import torch
from mmdet.models.detectors.base import BaseDetector
from mmdet.registry import MODELS
from torch import nn
from torch.nn import functional as F


@MODELS.register_module()
class ProGNet(BaseDetector):
    def __init__(
        self,
        sam_backbone,
        point_head,
        fusion_neck,
        bbox_head,
        data_preprocessor=None,
        train_cfg=None,
        test_cfg=None,
        init_cfg=None,
        feature_strides=(4, 8, 16, 32, 64),
        prompt_loss_weight=1.0,
        inference_modality="visible",
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.sam_backbone = MODELS.build(sam_backbone)
        self.point_head = MODELS.build(point_head)
        self.fusion_neck = MODELS.build(fusion_neck)
        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = MODELS.build(bbox_head)
        self.feature_strides = feature_strides
        self.prompt_loss_weight = prompt_loss_weight
        if inference_modality not in {"visible", "thermal"}:
            raise ValueError("inference_modality must be visible or thermal")
        self.inference_modality = inference_modality
        channels = fusion_neck.get("out_channels", 256)
        self.pyramid_lateral = nn.ModuleList(
            [nn.Conv2d(channels, channels, 1) for _ in feature_strides]
        )

    def _split_inputs(self, batch_inputs):
        if batch_inputs.shape[1] != 6:
            raise ValueError("ProGNet expects paired six-channel visible-thermal inputs")
        return batch_inputs[:, :3], batch_inputs[:, 3:]

    def _active_modalities(self, batch_size, device):
        if self.training:
            active = torch.randint(0, 2, (1,), device=device)
            return active.expand(batch_size)
        return torch.zeros(batch_size, device=device, dtype=torch.long)

    def _routed_samples(self, data_samples, active_modalities):
        routed = []
        for sample, active in zip(data_samples, active_modalities):
            clone = sample.clone()
            modalities = getattr(clone.gt_instances, "modalities", None)
            if modalities is not None:
                keep = (modalities == active) | (modalities == 2)
                clone.gt_instances = clone.gt_instances[keep]
            routed.append(clone)
        return routed

    def _pyramid(self, feature):
        output = []
        base_stride = 16
        for projection, stride in zip(self.pyramid_lateral, self.feature_strides):
            if stride < base_stride:
                scale = base_stride // stride
                level = F.interpolate(feature, scale_factor=scale, mode="bilinear", align_corners=False)
            elif stride > base_stride:
                scale = stride // base_stride
                level = F.max_pool2d(feature, kernel_size=scale, stride=scale)
            else:
                level = feature
            output.append(projection(level))
        return tuple(output)

    def extract_feat(self, batch_inputs):
        visible, thermal = self._split_inputs(batch_inputs)
        visible_feature, thermal_feature = self.sam_backbone(visible, thermal)
        heatmap, size = self.point_head(visible_feature, thermal_feature)
        fused = self.fusion_neck(visible_feature, thermal_feature)
        target_size = (batch_inputs.shape[-2] // 16, batch_inputs.shape[-1] // 16)
        fused = F.interpolate(fused, size=target_size, mode="bilinear", align_corners=False)
        return visible_feature, thermal_feature, fused, heatmap, size

    def _prompt_map(self, visible_feature, thermal_feature, heatmap, active_modalities):
        points, labels = self.point_head.points(
            heatmap.detach(), prompt_size=self.sam_backbone.input_size
        )
        features = torch.stack(
            [
                visible_feature[index] if int(active) == 0 else thermal_feature[index]
                for index, active in enumerate(active_modalities)
            ]
        )
        return self.sam_backbone.decode_prompts(
            features, points, labels, output_size=heatmap.shape[-2:]
        )

    def _inference_modalities(self, batch_size, device):
        value = 0 if self.inference_modality == "visible" else 1
        return torch.full((batch_size,), value, device=device, dtype=torch.long)

    def loss(self, batch_inputs, batch_data_samples):
        visible_feature, thermal_feature, fused, heatmap, size = self.extract_feat(batch_inputs)
        active = self._active_modalities(batch_inputs.shape[0], batch_inputs.device)
        point_losses = self.point_head.loss(heatmap, size, batch_data_samples, active)
        routed_samples = self._routed_samples(batch_data_samples, active)
        prompt_map = self._prompt_map(visible_feature, thermal_feature, heatmap, active)
        detection_losses = self.bbox_head.loss(
            self._pyramid(fused), routed_samples, prompt_map=prompt_map
        )
        losses = {key: value * self.prompt_loss_weight for key, value in point_losses.items()}
        losses.update(detection_losses)
        return losses

    def predict(self, batch_inputs, batch_data_samples, rescale=True):
        visible_feature, thermal_feature, fused, heatmap, _ = self.extract_feat(batch_inputs)
        active = self._inference_modalities(batch_inputs.shape[0], batch_inputs.device)
        prompt_map = self._prompt_map(visible_feature, thermal_feature, heatmap, active)
        results = self.bbox_head.predict(
            self._pyramid(fused), batch_data_samples, rescale=rescale, prompt_map=prompt_map
        )
        return self.add_pred_to_datasample(batch_data_samples, results)

    def _forward(self, batch_inputs, batch_data_samples=None):
        visible_feature, thermal_feature, fused, heatmap, _ = self.extract_feat(batch_inputs)
        active = self._inference_modalities(batch_inputs.shape[0], batch_inputs.device)
        prompt_map = self._prompt_map(visible_feature, thermal_feature, heatmap, active)
        return self.bbox_head(self._pyramid(fused), prompt_map)
