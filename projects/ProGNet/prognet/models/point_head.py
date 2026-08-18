import torch
from mmdet.registry import MODELS
from torch import nn
from torch.nn import functional as F

from ..utils import draw_gaussian, gaussian_radius


def make_head(in_channels, hidden_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
        nn.GroupNorm(32, hidden_channels),
        nn.GELU(),
        nn.Conv2d(hidden_channels, out_channels, 1),
    )


@MODELS.register_module()
class CrossModalPointHead(nn.Module):
    def __init__(
        self,
        in_channels=256,
        hidden_channels=256,
        max_points=32,
        score_threshold=0.15,
        heatmap_weight=0.5,
        size_weight=0.5,
    ):
        super().__init__()
        self.max_points = max_points
        self.score_threshold = score_threshold
        self.heatmap_weight = heatmap_weight
        self.size_weight = size_weight
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, 1),
            nn.GroupNorm(32, hidden_channels),
            nn.GELU(),
        )
        self.center_head = make_head(hidden_channels, hidden_channels, 1)
        self.size_head = make_head(hidden_channels, hidden_channels, 2)
        nn.init.constant_(self.center_head[-1].bias, -2.19)

    def forward(self, visible, thermal):
        feature = self.projection(torch.cat([visible, thermal], dim=1))
        return self.center_head(feature).sigmoid(), F.softplus(self.size_head(feature))

    def build_targets(self, heatmap, data_samples, active_modalities):
        batch, _, height, width = heatmap.shape
        heatmap_target = heatmap.new_zeros((batch, 1, height, width))
        size_target = heatmap.new_zeros((batch, 2, height, width))
        size_mask = torch.zeros((batch, height, width), device=heatmap.device, dtype=torch.bool)
        for batch_index, (sample, active) in enumerate(zip(data_samples, active_modalities)):
            boxes = sample.gt_instances.bboxes
            modalities = getattr(sample.gt_instances, "modalities", None)
            if modalities is not None:
                keep = (modalities == active) | (modalities == 2)
                boxes = boxes[keep]
            image_height, image_width = sample.metainfo["img_shape"][:2]
            scale_x = width / image_width
            scale_y = height / image_height
            for box in boxes:
                x1, y1, x2, y2 = box
                box_width = max(float((x2 - x1) * scale_x), 1e-4)
                box_height = max(float((y2 - y1) * scale_y), 1e-4)
                center_x = min(max(int(float((x1 + x2) * 0.5 * scale_x)), 0), width - 1)
                center_y = min(max(int(float((y1 + y2) * 0.5 * scale_y)), 0), height - 1)
                radius = max(0, int(gaussian_radius(box_height, box_width)))
                draw_gaussian(heatmap_target[batch_index, 0], (center_x, center_y), radius)
                size_target[batch_index, :, center_y, center_x] = heatmap.new_tensor(
                    [box_width, box_height]
                )
                size_mask[batch_index, center_y, center_x] = True
        return heatmap_target, size_target, size_mask

    def loss(self, heatmap, size, data_samples, active_modalities):
        heatmap_target, size_target, size_mask = self.build_targets(
            heatmap, data_samples, active_modalities
        )
        loss_center = F.mse_loss(heatmap, heatmap_target)
        if size_mask.any():
            predicted = size.permute(0, 2, 3, 1)[size_mask]
            target = size_target.permute(0, 2, 3, 1)[size_mask]
            loss_size = F.l1_loss(predicted, target)
        else:
            loss_size = size.sum() * 0
        return {
            "loss_point_center": loss_center * self.heatmap_weight,
            "loss_point_size": loss_size * self.size_weight,
        }

    def points(self, heatmap, prompt_size):
        batch, _, height, width = heatmap.shape
        pooled = F.max_pool2d(heatmap, 3, stride=1, padding=1)
        scores = heatmap * pooled.eq(heatmap)
        flattened = scores.flatten(1)
        count = min(self.max_points, flattened.shape[1])
        values, indices = flattened.topk(count, dim=1)
        output_points = []
        output_labels = []
        for value, candidate_index in zip(values, indices):
            keep = value >= self.score_threshold
            index = candidate_index[keep]
            if index.numel() == 0:
                index = candidate_index[:1]
            x = index.remainder(width).float() * prompt_size / width
            y = torch.div(index, width, rounding_mode="floor").float() * prompt_size / height
            output_points.append(torch.stack([x, y], dim=-1))
            output_labels.append(torch.ones(index.numel(), device=heatmap.device, dtype=torch.int64))
        return output_points, output_labels

