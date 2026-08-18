from mmdet.models.dense_heads import FCOSHead
from mmdet.registry import MODELS
from torch import nn
from torch.nn import functional as F


@MODELS.register_module()
class PromptGuidedFCOSHead(FCOSHead):
    def __init__(self, *args, prompt_channels=1, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.in_channels
        self.feature_projection = nn.Conv2d(channels, channels, 1)
        self.prompt_projection = nn.Sequential(
            nn.Conv2d(prompt_channels, channels, 3, padding=1),
            nn.GroupNorm(32, channels),
            nn.GELU(),
        )
        self.mapping = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(32, channels),
            nn.GELU(),
        )

    def enhance(self, feature, prompt_map):
        prompt_map = F.interpolate(
            prompt_map, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        query = F.normalize(self.feature_projection(feature), dim=1)
        prompt = F.normalize(self.prompt_projection(prompt_map), dim=1)
        similarity = (query * prompt).sum(dim=1, keepdim=True)
        attention = similarity.flatten(2).softmax(dim=-1).view_as(similarity)
        attention = attention * attention.shape[-2] * attention.shape[-1]
        return self.mapping(feature * (1 + attention))

    def forward(self, features, prompt_map=None):
        if prompt_map is not None:
            features = tuple(self.enhance(feature, prompt_map) for feature in features)
        return super().forward(features)

    def loss(self, features, batch_data_samples, prompt_map=None):
        outputs = self(features, prompt_map)
        return self.loss_by_feat(
            *outputs,
            batch_gt_instances=[sample.gt_instances for sample in batch_data_samples],
            batch_img_metas=[sample.metainfo for sample in batch_data_samples],
            batch_gt_instances_ignore=[sample.ignored_instances for sample in batch_data_samples],
        )

    def predict(self, features, batch_data_samples, rescale=False, prompt_map=None):
        outputs = self(features, prompt_map)
        return self.predict_by_feat(
            *outputs,
            batch_img_metas=[sample.metainfo for sample in batch_data_samples],
            rescale=rescale,
        )

