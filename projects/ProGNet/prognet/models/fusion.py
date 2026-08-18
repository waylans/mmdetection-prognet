import math

import torch
from mmdet.registry import MODELS
from torch import nn


class CrossAttention(nn.Module):
    def __init__(self, channels, num_heads=8, dropout=0.0, max_source_tokens=1024):
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim**-0.5
        self.max_source_tokens = max_source_tokens
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_feature, source_feature):
        batch, _, height, width = query_feature.shape
        source_height, source_width = source_feature.shape[-2:]
        if source_height * source_width > self.max_source_tokens:
            ratio = math.sqrt(source_height * source_width / self.max_source_tokens)
            pooled_size = (
                max(1, int(source_height / ratio)),
                max(1, int(source_width / ratio)),
            )
            source_feature = torch.nn.functional.adaptive_avg_pool2d(source_feature, pooled_size)
        query = self.q(query_feature).reshape(batch, self.num_heads, self.head_dim, -1)
        key = self.k(source_feature).reshape(batch, self.num_heads, self.head_dim, -1)
        value = self.v(source_feature).reshape(batch, self.num_heads, self.head_dim, -1)
        attention = torch.matmul(query.transpose(-2, -1), key) * self.scale
        attention = self.dropout(attention.softmax(dim=-1))
        output = torch.matmul(attention, value.transpose(-2, -1)).transpose(-2, -1)
        output = output.reshape(batch, self.channels, height, width)
        return self.proj(output) + query_feature


@MODELS.register_module()
class CrossModalDetectionNeck(nn.Module):
    def __init__(
        self, in_channels=256, out_channels=256, num_heads=8, dropout=0.0, max_source_tokens=1024
    ):
        super().__init__()
        self.visible_projection = nn.Conv2d(in_channels, out_channels, 1)
        self.thermal_projection = nn.Conv2d(in_channels, out_channels, 1)
        self.visible_from_thermal = CrossAttention(
            out_channels, num_heads, dropout, max_source_tokens
        )
        self.thermal_from_visible = CrossAttention(
            out_channels, num_heads, dropout, max_source_tokens
        )
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid(),
        )
        self.output = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
        )

    def forward(self, visible, thermal):
        visible = self.visible_projection(visible)
        thermal = self.thermal_projection(thermal)
        visible_updated = self.visible_from_thermal(visible, thermal)
        thermal_updated = self.thermal_from_visible(thermal, visible)
        gate = self.gate(torch.cat([visible_updated, thermal_updated], dim=1))
        fused = gate * visible_updated + (1 - gate) * thermal_updated
        return self.output(fused)

