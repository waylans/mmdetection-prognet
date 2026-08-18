from contextlib import nullcontext

import torch
from mmdet.registry import MODELS
from torch import nn
from torch.nn import functional as F


@MODELS.register_module()
class FrozenSAMBackbone(nn.Module):
    def __init__(self, checkpoint, model_type="vit_b", freeze=True, input_size=1024):
        super().__init__()
        try:
            from segment_anything import sam_model_registry
        except ImportError as error:
            raise ImportError("Install segment-anything before building FrozenSAMBackbone") from error
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint)
        self.freeze = freeze
        self.input_size = input_size
        self.out_channels = 256
        if freeze:
            self.sam.requires_grad_(False)
            self.sam.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.sam.eval()
        return self

    def encode(self, images):
        resized = F.interpolate(
            images, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
        )
        resized = (resized - self.sam.pixel_mean) / self.sam.pixel_std
        context = torch.no_grad() if self.freeze else nullcontext()
        with context:
            features = self.sam.image_encoder(resized)
        return features

    def decode_prompts(self, features, points, labels, output_size):
        batch_masks = []
        context = torch.no_grad() if self.freeze else nullcontext()
        with context:
            for feature, point, label in zip(features, points, labels):
                if point.numel() == 0:
                    batch_masks.append(feature.new_zeros((1, *output_size)))
                    continue
                sparse, dense = self.sam.prompt_encoder(
                    points=(point.unsqueeze(0), label.unsqueeze(0)), boxes=None, masks=None
                )
                low_res, _ = self.sam.mask_decoder(
                    image_embeddings=feature.unsqueeze(0),
                    image_pe=self.sam.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse,
                    dense_prompt_embeddings=dense,
                    multimask_output=False,
                )
                mask = F.interpolate(
                    low_res, size=output_size, mode="bilinear", align_corners=False
                ).sigmoid()
                batch_masks.append(mask.squeeze(0))
        return torch.stack(batch_masks)

    def forward(self, visible, thermal):
        return self.encode(visible), self.encode(thermal)

