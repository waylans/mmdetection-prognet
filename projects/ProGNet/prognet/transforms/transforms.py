import mmcv
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS
from mmdet.structures.bbox import autocast_box_type


@TRANSFORMS.register_module()
class PairedResize(BaseTransform):
    def __init__(self, scale, keep_ratio=False, interpolation="bilinear"):
        self.scale = tuple(scale)
        self.keep_ratio = keep_ratio
        self.interpolation = interpolation

    @autocast_box_type()
    def transform(self, results):
        if self.keep_ratio:
            visible, scale_factor = mmcv.imrescale(
                results["img"], self.scale, return_scale=True, interpolation=self.interpolation
            )
            new_h, new_w = visible.shape[:2]
            w_scale = h_scale = scale_factor
        else:
            visible, w_scale, h_scale = mmcv.imresize(
                results["img"], self.scale, return_scale=True, interpolation=self.interpolation
            )
            new_h, new_w = visible.shape[:2]
        thermal = mmcv.imresize(
            results["thermal_img"], (new_w, new_h), interpolation=self.interpolation
        )
        results["img"] = visible
        results["thermal_img"] = thermal
        results["img_shape"] = (new_h, new_w)
        results["scale_factor"] = (w_scale, h_scale)
        if "gt_bboxes" in results:
            results["gt_bboxes"].rescale_((w_scale, h_scale))
            results["gt_bboxes"].clip_((new_h, new_w))
        if "gt_masks" in results:
            results["gt_masks"] = results["gt_masks"].resize((new_h, new_w))
        return results


@TRANSFORMS.register_module()
class PairedRandomFlip(BaseTransform):
    def __init__(self, prob=0.5, direction="horizontal"):
        self.prob = prob
        self.direction = direction

    @autocast_box_type()
    def transform(self, results):
        flip = bool(np.random.rand() < self.prob)
        results["flip"] = flip
        results["flip_direction"] = self.direction if flip else None
        if not flip:
            return results
        results["img"] = mmcv.imflip(results["img"], direction=self.direction)
        results["thermal_img"] = mmcv.imflip(
            results["thermal_img"], direction=self.direction
        )
        if "gt_bboxes" in results:
            results["gt_bboxes"].flip_(results["img_shape"], self.direction)
        if "gt_masks" in results:
            results["gt_masks"] = results["gt_masks"].flip(self.direction)
        return results

