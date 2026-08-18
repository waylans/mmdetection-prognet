import cv2
import mmcv
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadPairedImageFromFile(BaseTransform):
    def __init__(self, to_float32=False, color_type="color", imdecode_backend="cv2"):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.imdecode_backend = imdecode_backend

    def transform(self, results):
        visible = mmcv.imread(
            results["img_path"], flag=self.color_type, backend=self.imdecode_backend
        )
        thermal = mmcv.imread(
            results["thermal_path"], flag=self.color_type, backend=self.imdecode_backend
        )
        if visible is None or thermal is None:
            raise FileNotFoundError((results["img_path"], results["thermal_path"]))
        if visible.shape[:2] != thermal.shape[:2]:
            thermal = cv2.resize(thermal, (visible.shape[1], visible.shape[0]))
        if self.to_float32:
            visible = visible.astype(np.float32)
            thermal = thermal.astype(np.float32)
        results["img"] = visible
        results["thermal_img"] = thermal
        results["img_shape"] = visible.shape[:2]
        results["ori_shape"] = visible.shape[:2]
        return results

