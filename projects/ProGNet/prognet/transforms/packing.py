import numpy as np
import torch
from mmcv.transforms import BaseTransform, to_tensor
from mmengine.structures import InstanceData
from mmdet.registry import TRANSFORMS
from mmdet.structures import DetDataSample


@TRANSFORMS.register_module()
class PackPairedDetInputs(BaseTransform):
    mapping = {
        "gt_bboxes": "bboxes",
        "gt_bboxes_labels": "labels",
        "gt_ignore_flags": "ignored",
    }

    def __init__(self, meta_keys=None):
        self.meta_keys = meta_keys or (
            "img_id",
            "img_path",
            "thermal_path",
            "thermal_img_id",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "flip",
            "flip_direction",
        )

    def transform(self, results):
        visible = np.ascontiguousarray(results["img"].transpose(2, 0, 1))
        thermal = np.ascontiguousarray(results["thermal_img"].transpose(2, 0, 1))
        inputs = torch.from_numpy(np.concatenate([visible, thermal], axis=0))
        data_sample = DetDataSample()
        valid = InstanceData()
        ignored = InstanceData()
        ignore_flags = results.get("gt_ignore_flags")
        for source, target in self.mapping.items():
            if source not in results or source == "gt_ignore_flags":
                continue
            value = results[source]
            if ignore_flags is None:
                valid[target] = to_tensor(value) if isinstance(value, np.ndarray) else value
            else:
                valid_value = value[ignore_flags == 0]
                ignored_value = value[ignore_flags == 1]
                valid[target] = (
                    to_tensor(valid_value) if isinstance(valid_value, np.ndarray) else valid_value
                )
                ignored[target] = (
                    to_tensor(ignored_value)
                    if isinstance(ignored_value, np.ndarray)
                    else ignored_value
                )
        modalities = results.get("instance_modalities", [])
        if modalities:
            encoded = torch.tensor(
                [{"visible": 0, "thermal": 1, "both": 2}.get(x, 2) for x in modalities],
                dtype=torch.long,
            )
            if ignore_flags is None:
                valid.modalities = encoded
            else:
                flags = torch.as_tensor(ignore_flags)
                valid.modalities = encoded[flags == 0]
                ignored.modalities = encoded[flags == 1]
        data_sample.gt_instances = valid
        data_sample.ignored_instances = ignored
        data_sample.set_metainfo({key: results[key] for key in self.meta_keys if key in results})
        return {"inputs": inputs, "data_samples": data_sample}
