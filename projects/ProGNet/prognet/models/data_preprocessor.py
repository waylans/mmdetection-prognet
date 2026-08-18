from mmdet.models import DetDataPreprocessor
from mmdet.registry import MODELS


@MODELS.register_module()
class PairedDetDataPreprocessor(DetDataPreprocessor):
    def __init__(self, *args, thermal_mean=None, thermal_std=None, **kwargs):
        mean = kwargs.pop("mean", None)
        std = kwargs.pop("std", None)
        kwargs.pop("bgr_to_rgb", None)
        if mean is not None:
            thermal_mean = thermal_mean or mean
            thermal_std = thermal_std or std
            mean = list(mean) + list(thermal_mean)
            std = list(std) + list(thermal_std)
        super().__init__(*args, mean=mean, std=std, bgr_to_rgb=False, **kwargs)

    def forward(self, data, training=False):
        if isinstance(data["inputs"], (list, tuple)):
            data["inputs"] = [paired[[2, 1, 0, 5, 4, 3], ...] for paired in data["inputs"]]
        else:
            data["inputs"] = data["inputs"][:, [2, 1, 0, 5, 4, 3], ...]
        return super().forward(data, training=training)
