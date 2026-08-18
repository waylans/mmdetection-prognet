import copy

from mmdet.evaluation import CocoMetric
from mmdet.registry import METRICS


@METRICS.register_module()
class PairedCocoMetric(CocoMetric):
    def __init__(self, *args, modality="visible", **kwargs):
        if modality not in {"visible", "thermal"}:
            raise ValueError("modality must be visible or thermal")
        self.modality = modality
        super().__init__(*args, **kwargs)

    def process(self, data_batch, data_samples):
        if self.modality == "visible":
            return super().process(data_batch, data_samples)
        remapped = []
        for data_sample in data_samples:
            sample = copy.deepcopy(data_sample)
            sample["img_id"] = sample["thermal_img_id"]
            remapped.append(sample)
        return super().process(data_batch, remapped)

