import copy
import os.path as osp
from pathlib import PurePosixPath

from mmengine.fileio import get_local_path
from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS


def normalized_path(value):
    value = value.replace("\\", "/").lstrip("./")
    return value[7:] if value.startswith("images/") else value


def paired_path(value, source="00", target="01"):
    parts = list(PurePosixPath(normalized_path(value)).parts)
    for index, part in enumerate(parts):
        if part == source:
            parts[index] = target
            return "/".join(parts)
    raise ValueError(f"Image path has no {source} modality directory: {value}")


def pair_key(value):
    parts = list(PurePosixPath(normalized_path(value)).parts)
    parts = ["modality" if part in {"00", "01"} else part for part in parts]
    return "/".join(parts)


@DATASETS.register_module()
class RGBTCoCoDataset(CocoDataset):
    def __init__(self, *args, thermal_ann_file=None, **kwargs):
        self.thermal_ann_file = thermal_ann_file
        super().__init__(*args, **kwargs)

    def load_data_list(self):
        with get_local_path(self.ann_file, backend_args=self.backend_args) as visible_path:
            visible_coco = self.COCOAPI(visible_path)
        thermal_coco = None
        if self.thermal_ann_file:
            thermal_ann_file = self._join_root(self.thermal_ann_file)
            with get_local_path(thermal_ann_file, backend_args=self.backend_args) as thermal_path:
                thermal_coco = self.COCOAPI(thermal_path)
        self.cat_ids = visible_coco.get_cat_ids(cat_names=self.metainfo["classes"])
        if not self.cat_ids:
            self.cat_ids = sorted(visible_coco.get_cat_ids())
        self.cat2label = {cat_id: index for index, cat_id in enumerate(self.cat_ids)}
        self.cat_img_map = copy.deepcopy(visible_coco.cat_img_map)
        thermal_category_map = self._category_map(visible_coco, thermal_coco)
        thermal_images = self._index_images(thermal_coco) if thermal_coco else {}
        data_list = []
        unmatched = []
        for image_id in visible_coco.get_img_ids():
            visible_image = copy.deepcopy(visible_coco.load_imgs([image_id])[0])
            visible_image["file_name"] = normalized_path(visible_image["file_name"])
            visible_image["img_id"] = image_id
            visible_anns = self._annotations(visible_coco, image_id, "visible", None)
            thermal_image_id = self._match_thermal_image(
                visible_image, image_id, thermal_images, thermal_coco
            )
            if thermal_coco is not None and thermal_image_id is None:
                unmatched.append(visible_image["file_name"])
            thermal_anns = (
                self._annotations(
                    thermal_coco, thermal_image_id, "thermal", thermal_category_map
                )
                if thermal_image_id is not None
                else []
            )
            parsed = self.parse_data_info(
                {
                    "raw_img_info": visible_image,
                    "raw_ann_info": visible_anns + thermal_anns,
                }
            )
            parsed["thermal_img_id"] = thermal_image_id
            data_list.append(parsed)
        if unmatched:
            preview = ", ".join(unmatched[:5])
            raise ValueError(f"Unable to pair {len(unmatched)} thermal annotations: {preview}")
        return data_list

    def _join_root(self, path):
        if osp.isabs(path):
            return path
        return osp.join(self.data_root, path)

    def _index_images(self, coco):
        index = {}
        for image_id in coco.get_img_ids():
            image = coco.load_imgs([image_id])[0]
            index[pair_key(image["file_name"])] = image_id
        return index

    def _category_map(self, visible_coco, thermal_coco):
        if thermal_coco is None:
            return None
        visible_by_name = {
            category["name"]: category["id"]
            for category in visible_coco.load_cats(visible_coco.get_cat_ids())
        }
        mapping = {}
        for category in thermal_coco.load_cats(thermal_coco.get_cat_ids()):
            if category["name"] not in visible_by_name:
                raise ValueError(f"Unknown thermal category: {category['name']}")
            mapping[category["id"]] = visible_by_name[category["name"]]
        return mapping

    def _match_thermal_image(self, visible_image, image_id, thermal_images, thermal_coco):
        if thermal_coco is None:
            return None
        key = pair_key(visible_image["file_name"])
        if key in thermal_images:
            return thermal_images[key]
        if image_id in thermal_coco.imgs:
            return image_id
        return None

    def _annotations(self, coco, image_id, modality, category_map):
        annotations = coco.load_anns(coco.get_ann_ids(img_ids=[image_id]))
        for annotation in annotations:
            annotation["modality"] = modality
            if category_map is not None:
                annotation["category_id"] = category_map[annotation["category_id"]]
        return annotations

    def parse_data_info(self, raw_data_info):
        data_info = super().parse_data_info(raw_data_info)
        visible_name = normalized_path(raw_data_info["raw_img_info"]["file_name"])
        data_info["thermal_path"] = osp.join(
            self.data_prefix["img"], paired_path(visible_name)
        )
        modalities = []
        raw_img = raw_data_info["raw_img_info"]
        for ann in raw_data_info["raw_ann_info"]:
            if ann.get("ignore", False):
                continue
            x1, y1, box_width, box_height = ann["bbox"]
            intersection_width = max(0, min(x1 + box_width, raw_img["width"]) - max(x1, 0))
            intersection_height = max(0, min(y1 + box_height, raw_img["height"]) - max(y1, 0))
            if intersection_width * intersection_height == 0:
                continue
            if ann["area"] <= 0 or box_width < 1 or box_height < 1:
                continue
            if ann["category_id"] not in self.cat_ids:
                continue
            modalities.append(ann.get("modality", "both"))
        data_info["instance_modalities"] = modalities
        return data_info
