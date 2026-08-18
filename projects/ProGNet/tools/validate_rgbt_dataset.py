import argparse
import json
from pathlib import Path, PurePosixPath


def normalize(value):
    value = value.replace("\\", "/").lstrip("./")
    return value[7:] if value.startswith("images/") else value


def pair_key(value):
    parts = list(PurePosixPath(normalize(value)).parts)
    parts = ["modality" if part in {"00", "01"} else part for part in parts]
    return "/".join(parts)


def load(path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def validate_split(root, split):
    annotation_root = root / "annotations_coco"
    visible = load(annotation_root / f"instances_00_{split}2017.json")
    thermal = load(annotation_root / f"instances_01_{split}2017.json")
    visible_categories = [(item["id"], item["name"]) for item in visible["categories"]]
    thermal_categories = [(item["id"], item["name"]) for item in thermal["categories"]]
    if visible_categories != thermal_categories:
        raise ValueError(f"{split}: category mismatch")
    visible_images = {pair_key(item["file_name"]): item for item in visible["images"]}
    thermal_images = {pair_key(item["file_name"]): item for item in thermal["images"]}
    missing_thermal = visible_images.keys() - thermal_images.keys()
    missing_visible = thermal_images.keys() - visible_images.keys()
    if missing_thermal or missing_visible:
        raise ValueError(
            f"{split}: missing thermal={len(missing_thermal)}, missing visible={len(missing_visible)}"
        )
    samples = list(visible_images.values())[:100]
    missing_files = []
    for sample in samples:
        visible_path = root / "images" / normalize(sample["file_name"])
        thermal_name = normalize(sample["file_name"]).replace("/00/", "/01/")
        thermal_path = root / "images" / thermal_name
        if not visible_path.is_file():
            missing_files.append(visible_path)
        if not thermal_path.is_file():
            missing_files.append(thermal_path)
    if missing_files:
        raise FileNotFoundError(str(missing_files[0]))
    print(
        split,
        f"pairs={len(visible_images)}",
        f"visible_annotations={len(visible['annotations'])}",
        f"thermal_annotations={len(thermal['annotations'])}",
        f"categories={visible_categories}",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    validate_split(args.root, "train")
    validate_split(args.root, "test")
    print("RGBT-Tiny validation passed")


if __name__ == "__main__":
    main()

