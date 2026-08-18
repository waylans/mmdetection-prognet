import argparse
from pathlib import Path

import cv2
import mmcv
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.runner import load_checkpoint
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("visible")
    parser.add_argument("thermal")
    parser.add_argument("--output", default="outputs/result.jpg")
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    register_all_modules()
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")
    model.dataset_meta = checkpoint.get("meta", {}).get("dataset_meta", cfg.metainfo)
    model.to(args.device).eval()
    pipeline_cfg = [step for step in cfg.test_pipeline if step["type"] != "LoadAnnotations"]
    pipeline = Compose(pipeline_cfg)
    packed = pipeline(
        dict(img_id=0, img_path=args.visible, thermal_path=args.thermal)
    )
    result = model.test_step(pseudo_collate([packed]))[0]
    image = mmcv.imread(args.visible)
    boxes = result.pred_instances.bboxes.cpu().numpy()
    scores = result.pred_instances.scores.cpu().numpy()
    labels = result.pred_instances.labels.cpu().numpy()
    names = model.dataset_meta["classes"]
    for box, score, label in zip(boxes, scores, labels):
        if score < args.score_thr:
            continue
        x1, y1, x2, y2 = box.astype(int)
        text = f"{names[label]} {score:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.putText(image, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mmcv.imwrite(image, output)


if __name__ == "__main__":
    main()

