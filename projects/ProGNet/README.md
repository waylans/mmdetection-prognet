# ProG-Net

This project adds prompt-guided visible-thermal tiny object detection to the bundled MMDetection 3.3.0 source tree.

## Environment

```bash
conda create -n prognet python=3.10 -y
conda activate prognet
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install "mmengine>=0.10.4,<1.0" "mmcv>=2.1.0,<2.2.0"
pip install -r requirements/build.txt
pip install -v -e .
pip install -r projects/ProGNet/requirements.txt
```

Download the official SAM ViT-B checkpoint into `checkpoints/sam_vit_b_01ec64.pth`.

## Data

```text
data/RGBT-Tiny/
    ├── annotations_coco/
    │   ├── instances_00_train2017.json
    │   ├── instances_00_test2017.json
    │   ├── instances_01_train2017.json
    │   └── instances_01_test2017.json
    └── images/
        ├── DJI_0022_1/
        │   ├── 00/
        │   └── 01/
        ├── DJI_0024_2/
        │   ├── 00/
        │   └── 01/
        └── ...
```

`00` is the visible modality and `01` is the thermal modality. The loader reads visible samples from `instances_00_*.json`, pairs the corresponding thermal images by replacing the `00` path component with `01`, and merges thermal annotations from `instances_01_*.json`. Pairing uses the DJI sequence and relative frame path because visible and thermal image ids differ.

The default `data_root` is `data/RGBT-Tiny/`, relative to the MMDetection repository root. Set `RGBT_TINY_ROOT` only when using another location:

```bash
export RGBT_TINY_ROOT=/path/to/RGBT-Tiny/
python tools/train.py projects/ProGNet/configs/prognet_sam_b_rgbt_640x512.py
```

On Windows PowerShell:

```powershell
$env:RGBT_TINY_ROOT="D:/datasets/RGBT-Tiny/"
python tools/train.py projects/ProGNet/configs/prognet_sam_b_rgbt_640x512.py
```

Validate all annotation pairs and a sample of image files before training:

```bash
python projects/ProGNet/tools/validate_rgbt_dataset.py "data/RGBT-Tiny"
```

## Train

Set `data_root`, `class_names`, and `sam_checkpoint` in the config.

```bash
python tools/train.py projects/ProGNet/configs/prognet_sam_b_rgbt_640x512.py
```

## Test

```bash
python tools/test.py \
  projects/ProGNet/configs/prognet_sam_b_rgbt_640x512.py \
  work_dirs/prognet_sam_b_rgbt_640x512/best_coco_bbox_mAP_epoch_24.pth
```

Use `--cfg-options model.inference_modality=thermal` for thermal-routed prompt decoding. The default evaluator reports visible metrics against `instances_00_test2017.json` and thermal metrics against `instances_01_test2017.json`.

## Inference

```bash
python projects/ProGNet/tools/infer.py \
  projects/ProGNet/configs/prognet_sam_b_rgbt_640x512.py \
  work_dirs/prognet_sam_b_rgbt_640x512/best_coco_bbox_mAP_epoch_24.pth \
  visible.jpg \
  thermal.jpg \
  --output outputs/result.jpg
```

## Release safety

Keep data, checkpoints, logs, drafts, peer-review material, private paths, access keys, and unpublished results out of version control. Use a private repository until the work is public.

Run `python projects/ProGNet/tools/package_release.py` to build a sanitized source archive containing the complete MMDetection tree.
