import os


custom_imports = dict(imports=["projects.ProGNet.prognet"], allow_failed_imports=False)

data_root = os.getenv("RGBT_TINY_ROOT", "data/RGBT-Tiny/")
class_names = ("ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane")
metainfo = dict(classes=class_names)
num_classes = len(class_names)
sam_checkpoint = "checkpoints/sam_vit_b_01ec64.pth"

model = dict(
    type="ProGNet",
    data_preprocessor=dict(
        type="PairedDetDataPreprocessor",
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        thermal_mean=[0.0, 0.0, 0.0],
        thermal_std=[1.0, 1.0, 1.0],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    sam_backbone=dict(
        type="FrozenSAMBackbone",
        checkpoint=sam_checkpoint,
        model_type="vit_b",
        freeze=True,
        input_size=1024,
    ),
    point_head=dict(
        type="CrossModalPointHead",
        in_channels=256,
        hidden_channels=256,
        max_points=32,
        score_threshold=0.15,
        heatmap_weight=0.5,
        size_weight=0.5,
    ),
    fusion_neck=dict(
        type="CrossModalDetectionNeck",
        in_channels=256,
        out_channels=256,
        num_heads=8,
        dropout=0.0,
        max_source_tokens=1024,
    ),
    bbox_head=dict(
        type="PromptGuidedFCOSHead",
        num_classes=num_classes,
        in_channels=256,
        feat_channels=256,
        stacked_convs=4,
        strides=[4, 8, 16, 32, 64],
        regress_ranges=((-1, 32), (32, 64), (64, 128), (128, 256), (256, 1e8)),
        center_sampling=True,
        center_sample_radius=1.5,
        norm_on_bbox=True,
        centerness_on_reg=True,
        loss_cls=dict(
            type="FocalLoss",
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0,
        ),
        loss_bbox=dict(type="GIoULoss", loss_weight=1.0),
        loss_centerness=dict(type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0),
    ),
    feature_strides=(4, 8, 16, 32, 64),
    prompt_loss_weight=1.0,
    inference_modality="visible",
    train_cfg=None,
    test_cfg=dict(
        nms_pre=2000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type="nms", iou_threshold=0.6),
        max_per_img=500,
    ),
)

train_pipeline = [
    dict(type="LoadPairedImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="PairedResize", scale=(640, 512), keep_ratio=False),
    dict(type="PairedRandomFlip", prob=0.5, direction="horizontal"),
    dict(type="PackPairedDetInputs"),
]

test_pipeline = [
    dict(type="LoadPairedImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="PairedResize", scale=(640, 512), keep_ratio=False),
    dict(type="PackPairedDetInputs"),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=dict(
        type="RGBTCoCoDataset",
        data_root=data_root,
        ann_file="annotations_coco/instances_00_train2017.json",
        thermal_ann_file="annotations_coco/instances_01_train2017.json",
        data_prefix=dict(img="images/"),
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=True, min_size=1),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="RGBTCoCoDataset",
        data_root=data_root,
        ann_file="annotations_coco/instances_00_test2017.json",
        thermal_ann_file="annotations_coco/instances_01_test2017.json",
        data_prefix=dict(img="images/"),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline,
    ),
)
test_dataloader = val_dataloader

val_evaluator = [
    dict(
        type="PairedCocoMetric",
        modality="visible",
        ann_file=data_root + "annotations_coco/instances_00_test2017.json",
        metric="bbox",
        prefix="visible",
        format_only=False,
    ),
    dict(
        type="PairedCocoMetric",
        modality="thermal",
        ann_file=data_root + "annotations_coco/instances_01_test2017.json",
        metric="bbox",
        prefix="thermal",
        format_only=False,
    ),
]
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

optim_wrapper = dict(
    type="AmpOptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=1e-4),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type="CosineAnnealingLR", by_epoch=True, begin=0, end=24, eta_min=1e-6),
]

default_scope = "mmdet"
default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
    param_scheduler=dict(type="ParamSchedulerHook"),
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=3, save_best="coco/bbox_mAP"),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="DetVisualizationHook"),
)
env_cfg = dict(cudnn_benchmark=True, mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0))
vis_backends = [dict(type="LocalVisBackend")]
visualizer = dict(type="DetLocalVisualizer", vis_backends=vis_backends, name="visualizer")
log_processor = dict(type="LogProcessor", window_size=50, by_epoch=True)
log_level = "INFO"
load_from = None
resume = False
randomness = dict(seed=3407, deterministic=False)
work_dir = "work_dirs/prognet_sam_b_rgbt_640x512"
