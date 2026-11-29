# Cutlery — YOLO11 Instance Segmentation dataset

This is a conversion of Roboflow COCO Segmentation polygons (NOT OBB).

**Class convention**: `0=spoon`, `1=fork`, matching the prior cutlery YOLO project.
COCO input used `1=fork`, `2=spoon` (with unused category 0 placeholder).

## Layout

`data.yaml`, `images/{train,val,test}/*.jpg`, `labels/{train,val,test}/*.txt`.
Each non-empty TXT row: `class x1 y1 ... xn yn`, normalized to `[0,1]`.
Empty TXT files indicate images without labeled target objects.

## Training (Docker `yolo-detection`)

Extract ZIP into host `~/corecode/yolo_train/`; the project appears in Docker as
`/yolo_train/cutlery_seg`.

```bash
cd /yolo_train/cutlery_seg
yolo segment train \
  model=yolo11n-seg.pt \
  data=/yolo_train/cutlery_seg/data.yaml \
  epochs=50 imgsz=640 batch=4 device=cpu \
  project=/yolo_train/cutlery_seg/runs name=cutlery_seg_v1
```

For a quick smoke test set `epochs=3` and `name=cutlery_seg_smoke`.
This is *segmentation*, not OBB: do not use the OBB version of `train.py`.

## Quality checks

`qa/conversion_report.json`: per-split counts.
`qa/excluded_tiny_annotations.csv`: source annotations excluded because the
polygon's bounding rectangle was smaller than 25 square pixels (the source
COCO JSON remains unchanged; nothing is removed from the original ZIP).
`qa/label_preview.jpg`: a selection of polygon masks overlaid on images.

**Important**: check overlap images and incorrect classes manually. Even a
syntactically valid polygon is not automatically a correct mask. This export
contains only 162 original images from very similar tabletop scenes.
Avoid accidental near-duplicate frames across train/validation/test splits.
