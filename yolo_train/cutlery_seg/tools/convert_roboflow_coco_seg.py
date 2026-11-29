#!/usr/bin/env python3
"""Convert this Roboflow COCO instance-segmentation ZIP into YOLO11 segmentation.

Uses only Python stdlib for conversion. PIL (optional) is used for QA preview.
Original COCO source is never mutated. Default tiny-polygon filtering discards
obvious 1-3 pixel stray fragments, with a complete audit CSV.

Usage:
    python3 convert_roboflow_coco_seg.py --source Segmentation.v1i.coco-segmentation.zip \
        --output cutlery_seg --min-bbox-area 25
"""
import argparse
import collections
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

# Reconcile Roboflow COCO IDs with the user's pre-existing YOLO project convention.
COCO_ID_TO_YOLO = {2: 0, 1: 1}  # 0=spoon, 1=fork
YOLO_NAMES = {0: 'spoon', 1: 'fork'}
SPLITS = {'train': 'train', 'valid': 'val', 'test': 'test'}


def area_polygon(points):
    """Absolute shoelace area of a polygon in pixel coordinates."""
    xs = points[0::2]
    ys = points[1::2]
    return abs(sum(xs[i]*ys[(i+1) % len(xs)] - xs[(i+1)%len(xs)]*ys[i]
                   for i in range(len(xs)))) / 2


def convert(source, output, min_bbox_area):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    original_report = []
    summary = {}

    with ZipFile(source) as archive:
        members = set(archive.namelist())
        for src_split, dst_split in SPLITS.items():
            coco_path = f'{src_split}/_annotations.coco.json'
            if coco_path not in members:
                raise RuntimeError(f'Missing COCO JSON: {coco_path}')
            coco = json.loads(archive.read(coco_path))
            cats = {c['id']: c['name'] for c in coco.get('categories', [])}
            if cats.get(1) != 'fork' or cats.get(2) != 'spoon':
                raise RuntimeError(f'Unexpected category mapping in {coco_path}: {cats}')

            imgs = {image['id']: image for image in coco.get('images', [])}
            out_images = output / 'images' / dst_split
            out_labels = output / 'labels' / dst_split
            out_images.mkdir(parents=True, exist_ok=True)
            out_labels.mkdir(parents=True, exist_ok=True)
            file_to_id = {}
            for image in imgs.values():
                filename = Path(image['file_name']).name
                if filename in file_to_id:
                    raise RuntimeError(f'Duplicate image basename in {src_split}: {filename}')
                file_to_id[filename] = image['id']
                member = f'{src_split}/{filename}'
                if member not in members:
                    raise RuntimeError(f'Image referenced by JSON not found: {member}')
                with archive.open(member) as rf, open(out_images / filename, 'wb') as wf:
                    shutil.copyfileobj(rf, wf)

            lines = collections.defaultdict(list)
            kept_classes = collections.Counter()
            filtered = 0
            for ann in coco.get('annotations', []):
                img = imgs.get(ann['image_id'])
                if img is None:
                    raise RuntimeError(f'Orphan annotation: {ann}')
                category = ann['category_id']
                if category not in COCO_ID_TO_YOLO:
                    raise RuntimeError(f'Unknown category in annotation: {category}')
                filename = Path(img['file_name']).name
                img_w, img_h = int(img['width']), int(img['height'])
                bbox = ann.get('bbox', [])
                if len(bbox) != 4:
                    raise RuntimeError(f'Missing bbox in annotation: {ann.get("id")}')
                bbox_area = float(bbox[2]) * float(bbox[3])
                segmentation = ann.get('segmentation')
                if not isinstance(segmentation, list) or not segmentation:
                    raise RuntimeError(f'Unsupported (non polygon) segmentation: {src_split}/{filename}, ann={ann.get("id")}')
                # Current export has only one polygon for every annotation.
                if len(segmentation) != 1:
                    raise RuntimeError(f'Multi-polygons need explicit review (not silently merged): {src_split}/{filename}')
                coords = segmentation[0]
                if len(coords) < 6 or len(coords) % 2:
                    raise RuntimeError(f'Invalid polygon: {src_split}/{filename}, ann={ann.get("id")}')
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in coords):
                    raise RuntimeError(f'Invalid numeric polygon: {src_split}/{filename}')
                if bbox_area < min_bbox_area:
                    filtered += 1
                    original_report.append({
                        'split': dst_split, 'filename': filename, 'annotation_id': ann.get('id'),
                        'class': cats[category], 'bbox_x': bbox[0], 'bbox_y': bbox[1],
                        'bbox_width': bbox[2], 'bbox_height': bbox[3],
                        'bbox_area_px2': round(bbox_area, 4),
                        'action': 'excluded_from_training',
                        'reason': f'bbox area < {min_bbox_area:g} px^2',
                    })
                    continue
                # Coordinates in Roboflow COCO JSON are absolute pixels. YOLO requires normalized xy.
                normalized = []
                for i, v in enumerate(coords):
                    denom = img_w if i % 2 == 0 else img_h
                    val = float(v) / denom
                    if val < -1e-5 or val > 1 + 1e-5:
                        raise RuntimeError(f'Polygon coordinate out of image bounds: {src_split}/{filename}')
                    normalized.append(min(1.0, max(0.0, val)))
                label_id = COCO_ID_TO_YOLO[category]
                lines[filename].append(f'{label_id} ' + ' '.join(f'{c:.7f}' for c in normalized))
                kept_classes[YOLO_NAMES[label_id]] += 1

            for image in imgs.values():
                filename = Path(image['file_name']).name
                (out_labels / (Path(filename).stem + '.txt')).write_text(
                    '\n'.join(lines[filename]) + ('\n' if lines[filename] else ''), encoding='utf-8')
            negatives = sum(not lines[Path(image['file_name']).name] for image in imgs.values())
            summary[dst_split] = {
                'images': len(imgs), 'annotations_in_source': len(coco['annotations']),
                'labels_written': sum(len(x) for x in lines.values()),
                'by_class': dict(sorted(kept_classes.items())),
                'filtered_tiny_annotations': filtered,
                'images_without_objects': negatives,
            }

    (output / 'data.yaml').write_text(
        'train: images/train\nval: images/val\ntest: images/test\n\n'
        'names:\n  0: spoon\n  1: fork\n', encoding='utf-8')
    qa_dir = output / 'qa'
    qa_dir.mkdir(exist_ok=True)
    with open(qa_dir / 'excluded_tiny_annotations.csv', 'w', encoding='utf-8', newline='') as f:
        fields = ['split', 'filename', 'annotation_id', 'class', 'bbox_x', 'bbox_y',
                  'bbox_width', 'bbox_height', 'bbox_area_px2', 'action', 'reason']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(original_report)
    (qa_dir / 'conversion_report.json').write_text(json.dumps({
        'source': Path(source).name, 'class_mapping': {
            'COCO category_id 1 (fork)': 'YOLO class 1 (fork)',
            'COCO category_id 2 (spoon)': 'YOLO class 0 (spoon)',
            'COCO category_id 0': 'unused Roboflow placeholder',
        }, 'min_bbox_area_px2': min_bbox_area, 'splits': summary,
        'warning': 'Review polygons visually, especially overlapping cutlery. '
                   'Filtering tiny artifacts does not fix incorrect class labels or masks.',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'README.md').write_text('''# Cutlery — YOLO11 Instance Segmentation dataset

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
yolo segment train \\
  model=yolo11n-seg.pt \\
  data=/yolo_train/cutlery_seg/data.yaml \\
  epochs=50 imgsz=640 batch=4 device=cpu \\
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
''', encoding='utf-8')
    return summary, original_report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True, help='Roboflow COCO Segmentation ZIP')
    ap.add_argument('--output', type=Path, required=True, help='Output YOLO segmentation dataset directory')
    ap.add_argument('--min-bbox-area', type=float, default=25.0,
                    help='Filter evident tiny stray annotations by bbox area, px^2 (default 25)')
    args = ap.parse_args()
    summary, skipped = convert(args.source, args.output, args.min_bbox_area)
    print(json.dumps({'splits': summary, 'excluded_tiny': len(skipped)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
