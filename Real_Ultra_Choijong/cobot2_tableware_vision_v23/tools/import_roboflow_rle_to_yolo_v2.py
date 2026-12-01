#!/usr/bin/env python3
"""Convert Roboflow COCO instance-segmentation ZIP (compressed RLE or polygons)
into an isolated Ultralytics YOLO instance segmentation dataset, dataset_v2/.

Dependencies: numpy, opencv-python (or Ubuntu python3-opencv), PyYAML.
No pycocotools required. Never overwrites the previous dataset.

Example, inside Docker:
  python3 tools/import_roboflow_rle_to_yolo_v2.py \
    --zip 'exports/roboflow/soup_rice_v2.zip' --output dataset_v2 --dry-run
  python3 tools/import_roboflow_rle_to_yolo_v2.py \
    --zip 'exports/roboflow/soup_rice_v2.zip' --output dataset_v2
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile
import shutil
import cv2
import numpy as np

# These class names, not source COCO IDs, are used for remapping.
TARGET_CLASSES = ["rice_bowl", "soup_bowl", "plate", "cup", "spoon", "fork"]
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def decode_rle(encoded: dict) -> np.ndarray:
    """Decode standard COCO RLE, including compressed count strings.

    COCO RLE flattens in Fortran (column-major) pixel order.
    """
    h, w = map(int, encoded["size"])
    rle_counts = encoded["counts"]
    if isinstance(rle_counts, (list, tuple)):
        counts = [int(i) for i in rle_counts]
    else:
        if isinstance(rle_counts, bytes):
            rle_counts = rle_counts.decode("ascii")
        counts = []
        p = 0
        while p < len(rle_counts):
            value = 0
            bit = 0
            while True:
                c = ord(rle_counts[p]) - 48
                p += 1
                if not 0 <= c <= 63:
                    raise ValueError("Invalid compressed COCO RLE character")
                value |= (c & 0x1F) << (5 * bit)
                bit += 1
                if not (c & 0x20):
                    if c & 0x10:  # signed variable-length integer
                        value |= -(1 << (5 * bit))
                    break
            # pycocotools' rleFrString uses a second-order differential encoding
            if len(counts) > 2:
                value += counts[-2]
            counts.append(value)
    if any(c < 0 for c in counts) or sum(counts) != h * w:
        raise ValueError(f"COCO RLE run lengths do not sum to {h*w}")
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    for idx, count in enumerate(counts):
        if idx & 1:
            flat[pos:pos+count] = 255
        pos += count
    return flat.reshape((h, w), order="F")


def annotation_mask(ann: dict, height: int, width: int) -> np.ndarray:
    s = ann["segmentation"]
    if isinstance(s, dict):
        m = decode_rle(s)
        if m.shape != (height, width):
            raise ValueError(f"RLE size mismatch for annotation {ann['id']}")
        return m
    if isinstance(s, list):
        m = np.zeros((height, width), dtype=np.uint8)
        for polygon in s:
            if len(polygon) < 6 or len(polygon) % 2:
                raise ValueError(f"Invalid polygon at annotation {ann['id']}")
            pts = np.rint(np.array(polygon, dtype=float).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(m, [pts], 255)
        return m
    raise ValueError(f"Unsupported annotation mask type {type(s)}")


def mask_to_yolo_polygon(mask: np.ndarray, min_pixel_area: int) -> tuple[str | None, str]:
    area = int(np.count_nonzero(mask))
    if area < min_pixel_area:
        return None, "tiny_mask"
    # Disconnected tiny specks are ignored; largest coherent visible component
    # represents the object, as a single YOLO instance mask cannot encode holes.
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, "no_contour"
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 3 or cv2.contourArea(cnt) < 4:
        return None, "degenerate_polygon"
    # Keep the detailed external boundary (no extreme simplification of cutlery).
    pts = cnt.reshape(-1, 2)
    height, width = mask.shape
    x = np.clip(pts[:, 0] / float(width), 0, 1)
    y = np.clip(pts[:, 1] / float(height), 0, 1)
    coords = np.empty(pts.size, dtype=np.float64)
    coords[0::2] = x
    coords[1::2] = y
    # For diagnostic logging, if meaningful secondary components are present,
    # a single polygon cannot faithfully represent all the disconnected parts.
    if len(cnts) > 1:
        total = sum(cv2.contourArea(c) for c in cnts)
        if total > 0 and cv2.contourArea(cnt) / total < 0.95:
            issue = "multipart_largest_only"
        else:
            issue = "multipart_tiny_specks"
    else:
        issue = "ok"
    return " ".join(f"{v:.7f}" for v in coords), issue


def import_dataset(archive: Path, out: Path, min_pixel_area: int = 32, dry_run: bool = False) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Target folder is not empty: {out}. Choose another --output; existing data never overwritten.")
    report = {"source_zip": str(archive), "target_dataset": str(out),
              "target_names": TARGET_CLASSES, "min_mask_pixels": min_pixel_area,
              "splits": {}, "warnings": []}
    all_counts = Counter()
    class_to_id = {name: i for i, name in enumerate(TARGET_CLASSES)}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        for src_split, dst_split in SPLITS.items():
            json_name = f"{src_split}/_annotations.coco.json"
            if json_name not in names:
                raise FileNotFoundError(f"Missing COCO annotation: {json_name}")
            coco = json.loads(z.read(json_name))
            category_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
            used_categories = {category_id_to_name[a["category_id"]] for a in coco["annotations"]}
            unknown = sorted(used_categories - set(class_to_id))
            if unknown:
                raise ValueError(f"Unknown annotation classes in {src_split}: {unknown}")
            by_image: dict[int, list] = defaultdict(list)
            for ann in coco["annotations"]:
                by_image[ann["image_id"]].append(ann)
            stats = Counter(); issues = []
            for im in coco["images"]:
                src_img = f"{src_split}/{Path(im['file_name']).name}"
                if src_img not in names:
                    raise FileNotFoundError(f"Missing image in ZIP: {src_img}")
                height, width = int(im["height"]), int(im["width"])
                labels = []
                for ann in by_image[im["id"]]:
                    cat = category_id_to_name[ann["category_id"]]
                    m = annotation_mask(ann, height, width)
                    polygon, issue = mask_to_yolo_polygon(m, min_pixel_area)
                    if polygon is None:
                        stats[f"excluded_{issue}"] += 1
                        if len(issues) < 40: issues.append({"image": im['file_name'], "ann_id": ann['id'], "class": cat, "issue": issue, "mask_pixels": int(np.count_nonzero(m))})
                        continue
                    labels.append(f"{class_to_id[cat]} {polygon}")
                    stats[cat] += 1
                    if issue != "ok":
                        stats[issue] += 1
                        if len(issues) < 40: issues.append({"image": im['file_name'], "ann_id": ann['id'], "class": cat, "issue": issue})
                stats["images"] += 1
                if not labels: stats["empty_images"] += 1
                if not dry_run:
                    img_out = out / 'images' / dst_split / (f"v2_{Path(im['file_name']).name}")
                    label_out = out / 'labels' / dst_split / (img_out.stem + '.txt')
                    img_out.parent.mkdir(parents=True, exist_ok=True)
                    label_out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(src_img) as fi, img_out.open('wb') as fo:
                        shutil.copyfileobj(fi, fo)
                    label_out.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            report['splits'][dst_split] = {"counts": dict(stats), "sample_issues": issues}
            all_counts.update(stats)
    report["totals"] = dict(all_counts)
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'data.yaml').write_text(
            'train: images/train\nval: images/val\ntest: images/test\nnames:\n' +
            ''.join(f'  {i}: {name}\n' for i, name in enumerate(TARGET_CLASSES)), encoding='utf-8')
        (out / 'conversion_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'splits': report['splits'], 'totals': report['totals']}, ensure_ascii=False, indent=2)[:14000])
    print('DRY RUN: no files created' if dry_run else f'Created dataset: {out}')
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--zip', type=Path, required=True, help='Roboflow COCO segmentation ZIP')
    ap.add_argument('--output', type=Path, default=Path('dataset_v2'), help='Fresh isolated dataset directory')
    ap.add_argument('--min-mask-pixels', type=int, default=32, help='Filter tiny pixel-mask fragments (default: 32)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.min_mask_pixels < 1:
        ap.error('--min-mask-pixels must be >= 1')
    import_dataset(args.zip, args.output, args.min_mask_pixels, args.dry_run)


if __name__ == '__main__':
    main()
