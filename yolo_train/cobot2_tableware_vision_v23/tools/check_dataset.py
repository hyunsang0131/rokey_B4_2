#!/usr/bin/env python3
"""Validate YOLO instance-segmentation dataset; does not change any files."""
import argparse
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
import yaml

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def polygon_area(xy):
    pairs = list(zip(xy[::2], xy[1::2]))
    return abs(sum(x * pairs[(i + 1) % len(pairs)][1] - y * pairs[(i + 1) % len(pairs)][0]
                   for i, (x, y) in enumerate(pairs))) / 2.0


def image_dir_to_label_dir(img_dir: Path):
    # Ultralytics mapping: /images/ -> /labels/, works both:
    # dataset/images/train and Roboflow dataset/train/images.
    parts = list(img_dir.parts)
    matches = [i for i, v in enumerate(parts) if v == 'images']
    if not matches:
        raise ValueError(f'images component missing in image path: {img_dir}')
    parts[matches[-1]] = 'labels'
    return Path(*parts)


def validate(data_file: Path):
    data_file = Path(data_file).expanduser().resolve()
    if not data_file.is_file():
        raise SystemExit(f'DATASET ERROR: missing data.yaml: {data_file}')
    data = yaml.safe_load(data_file.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or 'names' not in data:
        raise SystemExit('DATASET ERROR: data.yaml needs names: and train:/val:/test:')
    raw = data['names']
    if isinstance(raw, dict):
        try: names = {int(k): str(v) for k, v in raw.items()}
        except (ValueError, TypeError): raise SystemExit('DATASET ERROR: invalid class keys')
    elif isinstance(raw, list):
        names = dict(enumerate(map(str, raw)))
    else:
        raise SystemExit('DATASET ERROR: names must be a list or dict')
    if sorted(names) != list(range(len(names))) or len(set(names.values())) != len(names):
        raise SystemExit(f'DATASET ERROR: class IDs must be contiguous and names unique: {names}')
    declared_path = data.get('path')
    dataset_root = ((data_file.parent / declared_path).resolve()
                    if declared_path and not Path(declared_path).is_absolute()
                    else Path(declared_path).resolve() if declared_path else data_file.parent)

    errors, warnings = [], []
    img_hashes = defaultdict(list)
    totals = Counter()
    split_counts = {}
    for split in ('train', 'val', 'test'):
        rel = data.get(split)
        if not isinstance(rel, str) or not rel.strip():
            errors.append(f'{split}: data.yaml missing split path')
            continue
        img_dir = (dataset_root / rel).resolve()
        if not img_dir.is_dir():
            errors.append(f'{split}: missing image directory: {img_dir}')
            continue
        try:
            lbl_dir = image_dir_to_label_dir(img_dir)
        except ValueError as exc:
            errors.append(str(exc)); continue
        if not lbl_dir.is_dir():
            errors.append(f'{split}: missing corresponding labels directory: {lbl_dir}')
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)
        split_counts[split] = len(imgs)
        per_class = Counter()
        empty = 0
        for im in imgs:
            sha = hashlib.sha256()
            with im.open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    sha.update(block)
            img_hashes[sha.hexdigest()].append((split, str(im)))
            label = lbl_dir / (im.stem + '.txt')
            if not label.exists():
                empty += 1
                continue  # Negative/background images may have no labels.
            lines = label.read_text(encoding='utf-8').splitlines()
            if not any(x.strip() for x in lines): empty += 1
            for lineno, row in enumerate(lines, 1):
                if not row.strip(): continue
                fields = row.split()
                if len(fields) < 7 or len(fields) % 2 == 0:
                    errors.append(f'{label}:{lineno}: expected class + >=3 (x,y) pairs, got {len(fields)} fields')
                    continue
                try:
                    cls = int(fields[0])
                    xy = [float(v) for v in fields[1:]]
                except ValueError:
                    errors.append(f'{label}:{lineno}: nonnumeric / noninteger class')
                    continue
                if cls not in names:
                    errors.append(f'{label}:{lineno}: unknown class {cls}')
                if any(not math.isfinite(v) or not (0.0 <= v <= 1.0) for v in xy):
                    errors.append(f'{label}:{lineno}: invalid normalized coordinates')
                if polygon_area(xy) < 1e-6:
                    errors.append(f'{label}:{lineno}: polygon has near-zero area')
                if len(fields) == 9:
                    # Can be four-point polygon OR mistakenly reused OBB labels; human review needed.
                    pass
                if cls in names:
                    per_class[names[cls]] += 1
                    totals[names[cls]] += 1
        im_stems = {p.stem for p in imgs}
        orphans = [p for p in lbl_dir.glob('*.txt') if p.stem not in im_stems]
        if orphans:
            errors.append(f'{split}: {len(orphans)} label files have no matching image (e.g. {orphans[0]})')
        print(f'{split:5s}: images={len(imgs):4d}, polygons={dict(per_class)}, background/no-TXT={empty}')
    if split_counts.get('train', 0) == 0 or split_counts.get('val', 0) == 0:
        errors.append('train and val each need at least one image')
    if split_counts.get('test', 0) == 0:
        warnings.append('test images are empty. Create a held-out test split before final evaluation.')
    for same in img_hashes.values():
        if len({s for s, _ in same}) > 1:
            errors.append(f'identical file across train/val/test: {same}')
    for cls in names.values():
        if totals[cls] == 0:
            warnings.append(f'class {cls!r} has ZERO annotated instances (cannot reliably learn this class)')
    if any(data.get('train', '').endswith('/images') for _ in [0]):
        pass
    print('Dataset:', dataset_root)
    print('Class IDs:', names)
    print('Total annotations:', dict(totals))
    print('WARNING: OBB 4-point rectangles also pass polygon syntax. Visually check actual MASK shapes.')
    print('WARNING: exact-hash check cannot catch near-duplicate consecutive video frames; split by session.')
    for msg in warnings:
        print('WARN:', msg)
    if errors:
        for msg in errors[:25]:
            print('ERROR:', msg)
        raise SystemExit(f'DATASET ERROR: {len(errors)} error(s); training aborted')
    return {'dataset_root': dataset_root, 'data_file': data_file, 'classes': names, 'counts': split_counts}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'dataset' / 'data.yaml')
    args = p.parse_args()
    validate(args.data)
    print('PASS: dataset validation')
