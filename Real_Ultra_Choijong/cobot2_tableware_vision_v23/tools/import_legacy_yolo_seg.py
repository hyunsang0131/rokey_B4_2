#!/usr/bin/env python3
"""기존 YOLO Polygon Segmentation 이미지/라벨을 새 공식 클래스 순서로 재매핑해 복사."""
import argparse, shutil
from pathlib import Path
from collections import Counter
import yaml

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True, help='기존 cutlery_seg dataset 루트: data.yaml, images/, labels/ 존재')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--prefix', default='legacy_')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    src, root = a.source.resolve(), a.root.resolve()
    names_src = yaml.safe_load((src / 'data.yaml').read_text(encoding='utf-8'))['names']
    names_dst = yaml.safe_load((root / 'dataset' / 'data.yaml').read_text(encoding='utf-8'))['names']
    src_classes = {int(k): v for k, v in names_src.items()} if isinstance(names_src, dict) else dict(enumerate(names_src))
    dst_classes = {int(k): v for k, v in names_dst.items()} if isinstance(names_dst, dict) else dict(enumerate(names_dst))
    byname = {v: k for k, v in dst_classes.items()}
    remap = {}
    for i, name in src_classes.items():
        if name not in byname:
            raise ValueError(f'목표 data.yaml에 없는 클래스: {name}')
        remap[i] = byname[name]
    print('클래스 매핑:', {src_classes[k]: f'{k} -> {v}' for k, v in remap.items()})
    counts = Counter(); to_write = []
    for split in ('train', 'val', 'test'):
        img_dir, lab_dir = src / 'images' / split, src / 'labels' / split
        if not img_dir.exists():
            continue
        for image in sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS):
            label = lab_dir / (image.stem + '.txt')
            new_image = root / 'dataset' / 'images' / split / (a.prefix + image.name)
            new_label = root / 'dataset' / 'labels' / split / (a.prefix + image.stem + '.txt')
            if new_image.exists() or new_label.exists():
                raise FileExistsError(f'덮어쓰기 방지: {new_image} 또는 {new_label}')
            lines = []
            if label.exists():
                for no, line in enumerate(label.read_text(encoding='utf-8').splitlines(), 1):
                    fields = line.split()
                    if not fields: continue
                    if len(fields) < 7 or len(fields) % 2 != 1:
                        raise ValueError(f'YOLO Polygon 아닌 라벨: {label}:{no}')
                    class_id = int(fields[0])
                    if class_id not in remap:
                        raise ValueError(f'정의되지 않은 클래스 {class_id}: {label}:{no}')
                    lines.append(' '.join([str(remap[class_id])] + fields[1:]))
                    counts[src_classes[class_id]] += 1
            to_write.append((image, new_image, new_label, '\n'.join(lines) + ('\n' if lines else '')))
    print('대상 이미지:', len(to_write), 'Polygon 수:', dict(counts))
    if a.dry_run:
        print('DRY RUN: 파일 변경 없음'); return
    for image, dest_image, dest_label, content in to_write:
        dest_image.parent.mkdir(parents=True,exist_ok=True)
        dest_label.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(image,dest_image)
        dest_label.write_text(content,encoding='utf-8')
    print('완료. tools/check_dataset.py로 전체 점검하세요. 원본은 변경하지 않았습니다.')

if __name__ == '__main__': main()
