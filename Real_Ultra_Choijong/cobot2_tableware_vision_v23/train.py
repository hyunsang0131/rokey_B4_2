#!/usr/bin/env python3
"""YOLO11 Instance Segmentation training entry point (offline only; NO robot motion).

  python3 train.py --check-only
  python3 train.py --epochs 3 --batch 4 --device cpu --name smoke
  python3 train.py --epochs 50 --batch 4 --device cpu --name tableware_v1
"""
import argparse
from pathlib import Path

import yaml
from tools.check_dataset import validate

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description='Tableware YOLO11 instance segmentation fine-tuning')
    p.add_argument('--data', type=Path, default=ROOT / 'dataset' / 'data.yaml', help='data.yaml 경로')
    p.add_argument('--model', default='yolo11n-seg.pt', help='Segmentation pretrained weights')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--device', default='cpu', help='cpu or 0 (CUDA available)')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--name', default='tableware_seg_v1')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--check-only', action='store_true', help='데이터셋 검사만 하고 종료')
    p.add_argument('--no-augment', action='store_true', help='증강을 꺼서 비교 실험')
    return p.parse_args()


def main():
    args = parse_args()
    data_file = args.data.expanduser().resolve()
    meta = validate(data_file)
    if args.check_only:
        print('\nPASS: training data check complete (training not started).')
        return
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1 or args.workers < 0:
        raise SystemExit('Invalid: epochs>=1, imgsz>=32, batch>=1, workers>=0 required')

    # Training config has absolute dataset root; avoids Docker's datasets_dir YAML resolution.
    cfg = yaml.safe_load(data_file.read_text(encoding='utf-8'))
    cfg['path'] = str(meta['dataset_root'])
    # Path values already validated; keep train/val/test as relative paths within dataset root.
    runtime = ROOT / 'configs' / 'data_runtime.yaml'
    runtime.parent.mkdir(parents=True, exist_ok=True)
    runtime.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')

    # Only import ML dependencies when actually training. --check-only works without ultralytics.
    from ultralytics import YOLO
    model = YOLO(args.model)
    if model.task != 'segment':
        raise SystemExit(f'Model must be task=segment, got {model.task}. Use yolo11n-seg.pt, not an OBB model.')

    aug = (dict(degrees=0.0, translate=0.0, scale=0.0, fliplr=0.0, flipud=0.0,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0)
           if args.no_augment else
           dict(degrees=20.0, translate=0.10, scale=0.20, fliplr=0.5, flipud=0.5,
                hsv_h=0.015, hsv_s=0.30, hsv_v=0.20, mosaic=0.0, mixup=0.0, copy_paste=0.0))

    model.train(data=str(runtime), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, workers=args.workers,
                patience=args.patience, project=str(ROOT / 'runs'), name=args.name,
                seed=args.seed, deterministic=True, **aug)
    out = Path(model.trainer.save_dir)
    print('\nTraining finished.')
    print('Results:', out)
    print('Best model:', out / 'weights' / 'best.pt')
    print('Validation/Test evaluation is a separate command; preserve held-out test set.')


if __name__ == '__main__':
    main()
