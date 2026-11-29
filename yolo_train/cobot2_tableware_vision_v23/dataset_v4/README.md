# Tableware YOLO11 Instance Segmentation — dataset_v4

Source: RealRealJJINChoijong.v1i.coco-segmentation.zip (unmodified). Export originally 432x432.

Mapping aligned to user screenshot `dataset/data.yaml`:
0 rice_bowl, 1 soup_bowl, 2 plate, 3 cup, 4 spoon, 5 fork, 6 bottle.

This dataset excludes RLE annotation masks with <100 foreground pixels,
and splits two manually verified fork masks which incorrectly grouped two real forks into one instance.
No object count cap. Legitimate occluded/nested bowl instances are kept.

WARNING: Train/Val/Test contain temporally adjacent shots. For scientific evaluation
collect a separate holdout session from a different date/table arrangement.

Extract this ZIP in the project directory, creating `dataset_v4`.
From Docker `/yolo_train/cobot2_tableware_vision_v23`:

    python3 train.py --data dataset_v4/data.yaml --check-only
    python3 train.py --data dataset_v4/data.yaml \
      --model runs/rice_soup_bottle_v3_gpu/weights/best.pt \
      --epochs 150 --imgsz 640 --batch 8 --device 0 --patience 35 \
      --name rice_soup_bottle_v4_cleaned

Use `configs/data_runtime.yaml` only until the next training invocation; it is overwritten.
See `qa/report.json`, `qa/excluded_annotations.csv`, `qa/manual_review.csv`,
`qa/special_handling.csv`, and preview images.
