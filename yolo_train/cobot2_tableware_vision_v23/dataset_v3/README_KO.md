# 식기 Segmentation V3 정리 데이터셋

원본: `soup_rice separated.v2i.coco-segmentation.zip` (Roboflow COCO instance segmentation).

## 포함 이미지
총 881장, 원본 train/valid/test 분할 유지. `images/{train,val,test}`와 `labels/{train,val,test}`를 사용.

## 클래스 ID
```
0 rice_bowl
1 soup_bowl
2 plate
3 cup
4 spoon
5 fork
6 bottle
```

## 자동 정리
- 실제 마스크 면적 100 픽셀² 미만 잡음 제거
- 큰 접시가 있는 장면에서 접시 내부 무늬의 작은 `plate` 분리 어노테이션(<700 픽셀²) 제거
- 더 큰 같은 클래스 마스크에 95% 초과로 덮힌 작은 중복 마스크 제거
- COCO의 RLE와 polygon을 YOLO segmentation polygon으로 변환
- 원본 COCO ZIP은 변경하지 않음

`qa/excluded_annotations.csv`: 제거한 각 어노테이션 (원본 COCO annotation ID 포함).
`qa/manual_review.csv`: 그릇/접시 중복·다수 검출 가능성이 있어 사람이 검수해야 할 이미지 목록.
`qa/visual_review.jpg`: 오버레이 샘플.
`qa/conversion_report.json`: 상세 통계.

## 주의 사항
- 432x432 Stretch로 export된 원본 이미지를 그대로 유지했으므로 비율 왜곡은 남아 있음.
- 연속 촬영한 프레임이 train/valid/test에 섞였을 수 있어, 검증 지표가 실제 성능보다 높게 나올 수 있음.
  **신뢰할 수 있는 평가를 위해 다른 촬영 세션으로 만든 별도 테스트셋을 권장함.**
- 남은 `rice_bowl`/`soup_bowl` 마스크 중 일부는 서로 가려져 있어 육안 검수가 필요.
- 이전 6클래스 v2 가중치를 초기 모델로 사용할 수 있으나 7클래스로 바뀌어 출력 헤드는 재학습됨.

## 학습: 기존 Docker `yolo-detection`
Ubuntu에서 ZIP을 `~/corecode/yolo_train/cobot2_tableware_vision_v23/`에 압축 해제하면
Docker 내부에 `/yolo_train/cobot2_tableware_vision_v23/dataset_v3`가 생김.

```bash
cd /yolo_train/cobot2_tableware_vision_v23
python3 train.py --data dataset_v3/data.yaml --check-only
python3 train.py --data dataset_v3/data.yaml \
  --model runs/rice_soup_v2_100ep/weights/best.pt \
  --epochs 100 --imgsz 640 --batch 4 --device cpu --patience 25 --name rice_soup_bottle_v3_cleaned
```

추가 검증에 사용할 수 있도록 원본 test 분할은 학습에 섞지 않았음.
