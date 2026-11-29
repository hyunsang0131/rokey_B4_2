# 촬영 및 분할 계획 (초기안)

- 실제 손목 RealSense 관찰 자세/거리/시야 중심으로 사진 촬영. 카메라가 움직일 때의 영상으로 로봇 동작을 결정하지 않음.
- Session A: 각 물체 단독 (위치, 회전, 거리, 조명). 단독 그릇 2개를 모두 `bowl`로 라벨.
- Session B: 서로 다른 2~6개 물체와 실제 식탁 배치.
- Session C: 부분 가림/교차. 포크 날 가려짐, 컵 투명/반사.
- Session D: 분리된 검증/최종 테스트용 다른 조명/배치 세션.
- 비슷한 연속 프레임은 같은 split로 묶기. Train에만 온라인 증강 적용.
- Roboflow에서 Object Detection/OBB가 아닌 **Instance Segmentation** Polygon으로 라벨.
- 직접 관찰해 보이지 않는 물체 영역은 임의로 마스크를 채우지 않기.
- Export 후 클래스 이름 `bowl,plate,cup,spoon,fork,chopsticks`를 실제 계약과 대조.
- `chopsticks` 데이터를 확보하지 못했다면 ZERO 라벨 경고를 무시하고 로봇에서 인식할 수 있다고 가정하지 말 것.
