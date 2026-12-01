# v2.3 프로젝트 경계

이 폴더는 **학습/평가/RealSense RGB 디버그 프로젝트**이며, 로봇 제어를 구현하지 않습니다.

유저 제공 v2.3 설계안 기준:
- 모델 클래스명(실제 코드 기준): `bowl`, `plate`, `cup`, `spoon`, `fork`, `chopsticks`.
- 밥그릇/국그릇은 1차 시연에서 동일 클래스 `bowl`을 사용하고 위치로 구분.
- `hand_perception`: 호연 담당. RealSense 손 관절·웹캠 처리. **이 프로젝트는 손 인식을 구현하지 않음.**
- `object_perception`(spill) 및 `assist_yolo`는 은상 담당. 실제 3D 요청 서비스는 `/assist/get_3d_position` (`od_msg/SrvDepthPosition`).
- v2.3에서 내부/두산 경로는 **mm,deg**, RViz/TF 표준 경로는 **m,rad**. 임의 혼용 금지.
- 카메라 관측은 로봇이 빈손·관찰 자세·정지했을 때만 실 사용. 실험용 RGB 디버그 영상은 별도.
- **실제 `rokey_B4_2` 저장소의 `config/yolo_classes.yaml`과 모델 classes ID를 대조한 다음에만 assist_yolo에 배포.**
- `od_msg` .srv의 정확한 필드는 실제 파일 확인 전 추정 금지. 이 ZIP에는 서비스를 구현하지 않음.
- 사용자 제공 문서는 v2.3 제안안이며 최종 팀 승인/병합 여부는 저장소에서 확인.
