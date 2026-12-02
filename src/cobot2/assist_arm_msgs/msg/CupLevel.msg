# 컵 수위 (옆에서 보는 카메라, webcam_watch 의 cup_level_node, 선택) → task_manager pour (/assist/cup_level)
std_msgs/Header header
float32 ratio                      # 0 (빈 컵) ~ 1 (가득 줄)
float32 confidence                 # 낮으면 pour 가 시간·각도 추정으로 대체
