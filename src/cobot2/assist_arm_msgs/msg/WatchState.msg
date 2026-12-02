# webcam_watch → safety_monitor, intent_node (/assist/watch). 웹캠 안전 감시 (15 Hz 이상)
std_msgs/Header header             # frame_id = base_link
bool valid                         # 캘리브레이션·영상이 있어 판단 가능
bool person_present
bool stop_palm                     # 멈춤 손바닥 (연속 N프레임 확인됨)
float32 stop_confidence
geometry_msgs/Point[] points       # 손·팔 점들을 테이블 평면에 옮긴 위치 (base_link, m) — 근접 판단용
geometry_msgs/Point palm           # 손바닥 중심 (테이블 평면, m)
geometry_msgs/Point person         # 사람 위치 대략 (어깨 중심을 테이블 평면에, m)
