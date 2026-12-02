# safety_monitor → task_manager, intent_node (/assist/safety). 5 Hz + 바뀔 때
uint8 OK=0
uint8 PAUSE=1                      # 손이 작업 지점 200mm 안 → move_pause, 빠지면 자동 move_resume
uint8 STOP=2                       # 멈춤 손바닥·"멈춰"·heartbeat 끊김 → move_stop, resume 요청으로만 해제
std_msgs/Header header
uint8 state
string reason                      # proximity / gesture_stop / voice_stop / heartbeat:<node> / dance_* / manual
string mode                        # normal / dance
float32 hand_distance              # 손·팔 ↔ 작업 지점 최소 거리 (m), -1 = 모름
