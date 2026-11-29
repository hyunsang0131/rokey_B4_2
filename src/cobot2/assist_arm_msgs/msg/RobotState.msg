# task_manager → 모두 (/assist/robot_state, 5 Hz)
string IDLE="IDLE"
string OBSERVE="OBSERVE"             # 관찰 자세로 이동·스냅샷 중
string OBSERVING="OBSERVING"         # 관찰 자세에 멈춰 손동작 기다리는 중 (RealSense 손 인식 켜짐)
string WORK="WORK"
string RETURN="RETURN"
string PAUSED="PAUSED"
string STOPPED="STOPPED"
string ERROR="ERROR"
std_msgs/Header header
string state
string task                        # 지금 작업 (AssistRequest.task) 또는 ""
string skill                       # 지금 스킬 (observe / pick / place / pour / wipe / dance / home …)
string holding                     # 들고 있는 물체 종류, 빈손이면 ""
bool observing                     # 관찰 자세에 멈춰 있고 빈손 (= get_snapshot·RealSense 손 인식 가능)
geometry_msgs/Pose tcp             # 현재 TCP 자세 (base_link, m, 쿼터니언)
string last_error                  # 마지막 오류 코드 (OK / GRASP_FAIL / CONTACT_TIMEOUT / OUT_OF_WORKSPACE / PAUSED / STOPPED / GRIPPER_ERROR / TIMEOUT / ROBOT_ERROR)
