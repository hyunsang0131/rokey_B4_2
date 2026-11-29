# rs_perception → intent_node, safety_monitor (/assist/hand). 손목 RealSense 손 21점 3D (관찰 자세에서)
std_msgs/Header header             # frame_id = base_link
bool valid
string handedness                  # Left / Right (MediaPipe 기준)
float32 score
geometry_msgs/Point[] points       # 21점 (base_link, m). 깊이 못 구한 점은 빠질 수 있음 (n_points 확인)
geometry_msgs/Point fingertip      # 검지 끝 (landmark 8)
geometry_msgs/Point palm           # 손바닥 중심
bool pointing                      # 검지만 편 모양
geometry_msgs/Point[] points2      # 두 번째 손 (없으면 빈 배열)
