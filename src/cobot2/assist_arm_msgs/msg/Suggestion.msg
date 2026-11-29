# decision_node(·planner 확신 낮음) → intent_node (/assist/suggest). intent_node 가 묻고 대답을 받는다 (P2)
std_msgs/Header header
string id                          # 제안 ID (suggest_feedback 에 그대로)
string task                        # 수락하면 보낼 AssistRequest.task
string target_type
bool has_point
geometry_msgs/Point point
string text                        # 사용자에게 할 말 ("물 더 드릴까요?")
string reason
float32 timeout_sec                # 이 시간 안에 대답 없으면 ignored
