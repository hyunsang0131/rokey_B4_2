# intent_node → decision_node (/assist/suggest_feedback) (P2)
uint8 ACCEPTED=0
uint8 REJECTED=1
uint8 IGNORED=2
std_msgs/Header header
string id
uint8 response
string raw                         # 대답 원문 (thumbs_up / push / "네" …)
