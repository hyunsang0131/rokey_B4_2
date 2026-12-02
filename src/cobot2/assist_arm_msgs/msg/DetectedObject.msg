# GetSnapshot 응답의 물체 하나
string type                        # rice_bowl / soup_bowl / main_plate / spoon / fork / cup / bottle / side_dish (+ bowl = 종류 모름)
geometry_msgs/Point position       # base_link, m (물체 중심)
float32 yaw                        # rad (모르면 0)
float32 size                       # 대략 지름 m (모르면 0)
bool empty                         # 빈 그릇 여부 (fill < 기준)
float32 fill                       # 채움 정도 0~1, -1 = 모름
float32 confidence
