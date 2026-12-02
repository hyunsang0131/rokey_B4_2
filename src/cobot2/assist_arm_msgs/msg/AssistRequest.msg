# intent_node(·decision 제안 수락) → task_manager, safety_monitor (/assist/request). 통합 설계 3.1
std_msgs/Header header
string task                # clear | set_table | bring | pour | tissue | wipe | dance | stop | resume | cancel | confirm | deny
string target_type         # bring·pour 대상 (예: side_dish, cup, kimchi), clear 에서 'empty' 면 빈 그릇만. 없으면 ""
bool has_point             # point 가 유효한지 (콕·가리키기)
geometry_msgs/Point point  # 콕으로 찍은 테이블 위 점 (base_link, m)
uint8[] seats              # 대상 자리 번호 (table_layout.yaml seats). 비우면 전체
uint8 people               # "N명이야"의 N (set_table)
float32 value              # pour 목표 비율(0~1) 등
float32 confidence         # intent_node 가 확정한 것만 보냄 (낮으면 먼저 되물음)
string source              # voice | gesture | fused | suggestion | manual
string text                # 원문 (기록용)
