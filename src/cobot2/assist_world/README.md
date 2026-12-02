# assist_world (호연)

현상 님 DB·설정을 **읽기만 해서** 모든 물체의 지금 위치를 형님 DB(`~/data/assist_arm/world_state.db`)로 모으는 노드입니다.
로봇은 움직이지 않고, 현상 님 파일(`assist_arm.db`, `table_layout.yaml`, `seats.yaml`)과 코드는 바꾸지 않습니다.

## 무엇을 어디서 가져오나

| 가져오는 것 | 현상 님 쪽 | 형님 DB 표 |
| --- | --- | --- |
| 보관 자리 이름·종류·좌표 | `table_layout.yaml` storage | `locations` |
| 세팅 자리 | `seats.yaml` (task_manager `seats_file`) | `seats` |
| 선반 더미·수저통 재고 | `assist_arm.db` storage_inventory | `storage_mirror` (그대로 복사) + `objects` 선반 줄 |
| 집기·놓기 | `assist_arm.db` task_log (새 줄만) | `objects` 좌표 갱신 + `object_events` |
| 관찰 결과 | `/table/snapshot` (+ 나중에 은상 님 V23) | `objects` 처음 생성·보정 |
| 형님 특수 동작 결과 | — | `skill_log` |

- 현상 님 DB 는 `mode=ro`(읽기 전용)로만 엽니다. 파일이 달라서 잠금 충돌도 없습니다.
- 선반 안은 현상 님 storage_inventory 가 기준입니다(팀 문서 6.6). 식탁에서 선반으로 옮기면 손에 든 줄을 지우고 선반 줄은 복사본으로 맞춰서, 두 번 세지 않습니다.
- 세팅 자리 좌표는 현상 님 `table_planner.seat_slots` 를 그대로 불러서 계산합니다.
- 관찰할 때 같은 종류 + 60 mm(`type_match_radius_mm`) 안이면 같은 물체로 보고 좌표를 고칩니다. 전체 관찰에서 2번 연속 안 보이면 `missing`(팀 문서 6.7).

## 다음 동작에서 쓰는 법 (형님 skill 안)

```python
from assist_world.world_store import WorldStore
w = WorldStore()
cup = w.lookup('cup')                          # 마지막으로 알려진 위치 → 그쪽을 봄
xyz = w.refine(cup['id'], tm.detect_all(['cup']))   # 잡기 직전 재인식. None 이면 다시 보거나 멈춤
...
w.record_move('cup', xyz[:2], placed_xyz, label='near_hand')   # 옮긴 뒤 갱신
w.log_skill('pour_water', True, {'h_mm': 42, 'rounds': 2})
```

## 실행

```bash
colcon build --packages-select assist_world && source install/setup.bash
ros2 launch assist_world world_bridge.launch.py
ros2 topic echo /assist/world/objects           # 지금 위치 전체 (JSON, mm)
ros2 run assist_world world_show                # DB 를 표로 보기
ros2 service call /assist/world/reset_table std_srvs/srv/Trigger   # 시연 전 식탁 기록만 지우기
```

시험(ROS 없이): `python3 -m pytest -q src/cobot2/assist_world/test`
