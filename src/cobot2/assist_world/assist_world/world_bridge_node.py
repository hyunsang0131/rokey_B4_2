"""world_bridge_node (호연) — 현상 님 데이터·관찰 결과를 형님 DB(world_state.db)로 잇는 중간 노드.

로봇은 움직이지 않는다. 현상 님 파일·DB·노드는 읽기만 한다 (쓰기·수정 없음).

입력
  주기(poll_sec)      table_layout.yaml, seats.yaml, assist_arm.db(task_log·storage_inventory) 읽기 전용 동기화
  /table/snapshot      std_msgs/String JSON (task_manager scan_scene: objects[{cls, xyz(mm)}]) → 관찰 반영(전체 보기)
  /assist/observing    std_msgs/Bool (관찰 자세 정지 중) — 비전 결과를 '전체 보기'로 셀지 판단
  /assist/perception/stable_scene_json  (use_vision_scene=true 일 때만) 은상 님 V23 결과, base_xyz_mm 가 있을 때만
출력
  /assist/world/objects  std_msgs/String JSON — 모든 물체의 지금 위치 (바뀔 때 + 1초마다)
  /assist/world/reset_table  std_srvs/Trigger — 식탁 위 기록만 지움 (시연 시작 전). 선반 재고는 그대로
"""
import json
import os

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from assist_world.team_sync import TeamSync
from assist_world.world_store import DEFAULT_DB, WorldStore


def _default_layout():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('assist_arm'), 'config', 'table_layout.yaml')
    except Exception:  # noqa: BLE001
        return ''


class WorldBridge(Node):
    def __init__(self):
        super().__init__('world_bridge')
        p = self.declare_parameter
        p('world_db', DEFAULT_DB)
        p('team_db', '~/data/assist_arm/assist_arm.db')
        p('layout_path', _default_layout())
        p('seats_file', '~/data/assist_arm/seats.yaml')
        p('poll_sec', 0.5)
        p('publish_sec', 1.0)
        p('match_radius_mm', 0.0)          # 0 이면 table_layout.yaml 의 type_match_radius_mm (기본 60)
        p('miss_limit', 2)
        p('use_vision_scene', False)       # 핸드-아이 결과가 생겨 base_xyz_mm 가 나오면 true
        p('vision_topic', '/assist/perception/stable_scene_json')
        p('apply_task_log', True)          # false: 집기·놓기 좌표는 실행기(special_task_manager)가 직접 기록 → task_log 로 두 번 안 옮김
        p('log_actions', True)             # /assist/request · /assist/task_done → action_log (실행 동작 로그)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        store = WorldStore(g('world_db'), miss_limit=int(g('miss_limit')))
        self.sync = TeamSync(store, g('layout_path'), g('seats_file'), g('team_db'))
        self.sync.apply_moves = bool(g('apply_task_log'))
        self.sync.sync_layout(force=True)
        radius = float(g('match_radius_mm')) or float(self.sync.layout.get('type_match_radius_mm', 60.0))
        store.match_radius = radius
        self.store = store
        self.observing = False
        self.dirty = True

        self.pub = self.create_publisher(String, '/assist/world/objects', 10)
        self.create_subscription(String, '/table/snapshot', self.on_snapshot, 10)
        self.create_subscription(Bool, '/assist/observing', lambda m: setattr(self, 'observing', bool(m.data)), 10)
        if g('use_vision_scene'):
            self.create_subscription(String, g('vision_topic'), self.on_vision, 10)
        self.create_service(Trigger, '/assist/world/reset_table', self.on_reset)
        if g('log_actions'):
            try:
                from assist_arm_msgs.msg import TaskRequest
                self.create_subscription(TaskRequest, '/assist/request', self.on_request, 10)
            except ImportError:                # 메시지 패키지가 없는 환경(도커 등) → 끝난 것만 기록
                self.get_logger().warn('assist_arm_msgs 없음 → action_log 는 /assist/task_done 만')
            self.create_subscription(String, '/assist/task_done', self.on_done, 10)
        self.create_timer(float(g('poll_sec')), self.on_poll)
        self.create_timer(float(g('publish_sec')), self.publish)
        self.get_logger().info(f"world_bridge: 형님 DB={store.path}, 현상 DB(읽기 전용)={g('team_db')}, "
                               f"layout={g('layout_path')}, 같은 물체 반경 {radius:.0f} mm")

    def on_poll(self):
        try:
            changed = self.sync.sync_layout() | self.sync.sync_seats()
            r = self.sync.sync_team_db()
        except Exception as e:  # noqa: BLE001 — 동기화 실패로 노드가 죽지 않게
            self.get_logger().warn(f'동기화 실패 (다음 주기에 다시): {e}', throttle_duration_sec=5.0)
            return
        if changed or r['task_rows'] or r['storage_changed']:
            self.get_logger().info(f"동기화: task_log {r['task_rows']}줄, 선반 {r['storage_changed']}자리 변경")
            self.dirty = True

    def on_snapshot(self, msg):
        try:
            snap = json.loads(msg.data)
            dets = [{'cls': o['cls'], 'xyz': o['xyz'], 'fill': o.get('fill')} for o in snap.get('objects', [])]
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f'/table/snapshot 해석 실패: {e}')
            return
        self._observe(dets, full_view=True, source='table_snapshot')

    def on_vision(self, msg):
        try:
            scene = json.loads(msg.data)
        except ValueError:
            return
        if not scene.get('camera_stationary'):
            return
        dets = [{'cls': o.get('class'), 'xyz': o['base_xyz_mm']} for o in scene.get('objects', [])
                if o.get('base_xyz_mm') and o.get('class')]
        if dets:
            # 관찰 자세에서 본 것만 '전체 보기' (안 보인 물체 개수 세기). 다른 자세는 좌표 갱신만
            self._observe(dets, full_view=self.observing, source='vision_v23')

    def _observe(self, dets, full_view, source):
        r = self.store.observe(dets, full_view=full_view, source=source)
        if r['missing']:
            self.get_logger().warn(f"집은 기록 없이 안 보이는 물체 id {r['missing']} → 확인 필요 (팀 문서 6.7)")
        self.dirty = True

    def on_request(self, m):
        try:
            args = json.loads(m.args) if m.args else {}
        except ValueError:
            args = {'raw': m.args}
        self.store.action_start(m.task, m.source, args)
        self.dirty = True

    def on_done(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        self.store.action_end(d.get('task', ''), d.get('ok', False), d.get('reason', '') or d.get('error', ''))
        self.dirty = True

    def on_reset(self, req, res):
        with self.store._conn() as c:
            n = c.execute("DELETE FROM objects WHERE place IN ('table', 'held')").rowcount
            self.store._event(c, None, 'reset_table', None, note=f'{n}개 지움')
        res.success, res.message = True, f'식탁 위 기록 {n}개 지움 (선반 재고는 그대로)'
        self.dirty = True
        return res

    def publish(self):
        if not self.dirty and self.count_subscribers('/assist/world/objects') == 0:
            return
        self.pub.publish(String(data=json.dumps(self.store.snapshot(), ensure_ascii=False)))
        self.dirty = False


def main(args=None):
    rclpy.init(args=args)
    node = WorldBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
