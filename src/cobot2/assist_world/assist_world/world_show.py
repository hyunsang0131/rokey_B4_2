"""형님 DB 내용을 표로 보기 (ROS 없이):  ros2 run assist_world world_show  또는  python3 -m assist_world.world_show"""
import sys

from assist_world.world_store import DEFAULT_DB, WorldStore


def main():
    s = WorldStore(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB)
    print(f'DB: {s.path}   현상 task_log 마지막 id: {s.get_state("last_task_log_id", 0)}')
    print(f'자리: {s.seats()}')
    for o in s.snapshot()['objects']:
        xyz = '' if o['x_mm'] is None else f"({o['x_mm']:.0f}, {o['y_mm']:.0f}, {o['z_mm'] or 0:.0f})"
        print(f"#{o['id']:<4} {o['cls']:<10} {o['place']:<8} {o['location'] or '':<16} "
              f"{'' if o['level'] is None else o['level']:<3} {xyz:<22} {o['status']}")
    print('최근 이력:')
    for e in s.query('SELECT * FROM object_events ORDER BY id DESC LIMIT 10'):
        print(f"  {e['ts']} #{e['object_id']} {e['event']} {e['cls']} {e['from_loc'] or ''}→{e['to_loc'] or ''} {e['ref']}")


if __name__ == '__main__':
    main()
