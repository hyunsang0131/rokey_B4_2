"""손 인식 지연 실시간 확인 (rs_hand /rs/perf + gesture_node /gesture/perf, 1초마다 한 줄).

  source ~/cobot2_ws/install/setup.bash
  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/perf_watch.py [--csv 파일]

  cam/proc  : 카메라 fps / rs_hand 처리 fps (proc 가 cam 보다 많이 낮으면 CPU 부족 → 밀린 프레임은 버림)
  mp        : MediaPipe ms (중앙값/p90)
  rs_age    : 카메라 촬영 → /rs/landmarks 발행까지 ms
  g_age     : 촬영 → 제스처 판단 끝까지 ms (끝-끝, 확정 시간 0.45/0.9초는 별도)
"""
import argparse
import json
import time

import rclpy
from std_msgs.msg import String


def fmt(d, k):
    v = d.get(k + '_ms')
    return f"{v['med']:.0f}/{v['p90']:.0f}" if v else '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='')
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node('perf_watch')
    last = {'rs': {}, 'g': {}}
    n.create_subscription(String, '/rs/perf', lambda m: last.__setitem__('rs', json.loads(m.data)), 10)
    n.create_subscription(String, '/gesture/perf', lambda m: last.__setitem__('g', json.loads(m.data)), 10)
    f = open(a.csv, 'a') if a.csv else None
    print('시각      cam  proc  drop | mp(ms) med/p90 | rs_age | 모델(ms) | g_age(끝-끝)')
    t_print = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.1)
            if time.monotonic() - t_print < 1.0:
                continue
            t_print = time.monotonic()
            r, g = last['rs'], last['g']
            if not r and not g:
                print('… /rs/perf 기다리는 중 (관찰 자세 /assist/observing=true 인지 확인)')
                continue
            line = (f"{time.strftime('%H:%M:%S')} {r.get('fps_cam', 0):5.1f} {r.get('fps_proc', 0):5.1f} "
                    f"{r.get('dropped_total', 0):5d} | {fmt(r, 'mediapipe'):>9s} | {fmt(r, 'age_pub'):>7s} | "
                    f"{fmt(g, 'classify'):>7s} | {fmt(g, 'age_out'):>7s}")
            print(line)
            if f:
                f.write(json.dumps({'t': time.time(), 'rs': r, 'g': g}) + '\n')
                f.flush()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
