#!/usr/bin/env python3
"""RG2 그리퍼 터미널 원격 조종 (cobot2 셀: Compute Box Modbus 192.168.1.1:502, 실행기와 같은 robot_control.onrobot.RG)

  python3 gripper.py                 대화형: o 열기 | c 닫기 | 숫자 = 너비 mm (0~110) | f 숫자 = 힘 N | w 현재 너비 | q 종료
  python3 gripper.py open            열기
  python3 gripper.py close           닫기
  python3 gripper.py width 60        너비 60 mm
  python3 gripper.py width 60 20     너비 60 mm, 힘 20 N
  python3 gripper.py status          현재 너비·움직이는 중인지

ws_dsr 의 pjt_test1 gripper(컨트롤러 DO 방식)와 같은 쓰임. 이 셀은 실행기가 Modbus 로 너비·힘을 주므로 같은 방식.
ROS 가 필요 없음 (Modbus 직접). 로봇 작업(run_real.sh)이 돌고 있을 때는 그리퍼를 같이 잡게 되니 쓰지 마세요.
주의: 손가락을 그리퍼 사이에 넣지 마세요.
"""
import sys
import time

from robot_control.onrobot import RG

IP, PORT, NAME = '192.168.1.1', '502', 'rg2'
MAX_MM = 110.0


def wait(g, sec=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < sec:
        try:
            if not g.get_status()[0]:
                break
        except Exception:  # noqa: BLE001
            break
        time.sleep(0.1)


def width_now(g):
    try:
        return float(g.get_width_with_offset())          # mm
    except Exception:  # noqa: BLE001
        return float('nan')


def do(g, cmd, args, force_n):
    f = int(round(force_n * 10))                       # 드라이버 단위 0.1 N
    if cmd in ('o', 'open'):
        g.open_gripper(f)
    elif cmd in ('c', 'close'):
        g.close_gripper(f)
    elif cmd == 'width' and args:
        mm = float(args[0])
        if len(args) > 1:
            f = int(round(float(args[1]) * 10))
        if not 0.0 <= mm <= MAX_MM:
            print(f'  너비는 0 ~ {MAX_MM:.0f} mm')
            return
        g.move_gripper(int(round(mm * 10)), f)         # 드라이버 단위 0.1 mm
    elif cmd in ('status', 'w'):
        print(f'  너비 {width_now(g):.1f} mm, 움직이는 중 {bool(g.get_status()[0])}')
        return
    else:
        print(__doc__)
        return
    wait(g)
    print(f'  완료: 너비 {width_now(g):.1f} mm')


def main():
    a = sys.argv[1:]
    g = RG(NAME, IP, PORT)
    force = 40.0
    if a:
        do(g, a[0], a[1:], force)
        return
    print('=== RG2 그리퍼 === o 열기 | c 닫기 | 숫자 너비(mm) | f 숫자 힘(N) | w 현재 너비 | q 종료')
    while True:
        try:
            s = input(f'(힘 {force:.0f} N) > ').strip().lower().split()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not s:
            continue
        if s[0] == 'q':
            return
        if s[0] == 'f' and len(s) > 1:
            force = max(3.0, min(40.0, float(s[1])))
            continue
        try:
            float(s[0])
            do(g, 'width', s, force)
        except ValueError:
            do(g, s[0], s[1:], force)


if __name__ == '__main__':
    main()
