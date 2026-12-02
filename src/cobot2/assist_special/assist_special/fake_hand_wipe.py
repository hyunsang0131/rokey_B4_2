"""시뮬레이션용 가짜 손: 식탁 위에서 닦는 손 경로를 /rs/hand_table 로 내고, 끝나면 손을 치운다.
요청(/assist/request wipe_mirror)도 보낼 수 있다. 로봇·카메라 없이 닦기 미러링 흐름을 시험할 때만.

  ros2 run assist_special fake_hand_wipe --ros-args -p center:=[600.0,0.0] -p wipe_sec:=4.0 -p send_request:=true
  -p intrude_at_sec:=9.0  → 로봇이 따라 하는 중에 손을 다시 넣어 멈추는지 확인
"""
import math
import time

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node

from assist_arm_msgs.msg import HandTable, TaskRequest


class FakeHand(Node):
    def __init__(self):
        super().__init__('fake_hand_wipe')
        p = self.declare_parameter
        p('center', [600.0, 0.0])
        p('table_z', -2.8)
        p('height_mm', 40.0)
        p('amp_mm', [70.0, 40.0])
        p('wipe_sec', 4.0)
        p('lead_sec', 1.0)               # 시작 전 손 없음
        p('send_request', True)
        p('request_at_sec', 2.5)         # 제스처가 확정되는 시각 (닦는 도중)
        p('intrude_at_sec', -1.0)        # >0 이면 이 시각에 손을 다시 작업 영역에 넣음 (2 초)
        p('rate_hz', 30.0)
        p('task', 'wipe_table')          # 손등 흔들기 제스처가 보내는 이름 (wipe_gesture_mirror:=true 일 때 미러링)
        self.g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.rs = self.create_publisher(HandTable, '/rs/hand_table', 10)
        self.web = self.create_publisher(HandTable, '/user/hand_table', 10)
        self.req = self.create_publisher(TaskRequest, '/assist/request', 10)
        self.t0 = time.monotonic()
        self.sent = False
        self.create_timer(1.0 / self.g('rate_hz'), self.tick)

    def hand(self, x, y, z):
        m = HandTable()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base'
        m.valid = True
        m.palm = Point(x=x, y=y, z=z)
        m.fingertip = Point(x=x + 60.0, y=y, z=z - 10.0)
        # MediaPipe 21점 흉내: 손목 0 은 손바닥 뒤, 손가락 끝 4·8·12·16·20. 검지·중지·약지 끝 중심 = (x+70, y)
        lm = [(-50, 0)] * 21
        for i, (dx, dy) in {4: (30, 45), 8: (70, 20), 12: (75, 0), 16: (65, -20), 20: (45, -38),
                            5: (25, 20), 9: (25, 0), 13: (25, -20), 17: (20, -38)}.items():
            lm[i] = (dx, dy)
        m.points = [Point(x=x + dx, y=y + dy, z=z) for dx, dy in lm]
        return m

    def tick(self):
        t = time.monotonic() - self.t0
        lead, dur = self.g('lead_sec'), self.g('wipe_sec')
        cx, cy = self.g('center')
        ax, ay = self.g('amp_mm')
        z = self.g('table_z') + self.g('height_mm')
        it = self.g('intrude_at_sec')
        if lead <= t <= lead + dur:
            s = t - lead
            m = self.hand(cx + ax * math.sin(2 * math.pi * s / 1.2), cy + ay * (2 * s / dur - 1), z)
        elif it > 0 and it <= t <= it + 2.0:
            m = self.hand(cx, cy, z)
        elif lead + dur < t <= lead + dur + 1.0:
            m = self.hand(cx + 150.0, cy, z + 300.0)        # 손을 들어 사람 쪽으로 치움
        else:
            m = HandTable()
            m.valid = False
        self.rs.publish(m)
        w = HandTable()
        w.valid = m.valid
        if m.valid:
            w.palm, w.fingertip, w.points = m.palm, m.fingertip, m.points
        self.web.publish(w)
        if self.g('send_request') and not self.sent and t >= self.g('request_at_sec'):
            self.req.publish(TaskRequest(task=self.g("task"), source='fake_hand', args='{}'))
            self.sent = True
            self.get_logger().info('wipe_mirror 요청 보냄')


def main(args=None):
    rclpy.init(args=args)
    n = FakeHand()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()
