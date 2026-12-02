"""손동작 실시간 확인 화면 (perception.launch 와 같이 실행).

  source ~/cobot2_ws/install/setup.bash
  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/gesture_viewer.py [--observe]

  - RealSense 화면 + 손 관절 점 + 지금 인식된 동작 이름(큰 글씨, 확정이면 초록) + 확신도
  - 웹캠 화면도 옆 창에 (손·상체 점)
  - 작업 요청(/assist/request)이 나오면 아래에 8초 동안 표시 (dry_run 에서 콕→두 손가락 → move_dish 등 확인)
  - --observe : /assist/observing=true 를 같이 보내줌 (로봇 없이 RealSense 손 인식 켜기, 따로 topic pub 안 해도 됨)
  - 손끝 표시 (RealSense 창): 검지 끝 큰 원 + 손가락 수(1 콕 / 2 옮길 곳 / 3 자리) 색, 베이스 좌표(mm),
    머무는 시간 링(dwell_sec 차면 콕), 콕한 자리 표시(점 1·2·3, 20초), 비전 물체 상자(얇게),
    scene_bridge 가 고른 물체(굵은 상자 SELECTED) → 옮길 곳 화살표
노드 안의 디버그 창(show_debug)은 여러 스레드에서 그려서 Wayland 등에서 안 뜰 수 있어 이 화면을 따로 만듦.
키: q / Esc 종료
"""
import argparse
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool, String
import json

from assist_arm_msgs.msg import Gesture, HandTable, TaskRequest, UserLandmarks

INDEX_TIP = 8
MIDDLE_TIP = 12      # 세 손가락(중지·약지·새끼) 은 중지 끝이 기준점 (rs_hand 와 같게)
HINT_COL = {'pointing': (0, 255, 255), 'pointing2': (255, 255, 0), 'pointing3': (255, 0, 255)}   # BGR: 노랑·하늘·분홍
HINT_N = {'pointing': 1, 'pointing2': 2, 'pointing3': 3}
POKE_COL = {1: (0, 255, 255), 2: (255, 255, 0), 3: (255, 0, 255)}
MARK_SEC = 20.0
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


CLS_COL = {'rice_bowl': (60, 180, 255), 'soup_bowl': (255, 160, 60), 'plate': (200, 120, 255), 'cup': (80, 255, 120),
           'spoon': (0, 220, 255), 'fork': (255, 220, 0), 'bottle': (255, 80, 80), 'magic_block': (255, 255, 255),
           'tissue_box': (120, 120, 255), 'tissue': (220, 220, 220)}


class Viewer(Node):
    def __init__(self, observe):
        super().__init__('gesture_viewer')
        self.br = CvBridge()
        self.img = {'realsense': None, 'webcam': None}
        self._raw_img = {'realsense': None, 'webcam': None}
        self._dec_from = {}
        self.lm = {'realsense': None, 'webcam': None}
        self.ges = {'realsense': None, 'webcam': None}
        self.create_subscription(Image, '/camera/color/image_raw', lambda m: self.on_img(m, 'realsense'),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/webcam/image_raw', lambda m: self.on_img(m, 'webcam'), qos_profile_sensor_data)
        self.create_subscription(UserLandmarks, '/rs/landmarks', lambda m: self.lm.__setitem__('realsense', m), 10)
        self.create_subscription(UserLandmarks, '/user/landmarks', lambda m: self.lm.__setitem__('webcam', m), 10)
        self.create_subscription(Gesture, '/user/gesture', self.on_ges, 10)
        self.req = None      # 마지막 작업 요청 (/assist/request) — 콕→두 손가락 같은 연결 동작 확인용
        self.create_subscription(TaskRequest, '/assist/request',
                                 lambda m: setattr(self, 'req', (time.monotonic(), f'{m.task} {m.args}')), 10)
        self.obs_pub = self.create_publisher(Bool, '/assist/observing', 10) if observe else None
        # 손끝·콕·선택 표시
        self.hand = None         # (t, HandTable)  /rs/hand_table (베이스 mm 손끝 + 손가락 수 힌트)
        self.dwell = []          # [(t, xyz)] 손끝이 머문 기록 (finger_pointer 와 같은 기준)
        self.marks = []          # [(t, n, (u, v), xyz)] 콕한 자리 (화면 픽셀은 콕 순간의 검지 끝)
        self.scene = None        # (t, dict) 비전 장면
        self.sel = None          # (t, dict) scene_bridge /assist/point_select
        self.sstate = None       # (t, dict) request_router /assist/select_state (선택→옮기기 대기 중인지)
        self.dwell_sec, self.dwell_r = 1.0, 15.0
        self.create_subscription(HandTable, '/rs/hand_table', self.on_hand, 10)
        for topic, n in (('/user/poke', 1), ('/user/poke2', 2), ('/user/poke_seat', 3)):
            self.create_subscription(PointStamped, topic, lambda m, n=n: self.on_poke(m, n), 10)
        self.create_subscription(String, '/assist/perception/stable_scene_json', lambda m: self.on_json(m, 'scene'), 10)
        self.create_subscription(String, '/assist/point_select', lambda m: self.on_json(m, 'sel'), 10)
        # 12-01 형님: 인식할 때 segmentation 테두리가 보이게 — 비전 안정화 인스턴스 ID 그림(마스크) 외곽선 + 테두리 원 맞춤
        self.ids = None          # (t, np.uint16 HxW) stable_instance_ids (track_id + 1, 0 배경)
        self.raw_ids = None      # (t, ...) instance_ids (원본 검출, id + 1)
        self.rim = None          # (t, dict) scene_bridge /assist/perception/rim_fit
        self.K = None
        self.create_subscription(Image, '/assist/perception/stable_instance_ids', lambda m: self.on_ids(m, 'ids'), 5)
        self.create_subscription(Image, '/assist/perception/instance_ids', lambda m: self.on_ids(m, 'raw_ids'), 5)
        self.create_subscription(String, '/assist/perception/scene_json', lambda m: self.on_json(m, 'raw_scene'), 10)
        self.raw_scene = None
        self.create_subscription(String, '/assist/perception/rim_fit', lambda m: self.on_json(m, 'rim'), 10)
        self.create_subscription(CameraInfo, '/camera/color/camera_info',
                                 lambda m: setattr(self, 'K', np.asarray(m.k, float).reshape(3, 3)), qos_profile_sensor_data)
        self.create_subscription(String, '/assist/select_state', lambda m: self.on_json(m, 'sstate'), 10)
        if observe:
            self.create_timer(0.5, lambda: self.obs_pub.publish(Bool(data=True)))

    def on_img(self, m, src):
        self._raw_img[src] = m          # 받기만 하고 화면 그릴 때 최신 것만 풂 (2026-11-30, 지연 줄이기)

    def decode_latest(self):
        for src, m in list(self._raw_img.items()):
            if m is not None and m is not self._dec_from.get(src):
                try:
                    self.img[src] = self.br.imgmsg_to_cv2(m, 'bgr8')
                    self._dec_from[src] = m
                except Exception:  # noqa: BLE001
                    pass

    def point_n(self):
        """지금 가리키는 손가락 수 1/2/3, 아니면 0. 손끝 좌표(/rs/hand_table) 힌트 우선, 없으면(로봇 자세 없이 실행)
        RealSense 제스처 결과 (point / point2 / point3)"""
        now = time.monotonic()
        hd = self.hand[1] if self.hand and now - self.hand[0] < 0.5 else None
        if hd is not None and hd.valid:
            n = HINT_N.get(hd.gesture_hint.split('|')[0], 0)
            if n:
                return n
        g = self.ges['realsense']
        if g is not None and now - g[0] < 0.5:
            return {'point': 1, 'point2': 2, 'point3': 3}.get(g[1], 0)
        return 0

    def tip_id(self):
        return MIDDLE_TIP if self.point_n() == 3 else INDEX_TIP

    def tip_px(self):
        lm = self.lm['realsense']
        img = self.img['realsense']
        if lm is None or img is None or not lm.hand_valid or len(lm.hand) != 63:
            return None
        h, w = img.shape[:2]
        p = np.asarray(lm.hand).reshape(21, 3)[self.tip_id(), :2] * [w, h]
        return int(p[0]), int(p[1])

    def on_hand(self, m):
        now = time.monotonic()
        self.hand = (now, m)
        hint = m.gesture_hint.split('|')[0]
        if not m.valid or hint not in HINT_N:
            self.dwell = []
            return
        xyz = np.array([m.fingertip.x, m.fingertip.y, m.fingertip.z])
        if self.dwell and (np.linalg.norm(xyz - self.dwell[0][1]) > self.dwell_r or self.dwell[0][2] != hint):
            self.dwell = []
        self.dwell.append((now, xyz, hint))

    def on_poke(self, m, n):
        uv = self.tip_px()
        if uv is not None:
            self.marks.append((time.monotonic(), n, uv, (m.point.x, m.point.y, m.point.z)))
        self.dwell = []

    def on_ids(self, m, key):
        try:
            setattr(self, key, (time.monotonic(), self.br.imgmsg_to_cv2(m, 'passthrough')))
        except Exception:  # noqa: BLE001
            pass

    def draw_masks(self, v):
        """segmentation 마스크 외곽선 (안정화된 것은 굵게+이름, 원본 검출은 가늘게) + 테두리 원 맞춤(노란 원·중심)"""
        now = time.monotonic()
        h, w = v.shape[:2]
        for key, scene_key, thick, id_key in (('raw_ids', 'raw_scene', 1, 'id'), ('ids', 'scene', 2, 'track_id')):
            pack, sc = getattr(self, key), getattr(self, scene_key)
            if not pack or now - pack[0] > 3.0:
                continue
            ids = pack[1]
            if ids.shape[:2] != (h, w):
                ids = cv2.resize(ids, (w, h), interpolation=cv2.INTER_NEAREST)
            objs = {int(o.get(id_key, -1)) + 1: o for o in ((sc[1] if sc else {}) or {}).get('objects', []) or []}
            for code in np.unique(ids):
                if code == 0 or code == 65535:
                    continue
                m = (ids == code).astype(np.uint8)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                o = objs.get(int(code), {})
                cls = str(o.get('class', '?'))
                col = CLS_COL.get(cls, (200, 200, 200))
                if thick == 2:                                  # 확정: 마스크를 반투명으로 칠하고 이름·신뢰도
                    sel = m.astype(bool)
                    v[sel] = (0.55 * v[sel] + 0.45 * np.asarray(col)).astype(np.uint8)
                cv2.drawContours(v, cs, -1, col, thick)
                if cs:
                    x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
                    txt = cls                                   # 12-02 형님: 신뢰도 숫자는 안 보임
                    if thick == 2:
                        cv2.putText(v, txt, (x + 2, max(14, y - 4)), 0, 0.6, (0, 0, 0), 4)
                        cv2.putText(v, txt, (x + 2, max(14, y - 4)), 0, 0.6, col, 2)
                    else:                                       # 확정 전도 이름은 늘 (12-01 형님: 식탁에 많아도 label)
                        cv2.putText(v, txt, (x + 2, max(14, y - 4)), 0, 0.45, (0, 0, 0), 3)
                        cv2.putText(v, txt, (x + 2, max(14, y - 4)), 0, 0.45, col, 1)
        rim = self.rim[1] if self.rim and now - self.rim[0] < 3.0 else None
        if rim and self.K is not None:
            K = self.K

            def px(p):
                return int(K[0, 0] * p[0] / p[2] + K[0, 2]), int(K[1, 1] * p[1] / p[2] + K[1, 2])
            for f in rim.get('fits', []):
                rc = f.get('ring_cam_mm', [])
                for k in range(0, len(rc), 36):                 # 원 36점씩 (물통은 몸통·목 두 개)
                    ring = [px(p) for p in rc[k:k + 36] if p[2] > 1]
                    if len(ring) > 3:
                        cv2.polylines(v, [np.int32(ring)], True, (0, 255, 255), 2)
                c = f.get('center_cam_mm')
                if c and c[2] > 1:
                    u, vv = px(c)
                    cv2.drawMarker(v, (u, vv), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
                    cv2.putText(v, f"rim r{f.get('radius', 0):.0f}", (u + 8, vv + 16), 0, 0.45, (0, 255, 255), 1)

    def on_json(self, m, key):
        try:
            setattr(self, key, (time.monotonic(), json.loads(m.data)))
        except ValueError:
            pass

    def draw_pointing(self, v):
        now = time.monotonic()
        sc = self.scene[1] if self.scene and now - self.scene[0] < 2.0 else None
        for o in (sc or {}).get('objects', []) or []:   # 12-01: 박스 대신 draw_masks 의 segmentation 외곽선
            pass
        self.marks = [mk for mk in self.marks if now - mk[0] < MARK_SEC]
        for t, n, (u, w_), xyz in self.marks:
            cv2.circle(v, (u, w_), 10, POKE_COL[n], 3)
            cv2.putText(v, str(n), (u + 12, w_ - 8), 0, 0.8, POKE_COL[n], 2)
        st = self.sstate[1] if self.sstate and now - self.sstate[0] < 1.0 else None
        selecting = st is not None and st.get('state') == 'selected'
        if selecting:
            h, w = v.shape[:2]
            cv2.rectangle(v, (0, 72), (w, 110), (0, 90, 0), -1)
            cv2.putText(v, f"SELECTED -> 2 fingers to target  ({st.get('left_sec', 0):.0f}s)", (12, 100), 0, 0.8,
                        (255, 255, 255), 2)
        if self.sel and now - self.sel[0] < MARK_SEC and (selecting or self.sel[1].get('event') != 'select'
                                                          or st is None):
            e = self.sel[1]
            o = e.get('object') or {}
            b = o.get('bbox_xyxy')
            if e.get('ok') and b:
                x1, y1, x2, y2 = map(int, b)
                col = (0, 255, 0)
                cv2.rectangle(v, (x1, y1), (x2, y2), col, 3)
                cv2.putText(v, f"SELECTED {o.get('class')}", (x1, max(20, y1 - 8)), 0, 0.7, col, 2)
                to = [mk for mk in self.marks if mk[1] == 2 and mk[0] >= self.sel[0] - 0.5]
                if e.get('event') == 'move_to' and to:
                    cv2.arrowedLine(v, ((x1 + x2) // 2, (y1 + y2) // 2), to[-1][2], col, 3, tipLength=0.05)
            elif not e.get('ok') and now - self.sel[0] < 3.0:
                cv2.putText(v, f"{e.get('event')}: {e.get('reason')}", (12, 100), 0, 0.8, (0, 0, 255), 2)
        uv = self.tip_px()
        hd = self.hand[1] if self.hand and now - self.hand[0] < 0.5 else None
        n_pt = self.point_n()
        if n_pt == 0:
            return                      # 콕·두 손가락·세 손가락이 아니면 손끝 기준점 표시 안 함
        if uv is not None and (hd is None or not hd.valid):
            # 로봇 자세가 없으면(로봇·dry_posx 없이 실행) rs_hand 가 베이스 좌표(/rs/hand_table)를 못 냄
            # → 손끝 위치는 그대로 보여주고 좌표는 카메라 기준(mm)으로 (2026-11-30)
            lm = self.lm['realsense']
            col = POKE_COL[n_pt]
            cv2.circle(v, uv, 14, col, 3)
            cv2.line(v, (uv[0] - 22, uv[1]), (uv[0] + 22, uv[1]), col, 1)
            cv2.line(v, (uv[0], uv[1] - 22), (uv[0], uv[1] + 22), col, 1)
            c = np.asarray(lm.hand_cam, float).reshape(21, 3)[self.tip_id()] if len(lm.hand_cam) == 63 else None
            label = (f"cam ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})" if c is not None and np.all(np.isfinite(c))
                     else 'no depth') + f'  [{n_pt}] no robot pose'
            cv2.putText(v, label, (min(uv[0] + 20, max(0, v.shape[1] - 330)), uv[1] + 30), 0, 0.6, col, 2)
            return
        if uv is None or hd is None or not hd.valid:
            return
        hint = hd.gesture_hint.split('|')[0]
        col = HINT_COL.get(hint, (160, 160, 160))
        cv2.circle(v, uv, 14, col, 3)
        cv2.line(v, (uv[0] - 22, uv[1]), (uv[0] + 22, uv[1]), col, 1)
        cv2.line(v, (uv[0], uv[1] - 22), (uv[0], uv[1] + 22), col, 1)
        f = hd.fingertip
        label = f"{HINT_N.get(hint, '-')}  ({f.x:.0f}, {f.y:.0f}, {f.z:.0f})" + (' plane' if '|plane' in hd.gesture_hint else '')
        tw = cv2.getTextSize(label, 0, 0.6, 2)[0][0]
        x = uv[0] + 20 if uv[0] + 20 + tw < v.shape[1] else uv[0] - 20 - tw
        cv2.putText(v, label, (max(0, x), uv[1] + 30), 0, 0.6, col, 2)
        if self.dwell:
            frac = min(1.0, (now - self.dwell[0][0]) / self.dwell_sec)
            cv2.ellipse(v, uv, (24, 24), -90, 0, int(360 * frac), col, 4)

    def on_ges(self, m):
        src = 'realsense' if m.source.endswith('@realsense') else 'webcam'
        self.ges[src] = (time.monotonic(), m.label, m.confidence, m.confirmed, m.source)

    def frame(self, src):
        img = self.img[src]
        if img is None:
            return None
        v = img.copy()
        h, w = v.shape[:2]
        lm = self.lm[src]
        if lm is not None:
            for valid, pts in ((lm.hand_valid, lm.hand), (lm.hand2_valid, lm.hand2)):
                if valid and len(pts) == 63:
                    p = (np.asarray(pts).reshape(21, 3)[:, :2] * [w, h]).astype(int)
                    for a, b in HAND_LINKS:
                        cv2.line(v, tuple(p[a]), tuple(p[b]), (255, 200, 0), 2)
                    for q in p:
                        cv2.circle(v, tuple(q), 4, (0, 255, 0), -1)
        if src == 'realsense':
            self.draw_masks(v)
            self.draw_pointing(v)
        g = self.ges[src]
        hdr = np.zeros((70, w, 3), np.uint8)       # 12-01: 글씨 띠를 영상 위에 덮지 않고 따로 붙임 (화면 위쪽이 가려졌음)
        if src == 'realsense' and self.req is not None and time.monotonic() - self.req[0] < 8.0:
            cv2.rectangle(v, (0, h - 95), (w, h - 50), (60, 0, 60), -1)
            cv2.putText(v, f'REQUEST: {self.req[1]}'[:90], (12, h - 62), 0, 0.7, (255, 255, 255), 2)
        if lm is not None and getattr(lm, 'grip_gap_valid', False):   # 컵 쥠 판별 값 (작으면 실제 컵)
            cv2.putText(v, f'grip gap {lm.grip_gap_mm:.0f} mm', (12, h - 15), 0, 0.8, (255, 255, 0), 2)
        if g is not None and time.monotonic() - g[0] < 1.0:
            _, lab, conf, ok, s = g
            col = (0, 255, 0) if ok else (0, 255, 255)
            cv2.putText(hdr, f"{lab}{'  [CONFIRMED]' if ok else ''}", (12, 48), 0, 1.5, col, 3)
            pass                                            # 12-02 형님: 손동작 신뢰도 숫자도 안 보임
        else:
            cv2.putText(hdr, f'{src}: no gesture', (12, 48), 0, 1.2, (0, 0, 255), 2)
        return np.vstack([hdr, v])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observe', action='store_true', help='/assist/observing=true 같이 보내기')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = Viewer(a.observe)
    for name in ('RealSense (gesture)', 'Webcam'):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow('RealSense (gesture)', 880, 756)   # 640x(480+70) 비율
    cv2.resizeWindow('Webcam', 640, 360)
    blank = np.zeros((360, 640, 3), np.uint8)
    try:
        # 2026-11-30: 예전엔 spin_once 한 번(콜백 1개)마다 화면을 그려서, 메시지가 초당 100개 넘게 오면
        # 큐에 밀려 화면이 실제보다 늦게 보였음 → 받는 건 별도 스레드, 화면은 최신 것만 그림
        ex = SingleThreadedExecutor()
        ex.add_node(n)

        def _spin():
            try:
                ex.spin()
            except Exception:  # noqa: BLE001  (종료 중)
                pass
        threading.Thread(target=_spin, daemon=True).start()
        while rclpy.ok():
            n.decode_latest()
            for name, src in (('RealSense (gesture)', 'realsense'), ('Webcam', 'webcam')):
                f = n.frame(src)
                if f is None:
                    f = blank.copy()
                    cv2.putText(f, f'waiting {src} image...', (20, 180), 0, 0.9, (0, 0, 255), 2)
                cv2.imshow(name, f)
            if cv2.waitKey(15) & 0xFF in (ord('q'), 27):
                break
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
