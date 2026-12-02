"""rs_hand_node: 손목 RealSense 컬러 영상에 MediaPipe Hands → 손 21관절 (주 인식, 관찰 자세에서).

관찰 자세(/assist/observing=True, 로봇 정지)일 때만 돈다 (require_observing). 손목 카메라라 로봇이 움직이면 좌표가 틀어짐.
출력
  /rs/landmarks  assist_arm_msgs/UserLandmarks  웹캠 pose_node 와 같은 형식 (21점 정규화 + world landmarks, 양손)
                                                → gesture_node 가 같은 학습 모델로 제스처 인식
                 + hand_cam / hand2_cam: 관절별 깊이 3D (카메라 좌표 mm, 깊이 없으면 NaN) → 특징 v3 (v2.3 G1)
  /rs/hand_table assist_arm_msgs/HandTable      손 점들의 로봇 베이스 3D (mm): fingertip(검지 끝), palm, points(양손 21점씩)
                                                → finger_pointer 콕 판정, safety_monitor 근접 감시
3D 변환: aligned depth (중앙값 5px → 15px) → 카메라 좌표 → T_gripper2camera + 현재 posx → 베이스.
         깊이가 없으면 (너무 가까움·구멍) 카메라 광선과 테이블 평면(table_z_mm) 교점으로 대체.
재사용: object_detection 과 같은 RealSense 토픽/수식, robot_control 의 T_gripper2camera, dsr get_current_posx.
"""
import json
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String

from assist_arm_msgs.msg import Gesture, HandTable, UserLandmarks
from assist_arm.common.features import INDEX_TIP, MCP, PALM_IDS, TIP, WRIST, PointHint

MIDDLE_TIP = TIP['middle']
from assist_arm.common.heartbeat import attach_heartbeat
from assist_arm.common.filters import LandmarkSmoother, OneEuro
from assist_arm.common.geometry import median_depth
from assist_arm.common.mp_loader import HandTracker, MediaPipeMissing
from assist_arm.common.rs_camera import WristCamera


class RsHandNode(Node):
    def __init__(self):
        super().__init__('rs_hand_node')
        p = self.declare_parameter
        p('require_observing', True)
        p('rate_hz', 15.0)
        p('robot_id', 'dsr01')
        p('gripper2cam_path', '')
        p('table_z_mm', 0.0)
        p('min_depth_mm', 100.0)     # D435i 최소 깊이 ~10~20cm
        p('max_depth_mm', 1500.0)
        p('num_hands', 2)
        p('min_hand_score', 0.7)      # 이보다 확신 낮은 손은 버림 (포크 갈래를 손가락으로 오인 방지)
        p('palm_len_mm', [55.0, 120.0])   # 깊이로 잰 손목~중지 뿌리 길이가 이 범위 밖이면 손이 아님 (포크·그릇 가장자리)
        p('cam_min_valid', 12)        # 깊이 있는 관절이 이보다 적으면 hand_cam_valid=False (G5)
        p('min_hand_detection_confidence', 0.5)
        p('min_hand_presence_confidence', 0.5)
        p('min_hand_tracking_confidence', 0.5)
        p('hand_task_model', '~/data/assist_arm/models/hand_landmarker.task')
        p('dry_posx', [0.0])          # dry_run 테스트용 고정 자세 (원소 6개일 때만 사용)
        p('show_debug', False)
        # ---- 2026-11-30 지연·떨림 개선 (예전 동작: pipeline_mode timer, posx_cache_sec 0, smooth_* false)
        p('pipeline_mode', 'latest')  # latest: 새 프레임이 오면 바로 처리(밀린 프레임 버림, 전용 스레드) / timer: 예전(rate_hz 타이머)
        p('max_rate_hz', 30.0)        # latest 모드 최대 처리 속도 (카메라 fps 보다 크면 카메라 속도)
        p('posx_cache_sec', 0.5)      # 관찰 중(로봇 정지) 로봇 자세를 이 시간 재사용 → 프레임마다 서비스 왕복 없음. 0 = 매번 요청
        p('smooth_table', True)       # /rs/hand_table 검지 끝·손바닥 One Euro (콕·화면 떨림↓)
        p('smooth_landmarks', False)  # /rs/landmarks (제스처 모델 입력)도 거름 — 모델은 원본으로 학습해서 기본 끔
        p('one_euro_min_cutoff', 1.0) # Hz. 낮을수록 멈췄을 때 덜 떨림 (대신 느리게 따라옴)
        p('one_euro_beta', 0.02)      # 빠르게 움직일 때 지연 줄이는 정도 (mm/s 기준)
        p('smooth_reset_mm', 120.0)   # 검지 끝이 한 프레임에 이만큼 튀면 (다른 손으로 바뀜) 필터 새로 시작
        p('stamp_from_image', True)   # /rs/landmarks header.stamp = 카메라 영상 시각 (끝-끝 지연 계산용). false = 처리 시각(예전)
        p('lazy_decode', True)        # 영상은 쓰는 프레임만 풀기 (false = 예전: 30fps 전부 풀기)
        p('perf_topic', '/rs/perf')   # 단계별 시간 JSON 1초마다 ('' = 끔)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        cbg = ReentrantCallbackGroup()
        self.cam = WristCamera(self, cbg, g('robot_id'), g('gripper2cam_path'),
                               min_depth=g('min_depth_mm'), max_depth=g('max_depth_mm'),
                               lazy_decode=bool(g('lazy_decode')))
        if len(g('dry_posx')) == 6:
            fixed = [float(v) for v in g('dry_posx')]
            self.cam.dsr.request_posx = lambda cb, ref=0: cb(fixed)
        self.hands = HandTracker(max_hands=int(g('num_hands')), min_det=float(g('min_hand_detection_confidence')),
                                 min_presence=float(g('min_hand_presence_confidence')),
                                 min_track=float(g('min_hand_tracking_confidence')),
                                 task_model_path=g('hand_task_model'))
        self.observing = False
        self.lm_pub = self.create_publisher(UserLandmarks, '/rs/landmarks', 10)
        self.table_pub = self.create_publisher(HandTable, '/rs/hand_table', 10)
        self.hint = PointHint('realsense')            # 손가락 수: 학습 모델 결과 우선, 없으면 규칙
        self.create_subscription(Gesture, '/user/gesture', self.hint.on_gesture, 10, callback_group=cbg)
        self.create_subscription(Bool, '/assist/observing', self.on_observing, 10, callback_group=cbg)
        self._busy = threading.Lock()                 # 타이머 모드에서 tick 이 겹쳐 돌지 않게 (Reentrant 그룹)
        self._posx_cache = None                        # (monotonic, posx)
        self._install_posx_cache(float(g('posx_cache_sec')))
        self.tip_filter = OneEuro(g('one_euro_min_cutoff'), g('one_euro_beta'))
        self.palm_filter = OneEuro(g('one_euro_min_cutoff'), g('one_euro_beta'))
        self.lm_smooth = [LandmarkSmoother(g('one_euro_min_cutoff'), g('one_euro_beta')) for _ in range(2)]
        self.perf = deque(maxlen=120)
        self.perf_in = deque(maxlen=120)               # 카메라 프레임 도착 시각 (입력 fps)
        self._last_seq = 0
        if g('perf_topic'):
            self.perf_pub = self.create_publisher(String, g('perf_topic'), 10)
            self.create_timer(1.0, self.publish_perf, callback_group=cbg)
        self.mode = g('pipeline_mode')
        if self.mode == 'timer':
            self.create_timer(1.0 / float(g('rate_hz')), self.tick, callback_group=cbg)
        else:
            threading.Thread(target=self.worker, daemon=True).start()
        self.get_logger().info(f'rs_hand 처리 방식: {self.mode}, posx 재사용 {g("posx_cache_sec")}s, '
                               f'떨림 필터 table={g("smooth_table")} landmarks={g("smooth_landmarks")}')
        attach_heartbeat(self)

    def on_observing(self, m):
        if m.data and not self.observing:
            self._posx_cache = None                    # 관찰 자세에 새로 들어오면 자세 다시 받기
        self.observing = m.data

    def _install_posx_cache(self, ttl):
        if ttl <= 0:
            return
        orig = self.cam.dsr.request_posx

        def cached(cb, ref=0):
            c = self._posx_cache
            if ref == 0 and c is not None and time.monotonic() - c[0] < ttl and self.observing:
                cb(list(c[1]))
                return

            def on(posx):
                if posx is not None and ref == 0:
                    self._posx_cache = (time.monotonic(), list(posx))
                cb(posx)
            orig(on, ref)
        self.cam.dsr.request_posx = cached

    def worker(self):
        """latest 모드: 새 프레임이 오면 바로 처리. 처리하는 동안 온 프레임은 버리고 다음엔 가장 최신 것."""
        min_dt = 1.0 / max(1e-3, float(self.get_parameter('max_rate_hz').value))
        last_t = 0.0
        while rclpy.ok():
            if self.get_parameter('require_observing').value and not self.observing:
                self._last_seq = 0
                time.sleep(0.05)
                continue
            fr = self.cam.wait_new(self._last_seq, timeout=0.2)
            if fr is None:
                continue
            bgr, depth, seq, stamp, t_arr = fr
            if seq != self._last_seq + 1 and self._last_seq:
                self.perf_drop = getattr(self, 'perf_drop', 0) + (seq - self._last_seq - 1)
            self._last_seq = seq
            self.perf_in.append(t_arr)
            wait = time.monotonic() - last_t
            if wait < min_dt:
                time.sleep(min_dt - wait)
            last_t = time.monotonic()
            try:
                self.process(bgr, depth, stamp, t_arr)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'rs_hand 처리 오류: {e}', throttle_duration_sec=2.0)

    def _cam_fps(self):
        now, seq = time.monotonic(), self.cam.color_seq
        prev = getattr(self, '_cam_prev', None)
        self._cam_prev = (now, seq)
        return round((seq - prev[1]) / (now - prev[0]), 1) if prev and now > prev[0] else 0.0

    def publish_perf(self):
        if not self.perf:
            return
        rows = list(self.perf)
        span = rows[-1]['t'] - rows[0]['t'] if len(rows) > 1 else 0.0
        out = {'node': 'rs_hand', 'mode': self.mode,
               'fps_proc': round((len(rows) - 1) / span, 1) if span > 0 else 0.0,
               'fps_cam': self._cam_fps(),
               'dropped_total': getattr(self, 'perf_drop', 0)}
        for k in ('queue', 'mediapipe', 'depth', 'total', 'age_pub'):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                out[k + '_ms'] = {'med': round(float(np.median(v)), 1), 'p90': round(float(np.percentile(v, 90)), 1)}
        self.perf_pub.publish(String(data=json.dumps(out)))

    def joints_cam(self, pts, depth, w, h):
        """손 21점 → 카메라 좌표 3D (mm, 깊이 없는 관절 NaN), 유효 관절 수. 손가락은 작아서 창을 좁게(3px)"""
        out = np.full((21, 3), np.nan, np.float32)
        for j, (x, y, _) in enumerate(pts):
            c = self.cam.pixel_to_cam(x * w, y * h, depth, win=3)
            if c is not None:
                out[j] = c
        return out, int(np.isfinite(out).all(axis=1).sum())

    def plausible_hand(self, hd, depth, w, h):
        """진짜 손인지: MediaPipe 확신도 + RealSense 깊이로 잰 실제 손 크기 (포크 갈래·물체 오인 거르기)"""
        if float(hd.get('score', 1.0)) < float(self.get_parameter('min_hand_score').value):
            return False
        lo, hi = self.get_parameter('palm_len_mm').value
        a = self.cam.pixel_to_cam(hd['pts'][WRIST][0] * w, hd['pts'][WRIST][1] * h, depth, win=3)
        b = self.cam.pixel_to_cam(hd['pts'][MCP['middle']][0] * w, hd['pts'][MCP['middle']][1] * h, depth, win=3)
        if a is None or b is None:
            return True                      # 깊이가 없으면 크기 검사는 건너뜀 (확신도만)
        return lo <= float(np.linalg.norm(np.subtract(a, b))) <= hi

    @staticmethod
    def grip_gap(pts, depth, cam, w, h):
        """엄지 끝(4) ↔ 검지 끝(8)·중지 끝(12) 선분 위 25/50/75% 지점의 가장 가까운 깊이 − 세 손가락 끝 깊이 중앙값 (mm).
        컵을 쥐면 손가락 사이에 컵 벽이 있어 작고(<수 cm), 빈손 C자면 사이로 테이블·바닥이 보여 큼. → (gap 또는 None)"""
        tips = cam[[4, 8, 12], 2]
        tips = tips[np.isfinite(tips)]
        if depth is None or tips.size < 2:
            return None
        hand_z = float(np.median(tips))
        uv = pts[:, :2] * [w, h]
        zs = []
        for j in (8, 12):
            for t in (0.25, 0.5, 0.75):
                x, y = uv[4] + t * (uv[j] - uv[4])
                z = median_depth(depth, int(x), int(y), 2)
                if z is not None:
                    zs.append(z)
        return (min(zs) - hand_z) if zs else None

    def tick(self):
        """예전 방식 (pipeline_mode: timer): rate_hz 마다 가장 최근 프레임. 같은 프레임을 두 번 처리할 수도 있음"""
        if self.get_parameter('require_observing').value and not self.observing:
            return
        if not self._busy.acquire(blocking=False):
            return                                   # 이전 tick 이 아직 MediaPipe 중 → 겹치지 않게 건너뜀
        try:
            bgr, depth = self.cam.snapshot()
            if bgr is None:
                return
            self.process(bgr, depth, self.cam.color_stamp, self.cam.color_t)
        finally:
            self._busy.release()

    def _smooth_hands(self, hands, t):
        """smooth_landmarks: 손 순서(확신도 순)가 바뀌어도 같은 손끼리 거르도록 손목 위치로 짝을 맞춤"""
        prev = getattr(self, '_prev_wrist', [None, None])
        for i, hd in enumerate(hands[:2]):
            wr = hd['pts'][WRIST, :2]
            if prev[i] is None or np.linalg.norm(wr - prev[i]) > 0.15:
                self.lm_smooth[i].reset()
            hd['pts'], hd['cam_s'] = self.lm_smooth[i](t, hd['pts'], hd.get('cam'))
            prev[i] = wr
        for i in range(len(hands), 2):
            self.lm_smooth[i].reset()
            prev[i] = None
        self._prev_wrist = prev

    def process(self, bgr, depth, img_stamp=None, t_arr=None):
        t0 = time.monotonic()
        h, w = bgr.shape[:2]
        hands = self.hands.process_all(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t_mp = time.monotonic()
        hands = [hd for hd in hands if self.plausible_hand(hd, depth, w, h)]
        smooth_lm = bool(self.get_parameter('smooth_landmarks').value)
        if smooth_lm:
            for hd in hands[:2]:
                hd['cam'] = self.joints_cam(hd['pts'], depth, w, h)[0]
            self._smooth_hands(hands, t0)
        if self.get_parameter('show_debug').value:      # 손이 없어도 화면은 항상 보여줌
            vis = bgr.copy()
            for hd in hands:
                for x, y, _ in hd['pts']:
                    cv2.circle(vis, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
            cv2.putText(vis, f'hands {len(hands)}', (10, 30), 0, 0.8, (0, 255, 255), 2)
            cv2.imshow('rs_hand_node', vis)
            cv2.waitKey(1)
        now_msg = self.get_clock().now().to_msg()
        use_img = self.get_parameter('stamp_from_image').value and img_stamp is not None
        stamp = img_stamp if use_img else now_msg
        lm = UserLandmarks()
        lm.header.stamp, lm.header.frame_id = stamp, 'realsense'
        lm.image_width, lm.image_height = w, h
        if hands:
            h0 = hands[0]
            lm.hand_valid, lm.handedness, lm.hand_score = True, h0['handedness'], h0['score']
            lm.hand = h0['pts'].reshape(-1).tolist()
            if h0['world'] is not None:
                lm.hand_world_valid, lm.hand_world = True, h0['world'].reshape(-1).tolist()
        if len(hands) > 1:
            h1 = hands[1]
            lm.hand2_valid, lm.handedness2, lm.hand2_score = True, h1['handedness'], h1['score']
            lm.hand2 = h1['pts'].reshape(-1).tolist()
            if h1['world'] is not None:
                lm.hand2_world = h1['world'].reshape(-1).tolist()
        for i, hd in enumerate(hands[:2]):
            cam, n_ok = self.joints_cam(hd['pts'], depth, w, h)
            if smooth_lm and hd.get('cam_s') is not None:
                cam = np.where(np.isfinite(cam), hd['cam_s'], np.nan).astype(np.float32)
            ok = n_ok >= int(self.get_parameter('cam_min_valid').value)
            if i == 0:
                lm.hand_cam_valid, lm.hand_cam = ok, cam.reshape(-1).tolist()
                gap = self.grip_gap(hd['pts'], depth, cam, w, h)
                if gap is not None:
                    lm.grip_gap_valid, lm.grip_gap_mm = True, float(gap)
            else:
                lm.hand2_cam_valid, lm.hand2_cam = ok, cam.reshape(-1).tolist()
        self.lm_pub.publish(lm)
        t_pub = time.monotonic()
        rec = {'t': t_pub, 'mediapipe': (t_mp - t0) * 1e3, 'depth': (t_pub - t_mp) * 1e3, 'total': (t_pub - t0) * 1e3,
               'queue': (t0 - t_arr) * 1e3 if t_arr else None}
        if img_stamp is not None:
            age = (self.get_clock().now().nanoseconds - (img_stamp.sec * 10**9 + img_stamp.nanosec)) * 1e-6
            rec['age_pub'] = age if -1000 < age < 5000 else None      # 카메라 시계가 다르면 버림
        self.perf.append(rec)
        if not hands:
            self.tip_filter.reset()
            self.palm_filter.reset()
            self.table_pub.publish(HandTable(valid=False))
            return
        smooth_tb = bool(self.get_parameter('smooth_table').value)
        reset_mm = float(self.get_parameter('smooth_reset_mm').value)
        uvs = [tuple(q) for hd in hands[:2] for q in hd['pts'][:, :2] * [w, h]]
        n_point = self.hint.n_point(hands[0]['pts'])      # 1 콕(선택), 2 옮길 곳, 3 자리 (2026-11-27 새 구성)
        tip_id = MIDDLE_TIP if n_point == 3 else INDEX_TIP   # 세 손가락(중지·약지·새끼) = 중지 끝이 기준점 (2026-11-30)
        if tip_id != getattr(self, '_tip_id', tip_id):
            self.tip_filter.reset()                      # 기준 손가락이 바뀌면 필터가 미끄러지지 않게 새로
        self._tip_id = tip_id
        n0 = 21

        def done(res):
            if res is None:
                self.get_logger().warn('로봇 자세 없음 → 3D 변환 생략', throttle_duration_sec=3.0)
                return
            pts = [r[0] for r in res]
            ok = [p is not None for p in pts]
            if not ok[tip_id]:
                return
            m = HandTable()
            m.header.stamp, m.header.frame_id = stamp, 'base'
            m.valid = True
            tip = np.asarray(pts[tip_id], float)
            palm = [pts[i] for i in PALM_IDS if pts[i] is not None]
            pc = np.mean(palm, axis=0) if palm else None
            if smooth_tb:
                if self.tip_filter.x is not None and np.linalg.norm(tip - self.tip_filter.x) > reset_mm:
                    self.tip_filter.reset()
                    self.palm_filter.reset()
                tip = self.tip_filter(t0, tip)
                if pc is not None:
                    pc = self.palm_filter(t0, pc)
            m.fingertip = Point(**dict(zip('xyz', map(float, tip))))   # 세 손가락이면 중지 끝
            if pc is not None:
                m.palm = Point(**dict(zip('xyz', map(float, pc))))
            m.points = [Point(**dict(zip('xyz', map(float, p)))) for p in pts if p is not None]
            srcs = {r[1] for r in res[:n0]}
            hint = {1: 'pointing', 2: 'pointing2', 3: 'pointing3'}.get(n_point, 'other')
            m.gesture_hint = hint + ('|plane' if 'plane' in srcs else '')
            self.table_pub.publish(m)
        self.cam.pixels_to_base_async(uvs, depth, done, plane_z=float(self.get_parameter('table_z_mm').value))



def main(args=None):
    rclpy.init(args=args)
    try:
        node = RsHandNode()
    except MediaPipeMissing as e:
        print(f'[rs_hand_node] {e}', file=sys.stderr)
        rclpy.try_shutdown()
        sys.exit(1)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
