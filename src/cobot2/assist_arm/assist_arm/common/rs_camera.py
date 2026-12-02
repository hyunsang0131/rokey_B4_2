"""손목 RealSense 공용 구독 + 픽셀→베이스 변환 (spill_node 가 사용).

토픽과 수식은 object_detection/realsense.py(ImgNode), detection.py 와 동일.
로봇 자세는 dsr_controller2 의 get_current_posx 서비스를 비동기로 받아 쓴다.
"""
import struct
import threading
import time

from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image

from assist_arm.common.dsr_services import DsrServices
from assist_arm.common.geometry import (load_gripper2cam, median_depth, pixel_ray_to_plane, pixel_to_camera,
                                        transform_to_base)


class WristCamera:
    def __init__(self, node, callback_group=None, robot_id='dsr01', gripper2cam_path='',
                 color_topic='/camera/color/image_raw',
                 depth_topic='/camera/aligned_depth_to_color/image_raw',
                 info_topic='/camera/color/camera_info', min_depth=150.0, max_depth=1500.0, lazy_decode=True):
        """lazy_decode: 영상 메시지를 직렬화된 채로 받아 두고 실제로 쓰는 프레임만 풀기 (2026-11-30).
        30fps 컬러+깊이를 매번 파이썬에서 풀면 같은 프로세스의 MediaPipe 가 느려짐 (측정 66→90ms)."""
        self.node = node
        self.lazy = bool(lazy_decode)
        self._raw = {'color': None, 'depth': None}     # lazy: (seq, bytes)
        self._dec = {'color': (None, None), 'depth': (None, None)}   # (seq, 푼 영상) 캐시
        self._depth_seq = 0
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.color = self.depth = self.intr = None
        self.color_seq, self.color_stamp, self.color_t = 0, None, 0.0     # 새 프레임 번호, 영상 stamp, 도착 시각
        self.new_frame = threading.Condition(self.lock)
        self.min_depth, self.max_depth = min_depth, max_depth
        self.T_g2c = load_gripper2cam(gripper2cam_path)
        self.dsr = DsrServices(node, robot_id=robot_id)
        kw = {'callback_group': callback_group} if callback_group else {}
        if self.lazy:
            node.create_subscription(Image, color_topic, self._on_color_raw, 2, raw=True, **kw)
            node.create_subscription(Image, depth_topic, self._on_depth_raw, 2, raw=True, **kw)
        else:
            node.create_subscription(Image, color_topic, self._on_color, 5, **kw)
            node.create_subscription(Image, depth_topic, self._on_depth, 5, **kw)
        node.create_subscription(CameraInfo, info_topic, self._on_info, 5, **kw)

    def _on_info(self, msg):
        self.intr = {"fx": msg.k[0], "fy": msg.k[4], "ppx": msg.k[2], "ppy": msg.k[5]}

    def _on_color(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')    # 변환은 잠금 밖에서
        with self.lock:
            self.color = img
            self.color_seq += 1
            self.color_stamp, self.color_t = msg.header.stamp, time.monotonic()
            self.new_frame.notify_all()

    def _on_depth(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        with self.lock:
            self.depth = img

    @staticmethod
    def _raw_stamp(b):
        """직렬화(CDR)된 Image 의 header.stamp 만 꺼냄 (풀지 않고)"""
        try:
            fmt = '<iI' if b[1] == 1 else '>iI'
            sec, nsec = struct.unpack_from(fmt, b, 4)
            return Time(sec=sec, nanosec=nsec)
        except Exception:  # noqa: BLE001
            return None

    def _on_color_raw(self, b):
        with self.lock:
            self.color_seq += 1
            self._raw['color'] = (self.color_seq, b)
            self.color_stamp, self.color_t = self._raw_stamp(b), time.monotonic()
            self.new_frame.notify_all()

    def _on_depth_raw(self, b):
        with self.lock:
            self._depth_seq += 1
            self._raw['depth'] = (self._depth_seq, b)

    def _decode(self, kind, raw):
        seq, b = raw
        if self._dec[kind][0] == seq:
            return self._dec[kind][1]
        img = self.bridge.imgmsg_to_cv2(deserialize_message(b, Image),
                                        desired_encoding='bgr8' if kind == 'color' else 'passthrough')
        self._dec[kind] = (seq, img)
        return img

    def _latest(self):
        """잠금 안에서 호출: (color_raw, depth_raw) 또는 None"""
        if self.intr is None or self._raw['color'] is None or self._raw['depth'] is None:
            return None
        return self._raw['color'], self._raw['depth']

    def snapshot(self):
        """(bgr, depth) 복사본 또는 (None, None)"""
        if self.lazy:
            with self.lock:
                r = self._latest()
            if r is None:
                return None, None
            return self._decode('color', r[0]).copy(), self._decode('depth', r[1]).copy()
        with self.lock:
            if self.color is None or self.depth is None or self.intr is None:
                return None, None
            return self.color.copy(), self.depth.copy()

    def wait_new(self, last_seq, timeout=0.2):
        """last_seq 보다 새 컬러 프레임이 올 때까지 기다림 → (bgr, depth, seq, stamp, 도착 monotonic) 또는 None.
        밀린 프레임은 건너뛰고 항상 가장 최신 것 (지연 쌓이지 않게)."""
        with self.lock:
            if not self.new_frame.wait_for(lambda: self.color_seq != last_seq, timeout):
                return None
            if self.lazy:
                r = self._latest()
                meta = (self.color_seq, self.color_stamp, self.color_t)
            elif self.color is None or self.depth is None or self.intr is None:
                return None
            else:
                return self.color.copy(), self.depth.copy(), self.color_seq, self.color_stamp, self.color_t
        if r is None:
            return None
        # 푼 영상은 이 스레드만 씀 (캐시는 seq 로 구분) → 복사 불필요
        return (self._decode('color', r[0]), self._decode('depth', r[1])) + meta

    def pixel_to_cam(self, u, v, depth, win=5):
        z = median_depth(depth, int(u), int(v), win)
        if z is None or not (self.min_depth < z < self.max_depth):
            return None
        return pixel_to_camera(u, v, z, self.intr)

    def to_base_async(self, cam_points, callback):
        """cam_points: list[(x,y,z) | None] → callback(list[np.array | None] | None)"""
        def on_posx(posx):
            if posx is None:
                callback(None)
                return
            callback([None if c is None else transform_to_base(c, self.T_g2c, posx)
                      for c in cam_points])
        self.dsr.request_posx(on_posx)

    def pixels_to_base_async(self, uvs, depth, callback, plane_z=None, win=5, wide_win=15):
        """여러 픽셀 → 베이스 3D. 깊이 순서: (1) win 중앙값 (2) wide_win 중앙값 (3) plane_z 평면 교점.
        callback(list[(xyz | None, source)] | None)  source: depth / depth_wide / plane"""
        cams = []
        for u, v in uvs:
            c = self.pixel_to_cam(u, v, depth, win)
            src = 'depth'
            if c is None:
                c, src = self.pixel_to_cam(u, v, depth, wide_win), 'depth_wide'
            cams.append((c, src, u, v))

        def on_posx(posx):
            if posx is None:
                callback(None)
                return
            out = []
            for c, src, u, v in cams:
                if c is not None:
                    out.append((transform_to_base(c, self.T_g2c, posx), src))
                elif plane_z is not None:
                    p = pixel_ray_to_plane(u, v, self.intr, self.T_g2c, posx, plane_z)
                    out.append((p, 'plane') if p is not None else (None, 'none'))
                else:
                    out.append((None, 'none'))
            callback(out)
        self.dsr.request_posx(on_posx)
