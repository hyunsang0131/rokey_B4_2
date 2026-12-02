"""손 랜드마크 → 특징 벡터 / 규칙 기반 제스처.

gesture(intent_node), tools/live_record.py, tools/train_gesture_sklearn.py·Colab 노트북이 *같은* 전처리를 써야 하므로
이 파일 하나에 모아둔다. (training 스크립트는 Colab 에서 이 파일을 함께 업로드해서 import)
"""
import numpy as np

WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
MCP = {'index': 5, 'middle': 9, 'ring': 13, 'pinky': 17}
PIP = {'index': 6, 'middle': 10, 'ring': 14, 'pinky': 18}
TIP = {'index': 8, 'middle': 12, 'ring': 16, 'pinky': 20}
PALM_IDS = [0, 5, 9, 13, 17]

FEATURE_DIM = 63
# 제스처 라벨 (규칙 기반 fallback 으로 모두 나옴; 학습/kNN 으로 사람마다 다듬기)
#   stop      손바닥을 카메라로 펴서 내밀기         → 안전 정지
#   push      손등을 보이며 손 펴기 (밀어내기)       → '치워' (빈 그릇 정리 / 콕 선택 후 치우기)
#   cup_grasp 컵 잡는 C자                           → 물 (음성 "물 줘" 와 함께일 때만)
#   point     검지만 펴기                            → finger_pointer 가 1초 머물면 poke 이벤트
#   thumbs_up 엄지 척                                → 식사 끝 (테이블 전체 정리)
#   v_sign    검지+중지                              → 음악/율동
#   beckon    엄지 빼고 네 손가락 굽혔다 펴기 (이리 와) → 휴지 가져다주기
#   wipe      손바닥 편 채 테이블 위를 문지르기     → 행주로 얼룩 찾아 닦기
#   point2    손가락 두 개 붙여서 가리키기               → 콕(한 손가락) 다음이면 그 그릇을 여기로 옮기기
#   point3    손가락 세 개 붙여서 테이블 밖 가리키기     → 콕 다음이면 그 그릇 아예 치우기
DEFAULT_LABELS = ['idle', 'stop', 'push', 'cup_grasp', 'point', 'thumbs_up', 'v_sign', 'point3']


def hand_feature(pts, handedness='Right'):
    """(21,3) 정규화좌표 → 63차원. 손목 원점, 손 크기(손목-중지MCP) 정규화, 왼손은 x 반전."""
    p = np.asarray(pts, dtype=np.float32).reshape(21, 3).copy()
    p -= p[WRIST]
    if handedness == 'Left':
        p[:, 0] *= -1.0
    scale = np.linalg.norm(p[MCP['middle'], :2])
    if scale < 1e-6:
        scale = 1.0
    p /= scale
    return p.reshape(-1)


def hand_feature_world(world, handedness='Right'):
    """MediaPipe hand world landmarks (21,3, 미터) → 63차원. 손목 원점, 손목-중지MCP 3D 길이로 정규화,
    왼손은 x 반전. 화면 위치·카메라 거리와 무관한 '실제 손 모양' 이라 학습에 유리."""
    p = np.asarray(world, dtype=np.float32).reshape(21, 3).copy()
    p -= p[WRIST]
    if handedness == 'Left':
        p[:, 0] *= -1.0
    scale = np.linalg.norm(p[MCP['middle']])
    p /= scale if scale > 1e-6 else 1.0
    return p.reshape(-1)


def shape_feature(pts, handedness='Right', world=None, space='world'):
    """space='world' 이고 world 가 있으면 world 특징, 아니면 이미지 좌표 특징. → (63차원, 실제 사용 space)"""
    if space == 'world' and world is not None and np.all(np.isfinite(world)):
        return hand_feature_world(world, handedness), 'world'
    return hand_feature(pts, handedness), 'image'


def finger_curl_ratios(pts):
    """손가락별 (손목-끝 거리)/(손목-MCP 거리). 펴면 ~1.8+, 주먹 ~1.0 이하."""
    p = np.asarray(pts, dtype=np.float32).reshape(21, 3)[:, :2]
    w = p[WRIST]
    out = {}
    for f in ('index', 'middle', 'ring', 'pinky'):
        d_mcp = np.linalg.norm(p[MCP[f]] - w) + 1e-6
        out[f] = float(np.linalg.norm(p[TIP[f]] - w) / d_mcp)
    return out


def hand_size(pts):
    p = np.asarray(pts, dtype=np.float32).reshape(21, 3)[:, :2]
    return float(np.linalg.norm(p[MCP['middle']] - p[WRIST]) + 1e-6)


def palm_facing_camera(pts, handedness='Right', palm_sign=1.0):
    """손바닥이 카메라를 향하면 True (손등이면 False). 손목·검지MCP·소지MCP 로 만든 법선의 z 부호.
    카메라/거울 설정에 따라 부호가 반대일 수 있음 → gesture_node 파라미터 palm_sign 으로 보정."""
    p = np.asarray(pts, dtype=np.float32).reshape(21, 3)
    n = np.cross(p[MCP['index']] - p[WRIST], p[MCP['pinky']] - p[WRIST])
    side = 1.0 if handedness == 'Right' else -1.0
    return bool(n[2] * side * palm_sign < 0)


def rule_gesture(pts, handedness='Right', palm_sign=1.0, open_th=1.75, curl_lo=1.05, curl_hi=1.6,
                 c_gap_min=0.35, bent_th=1.3):
    """규칙 기반 fallback.  반환: (label, confidence)"""
    r = finger_curl_ratios(pts)
    vals = np.array(list(r.values()))
    p = np.asarray(pts, dtype=np.float32).reshape(21, 3)[:, :2]
    gap = float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP]) / hand_size(pts))
    ext = {f: r[f] > open_th for f in r}
    bent = {f: r[f] < bent_th for f in r}
    if all(ext.values()):
        if palm_facing_camera(pts, handedness, palm_sign):
            return 'stop', float(min(1.0, (vals.min() - open_th) / 0.3 + 0.6))
        return 'push', 0.7
    if np.all(vals < curl_lo):                                   # 주먹 (네 손가락 완전히 굽힘)
        hs = hand_size(pts)
        if p[THUMB_TIP][1] < p[MCP['index']][1] - 0.5 * hs:      # 엄지 끝이 손 위로 확실히 (이미지 y 작음)
            return 'thumbs_up', 0.7
        return 'idle', 0.5
    if ext['index'] and bent['middle'] and bent['ring'] and bent['pinky']:
        return 'point', 0.7
    if ext['pinky'] and bent['index'] and bent['middle'] and bent['ring']:
        return 'point_seat', 0.7                                  # 새끼손가락만 = 자리
    if ext['index'] and ext['middle'] and bent['ring'] and bent['pinky']:
        if fingers_together(pts, ('index', 'middle')):
            return 'point2', 0.7                                  # 붙인 두 손가락 = 옮길 곳
        return 'v_sign', 0.7                                      # 벌린 V자 = 음악
    if ext['index'] and ext['middle'] and ext['ring'] and bent['pinky'] and \
            fingers_together(pts, ('index', 'middle', 'ring')):
        return 'point3', 0.7
    if np.all((vals > curl_lo) & (vals < curl_hi)) and gap > c_gap_min:
        return 'cup_grasp', 0.7
    return 'idle', 0.5


def is_pointing(pts, open_th=1.75, bent_th=1.3):
    return pointing_fingers(pts, open_th, bent_th) == 1


TOGETHER_TH = 0.4      # 붙인 손가락: 이웃 손가락 끝 거리 < 손 크기 × 0.4 (V자는 벌어져서 더 큼)


def fingers_together(pts, names, th=TOGETHER_TH):
    p = np.asarray(pts, dtype=np.float32).reshape(21, 3)[:, :2]
    hs = hand_size(pts)
    return all(np.linalg.norm(p[TIP[a]] - p[TIP[b]]) / hs < th for a, b in zip(names, names[1:]))


SEAT_POINT = 4          # pointing_fingers: 새끼손가락만 = 자리 가리키기


def pointing_fingers(pts, open_th=1.75, bent_th=1.3):
    """가리키는 손가락 수: 검지만 1, 검지+중지 붙여서 2, 검지+중지+약지 붙여서 3 (나머지는 굽힘),
    새끼손가락만 SEAT_POINT(4, 자리), 아니면 0. 두 손가락을 벌리면(V자) 0 → 음악 v_sign 과 구분"""
    r = finger_curl_ratios(pts)
    order = ('index', 'middle', 'ring', 'pinky')
    if r['pinky'] > open_th and all(r[f] < bent_th for f in order[:3]):
        return SEAT_POINT
    for n in (1, 2, 3):
        if all(r[f] > open_th for f in order[:n]) and all(r[f] < bent_th for f in order[n:]):
            return n if n == 1 or fingers_together(pts, order[:n]) else 0
    return 0


def is_grasping(pts, curl_th=1.35):
    """핸드오버용: 손가락이 (컵을) 감싸 굽혀져 있는가. 검지~약지 3개 이상 굽힘."""
    r = finger_curl_ratios(pts)
    bent = sum(1 for f in ('index', 'middle', 'ring', 'pinky') if r[f] < curl_th)
    return bent >= 3


MODEL_POINT = {'point': 1, 'point2': 2, 'point3': 3}     # 시스템 라벨 → 손가락 수 (3 = 자리)


class PointHint:
    """'가리키는 손가락 수'를 학습 모델 결과(/user/gesture)로 판단. 규칙(pointing_fingers)은 RealSense 위 시점에서
    6할 정도만 맞아서, 모델 결과가 max_age 초 안에 있으면 그것을 쓰고 없으면 규칙으로 대체.
    cam: 'realsense' / 'webcam' — 그 카메라에서 나온 모델 결과만 씀 (규칙 결과 'rule@..' 는 무시)"""

    def __init__(self, cam, max_age=0.5):
        import time
        self._now = time.monotonic
        self.cam, self.max_age, self.last = cam, max_age, None

    def on_gesture(self, m):
        src = getattr(m, 'source', '')
        if src.endswith('@' + self.cam) and not src.startswith(('rule', 'none')):
            self.last = (self._now(), m.label)

    def n_point(self, pts):
        if self.last is not None and self._now() - self.last[0] < self.max_age:
            return MODEL_POINT.get(self.last[1], 0)
        return pointing_fingers(pts)


# ---------------------------------------------------------------------- 학습·추론 공통 특징 (버전 2)
# 카메라가 바뀌어도(노트북 웹캠 / USB 캠 / RealSense) 비슷하게 나오도록 '손 기준 좌표'로 정규화한다.
#   손 기준 좌표: 손목 원점, x축 = 손목→중지 MCP, z축 = 손바닥 법선(검지MCP × 새끼MCP), y = z × x,
#               크기 = 손목-중지MCP 길이로 나눔. 왼손은 x 반전 후 계산 → 왼손/오른손 같은 모양이면 같은 값.
#   (world landmarks(미터 3D)가 있으면 그것으로, 없으면 이미지 좌표로)
# 정지 특징(STATIC_DIM 66) = 손 기준 21점(63) + 손바닥 법선의 카메라 방향(3: 손바닥/손등 구분용)
# 시퀀스 특징(SEQ_FEATURE_DIM 71) = 정지 66 + 손 중심 속도를 손바닥 좌표계로(3) + 속력(1, 초당 손 크기) + 손 있음(1)
FEATURE_VERSION = 2
SEQ_LEN = 30                       # 2초 (≈15fps)
STATIC_DIM = FEATURE_DIM + 3
SEQ_FEATURE_DIM = STATIC_DIM + 5
MAX_SPEED = 20.0                   # 초당 손 크기, 이상치 자르기

# 녹화 라벨 → 시스템 라벨 (request_router / safety_monitor 가 쓰는 이름)
# ===== 손동작 구성 (2026-11-27 새 구성, 호연) — 녹화 라벨(폴더 이름)은 기존 데이터 재활용, 뜻만 바뀜 =====
#   키  녹화 라벨     동작                              시스템 라벨 → 하는 일
#   1   idle        평소 손 (명령 아님)                 idle
#   2   poke        검지 하나 1초                       point      → 그릇 선택 (/user/poke)
#   x   point2      두 손가락 붙여 1초                  point2     → 콕 다음: 그 그릇을 여기로 옮기기 (/user/poke2)
#   c   point3      세 손가락 붙여 1초 (여러 곳)         point3     → 자리 세팅 (/user/poke_seat)
#   3   v_sign      두 손가락 벌린 V                    clear_all  → 전체 치우기
#   z   clear       편 손, 손등 보이게 흔들기            wipe       → 행주로 얼룩 찾아 닦기
#   6   meal_done   엄지 척                             stop       → 안전 정지 (safety_monitor)
#   5   drink       엄지·새끼만 펴기 🤙                  drink      → 물 따르기 (컵·물병 찾아 따르고 손 옆에)
#   9   hold_cup    진짜 컵 쥔 손 (명령 아님)            idle       (학습 때 idle 로 합침)
#   0   stop        손바닥 활짝 펴서 보이기              tissue     → 휴지 가져오기
GESTURE_ALIASES = {'poke': 'point', 'v_sign': 'clear_all', 'clear': 'wipe', 'meal_done': 'stop', 'stop': 'tissue',
                   'hold_cup': 'idle'}
RECORD_LABELS = ['idle', 'poke', 'v_sign', 'drink', 'meal_done', 'hold_cup', 'stop', 'clear', 'point2', 'point3']
RECORD_KEYS = '1235690zxc'
TRAIN_LABEL_MAP = {'hold_cup': 'idle'}                               # 학습 때 합치기
TRAIN_DROP = {'beckon', 'wipe', 'point_seat', 'cup_grab'}            # 예전 구성 라벨: 학습에서 뺌 (파일은 그대로)
MOTION_LABELS = {'clear'}                                            # 움직임 모델(seq)로 판단, 나머지는 프레임 판단
# 규칙(모델 없을 때·웹캠): 안전 정지만 (엄지 척·손바닥 → stop), 나머지는 idle
RULE_ALIASES = {'thumbs_up': 'stop', 'stop': 'stop'}
RECORD_HINTS = {'idle': 'no command: rest, eat, touch things', 'poke': 'SELECT: index finger, hold 1s on the dish',
                'point2': 'MOVE HERE: 2 fingers TOGETHER, hold 1s', 'point3': 'SEAT: 3 fingers TOGETHER, hold 1s',
                'v_sign': 'CLEAR ALL: V sign (fingers apart)', 'clear': 'WIPE: open hand, wave with BACK of hand',
                'meal_done': 'STOP: thumbs up', 'drink': 'WATER: thumb + pinky out (shaka)',
                'hold_cup': 'hold the REAL cup (not a command)', 'stop': 'TISSUE: open palm, fingers spread'}


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def palm_frame(P):
    """P (21,3) → (R 3x3: 행 = 손바닥 x,y,z 축 (원래 좌표계 기준), scale)"""
    x = _unit(P[MCP['middle']] - P[WRIST])
    z = _unit(np.cross(P[MCP['index']] - P[WRIST], P[MCP['pinky']] - P[WRIST]))
    z = _unit(z - np.dot(z, x) * x)
    y = np.cross(z, x)
    return np.stack([x, y, z]), float(np.linalg.norm(P[MCP['middle']] - P[WRIST]) + 1e-9)


def _source_points(pts, handedness, world):
    use_world = world is not None and np.all(np.isfinite(world))
    P = np.asarray(world if use_world else pts, np.float64).reshape(21, 3).copy()
    if not use_world:
        P[:, 2] *= 1.0          # 이미지 z 는 상대 깊이 (손목 기준) 그대로
    if handedness == 'Left':
        P[:, 0] *= -1.0
    return P


# ---------------------------------------------------------------------- 버전 3 (v2.3 G2, RealSense 깊이 3D)
# 차원은 버전 2 와 같음 (STATIC_DIM 66, SEQ_FEATURE_DIM 71). 다른 점:
#   손 모양 = RealSense 깊이로 잰 관절 3D (hand_cam, 카메라 좌표 mm). 깊이 빠진 관절은 MediaPipe world 로 채움
#   움직임 = 손바닥 중심의 3D 속도 (z 포함, 앞뒤로 미는 동작을 봄)
#   유효 관절이 CAM_MIN_VALID 보다 적은 프레임은 버전 2 방식(MediaPipe 3D, 이미지 속도)으로 대체 (G5)
# RealSense 전용 모델(gesture_static_rs.joblib, gesture_seq_rs.onnx)에만 씀. 웹캠은 계속 버전 2.
FEATURE_VERSION_RS = 3
CAM_MIN_VALID = 12


def cam_points(cam, world=None, min_valid=CAM_MIN_VALID):
    """hand_cam (21,3 mm, 없는 관절 NaN) → 빈 관절을 채운 (21,3) mm, 또는 None (유효 관절 부족)"""
    if cam is None:
        return None
    C = np.asarray(cam, np.float64).reshape(21, 3).copy()
    ok = np.isfinite(C).all(axis=1)
    if ok.sum() < min_valid or not ok[WRIST] or not ok[MCP['middle']]:
        return None
    if not ok.all():
        if world is None or not np.all(np.isfinite(world)):
            return None
        W = np.asarray(world, np.float64).reshape(21, 3) * 1000.0      # m → mm (손 중심 원점)
        C[~ok] = W[~ok] + np.mean(C[ok] - W[ok], axis=0)             # 평행이동만 맞춰 채움
    return C


def _source_points_v3(pts, handedness, world, cam):
    C = cam_points(cam, world)
    if C is None:
        return None
    if handedness == 'Left':
        C[:, 0] *= -1.0
    return C


def static_feature(pts, handedness='Right', world=None, cam=None, version=FEATURE_VERSION):
    """정지 자세 특징 (STATIC_DIM). 카메라 회전·거리에 덜 민감한 손 기준 좌표 + 손바닥 방향.
    version=3 이고 cam(RealSense 깊이 3D, mm) 이 충분하면 깊이 3D 로, 아니면 버전 2 와 같음."""
    P = _source_points_v3(pts, handedness, world, cam) if version >= 3 else None
    if P is None:
        P = _source_points(pts, handedness, world)
    R, scale = palm_frame(P)
    local = ((P - P[WRIST]) @ R.T) / scale
    return np.concatenate([local.reshape(-1), R[2]]).astype(np.float32)


class SeqFeaturizer:
    """프레임마다 step() → SEQ_FEATURE_DIM. 손 중심 속도를 손바닥 좌표계로 바꿔 넣어 카메라 위치와 덜 관련되게."""

    def __init__(self, version=FEATURE_VERSION):
        self.version = version
        self.prev = None

    def reset(self):
        self.prev = None

    def step(self, pts, handedness='Right', world=None, t=0.0, cam=None):
        out = np.zeros(SEQ_FEATURE_DIM, np.float32)
        if pts is None:
            self.prev = None
            return out
        pts = np.asarray(pts, np.float32).reshape(21, 3)
        out[:STATIC_DIM] = static_feature(pts, handedness, world, cam, self.version)
        P3 = _source_points_v3(pts, handedness, world, cam) if self.version >= 3 else None
        P = P3 if P3 is not None else _source_points(pts, handedness, world)
        R, _ = palm_frame(P)
        if P3 is not None:          # v3: 깊이 3D 손바닥 중심 (mm), 크기 = 손목-중지MCP (mm) → z 포함 속도
            c = P3[PALM_IDS].mean(axis=0)
            size = float(np.linalg.norm(P3[MCP['middle']] - P3[WRIST]) + 1e-6)
        else:
            c = np.r_[pts[PALM_IDS, :2].mean(axis=0).astype(np.float64), 0.0]
            if handedness == 'Left':
                c[0] = -c[0]
            size = hand_size(pts)
        if self.prev is not None and t - self.prev[0] > 1e-3 and self.prev[2] == (P3 is not None):
            v3 = (c - self.prev[1]) / (t - self.prev[0]) / size        # 초당 손 크기 (v3 는 z 포함)
            sp = float(np.linalg.norm(v3))
            if sp > MAX_SPEED:
                v3 *= MAX_SPEED / sp
                sp = MAX_SPEED
            out[STATIC_DIM:STATIC_DIM + 3] = R @ v3
            out[STATIC_DIM + 3] = sp
        out[STATIC_DIM + 4] = 1.0
        self.prev = (t, c, P3 is not None)
        return out


def mirror_frame(hand, handedness, pose=None, world=None):
    """좌우 반전 증강: 이미지 x → 1-x (world 는 x → -x), 왼손↔오른손, Pose 좌우 관절 교환.
    world 를 주면 (hand, handedness, pose, world) 4개를 돌려줌."""
    h = None if hand is None else np.asarray(hand, np.float32).reshape(21, 3).copy()
    if h is not None:
        h[:, 0] = 1.0 - h[:, 0]
    w = None if world is None else np.asarray(world, np.float32).reshape(21, 3).copy()
    if w is not None:
        w[:, 0] = -w[:, 0]
    p = None
    if pose is not None:
        p = np.asarray(pose, np.float32).reshape(33, 4).copy()
        p[:, 0] = 1.0 - p[:, 0]
        p[[11, 12]] = p[[12, 11]]
    hd = 'Left' if handedness == 'Right' else 'Right'
    if world is not None:
        return h, hd, p, w
    return h, hd, p


def random_rotation(rng, max_deg=40.0):
    """증강용 3D 랜덤 회전 (각 축 ±max_deg)"""
    ax, ay, az = np.deg2rad(rng.uniform(-max_deg, max_deg, 3))
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx, az


def augment_frames(hands, worlds, rng, max_deg=40.0, scale=(0.85, 1.15), noise_img=0.003, noise_world=0.003):
    """시퀀스 전체에 같은 변환: world 3D 회전 + 노이즈, 이미지 좌표 roll 회전·스케일(손목 기준) + 노이즈.
    hands/worlds: list of (21,3) | None. → (hands, worlds) 새 리스트"""
    R, roll = random_rotation(rng, max_deg)
    s = rng.uniform(*scale)
    c, sn = np.cos(roll), np.sin(roll)
    R2 = np.array([[c, -sn], [sn, c]])
    out_h, out_w = [], []
    for h, w in zip(hands, worlds):
        if h is None:
            out_h.append(None)
            out_w.append(None)
            continue
        h = np.asarray(h, np.float32).copy()
        o = h[WRIST, :2].copy()
        h[:, :2] = (h[:, :2] - o) @ R2.T * s + o + rng.normal(0, noise_img, (21, 2))
        out_h.append(h)
        if w is not None and np.all(np.isfinite(w)):
            out_w.append((np.asarray(w, np.float64) @ R.T * s + rng.normal(0, noise_world, (21, 3))).astype(np.float32))
        else:
            out_w.append(None)
    return out_h, out_w
