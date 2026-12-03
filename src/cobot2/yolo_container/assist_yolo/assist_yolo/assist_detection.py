"""yolo-detection 컨테이너 안에서 도는 3D 위치 서비스 (assist_arm 용).

기존 object_detection 은 공구 모델(yolov8n_tools_0122.pt)이 고정이라 cup/bowl 등이 없다.
기존 파일을 수정하지 않기 위해 같은 코드를 재사용하면서 모델 경로만 파라미터로 받는 노드를 따로 둔다.
  - 영상/깊이/내부파라미터: object_detection.realsense.ImgNode (그대로)
  - 탐지 집계: object_detection.yolo.YoloModel 의 get_frames/_aggregate_detections (그대로)
  - 3D 계산: object_detection.detection.ObjectDetectionNode 의 _get_depth/_pixel_to_camera_coords (그대로 상속)
  - 서비스 타입: od_msg/SrvDepthPosition (그대로), 이름 /assist/get_3d_position
    (컨테이너는 yolo_container 만 마운트하므로 assist_arm_msgs 를 쓸 수 없어 기존 타입에 규약을 얹음)

요청 규약 (request.target)
  "cup"                → 기존과 동일: 가장 확실한 1개 [x, y, z] (카메라 mm), 없으면 [0,0,0]
  "grasp:spoon,fork"   → 수저 3D 축 (2026-11-30): 1개당 15개 [머리 끝 xyz, 손잡이 방향 단위벡터 xyz, 길이,
                         score, class_index, 위아래(0 단독·1 위·2 아래·3 모름), 애매(0/1), 손잡이 폭 mm(-1 모름),
                         잡는 구간 손잡이 방향 xyz(마스크 긴 축, 여러 장 평균)]
                         — 카메라 좌표 mm
  "all:bowl,plate,cup" → 해당 클래스 전부, 1개당 6개 값을 이어 붙임:
                         [x, y, z, score, class_index(요청 목록 순서), fill]
                         fill = 그릇 안쪽이 채워진 정도 0~1 (임시 규칙), 계산 불가면 -1
  "alle:..."           → all: 과 같고 1개당 7번째 값 = 걸린 화면 가장자리 (1 왼·2 위·4 오른·8 아래, 0 안쪽) (12-01)
  all:/alle: 는 파라미터 stabilize(기본 true)면 은상 시간 안정화(stabilize.py: 10 fps 로 고른 영상들에서 조각 병합 →
  겹침 분리 → 마스크 윗면 3D 중앙값 → 추적·종류 투표·확신도 EMA, 5장 중 3장)를 거친 물체만. score = 확신도 EMA,
  xyz = 창(5장) 상자 중앙값의 중심 광선 + 그 둘레 깊이 (예전과 같은 방식. 마스크 중앙값은 가려진 그릇에서 ~30 mm 치우침). -p stabilize:=false 면 예전(상자 중심 깊이, 1초 중 절반 이상 보인 것)
별칭: aliases 파라미터 "요청이름:모델클래스" (예: "rice_bowl:bowl", "plate:bowl") — 커스텀 모델 전까지 COCO 로 대체
model_path 기본 yolov8n.pt (COCO: cup 41, fork 42, knife 43, spoon 44, bowl 45, bottle 39) — 첫 실행 시 다운로드.
  (이미 받아 둔 파일: /yolo_train/Fruits/yolov8n.pt — -p model_path:=/yolo_train/Fruits/yolov8n.pt 로 다운로드 없이)
식탁 커스텀 모델 (assist_arm/tools/colab_yolo_train.ipynb 로 학습): 호스트 ~/corecode/yolo_train/assist_table/best.pt
  → -p model_path:=/yolo_train/assist_table/best.pt  (클래스: rice_bowl side_dish cup water_bottle spoon chopsticks tissue cloth soup_bowl plate fork — 순서는 config/yolo_classes.yaml)
  모델에 그 이름이 있으면 별칭보다 먼저 씀 → aliases 는 그대로 둬도 됨.
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from ultralytics import YOLO

from od_msg.srv import SrvDepthPosition
from object_detection.detection import ObjectDetectionNode
from object_detection.yolo import YoloModel
from assist_yolo.stabilize import same_size_box


class ConfigurableYolo(YoloModel):
    def __init__(self, model_path):  # YoloModel.__init__ (고정 경로) 대신
        self.model = YOLO(model_path)
        self.reversed_class_dict = {v: int(k) for k, v in self.model.names.items()}


def fill_ratio(bgr, depth, box):
    """임시 규칙: 그릇 안쪽(가운데 50%)이 테두리(바깥 고리)와 색이 다르거나 더 솟아 있으면 '음식 있음'.
    반환 0(빈 그릇)~1(가득). depth 는 mm(카메라 기준, 작을수록 가까움 = 위에서 볼 때 높음)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return -1.0
    bw, bh = x2 - x1, y2 - y1
    ix1, iy1, ix2, iy2 = x1 + bw // 4, y1 + bh // 4, x2 - bw // 4, y2 - bh // 4
    lab = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = np.ones(lab.shape[:2], bool)
    ring[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = False
    inner = lab[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1].reshape(-1, 3)
    color_score = np.clip((np.linalg.norm(inner.mean(0) - lab[ring].mean(0)) - 10) / 30, 0, 1)
    texture_score = np.clip((inner.std(0).mean() - 6) / 20, 0, 1)
    d = depth[y1:y2, x1:x2].astype(np.float32)
    di, dr = d[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1], d[ring]
    depth_score = 0.0
    if (di > 0).sum() > 20 and (dr > 0).sum() > 20:
        # 빈 그릇은 바닥이 테두리보다 멀다(깊다). 음식이 차면 차이가 줄어듦
        gap = np.median(di[di > 0]) - np.median(dr[dr > 0])
        depth_score = float(np.clip(1 - gap / 40.0, 0, 1))
    return float(np.clip(0.4 * color_score + 0.3 * texture_score + 0.3 * depth_score, 0, 1))


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


FLOOR_DEPTH_CLASSES = ('rice_bowl', 'soup_bowl', 'bowl', 'plate', 'cup')   # 12-01: z = 안쪽 바닥 (stabilize.floor_depth)
DISH_GROUP = ('rice_bowl', 'soup_bowl', 'plate', 'bowl', 'side_dish', 'side_dish_bowl', 'cup')


def dedupe_cross_class(dets, names, iou_min=0.8, logger=None):
    """같은 물체를 다른 그릇 종류로 동시에 본 검출(상자가 거의 같음)은 확신도 높은 하나만 남긴다 (11-30 실측).
    포갠 밥그릇·국그릇은 크기가 달라 겹침이 ~0.6 이라 둘 다 남는다."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i]['score'])
    keep = []
    for i in order:
        d = dets[i]
        name = names.get(d['label'], str(d['label'])) if isinstance(names, dict) else str(d['label'])
        dup = None
        if name in DISH_GROUP:
            for j in keep:
                other = names.get(dets[j]['label'], '') if isinstance(names, dict) else ''
                if other in DISH_GROUP and dets[j]['label'] != d['label'] and _iou(dets[j]['box'], d['box']) >= iou_min \
                        and same_size_box(dets[j]['box'], d['box']):          # 12-01: 잘린 포갬 밥·국그릇은 크기가 달라 남김
                    dup = j
                    break
        if dup is None:
            keep.append(i)
        elif logger is not None:
            logger.warn(f'같은 물체를 다른 종류로 중복 검출 → 제외: {name} ({d["score"]:.2f})')
    return [dets[i] for i in sorted(keep)]


def fresh_frames(img_node, duration=1.0, with_depth=False):
    """요청 뒤에 들어온 영상만 모은다. (기존 YoloModel.get_frames 는 첫 장으로 지난 요청 때의 마지막 영상을
    넣어서, 식기를 옮기기 전 위치가 유령처럼 검출됐다 — 2026-11-30 실측)
    with_depth=True 면 [(영상, 그때의 정렬 깊이 mm, 받은 시각 s)] (12-01 안정화용, 깊이 없으면 그 영상 버림)."""
    import time
    img_node.color_frame = None
    old = img_node.color_frame_stamp
    frames, end = {}, time.time() + duration
    while time.time() < end:
        img_node.spin_once()
        f, st = img_node.get_color_frame(), img_node.get_color_frame_stamp()
        if f is not None and st is not None and st != old and st not in frames:
            if with_depth:
                d = img_node.get_depth_frame()
                if d is not None:
                    frames[st] = (f, np.array(d, copy=True), time.time())
            else:
                frames[st] = f
        time.sleep(0.01)
    return list(frames.values())


def supported_detections(results, min_score, min_support, logger=None, iou=0.5):
    """영상마다 검출 → 같은 클래스·IOU 로 묶음 → 모은 영상의 min_support 비율 이상에서 보인 묶음만 평균."""
    def box_iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0
    groups = []
    for fi, res in enumerate(results):
        for box, score, label in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            if score < min_score:
                continue
            for g in groups:
                if g['label'] == int(label) and box_iou(np.mean(g['boxes'], 0), box) >= iou:
                    g['boxes'].append(box); g['scores'].append(score); g['frames'].add(fi)
                    break
            else:
                groups.append({'label': int(label), 'boxes': [box], 'scores': [score], 'frames': {fi}})
    need = max(1, int(np.ceil(min_support * len(results))))
    out = []
    for g in groups:
        if len(g['frames']) < need:
            if logger is not None:
                logger.info(f'영상 {len(g["frames"])}/{len(results)} 장에서만 보임 → 제외: 클래스 {g["label"]}')
            continue
        out.append({'box': np.mean(g['boxes'], 0).tolist(), 'score': float(np.mean(g['scores'])), 'label': g['label']})
    return out


def depth_near(depth, cx, cy, box, wins=(12, 25, 40)):
    """(cx, cy) 둘레를 점점 넓혀 유효 깊이(>0)의 중앙값. 상자 안쪽 50% 밖으로는 넓히지 않는다
    (그릇이면 안쪽 바닥에 머물고 테두리·식탁 깊이가 섞이지 않게)."""
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    lx0, lx1 = max(0, x1 + bw // 4), min(w, x2 - bw // 4 + 1)
    ly0, ly1 = max(0, y1 + bh // 4), min(h, y2 - bh // 4 + 1)
    for win in wins:
        x0, xa = max(lx0, cx - win), min(lx1, cx + win + 1)
        y0, ya = max(ly0, cy - win), min(ly1, cy + win + 1)
        if x0 >= xa or y0 >= ya:
            continue
        patch = depth[y0:ya, x0:xa]
        valid = patch[patch > 0]
        if valid.size >= 20:
            return float(np.median(valid))
    return None


class AssistDetectionNode(ObjectDetectionNode):
    def __init__(self):
        Node.__init__(self, 'assist_detection_node')
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('service_name', '/assist/get_3d_position')
        self.declare_parameter('aliases', ['rice_bowl:bowl', 'soup_bowl:bowl', 'side_dish:bowl', 'side_dish_bowl:bowl',
                                           'plate:bowl', 'water_bottle:bottle'])
        self.declare_parameter('min_score', 0.4)
        self.declare_parameter('min_support', 0.5)    # 모은 영상 중 이 비율 이상에서 보인 물체만 (한두 장 오검출 제거)
        self.declare_parameter('edge_margin_px', 10)   # 12-01: 3 → 10. 위 끝에 잘린 국그릇 상자 y1 이 4~5 px 라 잘림으로 안 잡혀 다시 보러 안 감
        self.declare_parameter('axis_frames', 8)
        self.declare_parameter('held_max_depth_mm', 320.0)   # 쥔 수저: 손목 카메라에서 이 거리 안
        self.declare_parameter('held_rim_max_depth_mm', 420.0)   # 12-03 쥔 그릇·접시 테두리: 손목 카메라에서 이 거리 안
        self.declare_parameter('stable_duration_sec', 2.0)   # 12-01: 안정화에 모을 시간 (10 fps → 20장, 다수결)
        self.declare_parameter('stabilize', True)     # 12-01: all:/alle: 를 은상 시간 안정화(stabilize.py)로
        self.declare_parameter('dup_iou', 0.8)        # 같은 물체를 다른 그릇 종류로 두 번 본 검출 합치기 (상자 겹침)      # 수저 손잡이 방향을 평균할 최근 영상 수   # 상자가 화면 가장자리에서 이 안이면 잘린 것으로 보고 제외
        from object_detection.realsense import ImgNode
        self.img_node = ImgNode()
        self.model = ConfigurableYolo(self.get_parameter('model_path').value)
        self.alias = dict(a.split(':', 1) for a in self.get_parameter('aliases').value if ':' in a)
        self.get_logger().info(f'classes: {list(self.model.reversed_class_dict)} aliases: {self.alias}')
        self.intrinsics = self._wait_for_valid_data(self.img_node.get_camera_intrinsic, 'camera intrinsics')
        self.create_service(SrvDepthPosition, self.get_parameter('service_name').value, self.on_request)
        self.get_logger().info('AssistDetectionNode initialized.')

    def utensil_grasp(self, names):
        """grasp:spoon,fork → 수저마다 11개 (utensil_line.encode). 마지막 영상의 분할 마스크 + 그 순간 깊이.
        1초 동안 모은 영상의 절반 이상에서 보인 수저만, 화면 가장자리에 걸린 수저는 제외."""
        from assist_yolo import utensil_line as ul
        ids = [self._cls(n) for n in names]
        frames = fresh_frames(self.img_node)
        if not frames:
            self.get_logger().warn('grasp: 새 영상 없음')
            return []
        results = self.model.model(frames, verbose=False)
        supported = supported_detections(results, self.get_parameter('min_score').value,
                                         self.get_parameter('min_support').value, self.get_logger())
        last = results[-1]
        depth = self._wait_for_valid_data(self.img_node.get_depth_frame, 'depth frame').astype(float)
        if last.masks is None:
            self.get_logger().info('grasp: 마스크 없음 (분할 모델인지 확인)')
            return []
        masks = _masks_full(last, frames[-1].shape)
        h, w = frames[-1].shape[:2]
        margin = self.get_parameter('edge_margin_px').value
        fits, keep_masks, scores, kidx = [], [], [], []
        cands = []
        for box, score, label, m in zip(last.boxes.xyxy.tolist(), last.boxes.conf.tolist(),
                                        last.boxes.cls.tolist(), masks):
            label = int(label)
            if label not in ids or score < self.get_parameter('min_score').value:
                continue
            if not any(g['label'] == label and _iou(g['box'], box) >= 0.5 for g in supported):
                continue                                 # 한두 장에서만 보인 것
            x1, y1, x2, y2 = box
            if x1 < margin or y1 < margin or x2 > w - 1 - margin or y2 > h - 1 - margin:
                self.get_logger().warn(f'grasp: 가장자리에 걸림 → 제외 {names[ids.index(label)]}')
                continue
            cands.append({'mask': m, 'label': label, 'score': score, 'box': box})
        n_dup = len(cands)
        cands = ul.drop_contained(cands)                             # 같은 수저 일부를 또 잡은 검출 → 버림
        if len(cands) < n_dup:
            self.get_logger().info(f'grasp: 같은 수저의 겹친 검출 {n_dup - len(cands)}개 뺌')
        n_before = len(cands)
        cands = ul.merge_fragments(cands, depth, self.intrinsics)   # 가려서 두 조각이 된 수저 → 하나
        if len(cands) < n_before:
            self.get_logger().info(f'grasp: 가려진 수저 조각 {n_before - len(cands)}개를 합침')
        for c in cands:
            box, score, label, m = c['box'], c['score'], c['label'], c['mask']
            f = ul.fit_utensil(m, depth, self.intrinsics)
            if f is None:
                self.get_logger().warn(f'grasp: 축을 못 구함 {names[ids.index(label)]} (깊이 부족)')
                continue
            # 손잡이 방향은 최근 여러 장의 마스크로 평균 (한 장 마스크의 흔들림 ±2~4° 줄이기)
            axes = [f['handle_axis']]
            for prev in results[-self.get_parameter('axis_frames').value:-1]:
                if prev.masks is None:
                    continue
                for pbox, plab, pmask in zip(prev.boxes.xyxy.tolist(), prev.boxes.cls.tolist(),
                                             _masks_full(prev, frames[-1].shape)):
                    if int(plab) == label and _iou(pbox, box) >= 0.5:
                        axes.append(ul.handle_axis(pmask, f, self.intrinsics))
                        break
            spread = [np.degrees(np.arccos(np.clip(abs(float(a @ f['handle_axis'])), -1, 1))) for a in axes if a is not None]
            f['handle_axis'] = ul.average_axes(axes)
            f['axis_frames'], f['axis_spread_deg'] = len([a for a in axes if a is not None]), max(spread) if spread else 0.0
            fits.append(f); keep_masks.append(m); scores.append(score); kidx.append(ids.index(label))
        states = ul.stack_states(fits, keep_masks, self.intrinsics)
        for f, st, k in zip(fits, states, kidx):
            pitch = float(np.degrees(np.arcsin(np.clip(-f['axis'][2], -1, 1))))
            self.get_logger().info(f'grasp: {names[k]} 길이 {f["length"]:.0f} 손잡이 폭 {f.get("handle_width") or -1:.1f} '
                                   f'방향 평균 {f.get("axis_frames", 1)}장(최대 차 {f.get("axis_spread_deg", 0):.1f}°) '
                                   f'카메라기준 기울기 {pitch:.0f}° '
                                   f'위아래 {st} 애매 {f["uncertain"]} (폭비 {f["head_ratio"]:.2f})')
        return ul.encode(fits, states, scores, kidx)

    def raw_scores(self, names, floor=0.1):
        """raw:rice_bowl,soup_bowl,... → 종류마다 4개 [요청 순번, 보인 영상 비율, 영상별 최고 확신도 평균, 최고 확신도].
        검출 기준(min_score) 아래도 floor 까지 센다. 인식 자세를 고르는 실험용 (실행에는 안 씀)."""
        frames = fresh_frames(self.img_node)
        if not frames:
            return []
        results = self.model.model(frames, verbose=False)
        out = []
        for k, name in enumerate(names):
            cid = self._cls(name)
            best = []
            for r in results:
                sc = [float(c) for c, l in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(l) == cid and c >= floor]
                best.append(max(sc) if sc else 0.0)
            seen = [b for b in best if b > 0]
            out += [float(k), len(seen) / len(best), float(np.mean(seen)) if seen else 0.0, max(best)]
        self.get_logger().info('raw: ' + ', '.join(f'{n} {out[4 * i + 2]:.2f}' for i, n in enumerate(names)))
        return out

    def held_points(self, names):
        """held:spoon → 쥔 수저 윗면 3D 점 [x, y, z, ...] (카메라 좌표 mm, 최대 400개). 손목 카메라에서
        held_max_depth_mm 안의 그 종류 마스크 중 가장 가까운 것. 없으면 빈 목록."""
        from assist_yolo import utensil_line as ul
        ids = [self._cls(n) for n in names]
        frames = fresh_frames(self.img_node, duration=0.5)
        if not frames:
            self.get_logger().warn('held: 새 영상 없음')
            return []
        last = self.model.model(frames[-1:], verbose=False)[0]
        if last.masks is None:
            return []
        depth = self._wait_for_valid_data(self.img_node.get_depth_frame, 'depth frame').astype(float)
        masks = [m for m, label in zip(_masks_full(last, frames[-1].shape), last.boxes.cls.tolist()) if int(label) in ids]
        pts = ul.held_points(masks, depth, self.intrinsics, near_max=self.get_parameter('held_max_depth_mm').value)
        self.get_logger().info(f'held: {names} → {0 if pts is None else len(pts)}점'
                               + ('' if pts is None else f' (깊이 중앙 {np.median(pts[:, 2]):.0f} mm)'))
        return [] if pts is None else pts.reshape(-1).tolist()

    def held_rim(self, names, max_pts=600):
        """heldrim:rice_bowl → 쥔 식기 테두리 띠 3D 점 [x, y, z, ...] (카메라 좌표 mm). 없으면 빈 목록 (12-03)."""
        from assist_yolo import stabilize as stb
        from assist_yolo import utensil_line as ul
        ids = [self._cls(n) for n in names]
        frames = fresh_frames(self.img_node, duration=0.5)
        if not frames:
            self.get_logger().warn('heldrim: 새 영상 없음')
            return []
        last = self.model.model(frames[-1:], verbose=False)[0]
        if last.masks is None:
            self.get_logger().info(f'heldrim: {names} → 마스크 없음')
            return []
        depth = self._wait_for_valid_data(self.img_node.get_depth_frame, 'depth frame').astype(float)
        masks = [m for m, label in zip(_masks_full(last, frames[-1].shape), last.boxes.cls.tolist()) if int(label) in ids]
        got = stb.held_rim_band(masks, depth, near_max=float(self.get_parameter('held_rim_max_depth_mm').value))
        if got is None:
            self.get_logger().info(f'heldrim: {names} → 가까운 테두리 없음 (마스크 {len(masks)}개)')
            return []
        us, vs, z = got
        pts = ul.deproject(us.astype(float), vs.astype(float), z, self.intrinsics)
        if len(pts) > max_pts:
            pts = pts[np.linspace(0, len(pts) - 1, max_pts).astype(int)]
        self.get_logger().info(f'heldrim: {names} → {len(pts)}점 (깊이 {np.min(pts[:, 2]):.0f}~{np.max(pts[:, 2]):.0f} mm)')
        return pts.reshape(-1).tolist()

    def all_stable(self, names, ids, edges):
        """all:/alle: 를 은상 시간 안정화로 (12-01). 1초 영상 중 10 fps 간격 장들 → 마스크·깊이·추적·투표 →
        마지막 영상의 안정 물체. 위치 = 창 상자 중앙값의 중심 + 그 둘레 깊이 (마스크 중앙값은 가려진 그릇에서 치우침)."""
        from assist_yolo import stabilize as stb
        got = fresh_frames(self.img_node, duration=float(self.get_parameter('stable_duration_sec').value),
                           with_depth=True)
        if not got:
            self.get_logger().warn('새 영상 없음 (카메라 토픽 확인)')
            return []
        pick = stb.pick_frames(len(got), [g[2] for g in got])
        got = [got[i] for i in pick]
        frames = [g[0] for g in got]
        results = self.model.model(frames, verbose=False)
        names_by_id = self.model.model.names
        records_per_frame, depths_m = [], []
        for (bgr, depth_mm, _), r in zip(got, results):
            recs = []
            if r.masks is not None:
                for box, score, label, m in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(),
                                                _masks_full(r, bgr.shape)):
                    recs.append({'label': names_by_id[int(label)], 'confidence': float(score),
                                 'bbox': [float(v) for v in box], 'mask': m.astype(np.uint8)})
            records_per_frame.append(recs)
            depths_m.append(np.asarray(depth_mm, np.float32) / 1000.0)
        stable, status, merged = stb.stable_objects(records_per_frame, depths_m, self.intrinsics)
        h, w = frames[-1].shape[:2]
        margin = self.get_parameter('edge_margin_px').value
        class_ids = {v: int(k) for k, v in names_by_id.items()}
        dets = stb.stable_detections(stable, class_ids, w, h, margin, self.get_parameter('min_score').value)
        min_score = float(self.get_parameter('min_score').value)
        for o in stable:                                # 안정인데 결과에서 빠진 것 (12-01 +y 밥그릇 추적용)
            why = ('확신도 %.2f < %.2f' % (o['confidence'], min_score) if o['confidence'] < min_score else
                   None if o['class'] in names else '요청 안 한 종류')
            if why:
                self.get_logger().info(f"안정이지만 제외: {o['class']} 상자 {[round(v) for v in o['bbox_xyxy']]} ({why})")
        kept = []
        for d in dets:
            if d['edge'] and not edges:
                self.get_logger().warn(f'가장자리에 걸림 → 제외: 클래스 {d["label"]} 상자 {[round(v) for v in d["box"]]}')
                continue
            kept.append(d)
        dets = dedupe_cross_class(kept, names_by_id, self.get_parameter('dup_iou').value, self.get_logger())
        bgr, depth = frames[-1], got[-1][1]
        out = []
        for d in dets:
            for k, cid in enumerate(ids):
                if cid is None or d['label'] != cid:
                    continue
                b = d['box_med']                # 위치 = 창 상자 중앙값의 중심 광선 + 그 둘레 깊이 (예전 all: 과 같은 방식)
                cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
                cz = None
                if names[k] in FLOOR_DEPTH_CLASSES:     # 그릇·접시: 자기 마스크의 보이는 가장 낮은 안쪽 면 (stb.floor_depth)
                    fi = {}
                    cz = stb.floor_depth(depth, b, d.get('own_mask'), d.get('exclude'), info=fi)
                    if fi:                      # 12-02 실물: 가까이 본 밥그릇 바닥이 테두리 근처(+44 mm)로 나옴 → 깊이 구멍 확인용
                        self.get_logger().info(
                            f"바닥 깊이 {names[k]}: {cz if cz is None else round(cz)} | 유효 {fi['valid']}/{fi['total']}"
                            + (f" ({100.0 * fi['valid'] / fi['total']:.0f}%)" if fi['total'] else '')
                            + (f", 가까운 10% {fi['near']:.0f} · 먼 90% {fi['far']:.0f}" if fi['near'] is not None else ''))
                if cz is None and names[k] in FLOOR_DEPTH_CLASSES:
                    # 12-02 실물: 밥그릇이 든 국그릇을 바로 위에서 보면 마스크가 테두리 고리뿐이라 바닥 깊이 영역이 비고
                    # (유효 0/0) 상자 가운데도 밥그릇이라 빠져 '깊이 없음' → 국그릇 위치를 못 고쳐 잡기 틈 계산이 어긋남.
                    # 보이는 고리 깊이의 중앙값을 쓴다 (로봇은 그릇 xy 를 테두리 높이 광선으로 내므로 xy 에는 충분)
                    cz = stb.ring_depth(depth, d.get('own_mask'), d.get('exclude'))
                    if cz is not None:
                        self.get_logger().info(f'바닥 깊이 {names[k]}: 없음 → 보이는 고리 깊이 {cz:.0f} 사용')
                if cz is None:
                    dz = depth
                    if d.get('exclude') is not None and d['exclude'].shape == depth.shape[:2]:
                        dz = np.where(d['exclude'], 0, depth)   # 가운데를 덮은 더 작은 물체(숟가락 등) 화소는 빼고 잼
                    cz = depth_near(dz, cx, cy, b, wins=(5, 12, 25, 40))   # 5 = 예전 _get_depth 창
                    if cz is None and dz is not depth:
                        cz = depth_near(depth, cx, cy, b, wins=(5, 12, 25, 40))
                if cz is None:
                    self.get_logger().warn(f'깊이 없음: {names[k]} 상자 중심 ({cx},{cy}) 주변 전체')
                    continue
                out += [*self._pixel_to_camera_coords(cx, cy, cz), d['score'], float(k), fill_ratio(bgr, depth, d['box'])]
                if edges:
                    out.append(float(d['edge']))
        stride = 7 if edges else 6
        self.get_logger().info(f'{"alle" if edges else "all"}(안정화 {len(frames)}장): {names} → {len(out) // stride}개'
                               f' | 마지막 장 상태 {dict(status)}' + (f' | 조각 병합 {merged}' if merged else ''))
        return out

    def _cls(self, name):
        name = name.strip()
        if name in self.model.reversed_class_dict:
            return self.model.reversed_class_dict[name]
        return self.model.reversed_class_dict.get(self.alias.get(name, ''), None)

    def on_request(self, request, response):   # 이름이 handle 이면 rclpy Node.handle 과 충돌 (Jazzy)
        t = request.target
        if t.startswith('raw:'):                    # 인식 자세 실험용: 종류별 확신도 (기준 아래 포함, 11-30)
            response.depth_position = [float(v) for v in self.raw_scores([n for n in t[4:].split(',') if n.strip()])]
            return response
        if t.startswith('heldrim:'):                # 12-03 쥔 그릇·접시 테두리 점 (손 안 기울기 재기)
            response.depth_position = [float(v) for v in self.held_rim([n for n in t[8:].split(',') if n.strip()])]
            return response
        if t.startswith('held:'):                   # 쥔 수저 윗면 점 (11-30, 놓을 높이 재기)
            response.depth_position = [float(v) for v in self.held_points([n for n in t[5:].split(',') if n.strip()])]
            return response
        if t.startswith('grasp:'):                  # 수저 3D 축 (all: 이 아닌 요청을 '물체 하나' 로 보기 전에)
            response.depth_position = [float(v) for v in self.utensil_grasp([n for n in t[6:].split(',') if n.strip()])]
            return response
        edges = t.startswith('alle:')             # 12-01: 가장자리에 걸린 것도 표시해서 돌려줌 (다시 보기 판단용)
        if edges:
            t = 'all:' + t[5:]
        if not t.startswith('all:'):
            original = t
            request.target = t if t in self.model.reversed_class_dict else self.alias.get(t, t)
            self.get_logger().info(f'single: {original} → {request.target}')
            return self.handle_get_depth(request, response)
        names = [n for n in t[4:].split(',') if n.strip()]
        ids = [self._cls(n) for n in names]
        if self.get_parameter('stabilize').value:
            response.depth_position = [float(v) for v in self.all_stable(names, ids, edges)]
            return response
        frames = fresh_frames(self.img_node)
        if not frames:
            self.get_logger().warn('새 영상 없음 (카메라 토픽 확인)')
            response.depth_position = []
            return response
        results = self.model.model(frames, verbose=False)
        dets = supported_detections(results, self.get_parameter('min_score').value,
                                    self.get_parameter('min_support').value, self.get_logger())
        h, w = frames[-1].shape[:2]
        margin = self.get_parameter('edge_margin_px').value
        kept = []
        for d in dets:                                  # 화면 가장자리에 걸린 상자는 중심이 안쪽으로 치우친다
            x1, y1, x2, y2 = d['box']
            d['edge'] = ((1 if x1 < margin else 0) | (2 if y1 < margin else 0)
                         | (4 if x2 > w - 1 - margin else 0) | (8 if y2 > h - 1 - margin else 0))
            if d['edge'] and not edges:
                self.get_logger().warn(f'가장자리에 걸림 → 제외: 클래스 {d["label"]} 상자 {[round(v) for v in d["box"]]}')
                continue
            kept.append(d)
        dets = dedupe_cross_class(kept, self.model.model.names, self.get_parameter('dup_iou').value, self.get_logger())
        bgr = frames[-1]
        depth = self._wait_for_valid_data(self.img_node.get_depth_frame, 'depth frame')
        out = []
        for d in dets:
            for k, cid in enumerate(ids):
                if cid is None or d['label'] != cid:
                    continue
                b = d['box']
                cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
                cz = self._get_depth(cx, cy)
                if cz is None:              # 하얀·매끈한 그릇 바닥은 깊이에 구멍이 잦다 → 상자 안쪽에서 넓혀 찾기
                    cz = depth_near(depth, cx, cy, b)
                    if cz is None:
                        self.get_logger().warn(f'깊이 없음: {names[k]} 상자 중심 ({cx},{cy}) 주변 전체')
                        continue
                    self.get_logger().info(f'{names[k]}: 중심 깊이 구멍 → 주변 중앙값 {cz:.0f} mm')
                x, y, z = self._pixel_to_camera_coords(cx, cy, cz)
                out += [x, y, z, d['score'], float(k), fill_ratio(bgr, depth, b)]
                if edges:                   # alle: 7번째 값 = 걸린 가장자리 (1 왼 · 2 위 · 4 오른 · 8 아래, 0 = 안쪽)
                    out.append(float(d['edge']))
        stride = 7 if edges else 6
        self.get_logger().info(f'{"alle" if edges else "all"}: {names} → {len(out) // stride}개'
                               + (f' (가장자리 {sum(1 for i in range(6, len(out), 7) if out[i])})' if edges else ''))
        response.depth_position = [float(v) for v in out]
        return response


def _masks_full(result, shape):
    """분할 결과의 다각형(원본 영상 좌표)을 원본 크기 마스크로."""
    h, w = shape[:2]
    out = []
    for poly in (result.masks.xy if result.masks is not None else []):
        m = np.zeros((h, w), np.uint8)
        if len(poly) >= 3:
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        out.append(m.astype(bool))
    return out


def main(args=None):
    rclpy.init(args=args)
    node = AssistDetectionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
