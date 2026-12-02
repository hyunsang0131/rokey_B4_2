"""비전 장면 JSON ↔ 손끝 좌표 계산 (ROS 없이 테스트 가능한 순수 함수).

비전(은상 v23, tableware_seg_depth_surface.py)의 /assist/perception/stable_scene_json 한 장:
  {"stamp_ns", "camera_stationary", "objects": [{"track_id", "class", "confidence",
    "camera_xyz_m": [x,y,z], "base_xyz_mm"(TF 있을 때만), "bbox_xyxy", ...}], ...}
단위: 비전은 카메라 m → 여기서 카메라 mm 로 바꿈 (robot_io 의 transform_to_base 가 카메라 mm 를 받음).
"""
import numpy as np

from assist_arm.common.geometry import transform_to_base


def parse_aliases(items):
    """['water_bottle:bottle', 'bowl:rice_bowl|soup_bowl'] → {'water_bottle': ['bottle'], 'bowl': [...]}"""
    out = {}
    for a in items or []:
        if ':' not in a:
            continue
        k, v = a.split(':', 1)
        out[k.strip()] = [s.strip() for s in v.split('|') if s.strip()]
    return out


def scene_objects(scene, min_conf=0.0):
    """장면 dict → [{'cls', 'cam_mm'(np 3), 'score', 'track_id', 'base_mm'(np 3 | None), 'bbox'}]"""
    out = []
    for o in (scene or {}).get('objects', []) or []:
        cam = o.get('camera_xyz_m')
        if cam is None or len(cam) < 3 or not np.isfinite(cam[:3]).all():
            continue
        if o.get('valid') is False:
            continue
        score = float(o.get('confidence', 1.0))
        if score < min_conf:
            continue
        base = o.get('base_xyz_mm')
        out.append({
            'cls': str(o.get('class', '')),
            'cam_mm': np.asarray(cam[:3], float) * 1000.0,
            'score': score,
            'track_id': o.get('track_id', o.get('id')),
            'base_mm': None if base is None else np.asarray(base[:3], float),
            'bbox': o.get('bbox_xyxy'),
            'pts': o.get('pts_cam_m'),            # 12-01 rim_v3: 마스크 3D 점 (테두리 원 맞춤용)
        })
    return out


def request_index(model_cls, req_classes, aliases):
    """모델 클래스 → 요청 목록의 번호. 이름이 같으면 그것, 아니면 별칭(요청이름: 모델클래스들). 없으면 None"""
    if model_cls in req_classes:
        return req_classes.index(model_cls)
    for i, r in enumerate(req_classes):
        if model_cls in aliases.get(r, []):
            return i
    return None


def all_response(objs, req_classes, aliases, fill=-1.0):
    """'all:a,b,c' 응답: 물체마다 [x, y, z(카메라 mm), score, class_index, fill] 를 이어 붙임 (assist_detection 과 같은 규약)"""
    flat = []
    for o in objs:
        k = request_index(o['cls'], req_classes, aliases)
        if k is None:
            continue
        # 12-02: 테두리 원 맞춤이 된 물체는 fill 자리에 -2 (실행기가 테두리 평면 재투영을 건너뛰게). 둘 다 음수라 '채움 모름' 그대로
        flat += [*map(float, o['cam_mm']), float(o['score']), float(k), -2.0 if o.get('rim') else float(fill)]
    return flat


def one_response(objs, target, aliases):
    """단일 클래스 요청: 가장 확실한 1개 [x, y, z] (카메라 mm), 없으면 [0, 0, 0]"""
    cands = [o for o in objs if request_index(o['cls'], [target], aliases) is not None]
    if not cands:
        return [0.0, 0.0, 0.0]
    return [float(v) for v in max(cands, key=lambda o: o['score'])['cam_mm']]


class CamToBase:
    """카메라 mm → 로봇 베이스 mm. 손눈 보정이 바뀌어도 이 클래스만 바꾸면 되도록 방식을 고른다.

    mode
      handeye  : base = T_base←gripper(posx) · T_gripper←camera · cam   (robot_io / rs_hand 와 같은 식, 기본)
      scene_tf : 비전이 TF 로 계산해 넣은 base_xyz_mm 를 그대로 (TF 트리가 보정돼 있을 때)
      fixed    : 관찰 자세 한 곳에서만 쓰는 4x4 T_base←camera (yaml/npy 로 따로 잰 경우)
    """

    def __init__(self, mode='handeye', T_g2c=None, T_b2c_fixed=None):
        self.mode = mode
        self.T_g2c = None if T_g2c is None else np.asarray(T_g2c, float)
        self.T_fixed = None if T_b2c_fixed is None else np.asarray(T_b2c_fixed, float)

    def __call__(self, obj_or_cam, posx=None):
        cam = obj_or_cam['cam_mm'] if isinstance(obj_or_cam, dict) else np.asarray(obj_or_cam, float)
        if self.mode == 'scene_tf':
            b = obj_or_cam.get('base_mm') if isinstance(obj_or_cam, dict) else None
            return None if b is None else np.asarray(b, float)
        if self.mode == 'fixed':
            if self.T_fixed is None:
                return None
            return (self.T_fixed @ np.append(cam, 1.0))[:3]
        if self.T_g2c is None or posx is None:
            return None
        return np.asarray(transform_to_base(cam, self.T_g2c, posx), float)


def nearest_object(objs_base, xy, radius_mm, classes=None):
    """손끝 xy(베이스 mm) 에서 가장 가까운 물체 (테이블 평면 거리). radius 밖이면 None. → (obj, dist)"""
    xy = np.asarray(xy[:2], float)
    cands = [o for o in objs_base if o.get('base') is not None and (classes is None or o['cls'] in classes)]
    if not cands:
        return None, None
    d = [float(np.linalg.norm(o['base'][:2] - xy)) for o in cands]
    i = int(np.argmin(d))
    return (cands[i], d[i]) if d[i] <= radius_mm else (None, d[i])
