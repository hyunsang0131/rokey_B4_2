"""통합 설계(3장) 인터페이스 이름 · 단위 변환 · 요청 변환을 한곳에.

토픽/서비스 이름은 여기 상수로만 쓴다 (노드마다 문자열을 다시 쓰지 않게).
단위: ROS 메시지는 m·rad (base_link). 노드 내부와 두산 API 는 mm·deg — 변환은 이 파일 함수로만.
"""
import math

import numpy as np
from geometry_msgs.msg import Point, Pose
from scipy.spatial.transform import Rotation

FRAME = 'base_link'

# ---------------------------------------------------------------- 층 사이 인터페이스 (통합 설계 3.1, 3.2)
REQUEST = '/assist/request'            # AssistRequest      intent_node(·suggestion 수락) → task_manager, safety_monitor
HAND = '/assist/hand'                  # HandLandmarks      rs_perception → intent_node, safety_monitor
WATCH = '/assist/watch'                # WatchState         webcam_watch → safety_monitor, intent_node, task_manager
WORK_POINT = '/assist/work_point'      # PointStamped (m)   task_manager → safety_monitor
SAFETY = '/assist/safety'              # SafetyState        safety_monitor → task_manager, intent_node
ROBOT_STATE = '/assist/robot_state'    # RobotState         task_manager → 모두
SAY = '/assist/say'                    # String             task_manager, intent_node → TTS/로그
SUGGEST = '/assist/suggest'            # Suggestion         decision_node, planner → intent_node(router)
SUGGEST_FEEDBACK = '/assist/suggest_feedback'   # SuggestionFeedback  intent_node → decision_node
MUSIC = '/assist/music'                # String "play:<mood>" / "stop"   task_manager → music_node
GET_SNAPSHOT = '/assist/get_snapshot'  # GetSnapshot        task_manager → rs_perception
# 설계 밖 보조 (기록)
SCENE = '/assist/scene'                # String JSON 요약   task_manager → decision_node, planner (제안 판단용)
CUP_LEVEL = '/assist/cup_level'        # CupLevel           webcam_watch(cup_level_node, 선택) → task_manager pour
DRY_WORLD = '/assist/dry_world'        # String             dry_run 전용: 가짜 식탁에서 집은 물체 빼기

# 물체 이름 (통합 설계 1장). bowl = YOLO 가 밥/국을 구분 못 할 때 (위치로 판정)
OBJECT_TYPES = ['rice_bowl', 'soup_bowl', 'main_plate', 'spoon', 'fork', 'cup', 'bottle', 'side_dish']

TASKS = ['clear', 'set_table', 'bring', 'pour', 'tissue', 'wipe', 'dance',
         'stop', 'resume', 'cancel', 'confirm', 'deny']

# 스킬 오류 코드 (통합 설계 3.4)
ERROR_CODES = ['OK', 'GRASP_FAIL', 'CONTACT_TIMEOUT', 'OUT_OF_WORKSPACE', 'PAUSED', 'STOPPED',
               'GRIPPER_ERROR', 'TIMEOUT', 'ROBOT_ERROR']


# ---------------------------------------------------------------- 단위 변환
def mm_to_point(xyz_mm):
    x, y, z = (list(xyz_mm) + [0.0, 0.0, 0.0])[:3]
    return Point(x=float(x) / 1000.0, y=float(y) / 1000.0, z=float(z) / 1000.0)


def point_to_mm(p):
    return np.array([p.x * 1000.0, p.y * 1000.0, p.z * 1000.0], float)


def posx_to_pose(posx):
    """두산 posx [x,y,z mm, rx,ry,rz deg ZYZ] → geometry_msgs/Pose (m, 쿼터니언)"""
    pose = Pose()
    if posx is None or len(posx) < 6:
        pose.orientation.w = 1.0
        return pose
    pose.position = mm_to_point(posx[:3])
    q = Rotation.from_euler('ZYZ', [float(v) for v in posx[3:6]], degrees=True).as_quat()
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
    return pose


def pose_to_posx(pose):
    """geometry_msgs/Pose → 두산 posx (mm, deg ZYZ)"""
    import warnings
    o = pose.orientation
    quat = [o.x, o.y, o.z, o.w]
    if np.allclose(quat, 0):
        quat = [0, 0, 0, 1]
    with warnings.catch_warnings():          # ry=180° 근처 짐벌락 경고 (값은 맞음)
        warnings.simplefilter('ignore')
        zyz = Rotation.from_quat(quat).as_euler('ZYZ', degrees=True)
    return list(point_to_mm(pose.position)) + [float(v) for v in zyz]


def nan_point():
    return Point(x=math.nan, y=math.nan, z=math.nan)


# ---------------------------------------------------------------- 요청 변환
def nearest_seat(xy_mm, seats_xy, max_mm=None):
    """seats_xy {번호: [x, y] mm} 중 가장 가까운 자리 번호 (max_mm 보다 멀면 None)"""
    if not seats_xy:
        return None
    p = np.asarray(xy_mm[:2], float)
    k = min(seats_xy, key=lambda s: float(np.linalg.norm(np.asarray(seats_xy[s][:2], float) - p)))
    if max_mm is not None and np.linalg.norm(np.asarray(seats_xy[k][:2], float) - p) > max_mm:
        return None
    return int(k)


def make_request(msg_cls, task, source, text='', point_mm=None, target_type='', seats=(), people=0,
                 value=0.0, confidence=1.0):
    """AssistRequest 만들기 (header.stamp 는 보내는 쪽에서)"""
    m = msg_cls()
    m.header.frame_id = FRAME
    m.task, m.source, m.text = task, source, text or ''
    m.target_type = target_type or ''
    if point_mm is not None:
        m.has_point, m.point = True, mm_to_point(point_mm)
    m.seats = [int(s) for s in seats]
    m.people = int(people)
    m.value = float(value)
    m.confidence = float(confidence)
    return m


def request_to_job(m):
    """AssistRequest → (task_manager 내부 작업 이름, args dict mm 단위) 또는 (None, 이유)

    clear     : 점 있음 → clear_dish(그 그릇) / target_type='empty' → clear_empty / 그 밖 → clear_table (table_planner)
    set_table : seat_setting (table_planner, 자리 번호·인원)
    bring     : 점 → bring_dish{point} / target_type → bring_dish{food}
    pour      : pour_water{ratio}     tissue: tissue     wipe: wipe_table     dance: music{mood}
    resume / cancel 은 task_manager 가 따로 처리, stop 은 safety_monitor 가 처리
    """
    args = {}
    if m.has_point:
        args['point'] = [float(v) for v in point_to_mm(m.point)]
    if m.seats:
        args['seats'] = [int(s) for s in m.seats]
    t = m.task
    if t == 'clear':
        if m.has_point:
            return 'clear_dish', args
        if m.target_type == 'empty':
            return 'clear_empty', args
        return 'clear_table', args
    if t == 'set_table':
        args['people'] = int(m.people)
        return 'seat_setting', args
    if t == 'bring':
        if not m.has_point:
            if not m.target_type:
                return None, 'bring: point 또는 target_type 필요'
            args['food'] = m.target_type
        return 'bring_dish', args
    if t == 'pour':
        args['ratio'] = float(m.value) if m.value > 0 else None
        return 'pour_water', args
    if t == 'tissue':
        return 'tissue', args
    if t == 'wipe':
        return 'wipe_table', args
    if t == 'dance':
        args['mood'] = m.target_type or 'any'
        return 'music', args
    return None, f'task_manager 가 실행하지 않는 요청: {t}'
