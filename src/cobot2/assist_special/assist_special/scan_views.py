"""다자세 스캔 + 뒤쪽 특수 선반 (2026-11-30). 한 자세로 식탁·선반이 다 안 보여서 카메라를 여러 자세로 옮겨 좌표를 모은다.

작업 scan_all (/assist/request task: scan_all)
  1) special_skills.yaml scan.views 순서대로 movej → 멈춤(settle) → 비전 'all:' → 새 손눈 행렬 + 그 자세 posx 로 베이스 mm
  2) 자세마다 그 자세가 맡은 구역(region) 밖 검출은 버림, 같은 종류 merge_mm 안이면 하나로 (평균)
  3) /table/snapshot (world DB 반영), /assist/scan_report (JSON: 물체 목록, 설정 배치와 비교 — 없음/어긋남)
특수 동작 물건 찾기 (special_skills.detect 를 감쌈)
  scan.special_shelf.items 에 있는 종류(물통·휴지 상자·매직블록·컵)는 특수 선반 자세로 가서 먼저 보고,
  못 찾으면 마지막 스캔 결과 → 원래 방식(지금 자세 / 설정 자리)
특수 선반 높이: special_shelf.area 안의 직선 이동 목표는 z 에 surface_mm 를 더한다 (특수 동작 높이는 식탁 기준이라서)
뒤쪽 선반 ↔ 식탁 이동
  직선 이동이 로봇 몸통을 가로지르면(베이스 기준 방향 차이 > cross_deg) 옆쪽 경유점(arc_radius_mm, 높이 유지)을 거친다.
"""
import json
import math
import os
import time

import numpy as np

from assist_arm.common.geometry import transform_to_base


def cfg(tm):
    return tm.sp.get('scan', {}) or {}


def task_cfg(tm):
    """작업 중 다시 보기: 시작 스캔보다 짧게 (12-01 실물: 컵·물통 다시 보기에 15초씩 → 물 따르기가 70초 멈춘 것처럼 보임)"""
    c = dict(cfg(tm))
    c['view_collect_sec'] = float(c.get('task_view_collect_sec', 3.0))
    c['view_max_sec'] = float(c.get('task_view_max_sec', 6.0))
    return c


def log(tm):
    return tm.get_logger()


# ---------------------------------------------------------------------- 자세 목록
def views(tm):
    """[(이름, 관절, 구역 dict)]. table:<i> 는 waypoints table_detect_views, wp:<이름> 은 waypoints 관절"""
    out = []
    for v in cfg(tm).get('views', []):
        q = v.get('joints')
        src = v.get('from', '')
        if src.startswith('table:'):
            tv = tm.wp.get('table_detect_views') or ([tm.wp['table_detect_j']] if tm.wp.get('table_detect_j') else [])
            k = int(src.split(':')[1])
            q = tv[k] if k < len(tv) else None
        elif src.startswith('wp:'):
            q = tm.wp.get(src[3:])
        if q is None:
            log(tm).warn(f"스캔 자세 {v.get('name')}: 관절 없음 → 건너뜀")
            continue
        out.append((v['name'], [float(a) for a in q], dict(v.get('region', {}), _scan=v.get('scan', True),
                                                             _via=[[float(a) for a in w] for w in (v.get('via') or [])])))
    return out


def in_region(xyz, region, table_z, cls=None):
    if not region:
        return True
    if cls is not None and region.get('classes') and cls not in region['classes']:
        return False                                  # 그 구역에 있을 수 없는 종류 (예: 식탁의 휴지 상자) → 무시
    x, y, z = xyz
    if 'x' in region and not region['x'][0] <= x <= region['x'][1]:
        return False
    if 'y' in region and not region['y'][0] <= y <= region['y'][1]:
        return False
    surf = table_z + float(region.get('surface_mm', 0.0))
    return -40.0 <= z - surf <= 300.0


def detect_here(tm, classes, tries=1, wait=1.0):
    """안정화 비전은 멈춘 뒤 몇 프레임 지나야 물체를 확정 → 비면 tries 번까지 다시 물어봄 (12-01 실물: 기울인 자세에서 0개)"""
    flat = []
    for k in range(max(1, int(tries))):
        flat = tm._call_detect('all:' + ','.join(classes))
        if len(flat) >= 6:
            break
        if k + 1 < tries:
            time.sleep(wait)
    cur = tm.posx()
    out = []
    for i in range(0, len(flat) - 5, 6):
        x, y, z, s, k, fill = flat[i:i + 6]
        b = np.asarray(transform_to_base([x, y, z], tm.T_g2c, cur), float)
        b[2] += tm.vision_dz()
        out.append({'cls': classes[int(k)], 'xyz': b, 'score': float(s)})
    return out


# ---------------------------------------------------------------------- 천천히·정확히 (12-01 형님)
def _ensure_scene_sub(tm):
    """비전 원본 장면(/assist/perception/scene_json, 프레임마다)을 모아 둔다 — 안정화가 확정을 못 하는 물체
    (휴지가 튀어나와 상자와 겹침 → 'ambiguous', 기울여 본 상자·눕힌 물통 → 깊이 퍼짐 초과) 도 여러 프레임 중앙값으로 쓰려고"""
    if hasattr(tm, '_raw_frames'):
        return
    import json as _j
    import threading
    from std_msgs.msg import String
    tm._raw_frames, tm._raw_lock = [], threading.Lock()

    def on(m):
        try:
            sc = _j.loads(m.data)
        except ValueError:
            return
        with tm._raw_lock:
            tm._raw_frames.append((time.monotonic(), sc.get('objects', []) or []))
            del tm._raw_frames[:-200]
    tm.create_subscription(String, '/assist/perception/scene_json', on, 10)


def collect_raw(tm, classes, since, min_frames, min_ratio=0.6, cluster_mm=40.0, posx=None):
    """since 이후 원본 프레임들에서 종류별로 카메라 좌표를 모아 3D 로 묶고, min_ratio 이상 프레임에 나온 것만 중앙값.
    → [{'cls', 'cam_mm', 'hits', 'frames', 'jitter_mm'}]"""
    with tm._raw_lock:
        frames = [objs for t, objs in tm._raw_frames if t >= since]
    if len(frames) < min_frames:
        return [], len(frames)
    groups = []
    for fi, objs in enumerate(frames):
        for o in objs:
            if o.get('class') not in classes or not o.get('valid', True) or not o.get('camera_xyz_m'):
                continue
            p = np.asarray(o['camera_xyz_m'][:3], float) * 1000.0
            if posx is not None and o.get('pts_cam_m') is not None:     # 12-01: 둥근 식기는 테두리 원 중심
                from assist_arm.common.geometry import get_robot_pose_matrix
                from assist_arm.common.rim_fit import refine_cam_mm
                p, _ = refine_cam_mm(o.get('class'), p, o['pts_cam_m'],
                                     get_robot_pose_matrix(*list(posx)[:6]) @ np.asarray(tm.T_g2c, float))
            for g in groups:
                if g['cls'] == o['class'] and np.linalg.norm(np.median(g['pts'], axis=0) - p) < cluster_mm:
                    if g['last'] != fi:
                        g['pts'].append(p)
                        g['last'] = fi
                    break
            else:
                groups.append({'cls': o['class'], 'pts': [p], 'last': fi})
    out = []
    for g in groups:
        if len(g['pts']) >= min_ratio * len(frames):
            P = np.asarray(g['pts'])
            m = np.median(P, axis=0)
            out.append({'cls': g['cls'], 'cam_mm': m, 'hits': len(P), 'frames': len(frames),
                        'jitter_mm': float(np.median(np.linalg.norm(P - m, axis=1)))})
    return out, len(frames)


def _attach_block_yaw(tm, since, posx, dets):
    """매직블록: 이 자세에서 받은 원본 프레임의 마스크 점으로 긴 축 방향(yaw) 을 재서 det['long_axis_deg'] 에"""
    if posx is None or not any(d.get('cls') == 'magic_block' for d in dets):
        return
    from assist_arm.common.geometry import get_robot_pose_matrix
    from assist_arm.common.rim_fit import block_yaw_deg
    T = get_robot_pose_matrix(*list(posx)[:6]) @ np.asarray(tm.T_g2c, float)
    with tm._raw_lock:
        frames = [objs for t, objs in tm._raw_frames if t >= since]
    for d in dets:
        if d.get('cls') != 'magic_block':
            continue
        angs = []
        for objs in frames[-8:]:
            for o in objs:
                if o.get('class') != 'magic_block' or not o.get('pts_cam_m'):
                    continue
                P = np.asarray(o['pts_cam_m'], float) * 1000.0
                Pb = (T[:3, :3] @ P.T).T + T[:3, 3]
                if np.linalg.norm(np.median(Pb[:, :2], 0) - np.asarray(d['xyz'][:2], float)) > 60.0:
                    continue
                a = block_yaw_deg(Pb)
                if a is not None:
                    angs.append(a)
        if angs:                                   # 0/180 경계를 넘는 각도 평균 (2배각)
            r = np.radians(2 * np.asarray(angs))
            d['long_axis_deg'] = float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) / 2 % 180.0)
            log(tm).info(f"[인식] 매직블록 긴 축 {d['long_axis_deg']:.0f}° (프레임 {len(angs)}개)")


def detect_view_slow(tm, classes, c):
    """한 자세에서 천천히: 멈춘 뒤 view_collect_sec 동안 원본 프레임을 모으고, 안정화 결과도 여러 번 받아
    둘을 합친다. 안정화로 확정된 건 그대로, 안정화가 못 한 종류는 원본 다수결·중앙값으로. 좌표는 이 자세 posx 로 변환."""
    _ensure_scene_sub(tm)
    t0 = time.monotonic()
    min_sec = float(c.get('view_collect_sec', 6.0))           # 적어도 이만큼은 멈춰서 봄
    max_sec = float(c.get('view_max_sec', 15.0))              # 결과가 안 맞아도 이만큼 지나면 다음 자세
    need_same = int(c.get('view_same_count', 3))              # 같은 결과(종류·좌표 15 mm 안)가 연속 이만큼이면 확정
    history, best = [], []

    def sig(ds):
        return sorted((d['cls'], round(float(d['xyz'][0]) / 15.0), round(float(d['xyz'][1]) / 15.0)) for d in ds)
    while True:
        try:
            got = detect_here(tm, classes)
        except Exception:  # noqa: BLE001
            got = []
        history.append(got)
        if len(got) >= len(best):
            best = got
        el = time.monotonic() - t0
        same = len(history) >= need_same and all(sig(h) == sig(history[-1]) for h in history[-need_same:])
        raw_seen = bool(collect_raw(tm, set(classes), t0, 1, float(c.get('view_min_ratio', 0.6)))[0])
        if el >= min_sec and same and (history[-1] or not raw_seen):   # 비어 있는 것도 원본까지 비면 확정 (빈 자세에서 15초 안 기다림)
            best = history[-1]
            log(tm).info(f'  {el:.0f}초: 같은 결과 {need_same}번 연속 → 확정')
            break
        if el >= max_sec:
            log(tm).warn(f'  {el:.0f}초: 결과가 계속 달라짐 → 가장 많이 본 결과로 ({len(best)}개)')
            break
        time.sleep(1.0)
    stable = best
    cur = tm.posx()
    raw, nfr = collect_raw(tm, set(classes), t0, int(c.get('view_min_frames', 8)),
                           float(c.get('view_min_ratio', 0.6)), posx=cur)
    out = [dict(d, src='stable') for d in stable]
    _attach_block_yaw(tm, t0, cur, out)
    for r in raw:
        b = np.asarray(transform_to_base(list(r['cam_mm']), tm.T_g2c, cur), float)
        b[2] += tm.vision_dz()
        if any(d['cls'] == r['cls'] and np.linalg.norm(d['xyz'][:2] - b[:2]) < 50.0 for d in out):
            continue                                      # 안정화로 이미 확정
        out.append({'cls': r['cls'], 'xyz': b, 'score': r['hits'] / max(r['frames'], 1), 'src': 'raw',
                    'jitter_mm': round(r['jitter_mm'], 1)})
    log(tm).info(f"  원본 {nfr}프레임 / 안정화 {len(stable)}개 / 원본 보충 {len(out) - len(stable)}개")
    return out


def go_view(tm, q, region=None):
    v = cfg(tm).get('joint_vel_dps')                  # 스캔은 천천히 (12-01 형님)
    for w in ((region or {}).get('_via') or []):      # 12-02: 노란 선반은 위 자세를 거쳐서
        tm.movej(w, float(v)) if v else tm.movej(w)
    tm.movej(q, float(v)) if v else tm.movej(q)
    tm._at_scan_view = True                       # 다음 직선 이동이 선반 위면 준비 자세(ready_j)를 먼저 거친다
    tm.at_observe = False
    time.sleep(float(tm.g('settle_sec')))


def save_view_image(tm, name):
    """자세마다 비전 디버그 화면 저장 (어디까지 보였는지 확인용) → scan.image_dir/<시각>_<자세>.jpg"""
    d = cfg(tm).get('image_dir', '~/data/integ_1130/logs/scan')
    if not d:
        return
    try:
        import os
        import cv2
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image
        if not hasattr(tm, '_scan_img'):
            tm._scan_img = {'msg': None}
            tm._scan_bridge = CvBridge()
            tm.create_subscription(Image, '/assist/perception/debug_image',
                                   lambda m: tm._scan_img.__setitem__('msg', m), 2)
        t0 = time.monotonic()
        tm._scan_img['msg'] = None
        while tm._scan_img['msg'] is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.05)
        m = tm._scan_img['msg']
        if m is None:
            return
        img = tm._scan_bridge.imgmsg_to_cv2(m, desired_encoding='bgr8')
        d = os.path.expanduser(d)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, time.strftime('%m%d_%H%M%S') + f'_{name}.jpg')
        cv2.imwrite(path, img)
        log(tm).info(f'스캔 화면 저장: {path}')
    except Exception as e:  # noqa: BLE001
        log(tm).warn(f'스캔 화면 저장 실패: {e}')


def merge(dets, merge_mm):
    groups = []
    for d in dets:
        for g in groups:
            if g['cls'] == d['cls'] and np.linalg.norm(g['xyz'][:2] - d['xyz'][:2]) < merge_mm:
                g['all'].append(d['xyz'])
                g['xyz'] = np.mean(g['all'], axis=0)
                g['views'].append(d['view'])
                break
        else:
            groups.append({'cls': d['cls'], 'xyz': np.asarray(d['xyz'], float), 'all': [d['xyz']], 'views': [d['view']]})
    return [{'cls': g['cls'], 'xyz': g['xyz'], 'views': g['views']} for g in groups]


def compare(objs, expected, tol_mm):
    """설정 배치(이름: [x, y]) 와 비교 → [{item, status: ok|moved|missing, dist}]"""
    rep = []
    for item, xy in (expected or {}).items():
        cands = [o for o in objs if o['cls'] == item]
        if not cands:
            rep.append({'item': item, 'status': 'missing', 'expected': xy})
            continue
        o = min(cands, key=lambda o: np.linalg.norm(o['xyz'][:2] - np.asarray(xy)))
        d = float(np.linalg.norm(o['xyz'][:2] - np.asarray(xy)))
        rep.append({'item': item, 'status': 'ok' if d <= tol_mm else 'moved', 'dist_mm': round(d, 1),
                    'expected': xy, 'found': np.round(o['xyz'], 1).tolist()})
    return rep


def scan_all(tm, args):
    c = cfg(tm)
    classes = list(c.get('classes', ['rice_bowl', 'soup_bowl', 'plate', 'cup', 'spoon', 'fork', 'bottle',
                                     'magic_block', 'tissue_box']))
    allv = []
    if args.get('reset', True) and getattr(tm, 'world', None) is not None:
        try:                                          # 이번 세션 기준으로 새로: 지난 기록(식탁·손)은 지우고 선반 재고는 그대로
            with tm.world._conn() as cc:
                n = cc.execute("DELETE FROM objects WHERE place IN ('table', 'held')").rowcount
                tm.world._event(cc, None, 'reset_table', None, note=f'scan_all 시작: {n}개 지움')
            log(tm).info(f'world DB: 지난 식탁 기록 {n}개 지움 (새 스캔 기준)')
        except Exception as e:  # noqa: BLE001
            log(tm).warn(f'world DB 초기화 실패: {e}')
    tm.say('주변을 천천히 한 바퀴 볼게요')
    prev_far = False
    for name, q, region in views(tm):
        if not region.get('_scan', True):
            continue
        far = abs(float(q[0])) > 90.0                 # 노란 선반처럼 몸을 크게 돌리는 자세
        if far != prev_far and c.get('unwind_between', True):
            tm.home()                                  # 몸통을 크게 돌리기 전·후 홈 경유 → 케이블 꼬임 방지
        prev_far = far
        go_view(tm, q, region)
        time.sleep(float(c.get('view_settle_sec', 1.0)))   # 비전 안정화(5프레임 중 4번) 여유
        save_view_image(tm, name)
        try:
            dets = detect_view_slow(tm, classes, c)
        except Exception as e:  # noqa: BLE001
            log(tm).warn(f'스캔 {name}: 인식 실패 {e}')
            continue
        keep = [dict(d, view=name, storage=bool(region.get('storage'))) for d in dets
                if in_region(d['xyz'], region, tm.table_z, d['cls'])]
        log(tm).info(f'스캔 {name}: {len(keep)}/{len(dets)}개 ' +
                     ', '.join(f"{d['cls']}{np.round(d['xyz'][:3], 0).tolist()}({d.get('src', '')})" for d in keep))
        if name in ((c.get('special_shelf', {}) or {}).get('view') or []):
            tm._shelf_cache = (time.monotonic(), [dict(d) for d in keep])   # 바로 뒤 작업은 이 결과를 씀 (같은 자세)
        keep = [d for d in keep if d['cls'] != 'tissue']   # 뽑힌 휴지는 노란 선반 기억에만 (식탁·DB 물체 아님)
        drop = [d for d in dets if not in_region(d['xyz'], region, tm.table_z, d['cls'])]
        if drop:
            log(tm).info(f'  구역 밖이라 버림: ' + ', '.join(f"{d['cls']}{np.round(d['xyz'][:3], 0).tolist()}" for d in drop))
        allv += keep
    objs = merge([d for d in allv if not d['storage']], float(c.get('merge_mm', 35.0)))
    for o in objs:                                    # 여러 자세에서 본 물체가 서로 다른 좌표면 경고 (좌표 확인용)
        pts = [d['xyz'][:2] for d in allv if d['cls'] == o['cls'] and d['view'] in o['views']]
        if len(pts) > 1:
            spread = float(np.max(np.linalg.norm(np.asarray(pts) - np.mean(pts, axis=0), axis=1)))
            o['spread_mm'] = round(spread, 1)
            if spread > 20.0:
                log(tm).warn(f"{o['cls']}: 자세마다 좌표 차이 {spread:.0f} mm ({', '.join(o['views'])})")
    stor = merge([d for d in allv if d['storage']], float(c.get('merge_mm', 35.0)))   # 오른쪽 선반: 재고는 현상 님 DB 가 기준
    sh = c.get('special_shelf', {}) or {}
    rep = compare(objs, sh.get('items'), float(c.get('layout_tol_mm', 60.0)))
    tm.scan_cache = {'t': time.monotonic(), 'objects': objs}
    tm._last_table_look = time.monotonic()            # 방금 식탁까지 다 봤으니 끝나고 바로 다시 안 봄
    from std_msgs.msg import String
    if not hasattr(tm, '_snap_pub'):
        tm._snap_pub = tm.create_publisher(String, '/table/snapshot', 10)
        tm._scan_pub = tm.create_publisher(String, '/assist/scan_report', 10)
    tm._snap_pub.publish(String(data=json.dumps({'objects': [
        {'cls': o['cls'], 'xyz': np.round(o['xyz'], 1).tolist()} for o in objs]})))
    tm._scan_pub.publish(String(data=json.dumps({'objects': [
        {'cls': o['cls'], 'xyz': np.round(o['xyz'], 1).tolist(), 'views': o['views']} for o in objs],
        'storage_seen': [{'cls': o['cls'], 'xyz': np.round(o['xyz'], 1).tolist()} for o in stor],
        'special_shelf': rep}, ensure_ascii=False)))
    save_scan(tm, objs)
    bad = [r for r in rep if r['status'] != 'ok']
    log(tm).info(f'스캔 끝: {len(objs)}개, 특수 선반 확인 ' + json.dumps(rep, ensure_ascii=False))
    if bad:
        tm.say('특수 선반 배치 확인: ' + ', '.join(f"{r['item']} {'없음' if r['status'] == 'missing' else '자리 다름'}"
                                           for r in bad))
    else:
        tm.say(f'{len(objs)}개 확인했어요')


# ---------------------------------------------------------------------- 특수 선반에서 찾기
def special_views(tm):
    """특수 선반 인식 자세들 [(관절, 구역)] — special_shelf.view 가 이름 하나 또는 목록"""
    want = (cfg(tm).get('special_shelf', {}) or {}).get('view', 'special_shelf')
    want = [want] if isinstance(want, str) else list(want)
    by = {name: (q, region) for name, q, region in views(tm)}
    return [by[n] for n in want if n in by]           # 설정에 적은 순서대로 (12-01: yellow_far 먼저)


def shelf_look(tm, max_age=None):
    """노란 선반을 한 번 보고 선반 물건 전부를 같이 기억 (12-01: 물 따르기가 컵·물통을 따로 보러 가서 각각 짧게 봄
    → 스캔(15 s, 8장)보다 적게 모여 못 찾음). max_age 안이면 다시 안 감. 물건을 옮기면 shelf_forget()."""
    if max_age is None:
        max_age = float(cfg(tm).get('shelf_memory_sec', 120.0))
    cache = getattr(tm, '_shelf_cache', None)
    if cache and getattr(tm, '_shelf_pinned', False):
        log(tm).info('[인식] 노란 선반: 지난 스캔 결과 씀 (다시 안 봄)')
        return cache[1]
    if cache and time.monotonic() - cache[0] < max_age:
        log(tm).info(f"[인식] 노란 선반: {time.monotonic() - cache[0]:.0f}초 전에 본 결과 씀")
        return cache[1]
    sh = cfg(tm).get('special_shelf', {}) or {}
    items = list((sh.get('items', {}) or {}).keys()) + list(sh.get('extra_classes', []) or [])
    out = []
    for q, region in special_views(tm):
        log(tm).info('[인식] 노란 선반 보러 감 (스캔과 같은 자세)')
        go_view(tm, q, region)
        time.sleep(float(cfg(tm).get('view_settle_sec', 2.0)))
        try:
            out += [d for d in detect_view_slow(tm, items, task_cfg(tm)) if in_region(d['xyz'], region, tm.table_z, d['cls'])]
        except Exception as e:  # noqa: BLE001
            log(tm).warn(f'[인식] 노란 선반 인식 실패: {e}')
    got = ', '.join(f"{d['cls']}{np.round(d['xyz'], 0).tolist()}({d.get('src')})" for d in out) or '없음'
    log(tm).info(f'[인식] 노란 선반 결과: {got}')
    tm._shelf_cache = (time.monotonic(), out)
    return out


SCAN_FILE = os.path.expanduser('~/data/integ_1130/logs/last_scan.json')


def _jsonable(d):
    return {k: (np.asarray(v, float).round(1).tolist() if isinstance(v, np.ndarray) else v)
            for k, v in d.items() if isinstance(v, (str, int, float, list, np.ndarray, bool)) or v is None}


def save_scan(tm, objs):
    """12-01 형님: 스캔 결과를 파일로 → 다음 실행을 scan:=false 로 켜면 다시 안 둘러보고 이걸 씀"""
    try:
        shelf = (getattr(tm, '_shelf_cache', None) or (0, []))[1]
        os.makedirs(os.path.dirname(SCAN_FILE), exist_ok=True)
        with open(SCAN_FILE, 'w') as f:
            json.dump({'time': time.strftime('%m-%d %H:%M:%S'), 'shelf': [_jsonable(d) for d in shelf],
                       'objects': [_jsonable(o) for o in objs]}, f, ensure_ascii=False, indent=1)
        log(tm).info(f'스캔 결과 저장: {SCAN_FILE} (다음엔 ./run_real.sh noscan 으로 다시 안 둘러봄)')
    except Exception as e:  # noqa: BLE001
        log(tm).warn(f'스캔 결과 저장 실패: {e}')


def load_scan(tm):
    """저장한 스캔 결과로 노란 선반 기억·식탁 목록을 채움 (기억은 물건을 옮기기 전까지 계속 씀)"""
    try:
        with open(SCAN_FILE) as f:
            d = json.load(f)
    except Exception as e:  # noqa: BLE001
        log(tm).warn(f'지난 스캔 결과 없음 ({e}) → 작업 때 직접 봄')
        return False
    shelf = [dict(x, xyz=np.asarray(x['xyz'], float)) for x in d.get('shelf', []) if x.get('xyz') is not None]
    objs = [dict(x, xyz=np.asarray(x['xyz'], float)) for x in d.get('objects', []) if x.get('xyz') is not None]
    tm._shelf_cache = (time.monotonic(), shelf)
    tm._shelf_pinned = True
    tm.scan_cache = {'t': time.monotonic(), 'objects': objs}
    tm._last_table_look = time.monotonic()
    log(tm).info(f"[인식] 지난 스캔({d.get('time')}) 결과 씀: 노란 선반 " +
                 ', '.join(f"{x['cls']}{np.round(x['xyz'], 0).tolist()}" for x in shelf) + f' / 식탁 {len(objs)}개')
    return True


def shelf_forget(tm):
    tm._shelf_cache = None
    tm._shelf_pinned = False


def special_view(tm):
    v = special_views(tm)
    return v[0] if v else (None, None)


def shelf_dz(tm, xy):
    """특수 선반 위(구역 안)면 식탁 대비 높이 (mm), 아니면 0.
    휴지처럼 높이를 비전 측정값(절대 z)으로 정하는 작업은 _no_shelf_dz 로 끔 (두 번 더하지 않게, 12-01)"""
    if getattr(tm, '_no_shelf_dz', False):
        return 0.0
    sh = cfg(tm).get('special_shelf', {}) or {}
    r = sh.get('area')
    if not r:
        return 0.0
    if r['x'][0] <= xy[0] <= r['x'][1] and r['y'][0] <= xy[1] <= r['y'][1]:
        return float(sh.get('surface_mm', 0.0))
    return 0.0


def wrap_detect(orig):
    def detect(tm, cls, fallback_xyz=None):
        sh = cfg(tm).get('special_shelf', {}) or {}
        names = set((sh.get('items') or {}).keys()) | set(sh.get('aliases', {}).get(cls, []))
        key = sh.get('aliases', {}).get(cls, cls) if isinstance(sh.get('aliases', {}).get(cls), str) else cls
        if key in names or cls in names:
            dets = [d for d in shelf_look(tm) if d['cls'] == key]
            if dets:
                d = max(dets, key=lambda d: (d.get('src') == 'stable', d.get('score', 0)))
                log(tm).info(f"[인식] '{cls}' 찾음 {np.round(d['xyz'], 0).tolist()} ({d.get('src')})")
                if not hasattr(tm, '_det_seen'):
                    tm._det_seen = {}
                tm._det_seen[key] = np.asarray(d['xyz'], float)   # 잡을 높이 계산용 (위에서 잰 z)
                if d.get('long_axis_deg') is not None:
                    tm._det_axis = dict(getattr(tm, '_det_axis', {}) or {}, **{key: float(d['long_axis_deg'])})
                return np.asarray(d['xyz'], float), 'vision'
            log(tm).warn(f"[인식] '{cls}' 노란 선반에서 못 찾음 → DB 좌표 확인")
            world = getattr(tm, 'world', None)        # 못 보면 world DB 의 마지막 위치 (스캔·이동 기록으로 갱신된 값)
            if world is not None:
                try:
                    rows = [r for r in world.objects_of(key) + (world.objects_of(cls) if cls != key else [])
                            if r['x_mm'] is not None]
                except Exception:  # noqa: BLE001
                    rows = []
                if rows:
                    r = max(rows, key=lambda r: r['updated_at'] or '')
                    log(tm).warn(f"[인식] '{cls}' world DB 마지막 위치 사용 id={r['id']} ({r['x_mm']:.0f}, {r['y_mm']:.0f})")
                    return np.array([r['x_mm'], r['y_mm'], r['z_mm'] or tm.table_z], float), 'db'
            cache = getattr(tm, 'scan_cache', None)
            if cache:
                hit = [o for o in cache['objects'] if o['cls'] in (cls, key)]
                if hit:
                    log(tm).warn(f"'{cls}' 마지막 스캔 위치 사용 {np.round(hit[0]['xyz'], 0).tolist()}")
                    return np.asarray(hit[0]['xyz'], float), 'scan'
        return orig(tm, cls, fallback_xyz)
    return detect


# ---------------------------------------------------------------------- 몸통 가로지르기 경유점
def via_points(cur, tgt, c):
    """베이스 기준 방향 차이가 cross_deg 넘으면 옆쪽(+y 또는 −y, 가까운 쪽 아닌 '지나가는 쪽') 호 위 경유점"""
    a0, a1 = math.atan2(cur[1], cur[0]), math.atan2(tgt[1], tgt[0])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    avoid = c.get('arc_avoid', '')
    if avoid in ('+y', '-y') and abs(math.degrees(da)) > float(c.get('cross_deg', 100.0)):
        side = math.pi / 2 if avoid == '+y' else -math.pi / 2
        # 지나가는 각도들 중에 피할 쪽(±90°)이 있으면 반대로 돈다 (12-01: 노란 선반은 −y 쪽으로 돌아서)
        rel = (side - a0) % (2 * math.pi) if da > 0 else (a0 - side) % (2 * math.pi)
        if rel < abs(da):
            da = da - math.copysign(2 * math.pi, da)
    if abs(math.degrees(da)) <= float(c.get('cross_deg', 100.0)):
        return []
    r = float(c.get('arc_radius_mm', 450.0))
    z = max(cur[2], tgt[2], float(c.get('arc_min_z_mm', 250.0)))
    n = max(1, int(math.ceil(abs(math.degrees(da)) / 60.0)) - 1)
    from scipy.spatial.transform import Rotation
    R0 = Rotation.from_euler('ZYZ', cur[3:6], degrees=True)
    pts = []
    for i in range(1, n + 1):
        f = i / (n + 1)
        a = a0 + da * f
        ori = (Rotation.from_euler('z', da * f) * R0).as_euler('ZYZ', degrees=True)   # 팔과 같이 돌림 (6축 감김 방지)
        pts.append([r * math.cos(a), r * math.sin(a), z, *ori])
    return pts


def tilt_toward(p, pitch_deg, tip_mm=72.0):
    """수직 하향 자세 p(TCP)를 손끝 점은 그대로 두고, 그리퍼를 물체 쪽(로봇 바깥 방향)으로 pitch 만큼 숙인 자세로.
    손끝 = TCP + tip_mm·(툴 z). 숙이면 TCP 가 로봇 쪽 위로 물러나서 먼 곳도 닿는다 (12-01 가상 M0609: 20~35° 면 노란 선반 끝까지)"""
    from scipy.spatial.transform import Rotation
    p = np.asarray(p, float)
    R0 = Rotation.from_euler('ZYZ', p[3:6], degrees=True)
    tip = p[:3] + tip_mm * R0.apply([0, 0, 1.0])
    a = math.atan2(tip[1], tip[0])
    out_dir = np.array([math.cos(a), math.sin(a), 0.0])     # 로봇 → 물체 (바깥)
    axis = np.cross([0, 0, 1.0], out_dir)                  # 이 축으로 돌리면 툴 z(아래)가 바깥쪽으로 기움
    R = Rotation.from_rotvec(-math.radians(pitch_deg) * axis / np.linalg.norm(axis)) * R0   # (−): 툴 z 가 바깥으로
    tcp = tip - tip_mm * R.apply([0, 0, 1.0])
    return [*tcp, *R.as_euler('ZYZ', degrees=True)]


def ik_ok(tm, p):
    """두산 컨트롤러 ikin/fkin 서비스로 자세가 닿는지 (실물·가상 컨트롤러 둘 다. 서비스 없으면 None = 모름).
    해 공간 0~7 중 하나라도 fkin 이 1 mm 안, |J5| ≥ 10, |J3| ≤ common.ik_max_j3_deg(133) 이면 닿음"""
    from dsr_msgs2.srv import Fkin, Ikin
    if not hasattr(tm, '_ik_cli'):
        pre = f"/{tm.g('robot_id')}/dsr_controller2/motion/"
        node = __import__('rclpy').create_node('assist_reach_check')
        tm._ik_cli = (node, node.create_client(Ikin, pre + 'ikin'), node.create_client(Fkin, pre + 'fkin'))
    node, ik, fk = tm._ik_cli
    if not ik.wait_for_service(timeout_sec=2.0):
        return None
    import rclpy as _r

    def call(c, req):
        f = c.call_async(req)
        _r.spin_until_future_complete(node, f, timeout_sec=1.5)
        return f.result()
    # 12-03 실물: J3 135.6° 자세를 컨트롤러가 'NOT REACHABLE' 로 거부 (123° 는 됨) → 한계를 설정값으로 (기본 133)
    j3max = float(((getattr(tm, 'sp', {}) or {}).get('common', {}) or {}).get('ik_max_j3_deg', 133.0))
    for k, sol in enumerate((2, 3, 0, 1, 4, 5, 6, 7)):
        r = call(ik, Ikin.Request(pos=[float(v) for v in p[:6]], sol_space=sol, ref=0))
        if r is None and k == 0:
            return None                                # 서비스가 대답을 안 함 → 모름 (원래 자세로 진행)
        if r is None or not r.success:
            continue
        q = np.asarray(r.conv_posj, float)
        f = call(fk, Fkin.Request(pos=q.tolist(), ref=0))
        if f is not None and np.linalg.norm(np.asarray(f.conv_posx[:3]) - np.asarray(p[:3], float)) < 1.0 \
                and abs(q[4]) >= 10.0 and abs(q[2]) <= j3max:
            return True
    return False


def reach_fix(tm, p):
    """수직 자세가 IK 로 안 닿으면 tilt_pitches 순서로 숙여서 닿는 첫 자세 (못 찾으면 원래 자세).
    12-01: 컨트롤러 ikin 서비스로 판단 → 실물·가상 컨트롤러 시뮬 둘 다 같은 동작"""
    if abs(abs(((float(p[4]) + 180) % 360) - 180) - 180) > 1.0 or not cfg(tm).get('tilt_when_unreachable', True):
        return p
    if getattr(tm, 'holding', None) in ('cup', 'bottle'):
        return p                                       # 물이 든 컵·물통을 들고는 절대 숙이지 않음 (쏟음)
    ok = ik_ok(tm, p)
    if ok is None or ok:
        return p
    tip = float((tm.layout or {}).get('tip_below_tcp_mm', 72.0))
    for pitch in cfg(tm).get('tilt_pitches', [20.0, 35.0, 65.0]):
        q = tilt_toward(p, float(pitch), tip)
        if ik_ok(tm, q):
            log(tm).warn(f'수직으로 안 닿음 → 그리퍼 {float(pitch):.0f}° 숙여서 ({np.round(p[:2], 0).tolist()})')
            return q
    return p


def push_out(tm, p):
    """로봇 베이스에서 min_radius_mm 안쪽 목표는 같은 방향으로 바깥으로 (몸에 붙는 경유점 방지). 도착 확인도 이 점으로"""
    rmin = float(cfg(tm).get('min_radius_mm', 300.0))
    r = float(np.hypot(p[0], p[1]))
    if 1e-6 < r < rmin:
        p = list(p)
        p[0], p[1] = p[0] * rmin / r, p[1] * rmin / r
        log(tm).warn(f'목표가 로봇 몸에 너무 가까움 (반경 {r:.0f} mm) → {rmin:.0f} mm 로 밀어냄')
    return p


def wrap_mv(orig):
    """special_skills.mv (이동 + 도착 확인) 에 선반 높이를 미리 더해서 넘김 → 도착 확인도 같은 목표로.
    수직으로 안 닿으면 숙인 자세로 바꿔서 (reach_fix)"""
    def mv(tm, p, vel, *a, **kw):
        dz = shelf_dz(tm, p)
        if dz:
            p = list(p)
            p[2] = float(p[2]) + dz
        p = push_out(tm, p)
        p = reach_fix(tm, p)
        side_mode_switch(tm, p)                        # 수직 ↔ 옆 잡기 전환은 관절 이동으로
        tm._skip_dz = True
        try:
            return orig(tm, p, vel, *a, **kw)
        finally:
            tm._skip_dz = False
    return mv


def _cup_cfg(tm, xy):
    """컵 옆 잡기 설정: 물통 옆 잡기와 같은 방식, 잡는 높이 = 위에서 잰 컵 높이의 절반, 벌림 = cup_open_width"""
    pc = dict(tm.sp.get('pour', {}) or {})
    seen = (getattr(tm, '_det_seen', {}) or {}).get('cup')
    h_cfg = float(pc.get('cup_rim_tip_z', 90.0))
    h = h_cfg
    if seen is not None and np.linalg.norm(np.asarray(xy[:2], float) - seen[:2]) < 40.0:
        hv = float(seen[2]) - (float(tm.table_z) + shelf_dz(tm, xy))
        h = hv if 30.0 <= hv <= 1.3 * h_cfg else h_cfg
    pc['grip_height_mm'] = round(0.5 * h, 1)
    pc['bottle_open_width'] = int(pc.get('cup_open_width', 900))
    return pc, h


def _radial(xy):
    v = np.asarray(xy[:2], float)
    return v / (np.linalg.norm(v) + 1e-9)          # 로봇 → 물체 (로봇 쪽에서 다가가 옆으로 잡음)


def cup_side_pick(tm, xy, vel):
    """물이 든 컵: 위에서 잡지 않고 옆에서 절반 높이를 잡아 세운 채로 들기 (12-01 형님)"""
    from assist_special import pour_geom as G
    from assist_special import special_skills as S
    c, h = _cup_cfg(tm, xy)
    log(tm).info(f"컵 높이 {h:.0f} mm → 옆에서 절반 {c['grip_height_mm']:.0f} mm 잡기")
    pre, grasp, lift = G.side_grasp_poses(np.asarray(xy[:2], float), c, tm.table_z, S.tip_off(tm), approach_dir=_radial(xy))
    up = float(c.get('carry_raise_mm', 80.0))
    tm.grip(False, width=int(c['bottle_open_width']))
    S.mv(tm, list(np.r_[np.asarray(pre[:3]) + [0, 0, up], pre[3:]]), vel)
    S.mv(tm, pre, vel * 0.5)
    S.mv(tm, grasp, float(c['tilt_vel_mms']))
    tm.grip(True)
    tm.holding = 'cup'
    S.mv(tm, lift, float(c['tilt_vel_mms']))
    S.mv(tm, list(np.r_[np.asarray(lift[:3]) + [0, 0, up], lift[3:]]), float(c['carry_vel_mms']))


def cup_side_place(tm, xy, vel):
    """든 컵을 세운 채로 xy 에 내려놓기: 위 → 놓는 높이 → 열기 → 로봇 쪽으로 빠지기 → 위"""
    from assist_special import pour_geom as G
    from assist_special import special_skills as S
    c, _ = _cup_cfg(tm, xy)
    seen = (getattr(tm, '_det_seen', {}) or {}).get('cup')
    pre, grasp, lift = G.side_grasp_poses(np.asarray(xy[:2], float), c, tm.table_z, S.tip_off(tm), approach_dir=_radial(xy))
    up = float(c.get('carry_raise_mm', 80.0))
    S.mv(tm, list(np.r_[np.asarray(lift[:3]) + [0, 0, up], lift[3:]]), float(c['carry_vel_mms']))
    S.mv(tm, lift, float(c['tilt_vel_mms']))
    S.mv(tm, list(np.r_[np.asarray(grasp[:3]) + [0, 0, 2.0], grasp[3:]]), float(c['tilt_vel_mms']) * 0.5)
    tm.grip(False, width=int(c['bottle_open_width']))
    tm.holding = None
    S.mv(tm, list(np.r_[np.asarray(pre[:3]) + [0, 0, 2.0], pre[3:]]), vel * 0.5)
    S.mv(tm, list(np.r_[np.asarray(pre[:3]) + [0, 0, up], pre[3:]]), vel)


def wrap_top_pick(orig):
    """물 따르기 중 컵을 '위에서' 집는 호출 → 옆에서 절반 높이 잡기로 바꿈"""
    def top_pick(tm, xy, grasp_tip_z, pre_lift, open_width, ori, vel, final_vel=None):
        if getattr(tm, '_cur_task', '') == 'pour_water' and (tm.sp.get('pour', {}) or {}).get('cup_side_grasp', True):
            return cup_side_pick(tm, xy, vel)
        return orig(tm, xy, grasp_tip_z, pre_lift, open_width, ori, vel, final_vel)
    return top_pick


def wrap_soft_place(orig):
    """물 따르기 중 든 컵을 놓는 호출 → 세운 채 옆 놓기"""
    def soft_place(tm, xy, place_tip_z, pre_lift, ori, vel, c, slow=True):
        if getattr(tm, '_cur_task', '') == 'pour_water' and tm.holding == 'cup' \
                and (tm.sp.get('pour', {}) or {}).get('cup_side_grasp', True):
            return cup_side_place(tm, xy, vel)
        return orig(tm, xy, place_tip_z, pre_lift, ori, vel, c, slow)
    return soft_place


# ---------------------------------------------------------------------- 옆 잡기 자세 (손목 뒤집기) — 12-01
def is_side(p):
    """옆으로 잡는 자세(툴이 수평에 가까움): ZYZ 둘째 각이 150° 미만"""
    b = abs(((float(p[4]) + 180) % 360) - 180)
    return b < 150.0


def ik_joint(tm, p, prefer=(3, 2, 1, 0, 4, 5, 6, 7)):
    """자세 p 의 관절해 (prefer 순서로 첫 번째 유효한 것). 1·4·6축은 지금 관절에서 가까운 ±360 쪽으로 맞춤"""
    from dsr_msgs2.srv import Fkin, Ikin
    ik_ok(tm, p)                                       # 클라이언트 준비
    node, ik, fk = tm._ik_cli
    import rclpy as _r

    def call(c, req):
        f = c.call_async(req)
        _r.spin_until_future_complete(node, f, timeout_sec=3.0)
        return f.result()
    try:
        cur = [float(v) for v in tm.dr.get_current_posj()] if getattr(tm, 'dr', None) is not None else None
    except Exception:  # noqa: BLE001
        cur = None
    for sol in prefer:
        r = call(ik, Ikin.Request(pos=[float(v) for v in p[:6]], sol_space=sol, ref=0))
        if r is None or not r.success:
            continue
        q = [float(v) for v in r.conv_posj]
        f = call(fk, Fkin.Request(pos=q, ref=0))
        if f is None or np.linalg.norm(np.asarray(f.conv_posx[:3]) - np.asarray(p[:3], float)) > 1.0:
            continue
        if abs(q[2]) > 150.0 or abs(q[4]) < 10.0 or abs(q[4]) > 135.0:
            continue
        if cur is not None:
            for j in (0, 3, 5):
                while q[j] - cur[j] > 180.0 and q[j] - 360.0 >= -360.0:
                    q[j] -= 360.0
                while cur[j] - q[j] > 180.0 and q[j] + 360.0 <= 360.0:
                    q[j] += 360.0
        return q, sol
    return None, None


def side_mode_switch(tm, p):
    """수직 하향 ↔ 옆 잡기 사이는 직선 이동으로 못 감(손목 뒤집힘) → 그 자세의 관절해로 관절 이동.
    물건을 든 채로는 바꾸지 않음 (기울어 쏟음)"""
    if getattr(tm, 'dr', None) is None:
        return
    side = is_side(p)
    if side == bool(getattr(tm, '_side_mode', False)):
        return
    if getattr(tm, 'holding', None):
        return
    q, sol = ik_joint(tm, p, (3, 2, 1, 0) if side else (2, 3, 0, 1))
    if q is None:
        log(tm).warn('옆 잡기 자세 관절해 없음 → 직선 이동 그대로')
        return
    log(tm).info(f"{'옆 잡기' if side else '수직'} 자세로 관절 이동 (해 공간 {sol}): {np.round(q, 1).tolist()}")
    tm.movej(q)
    tm._side_mode = side
