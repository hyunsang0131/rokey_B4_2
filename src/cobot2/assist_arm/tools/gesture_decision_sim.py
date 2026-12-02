"""제스처 '확정' 판단을 녹화 데이터로 재현 — 예전 설정 vs 새 설정 (카메라 없이 정확도·확정 지연 비교).

  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/gesture_decision_sim.py [--per_label 40] [--fps 15]

녹화 npz(손 21점 + 깊이 3D)를 섞어 이어 붙여 '연속 영상'처럼 흘리고, gesture_node 와 같은 2갈래 판단
(움직임 TCN 이 wipe 확신 → 그것, 아니면 정지 MLP) + 확정 규칙을 돌린다.
  old : min_confidence 0.6, 연속 8프레임(정지)/15프레임(움직임) — 예전 gesture_node
  new : 히스테리시스(0.8/0.6) + 다수결 3 + 시간 확정(0.45s/0.9s) + 움직임 모델 15fps
  new+smooth : new + 손 관절 One Euro (smooth_landmarks)
--fps 30 : 프레임을 두 배로 늘려(사이값) 30fps 카메라처럼 — new 는 seq_hz 15 로 움직임 모델 입력을 맞춤
지표: 동작별 맞게 확정된 비율, 확정까지 시간(구간 시작부터), 틀린 확정 수(idle 에서 나온 것 포함).
주의: 모델이 이 녹화로 학습돼서 절대 정확도는 높게 나옴 — 설정끼리 '비교'용.
"""
import argparse
import glob
import json
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from assist_arm.common.features import (FEATURE_VERSION_RS, GESTURE_ALIASES, MOTION_LABELS, TRAIN_DROP,  # noqa: E402
                                        TRAIN_LABEL_MAP, SeqFeaturizer, static_feature)
from assist_arm.common.filters import LabelStabilizer, LandmarkSmoother  # noqa: E402


def _so():
    import onnxruntime as ort
    so = ort.SessionOptions()
    n = int(os.environ.get('ORT_THREADS', '2'))
    if n > 0:
        so.intra_op_num_threads, so.inter_op_num_threads = n, 1
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(limits=1)
        except Exception:  # noqa: BLE001
            pass
    return so


DATA = os.path.expanduser('~/data/assist_arm')
MODELS = os.path.join(DATA, 'models')
SYS_MOTION = ['wipe', 'drink']          # gesture_node motion_labels (시스템 라벨)


def sys_label(rec):
    r = TRAIN_LABEL_MAP.get(rec, rec)
    return GESTURE_ALIASES.get(r, r)


class Models:
    def __init__(self):
        import joblib
        import onnxruntime as ort
        self.static = joblib.load(os.path.join(MODELS, 'gesture_static_rs.joblib'))
        self.st_labels = [str(c) for c in self.static.classes_]
        self.sess = ort.InferenceSession(os.path.join(MODELS, 'gesture_seq_rs.onnx'), sess_options=_so(),
                                         providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        with open(os.path.join(MODELS, 'gesture_seq_rs_labels.json')) as f:
            self.seq_labels = json.load(f)['labels']
        self.T = 30

    def static_pred(self, feat):
        pr = self.static.predict_proba(feat.reshape(1, -1))[0]
        i = int(pr.argmax())
        return self.st_labels[i], float(pr[i])

    def seq_pred(self, buf):
        pr = np.asarray(self.sess.run(None, {self.inp: np.stack(buf)[None].astype(np.float32)})[0]).reshape(-1)
        if pr.min() < 0 or abs(pr.sum() - 1) > 1e-3:
            e = np.exp(pr - pr.max())
            pr = e / e.sum()
        i = int(pr.argmax())
        return self.seq_labels[i], float(pr[i])


def build_stream(per_label, seed, fps, noise_mm=0.0, drop=0.0):
    rng = np.random.default_rng(seed)
    segs = []
    for d in sorted(glob.glob(os.path.join(DATA, 'gestures', '*'))):
        rec = os.path.basename(d)
        if rec in TRAIN_DROP:
            continue
        files = sorted(glob.glob(os.path.join(d, '*.npz')))
        rng.shuffle(files)
        for f in files[:per_label]:
            z = np.load(f, allow_pickle=True)
            if 'hand_cam' not in z.files:
                continue
            segs.append((sys_label(rec), z))
    rng.shuffle(segs)
    frames, spans, t = [], [], 0.0
    dt = 1.0 / fps
    rep = max(1, int(round(fps / 15.0)))
    for lab, z in segs:
        t0 = t
        n = len(z['hand'])
        for i in range(n):
            for k in range(rep):                    # 30fps 흉내: 다음 프레임과의 사이값
                j = min(i + 1, n - 1)
                a = k / rep
                ok = bool(z['hand_valid'][i])
                mix = lambda x: x[i] if (a == 0 or not z['hand_valid'][j]) else (1 - a) * x[i] + a * x[j]  # noqa: E731
                frames.append({'t': t, 'valid': ok, 'pts': mix(z['hand']), 'world': mix(z['hand_world']),
                               'cam': mix(z['hand_cam']), 'hd': str(z['handedness'][i]) or 'Right'})
                t += dt
        spans.append((lab, t0, t))
    if noise_mm > 0 or drop > 0:            # 실제 카메라처럼: 관절 흔들림 (mm, 화면 좌표는 손 거리 50cm 가정) + 손 놓침
        for fr in frames:
            if fr['valid'] and rng.random() < drop:
                fr['valid'] = False
            n = rng.normal(0, noise_mm, (21, 3))
            fr['cam'] = fr['cam'] + n
            fr['pts'] = fr['pts'] + n / 1000.0 * [1.0, 1.0, 0.0]
            fr['world'] = fr['world'] + rng.normal(0, noise_mm / 1000.0, (21, 3))
    return frames, spans


def run(frames, models, cfg):
    fz = SeqFeaturizer(FEATURE_VERSION_RS)
    buf = deque(maxlen=models.T)
    hist = deque(maxlen=15)
    thist = deque(maxlen=400)
    stab = LabelStabilizer(0.8, 0.6, 3, 2, ['stop'])
    sm = LandmarkSmoother(1.0, 0.02)
    last_push, seq_cache = -1e9, None
    events, prev_conf = [], None
    for fr in frames:
        now = fr['t']
        pts = world = cam = None
        if fr['valid']:
            pts, world, cam = fr['pts'].astype(np.float32), fr['world'].astype(np.float32), fr['cam'].astype(np.float32)
            if cfg.get('smooth'):
                ps, cs = sm(now, pts, cam)
                pts, cam = ps, np.where(np.isfinite(cam), cs, np.nan).astype(np.float32)
        else:
            sm.reset()
        if not cfg['seq_hz'] or now - last_push >= 0.8 / cfg['seq_hz']:
            last_push = now
            buf.append(fz.step(pts, fr['hd'], world, now, cam))
            seq_cache = models.seq_pred(buf) if len(buf) == models.T else None
        if pts is None:
            lab_m, conf, src = 'idle', 1.0, 'none'
        else:
            if seq_cache and seq_cache[0] in MOTION_LABELS and seq_cache[1] >= 0.7:
                lab_m, conf, src = GESTURE_ALIASES.get(seq_cache[0], seq_cache[0]), seq_cache[1], 'seq'
            else:
                l, conf = models.static_pred(static_feature(pts, fr['hd'], world, cam, FEATURE_VERSION_RS))
                lab_m, src = GESTURE_ALIASES.get(l, l), 'sk'
        if cfg['stabilize']:
            lab = stab.update(lab_m, conf)
        else:
            lab = lab_m if conf >= 0.6 else 'idle'
        motion = lab in SYS_MOTION
        if cfg['time']:
            thist.append((now, lab))
            need = 0.9 if (motion or src == 'seq') else cfg.get('static_s', 0.45)
            first, tn = None, now
            for ti, li in reversed(thist):
                if li != lab or tn - ti > 0.3:
                    break
                first, tn = ti, ti
            confd = lab != 'idle' and first is not None and now - first >= need - 1e-3
        else:
            hist.append(lab)
            need = 15 if motion else (15 if src == 'seq' else 8)
            rec = list(hist)[-need:]
            confd = len(rec) == need and len(set(rec)) == 1 and lab != 'idle'
        cur = lab if confd else None
        if cur and cur != prev_conf:
            events.append((now, cur))
        prev_conf = cur
    return events


def score(events, spans):
    per = {}
    wrong = []
    ei = 0
    for lab, t0, t1 in spans:
        evs = []
        while ei < len(events) and events[ei][0] < t1:
            if events[ei][0] >= t0:
                evs.append(events[ei])
            ei += 1
        r = per.setdefault(lab, {'n': 0, 'hit': 0, 'lat': [], 'wrong': 0})
        r['n'] += 1
        good = [t for t, l in evs if l == lab]
        if lab != 'idle' and good:
            r['hit'] += 1
            r['lat'].append(good[0] - t0)
        bad = [(t, l) for t, l in evs if l != lab]
        r['wrong'] += len(bad)
        wrong += [(lab, l) for _, l in bad]
    out = {}
    for lab, r in sorted(per.items()):
        out[lab] = {'n': r['n'], 'hit_rate': round(r['hit'] / r['n'], 3) if lab != 'idle' else None,
                    'latency_s_med': round(float(np.median(r['lat'])), 2) if r['lat'] else None,
                    'wrong_events': r['wrong']}
    return out, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_label', type=int, default=40)
    ap.add_argument('--fps', type=float, default=14.4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--noise_mm', type=float, default=0.0, help='관절마다 가우스 흔들림 (mm)')
    ap.add_argument('--drop', type=float, default=0.0, help='손 놓치는 프레임 비율')
    ap.add_argument('--cfgs', default='old,new,new+smooth')
    a = ap.parse_args()
    models = Models()
    frames, spans = build_stream(a.per_label, a.seed, a.fps, a.noise_mm, a.drop)
    print(f'연속 영상 {len(spans)}개 구간, {len(frames)} 프레임 ({frames[-1]["t"]:.0f}초, {a.fps}fps)')
    cfgs = {'old': {'stabilize': False, 'time': False, 'seq_hz': 0},
            'new': {'stabilize': True, 'time': True, 'seq_hz': 15},
            'new+smooth': {'stabilize': True, 'time': True, 'seq_hz': 15, 'smooth': True},
            'new_fast': {'stabilize': True, 'time': True, 'seq_hz': 15, 'static_s': 0.35},
            'new_fast+smooth': {'stabilize': True, 'time': True, 'seq_hz': 15, 'static_s': 0.35, 'smooth': True}}
    cfgs = {k: cfgs[k] for k in a.cfgs.split(',')}
    report = {}
    for name, cfg in cfgs.items():
        ev = run(frames, models, cfg)
        per, wrong = score(ev, spans)
        hits = [v['hit_rate'] for k, v in per.items() if v['hit_rate'] is not None]
        lats = [v['latency_s_med'] for v in per.values() if v['latency_s_med'] is not None]
        tot_wrong = sum(v['wrong_events'] for v in per.values())
        report[name] = {'per_label': per, 'mean_hit': round(float(np.mean(hits)), 3),
                        'mean_latency_s': round(float(np.mean(lats)), 2), 'wrong_events': tot_wrong,
                        'wrong_pairs': wrong[:40]}
        print(f'\n[{name}] 평균 확정률 {report[name]["mean_hit"]}, 평균 확정 시간 {report[name]["mean_latency_s"]}s, '
              f'틀린 확정 {tot_wrong}')
        for k, v in per.items():
            print(f'   {k:10s} n={v["n"]:3d} 확정률={v["hit_rate"]} 시간={v["latency_s_med"]} 틀림={v["wrong_events"]}')
    os.makedirs(os.path.join(DATA, 'bench'), exist_ok=True)
    out = os.path.join(DATA, 'bench', f'decision_sim_{int(a.fps)}fps_n{a.noise_mm:g}_d{a.drop:g}.json')
    with open(out, 'w') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f'\n저장: {out}')


if __name__ == '__main__':
    main()
