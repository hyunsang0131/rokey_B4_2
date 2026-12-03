"""손 인식 파이프라인 단계별 지연 측정 (카메라 없이, 녹화 클립으로).

  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/latency_bench.py [--n 20] [--res 1280x720,848x480,640x480]

측정 (프레임당 ms, 중앙값 / p90)
  1) cvtColor + resize (카메라 해상도별)
  2) MediaPipe HandLandmarker (VIDEO 모드, 손 2개) — 해상도별. 1280x720 과의 관절 위치 차이(px, 1280 기준)도
  3) 특징 v3 + 정지 모델(MLP) + 움직임 모델(TCN x5 ONNX)  — 녹화 npz 의 손 3D 로
  4) 관절 21개 깊이 중앙값 (가짜 깊이 영상, rs_hand.joints_cam 과 같은 계산)
  5) 떨림: 멈춘 동작(point2/point3/poke/stop/meal_done) 녹화의 검지 끝 프레임간 이동 (mm), 원본 vs One Euro
결과는 화면 + ~/data/assist_arm/bench/latency_bench_<시각>.json
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # assist_arm 패키지 (설치 안 해도)

from assist_arm.common.features import FEATURE_VERSION_RS, SeqFeaturizer, static_feature  # noqa: E402
from assist_arm.common.filters import LandmarkSmoother  # noqa: E402
from assist_arm.common.geometry import median_depth  # noqa: E402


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
STILL = ['point2', 'point3', 'poke', 'stop', 'meal_done']


def stats(xs):
    a = np.asarray(xs, float)
    return {'median': round(float(np.median(a)), 2), 'p90': round(float(np.percentile(a, 90)), 2),
            'mean': round(float(a.mean()), 2), 'n': int(a.size)}


def clip_frames(path, max_frames=40):
    cap = cv2.VideoCapture(path)
    out = []
    while len(out) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def bench_mediapipe(clips, resolutions, num_hands):
    from assist_arm.common.mp_loader import HandTracker
    res_out, ref_pts = {}, {}
    for res in resolutions:
        w, h = map(int, res.split('x'))
        conv, mp_t, diffs, found = [], [], [], 0
        total = 0
        for ci, frames in enumerate(clips):
            tr = HandTracker(max_hands=num_hands, task_model_path=os.path.join(MODELS, 'hand_landmarker.task'))
            for fi, f in enumerate(frames):
                t0 = time.perf_counter()
                img = f if (f.shape[1], f.shape[0]) == (w, h) else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                t1 = time.perf_counter()
                hands = tr.process_all(rgb)
                t2 = time.perf_counter()
                time.sleep(max(0.0, 1 / 15 - (t2 - t0)))       # 15fps 처럼 (VIDEO 모드 추적 간격 맞춤)
                conv.append((t1 - t0) * 1e3)
                mp_t.append((t2 - t1) * 1e3)
                total += 1
                if hands:
                    found += 1
                    p = hands[0]['pts'][:, :2] * [1280, 720]
                    key = (ci, fi)
                    if res == resolutions[0]:
                        ref_pts[key] = p
                    elif key in ref_pts:
                        diffs.append(float(np.linalg.norm(p - ref_pts[key], axis=1).mean()))
            tr.close()
        res_out[res] = {'convert_ms': stats(conv), 'mediapipe_ms': stats(mp_t),
                        'hand_found_ratio': round(found / max(1, total), 3)}
        if diffs:
            res_out[res]['landmark_diff_px_vs_first'] = stats(diffs)
        print(f'  {res}: convert {stats(conv)["median"]} ms, mediapipe {stats(mp_t)["median"]} ms '
              f'(p90 {stats(mp_t)["p90"]}), 손 찾음 {found}/{total}'
              + (f', 관절 차이 {stats(diffs)["median"]} px' if diffs else ''))
    return res_out


def load_npz(labels, per_label):
    out = []
    for lab in labels:
        for f in sorted(glob.glob(os.path.join(DATA, 'gestures', lab, '*.npz')))[:per_label]:
            d = np.load(f, allow_pickle=True)
            if 'hand_cam' in d.files:
                out.append((lab, d))
    return out


def bench_models(samples):
    import joblib
    import onnxruntime as ort
    static = joblib.load(os.path.join(MODELS, 'gesture_static_rs.joblib'))
    sess = ort.InferenceSession(os.path.join(MODELS, 'gesture_seq_rs.onnx'), sess_options=_so(),
                                         providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    T = inp.shape[1] if isinstance(inp.shape[1], int) else 30
    feat_t, st_t, seq_t = [], [], []
    for _, d in samples:
        fz = SeqFeaturizer(FEATURE_VERSION_RS)
        buf = []
        for i in range(len(d['hand'])):
            if not d['hand_valid'][i]:
                continue
            pts, world, cam = d['hand'][i], d['hand_world'][i], d['hand_cam'][i]
            hd = str(d['handedness'][i]) or 'Right'
            t0 = time.perf_counter()
            sf = static_feature(pts, hd, world, cam, FEATURE_VERSION_RS)
            buf.append(fz.step(pts, hd, world, i / 15, cam))
            t1 = time.perf_counter()
            static.predict_proba(sf.reshape(1, -1))
            t2 = time.perf_counter()
            feat_t.append((t1 - t0) * 1e3)
            st_t.append((t2 - t1) * 1e3)
            if len(buf) >= T:
                x = np.stack(buf[-T:])[None].astype(np.float32)
                t3 = time.perf_counter()
                sess.run(None, {inp.name: x})
                seq_t.append((time.perf_counter() - t3) * 1e3)
    r = {'feature_ms': stats(feat_t), 'static_mlp_ms': stats(st_t), 'seq_tcn5_ms': stats(seq_t) if seq_t else None}
    print(f'  특징 {r["feature_ms"]["median"]} ms, 정지 MLP {r["static_mlp_ms"]["median"]} ms, '
          f'움직임 TCN x5 {r["seq_tcn5_ms"]["median"] if seq_t else "-"} ms')
    return r


def bench_depth(w=1280, h=720, n=200):
    depth = (np.random.rand(h, w) * 600 + 300).astype(np.uint16)
    uv = np.random.rand(21, 2) * [w, h]
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        for u, v in uv:
            median_depth(depth, int(u), int(v), 3)
        ts.append((time.perf_counter() - t0) * 1e3)
    r = stats(ts)
    print(f'  관절 21개 깊이 중앙값 {r["median"]} ms')
    return r


def bench_jitter(samples, min_cutoff, beta):
    """멈춘 동작: 검지 끝(8)·손바닥 중심 카메라 3D 의 프레임간 이동 (mm). 원본 vs One Euro"""
    raw, filt, lag = [], [], []
    for lab, d in samples:
        if lab not in STILL:
            continue
        sm = LandmarkSmoother(min_cutoff=min_cutoff, beta=beta)
        prev_r = prev_f = None
        for i in range(len(d['hand'])):
            if not d['hand_valid'][i]:
                sm.reset()
                prev_r = prev_f = None
                continue
            cam = d['hand_cam'][i].astype(np.float64)
            pts = d['hand'][i].astype(np.float64)
            _, fcam = sm(i / 15.0, pts, cam)
            r, f = cam[8], fcam[8]
            if np.all(np.isfinite(r)) and prev_r is not None and np.all(np.isfinite(prev_r)):
                raw.append(float(np.linalg.norm(r - prev_r)))
            if np.all(np.isfinite(f)) and prev_f is not None and np.all(np.isfinite(prev_f)):
                filt.append(float(np.linalg.norm(f - prev_f)))
                if np.all(np.isfinite(r)):
                    lag.append(float(np.linalg.norm(f - r)))
            prev_r, prev_f = r, f
    out = {'raw_step_mm': stats(raw), 'filtered_step_mm': stats(filt), 'filtered_minus_raw_mm': stats(lag)}
    print(f'  검지 끝 프레임간 떨림: 원본 {out["raw_step_mm"]["median"]} mm (p90 {out["raw_step_mm"]["p90"]}) → '
          f'One Euro {out["filtered_step_mm"]["median"]} mm (p90 {out["filtered_step_mm"]["p90"]})')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12, help='MediaPipe 측정에 쓸 클립 수')
    ap.add_argument('--res', default='1280x720,848x480,640x480')
    ap.add_argument('--hands', type=int, default=2)
    ap.add_argument('--per_label', type=int, default=30)
    ap.add_argument('--min_cutoff', type=float, default=1.0)
    ap.add_argument('--beta', type=float, default=0.02)
    ap.add_argument('--skip_mp', action='store_true')
    a = ap.parse_args()
    cv2.setNumThreads(1)
    report = {'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    if not a.skip_mp:
        paths = []
        for lab in STILL + ['clear', 'drink', 'v_sign', 'idle']:
            paths += sorted(glob.glob(os.path.join(DATA, 'clips', lab, '*.mp4')))[:max(1, a.n // 9)]
        clips = [clip_frames(p) for p in paths[:a.n]]
        print(f'[1] MediaPipe ({len(clips)}개 클립, 손 {a.hands}개)')
        report['mediapipe'] = bench_mediapipe(clips, a.res.split(','), a.hands)
    samples = load_npz(STILL + ['clear', 'drink', 'v_sign', 'idle'], a.per_label)
    print(f'[2] 특징 + 모델 ({len(samples)}개 녹화)')
    report['models'] = bench_models(samples)
    print('[3] 깊이')
    report['depth21'] = bench_depth()
    print(f'[4] 떨림 (One Euro min_cutoff={a.min_cutoff}, beta={a.beta})')
    report['jitter'] = bench_jitter(samples, a.min_cutoff, a.beta)
    os.makedirs(os.path.join(DATA, 'bench'), exist_ok=True)
    out = os.path.join(DATA, 'bench', time.strftime('latency_bench_%Y%m%d_%H%M%S.json'))
    with open(out, 'w') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f'저장: {out}')


if __name__ == '__main__':
    main()
