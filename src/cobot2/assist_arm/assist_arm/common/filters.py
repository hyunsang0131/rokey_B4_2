"""손 추적 떨림 줄이기·제스처 판정 안정화 (2026-11-30, 지연/떨림 개선).

OneEuro       : One Euro filter (Casiez 2012). 느릴 때는 강하게 거르고(떨림↓) 빠를 때는 약하게(지연↓).
                배열 단위, NaN 관절은 건너뜀(이전 값 유지, 다시 보이면 그 값에서 시작).
LandmarkSmoother : 손 21점 정규화 좌표(pts) + 깊이 3D(cam, mm) 를 같이 거름. 손이 사라지면 reset.
                단위가 달라서 beta 따로: pts 는 화면 크기 1 기준, cam 은 mm.
LabelStabilizer : 프레임별 라벨 → 히스테리시스(들어갈 때 enter_conf, 유지 exit_conf) + 최근 N개 다수결.
                gesture_node 의 '연속 N 프레임 같아야 확정' 과 같이 씀 (한 프레임 튐에 확정이 끊기지 않게).
"""
import math
from collections import Counter, deque

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = float(min_cutoff), float(beta), float(d_cutoff)
        self.reset()

    def reset(self):
        self.x = self.dx = None
        self.t = None

    def __call__(self, t, x):
        x = np.asarray(x, np.float64)
        if self.x is None or self.x.shape != x.shape:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self.t
        if dt <= 1e-6:
            return self.x.copy()
        self.t = t
        ok = np.isfinite(x)
        fresh = ok & ~np.isfinite(self.x)          # 다시 보인 관절: 그 값에서 시작
        self.x[fresh], self.dx[fresh] = x[fresh], 0.0
        upd = ok & ~fresh
        if upd.any():
            dx = np.zeros_like(x)
            dx[upd] = (x[upd] - self.x[upd]) / dt
            a_d = _alpha(self.d_cutoff, dt)
            self.dx[upd] = a_d * dx[upd] + (1 - a_d) * self.dx[upd]
            cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
            tau = 1.0 / (2.0 * math.pi * cutoff)
            a = 1.0 / (1.0 + tau / dt)
            self.x[upd] = a[upd] * x[upd] + (1 - a[upd]) * self.x[upd]
        out = self.x.copy()
        out[~ok] = np.nan                           # 이번 프레임에 없는 관절은 없는 대로
        return out


class LandmarkSmoother:
    """pts (21,3 정규화) + cam (21,3 mm | None) 를 같이 거름. 반환 (pts, cam)."""

    def __init__(self, min_cutoff=1.0, beta=0.02, beta_pts=None, d_cutoff=1.0, max_gap_sec=0.3):
        # pts: 화면 폭 1 = 약 1 m (손 거리 50cm, D435 시야) → mm 기준 beta 를 1000 배
        self.f_pts = OneEuro(min_cutoff, beta * 1000.0 if beta_pts is None else beta_pts, d_cutoff)
        self.f_cam = OneEuro(min_cutoff, beta, d_cutoff)
        self.max_gap = max_gap_sec
        self.t = None

    def reset(self):
        self.f_pts.reset()
        self.f_cam.reset()
        self.t = None

    def __call__(self, t, pts, cam=None):
        if self.t is not None and t - self.t > self.max_gap:
            self.reset()                            # 손을 오래 놓쳤다 다시 찾으면 끌려오지 않게 새로 시작
        self.t = t
        p = self.f_pts(t, pts).astype(np.float32)
        c = None if cam is None else self.f_cam(t, cam).astype(np.float32)
        return p, c


class LabelStabilizer:
    """라벨 안정화. update(label, conf) → 안정된 라벨.
    - 다른 라벨로 바뀌려면 conf ≥ enter_conf (fast_labels 는 exit_conf 만 넘어도 바로 — 안전 '멈춰')
    - 지금 라벨은 conf ≥ exit_conf 면 유지 (히스테리시스). 다른 라벨이 애매하게(conf < enter) 나오면
      hold 프레임까지는 지금 라벨 유지, 그 뒤엔 idle
    - 위 결과를 최근 vote 개 다수결 (vote=1 이면 끔)"""

    def __init__(self, enter_conf=0.8, exit_conf=0.6, vote=3, hold=2, fast_labels=(), idle='idle'):
        self.enter, self.exit, self.idle = float(enter_conf), float(exit_conf), idle
        self.hold, self.fast = int(hold), set(fast_labels)
        self.win = deque(maxlen=max(1, int(vote)))
        self.reset()

    def reset(self):
        self.cur, self.miss = self.idle, 0
        self.win.clear()

    def update(self, label, conf):
        if label == self.cur:
            self.miss = 0
            if conf < self.exit:
                self.cur = self.idle
        elif conf >= (self.exit if label in self.fast else self.enter):
            self.cur, self.miss = label, 0
        else:
            self.miss += 1
            if self.miss > self.hold:
                self.cur, self.miss = self.idle, 0
        if self.cur in self.fast:
            self.win.clear()                     # 안전 라벨은 다수결로 늦추지 않음
            self.win.append(self.cur)
            return self.cur
        self.win.append(self.cur)
        lab, n = Counter(self.win).most_common(1)[0]
        return lab if n * 2 > len(self.win) else self.cur
