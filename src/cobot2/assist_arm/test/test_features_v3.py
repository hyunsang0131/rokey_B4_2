"""v2.3 G1~G3: 특징 v3 (RealSense 깊이 3D) — v2 는 그대로, v3 는 깊이·z 속도를 씀."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from assist_arm.common.features import (FEATURE_VERSION_RS, SEQ_FEATURE_DIM, STATIC_DIM, SeqFeaturizer,  # noqa: E402
                                        cam_points, static_feature)


def _hand(seed=0):
    rng = np.random.default_rng(seed)
    world = rng.normal(0, 0.03, (21, 3)).astype(np.float32)
    world[0] = 0
    world[9] = [0.0, -0.08, 0.0]
    world[5], world[17] = [0.03, -0.07, 0.0], [-0.03, -0.06, 0.0]
    pts = np.c_[0.5 + world[:, 0] * 2, 0.5 + world[:, 1] * 2, world[:, 2]].astype(np.float32)
    cam = (world * 1000 + [0, 0, 400]).astype(np.float32)
    return pts, world, cam


def test_v2_unchanged_without_cam():
    pts, world, cam = _hand()
    a = static_feature(pts, 'Right', world)
    assert np.allclose(a, static_feature(pts, 'Right', world, None, FEATURE_VERSION_RS))
    assert a.shape == (STATIC_DIM,)


def test_cam_fill_and_fallback():
    _, world, cam = _hand()
    c = cam.copy()
    c[[4, 8, 12]] = np.nan
    f = cam_points(c, world)
    assert np.allclose(f, cam, atol=1e-3)
    c[:15] = np.nan
    assert cam_points(c, world) is None          # 유효 관절 부족 → v2 대체


def test_v3_sees_depth_motion():
    pts, world, cam = _hand()
    f2, f3 = SeqFeaturizer(2), SeqFeaturizer(FEATURE_VERSION_RS)
    for i in range(3):                           # 화면상 그대로, 카메라 쪽으로만 다가옴 (손등 밀기)
        c = cam - [0, 0, 30.0 * i]
        o2 = f2.step(pts, 'Right', world, 0.1 * i, c)
        o3 = f3.step(pts, 'Right', world, 0.1 * i, c)
    assert o3.shape == (SEQ_FEATURE_DIM,)
    assert o2[STATIC_DIM + 3] < 1e-6             # v2 는 깊이 움직임을 못 봄
    assert o3[STATIC_DIM + 3] > 1.0              # v3 는 봄


def test_dataset_auto_v3(tmp_path):
    from gesture_dataset import auto_version, frame_dataset, load_samples, sequence_dataset
    pts, world, cam = _hand()
    T = 30
    os.makedirs(tmp_path / 'stop')
    np.savez_compressed(tmp_path / 'stop' / 'a.npz', hand=np.stack([pts] * T), hand_world=np.stack([world] * T),
                        hand_cam=np.stack([cam] * T), hand_valid=np.ones(T, bool),
                        handedness=np.array(['Right'] * T), fps=15.0, label='stop', person='p', source='realsense')
    s = load_samples(str(tmp_path))
    assert auto_version(s) == FEATURE_VERSION_RS
    X, y, _, _ = frame_dataset(s, augment=1)
    assert X.shape[1] == STATIC_DIM and np.isfinite(X).all()
    Xs, _, _, _ = sequence_dataset(s, augment=1)
    assert Xs.shape[1:] == (30, SEQ_FEATURE_DIM) and np.isfinite(Xs).all()
