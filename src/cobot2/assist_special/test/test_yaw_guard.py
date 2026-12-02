import numpy as np

from assist_special import yaw_guard as G


def test_flip_when_far_and_keep_while_holding():
    cur = [400, 0, 400, 72.5, 180, 84.8]            # 도구 yaw −12.3 (인식 자세 뒤)
    tgt = [500, -100, 110, 0, 180, -170.0]          # yaw 170 → 지금과 182° 차이
    p, flip = G.choose(tgt, cur, holding=False, last_flip=False)
    assert flip and abs(G.wrap(G.tool_yaw(p) - G.tool_yaw(cur))) <= 90.0
    place = [350, -190, 110, 0, 180, -170.0]
    q, f2 = G.choose(place, p, holding=True, last_flip=flip)   # 들고 있으면 같은 flip
    assert f2 and abs(G.wrap(G.tool_yaw(q) - G.tool_yaw(place) - 180.0)) < 1e-6


def test_no_flip_when_close_or_not_vertical():
    cur = [400, 0, 400, 0, 180, 0]
    p, flip = G.choose([500, 0, 110, 0, 180, 30.0], cur, False, False)
    assert not flip and np.allclose(p, [500, 0, 110, 0, 180, 30.0])
    side = [500, 0, 200, 90, 120, 0]
    p, flip = G.choose(side, cur, False, False)
    assert not flip and np.allclose(p, side)
