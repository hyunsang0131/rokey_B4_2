# 은상 cobot2_tableware_vision_v23/ros_debug/occlusion_merge.py 그대로 복사 (12-01, run_debug_ours.sh 의 occlusion_merge_enable 과 같이). 고치지 말 것
"""Conservative round-object fragment association; numpy/OpenCV only.
Never use inferred occluded pixels as measured depth or grasp candidates.
Input records: label, confidence, bbox, mask (full-image), external_id (optional).
"""
from collections import Counter
from itertools import combinations
import cv2
import numpy as np

ROUND = {'rice_bowl', 'soup_bowl', 'bowl', 'plate'}
OCCLUDERS = {'spoon', 'fork', 'chopsticks', 'cup', 'bottle', 'magic_block', 'tissue', 'tissue_box'}


def _median(depth, region, n=12):
    v = depth[region]
    v = v[np.isfinite(v) & (v > 0.12) & (v < 2.0)]
    if len(v) < n or len(v) < 0.25 * int(region.sum()):
        return None
    return float(np.median(v))


def _candidate(a, b, occs, depth, max_gap_px, depth_tol_m, front_margin_m):
    if a['label'] != b['label'] or a['label'] not in ROUND:
        return None
    if min(a['confidence'], b['confidence']) < 0.35:
        return None
    # Process a local crop, not a full-resolution image for every pair.
    h, w = depth.shape
    x0 = max(0, int(min(a['bbox'][0], b['bbox'][0]))-3)
    y0 = max(0, int(min(a['bbox'][1], b['bbox'][1]))-3)
    x1 = min(w, int(np.ceil(max(a['bbox'][2], b['bbox'][2])))+4)
    y1 = min(h, int(np.ceil(max(a['bbox'][3], b['bbox'][3])))+4)
    sl = np.s_[y0:y1, x0:x1]
    ma, mb = a['mask'][sl].astype(bool), b['mask'][sl].astype(bool)
    na, nb = int(ma.sum()), int(mb.sum())
    if min(na, nb) < 40 or min(na, nb) < 0.12*max(na, nb):
        return None
    if (ma & mb).sum() > 0.08*min(na, nb):
        return None  # duplicate/overlapping instances are a different problem
    da = cv2.distanceTransform((~ma).astype('uint8'), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~mb).astype('uint8'), cv2.DIST_L2, 5)
    gap = float(da[mb].min())
    if not 2 <= gap <= max_gap_px:
        return None
    union = ma | mb
    pts = cv2.findNonZero(union.astype('uint8'))
    hull = cv2.convexHull(pts)
    hull_mask = np.zeros_like(ma, dtype='uint8')
    cv2.fillConvexPoly(hull_mask, hull, 1)
    hull_mask = hull_mask.astype(bool)
    _, _, bw, bh = cv2.boundingRect(hull)
    area = cv2.contourArea(hull)
    peri = cv2.arcLength(hull, True)
    if min(bw, bh) < 1 or max(bw, bh)/min(bw, bh) > 1.65 or peri <= 0:
        return None
    if 4*np.pi*area/(peri*peri) < 0.73 or gap > 0.45*min(bw,bh):
        return None
    # Only the region between fragments is a possible bridge. Never fill the
    # entire convex hull (bowl rims/concavities may be real empty regions).
    corridor = hull_mask & ~union & (da <= 1.5*gap+3) & (db <= 1.5*gap+3)
    if corridor.sum() < 10:
        return None
    z = depth[sl]
    choices = []
    for occ in occs:
        om = occ['mask'][sl].astype(bool)
        hidden = hull_mask & ~union & om
        if (corridor & om).sum() < 0.60*corridor.sum():
            continue
        # Occluder must connect the two visible pieces, not merely be nearby.
        n, cc = cv2.connectedComponents((union | hidden).astype('uint8'), connectivity=8)
        if not (set(np.unique(cc[ma])) & set(np.unique(cc[mb])) - {0}):
            continue
        if (union | hidden).sum() < 0.72*hull_mask.sum():
            continue
        if hidden.sum() > 0.45*(union | hidden).sum():
            continue
        # Compare depth locally on both fragment edges. Unknown depth fails closed.
        near = cv2.dilate(om.astype('uint8'), np.ones((9,9),np.uint8)).astype(bool)
        za = _median(z, ma & ~om & near)
        zb = _median(z, mb & ~om & near)
        zo = _median(z, corridor & om)
        if None in (za, zb, zo) or abs(za-zb) > depth_tol_m:
            continue
        if zo > min(za,zb)-front_margin_m:
            continue
        # Observed support excludes the foreground mask even if YOLO overlaps it.
        visible = union & ~om
        if visible.sum() < 0.8*union.sum():
            continue
        hidden = (union | hidden) & om
        choices.append((visible, hidden))
    if len(choices) != 1:
        return None
    visible, hidden = choices[0]
    full = np.zeros_like(a['mask'], dtype=np.uint8)
    inferred = np.zeros_like(full)
    full[sl], inferred[sl] = visible, hidden
    x,y,ww,hh = cv2.boundingRect(full | inferred)
    return dict(label=a['label'], confidence=min(a['confidence'], b['confidence']),
                bbox=[x,y,x+ww,y+hh], mask=full, hidden=inferred,
                external_id=None, merged=True, uncertain=True,
                source_indices=[a['source_index'],b['source_index']])


def merge_fragments(records, depth_m, max_gap_px=60., depth_tol_m=0.025, front_margin_m=0.002):
    """Merge only mutually unique pairs. Returns (records, accepted_pair_count)."""
    occs = [r for r in records if r['label'] in OCCLUDERS and r['confidence'] >= 0.35]
    candidates = []
    for i,j in combinations(range(len(records)),2):
        m = _candidate(records[i], records[j], occs, depth_m, max_gap_px, depth_tol_m, front_margin_m)
        if m is not None:
            candidates.append((i,j,m))
    counts = Counter(k for i,j,_ in candidates for k in (i,j))
    accepted = [(i,j,m) for i,j,m in candidates if counts[i] == counts[j] == 1]
    replacement = {i:m for i,j,m in accepted}
    removed = {j for i,j,m in accepted}
    return [replacement.get(i,r) for i,r in enumerate(records) if i not in removed], len(accepted)


def draw_hidden(image, mask, color=(0,215,255)):
    """Sparse amber hatch: inferred occlusion, NOT measured mask."""
    ys,xs = np.nonzero(mask)
    keep = (xs+ys)%9 < 2
    image[ys[keep],xs[keep]] = color
