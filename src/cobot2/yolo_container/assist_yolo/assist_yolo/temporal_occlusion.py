# 은상 cobot2_tableware_vision_v23/ros_debug/temporal_occlusion.py 복사 (12-01). 바꾼 곳: temporal_filter 가져오는 줄만
"""Conservative geometry tracking and DISPLAY-ONLY short occlusion hold.
No ROS, no robot commands. All inferred pixels must remain non-clickable.
"""
from dataclasses import dataclass
from itertools import combinations
import zlib
import cv2
import numpy as np
try:                                   # assist_yolo 패키지 안 (12-01 이식)
    from .temporal_filter import TemporalInstanceFilter, _center, _bbox_iou
except ImportError:                    # 은상 원본처럼 같은 폴더에서 바로 실행
    from temporal_filter import TemporalInstanceFilter, _center, _bbox_iou

ROUND = {'rice_bowl', 'soup_bowl', 'bowl', 'plate'}
UTENSIL = {'spoon', 'fork', 'chopsticks'}
RESERVED = 65535


def class_color(label):
    palette = {'rice_bowl': (0,230,255), 'soup_bowl': (255,110,40),
               'plate': (220,80,220), 'spoon': (60,230,70), 'fork': (40,160,255),
               'cup': (220,200,40), 'bottle': (120,80,255),
               'magic_block': (255,180,100), 'tissue': (210,210,210),
               'tissue_box': (70,100,255)}
    if label in palette:
        return palette[label]
    hue = zlib.crc32(str(label).encode()) % 180
    return tuple(map(int, cv2.cvtColor(np.uint8([[[hue,190,230]]]), cv2.COLOR_HSV2BGR)[0,0]))


def _median(depth, mask):
    values = depth[mask]
    values = values[np.isfinite(values) & (values > .12) & (values < 2.)]
    if len(values) < max(15, int(mask.sum()*.25)):
        return None
    return float(np.median(values))


def separate_overlaps(records, depth, min_gap=.005, overlap_ratio=.55):
    """Exclude unresolved shared pixels from measurement. For known distinct
    classes with local depth support, assign only depth-confirmed foreground
    pixels to the front mask. Never assign hidden depth to the back object.
    Returns exclusive masks, ambiguous indices, depth-supported indices, shared mask.
    """
    masks = [np.asarray(r['mask'], dtype=bool) for r in records]
    count = np.zeros(depth.shape, np.uint32)
    for m in masks:
        count += m
    shared = count > 1
    visible = [m & ~shared for m in masks]
    ambiguous, supported = set(), set()
    for i,j in combinations(range(len(masks)),2):
        a,b = masks[i],masks[j]
        inter = a & b
        small = min(int(a.sum()),int(b.sum()))
        if not small or inter.sum()/small < overlap_ratio:
            continue
        la,lb = records[i]['label'],records[j]['label']
        allowed = la != lb and ((la in ROUND and lb in ROUND) or
                    (la in ROUND and lb in UTENSIL) or (lb in ROUND and la in UTENSIL))
        # Compare visible regions close to contact, excluding third instances.
        near = cv2.dilate(inter.astype(np.uint8), np.ones((15,15),np.uint8)).astype(bool)
        za = _median(depth, visible[i] & near)
        zb = _median(depth, visible[j] & near)
        zo = _median(depth, inter & (count == 2))
        good = (allowed and min(visible[i].sum(),visible[j].sum()) >= 20 and
                None not in (za,zb,zo) and abs(za-zb) >= min_gap and
                abs(zo-min(za,zb)) <= .015 and zo <= max(za,zb)-min_gap)
        # A utensil or an inner bowl may be almost entirely contained in the
        # larger detection. Its exclusive support can then be empty. Use the
        # contained silhouette plus the local surrounding depth as evidence.
        front = None
        far = None
        if good:
            front, far = (i,zb) if za<zb else (j,za)
        elif allowed and zo is not None:
            for inner, outer, z_outer in ((i,j,zb),(j,i,za)):
                if (inter.sum() >= .90*masks[inner].sum() and
                        masks[outer].sum() >= 1.2*masks[inner].sum() and
                        z_outer is not None and zo <= z_outer-min_gap):
                    front,far=inner,z_outer
                    break
        if front is not None:
            region = inter & (count==2)
            valid = region & np.isfinite(depth) & (depth>.12) & (depth<2.)
            # A foreground estimate must explain most of the actual overlap,
            # not just a few lucky depth pixels. Ambiguous pixels stay excluded.
            assign = valid & (np.abs(depth-zo)<=.015) & (depth<=far-min_gap)
            if assign.sum() >= max(15,.65*region.sum()):
                visible[front] |= assign
                good=True
            else:
                good=False
        if good:
            supported.update((i,j))
        else:
            ambiguous.update((i,j))
    return [m.astype(np.uint8) for m in visible], ambiguous, supported-ambiguous, shared


class OcclusionTemporalFilter(TemporalInstanceFilter):
    """Keep old filter available, but do not swap tracks across class labels.
    Reject current invalid depths and ambiguous overlap, even with good history.
    """
    def _match_score(self, track, det):
        if track.last['class'] != det['class']:
            return None
        if track.last.get('valid') and det.get('valid'):
            a,b = track.last.get('camera_xyz_m'),det.get('camera_xyz_m')
            if a is not None and b is not None and abs(a[2]-b[2]) > .035:
                return None
        if track.missed and _bbox_iou(track.last['bbox_xyxy'],det['bbox_xyxy']) < .15:
            return None
        return super()._match_score(track,det)

    def _stabilize(self, tr, ambiguous):
        d = tr.last
        if d.get('overlap_ambiguous'):
            return None, 'ambiguous_overlap_depth'
        if (not d.get('valid') or d.get('camera_xyz_m') is None or
                d.get('valid_ratio',0) < self.min_depth_ratio or
                d.get('depth_spread_m',float('inf')) > self.max_depth_spread_m):
            return None,'current_depth_invalid'
        xyz = np.asarray(d['camera_xyz_m'],dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            return None,'current_depth_invalid'
        return super()._stabilize(tr,ambiguous)

    def update(self, detections, masks, stamp_ns, stationary=True):
        filtered=[]
        for obj in detections:
            d=dict(obj)
            if d.get('overlap_ambiguous'):
                d['valid']=False
            filtered.append(d)
        return super().update(filtered,masks,stamp_ns,stationary)


@dataclass
class _Snapshot:
    label: str
    box: list
    mask: np.ndarray
    depth: np.ndarray
    stamp: int


class DisplayHold:
    """Only stores previously confirmed visible masks, not output coordinates.
    Rechecks current depth, rejects moved/replaced objects, expires by time.
    Never returns XYZ, never adds a stable object.
    """
    def __init__(self, hold_sec=.45):
        self.hold_ns=int(max(0.,min(1.,float(hold_sec)))*1e9)
        self.cache={}
        self.last_stamp=None

    def update(self, stable, candidates, detections, masks, depth, stamp, stationary):
        stamp=int(stamp)
        if not stationary or (self.last_stamp is not None and
                (stamp<=self.last_stamp or stamp-self.last_stamp>1_000_000_000)):
            self.cache.clear()
        self.last_stamp=stamp
        if not stationary or not self.hold_ns:
            self.cache.clear()
            return []
        active=set()
        for obj in stable:
            tid=int(obj['track_id']); idx=int(obj['source_detection_id'])
            active.add(tid)
            if obj.get('overlap_ambiguous') or obj.get('occlusion_merged') or (obj.get('uncertain') and not obj.get('overlap_depth_supported')):
                self.cache.pop(tid,None)
                continue
            m=np.asarray(masks[idx],dtype=bool).copy()
            self.cache[tid]=_Snapshot(obj['class'],list(obj['bbox_xyxy']),m,depth[m].copy(),stamp)
        by_track={int(c['track_id']):c for c in candidates}
        holds=[]
        for tid,s in list(self.cache.items()):
            if tid in active: continue
            if stamp-s.stamp>self.hold_ns or s.mask.shape!=depth.shape:
                del self.cache[tid]; continue
            c=by_track.get(tid)
            if c is not None:
                d=detections[int(c['source_detection_id'])]
                if (c['status'] in ('object_or_camera_moving','xyz_unstable','xyz_outliers') or
                    np.linalg.norm(_center(s.box)-_center(d['bbox_xyxy']))>15):
                    del self.cache[tid]; continue
            # A different current track with same label overlapping the old
            # location makes the hold ambiguous: do not show a duplicate.
            if any(other!=tid and detections[int(c2['source_detection_id'])]['class']==s.label and
                   _bbox_iou(s.box,detections[int(c2['source_detection_id'])]['bbox_xyxy'])>.20
                   for other,c2 in by_track.items()):
                del self.cache[tid]; continue
            old=s.depth; new=depth[s.mask]
            valid=np.isfinite(old)&np.isfinite(new)&(old>.12)&(new>.12)&(old<2)&(new<2)
            if valid.sum()<max(20,.40*len(old)):
                del self.cache[tid]; continue
            dz=new[valid]-old[valid]
            # Need remaining surface support and no substantial newly exposed
            # background. A closer occluder may explain part of the old mask.
            if np.mean(np.abs(dz)<=.012)<.30 or np.mean(dz>.020)>.20:
                del self.cache[tid]; continue
            holds.append((tid,s.label,s.mask))
        return holds


def draw_preview(image, ids, mask, label, color=(0,180,255)):
    """Outline only; do not overwrite measured IDs. Reserve non-measured pixels."""
    region=np.asarray(mask,dtype=bool)&(ids==0)
    if not region.any(): return
    ids[region]=RESERVED
    contours,_=cv2.findContours(region.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image,contours,-1,color,1)
    x,y,w,h=cv2.boundingRect(region.astype(np.uint8))
    cv2.putText(image,label,(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
