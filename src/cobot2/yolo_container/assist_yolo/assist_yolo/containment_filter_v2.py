"""Conservative same-class nested duplicate suppression (debug perception only).

Inputs are current visible YOLO masks, xyxy boxes and aligned depth in meters.
Never fills masks, changes labels or invents depth. Unknown geometry keeps both.
"""
from dataclasses import dataclass
import cv2
import numpy as np

BOWLS = {'rice_bowl', 'soup_bowl', 'bowl'}
UTENSILS = {'spoon', 'fork', 'chopsticks'}

@dataclass(frozen=True)
class ContainmentConfig:
    bbox_ios: float = .95
    mask_ios: float = .90
    max_area_ratio: float = .50
    min_parent_conf: float = .45
    min_parent_ellipse_iou: float = .82
    child_ellipse_iou: float = .88
    min_utensil_contact: float = .12
    depth_step_m: float = .008
    min_depth: float = .12
    max_depth: float = 2.0

    def __post_init__(self):
        for k in ('bbox_ios','mask_ios','max_area_ratio','min_parent_conf',
                  'min_parent_ellipse_iou','child_ellipse_iou','min_utensil_contact'):
            if not 0 < getattr(self,k) <= 1:
                raise ValueError(f'{k} must be in (0,1]')
        if self.max_area_ratio >= 1 or not 0 < self.depth_step_m or not 0 < self.min_depth < self.max_depth:
            raise ValueError('Invalid area or depth thresholds')


def bbox_ios(a, b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all(): return 0.
    area=lambda x: float(np.prod(np.maximum(x[2:]-x[:2],0)))
    den=min(area(a),area(b))
    inter=np.prod(np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0))
    return float(inter/den) if den>0 else 0.


def mask_ios(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    den=min(int(a.sum()),int(b.sum()))
    return float((a&b).sum()/den) if den else 0.


def _ellipse_iou(mask, hull=False):
    """Shape evidence only; fitting must not alter the measured mask."""
    m=mask.astype('uint8')
    contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours: return 0.
    contour=max(contours,key=cv2.contourArea)
    if hull:
        pts=cv2.findNonZero(m)
        if pts is None: return 0.
        contour=cv2.convexHull(pts)
        cv2.drawContours(m,[contour],-1,1,-1)
    if len(contour)<5: return 0.
    try: ellipse=cv2.fitEllipse(contour)
    except cv2.error: return 0.
    (x,y),(a,b),ang=ellipse
    if not np.isfinite([x,y,a,b,ang]).all() or min(a,b)<8 or max(a,b)/min(a,b)>3:
        return 0.
    fitted=np.zeros_like(m)
    cv2.ellipse(fitted,ellipse,1,-1)
    m=m.astype(bool); fitted=fitted.astype(bool)
    return float((m&fitted).sum()/max(1,(m|fitted).sum()))


def _dilate(m, n):
    return cv2.dilate(m.astype('uint8'),np.ones((n,n),np.uint8)).astype(bool)


def _erode(m,n):
    return cv2.erode(m.astype('uint8'),np.ones((n,n),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def _depth_evidence(parent, child, occ, depth, cfg):
    """Compare narrow bands inside/outside the child boundary by angular sector.

    Exclude cutlery and outer parent rim. Depth step or insufficient samples
    is a veto, not proof of a duplicate. All depths are measured, in meters.
    """
    interior=_erode(parent,7) & ~_dilate(occ,7)
    inner=child & ~_erode(child,7) & interior
    outer=_dilate(child,7) & ~child & interior
    valid=np.isfinite(depth)&(depth>=cfg.min_depth)&(depth<=cfg.max_depth)
    ys,xs=np.nonzero(child)
    yy,xx=np.ogrid[:child.shape[0],:child.shape[1]]
    ang=(np.arctan2(yy-ys.mean(),xx-xs.mean())+np.pi)/(2*np.pi)
    sectors=np.floor(ang*8).astype(int)%8
    diffs=[]
    for k in range(8):
        i=inner&(sectors==k); o=outer&(sectors==k)
        a=depth[i&valid]; b=depth[o&valid]
        if len(a)<12 or len(b)<12 or len(a)<.5*i.sum() or len(b)<.5*o.sum(): continue
        diffs.append(float(np.median(b)-np.median(a)))
    if len(diffs)<3: return 'insufficient_depth', diffs
    # Any consistent step across >=2 sectors, or a strong isolated step, vetoes.
    if (sum(d>=cfg.depth_step_m for d in diffs)>=2 or
        sum(d<=-cfg.depth_step_m for d in diffs)>=2 or
        max(map(abs,diffs))>=2*cfg.depth_step_m):
        return 'independent_depth_edge', diffs
    # Require most sampled sectors to be locally continuous, not merely no veto.
    if sum(abs(d)<cfg.depth_step_m for d in diffs)<.75*len(diffs):
        return 'uncertain_depth', diffs
    return 'continuous_depth', diffs


def filter_contained_duplicates(records, depth, cfg=ContainmentConfig()):
    """Return (kept records, audit list). Original records/masks untouched.

    Only removes smaller same-class bowl fragments with strong containment,
    round parent, non-round child, nearby crossing cutlery and continuous depth.
    Preserves distinct classes and all uncertain candidates.
    """
    depth=np.asarray(depth)
    if depth.ndim!=2: raise ValueError('depth must be aligned HxW meters')
    masks=[np.asarray(r['mask'],bool) for r in records]
    if any(m.shape!=depth.shape for m in masks): raise ValueError('mask/depth mismatch')
    areas=[int(m.sum()) for m in masks]
    occ=np.zeros(depth.shape,bool)
    for r,m in zip(records,masks):
        if r['label'] in UTENSILS: occ |= m
    order=sorted(range(len(records)),key=lambda i:(-areas[i],-float(records[i]['confidence']),i))
    removed=set(); audit=[]
    for i in order:
        if i in removed or records[i]['label'] not in BOWLS or areas[i]<200: continue
        parent=records[i]
        if float(parent['confidence'])<cfg.min_parent_conf: continue
        x,y,w,h=cv2.boundingRect(masks[i].astype('uint8'))
        if min(w,h)<20 or x==0 or y==0 or x+w==depth.shape[1] or y+h==depth.shape[0]: continue
        sl=np.s_[max(0,y-8):y+h+8,max(0,x-8):x+w+8]
        p=masks[i][sl]; oc=occ[sl]; dep=depth[sl]
        parent_shape=None
        for j in order:
            if j==i or j in removed or records[j]['label']!=parent['label'] or areas[j]<80: continue
            ratio=areas[j]/areas[i]
            if ratio>=1: continue
            bi=bbox_ios(parent['bbox'],records[j]['bbox'])
            if bi<.65: continue
            c=masks[j][sl]
            mi=float((p&c).sum()/areas[j])
            entry=dict(parent_source_index=int(parent.get('source_index',i)),
                       child_source_index=int(records[j].get('source_index',j)),
                       label=parent['label'],bbox_ios=round(bi,4),mask_ios=round(mi,4),
                       area_ratio=round(ratio,4),removed=False)
            def finish(reason):
                entry['reason']=reason; audit.append(entry)
            if ratio>cfg.max_area_ratio:
                finish('area_ratio_gate'); continue
            if bi<cfg.bbox_ios:
                finish('bbox_ios_gate'); continue
            if mi<cfg.mask_ios:
                finish('mask_ios_gate'); continue
            if parent_shape is None: parent_shape=_ellipse_iou(p,hull=True)
            entry['parent_ellipse_iou']=round(parent_shape,4)
            if parent_shape<cfg.min_parent_ellipse_iou:
                finish('parent_shape_uncertain'); continue
            child_shape=_ellipse_iou(c)
            entry['child_ellipse_iou']=round(child_shape,4)
            if child_shape>=cfg.child_ellipse_iou:
                finish('independent_round_shape'); continue
            # Child boundary must follow a utensil within the parent's silhouette.
            hull=cv2.convexHull(cv2.findNonZero(p.astype('uint8')))
            filled=np.zeros(p.shape,np.uint8); cv2.drawContours(filled,[hull],-1,1,-1)
            inside=oc&filled.astype(bool)
            edge=c&~_erode(c,3)
            contact=float((edge&_dilate(inside,7)).sum()/max(1,edge.sum()))
            entry['utensil_contact']=round(contact,4)
            if inside.sum()<20 or contact<cfg.min_utensil_contact:
                finish('no_cutlery_boundary_evidence'); continue
            reason,diffs=_depth_evidence(p,c,oc,dep,cfg)
            entry['depth_sector_steps_mm']=[round(v*1000,2) for v in diffs]
            if reason!='continuous_depth':
                finish(reason); continue
            # Do not remove a stronger competing candidate without more evidence.
            if float(records[j]['confidence'])>float(parent['confidence'])+.10:
                finish('child_confidence_conflict'); continue
            removed.add(j); entry['removed']=True; finish('contained_cutlery_fragment')
    return [r for i,r in enumerate(records) if i not in removed],audit
