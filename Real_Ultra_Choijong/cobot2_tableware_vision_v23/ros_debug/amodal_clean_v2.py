"""Presentation only. Never use full masks or preview suppression for XYZ."""
import cv2
import numpy as np
from amodal_preview import AmodalPreview, COLORS, ROUND, box
from containment_filter_v2 import _ellipse_iou, _depth_evidence, ContainmentConfig, _dilate, _erode, BOWLS, UTENSILS


def silhouette(mask):
    """Complete a nearly round observed outline. Limit extrapolation."""
    mask=np.asarray(mask,bool)
    pts=cv2.findNonZero(mask.astype('uint8'))
    if pts is None or mask.sum()<100: return None
    hull=cv2.convexHull(pts)
    if len(hull)<5: return None
    try: e=cv2.fitEllipse(hull)
    except cv2.error: return None
    (x,y),(a,b),ang=e
    if not np.isfinite([x,y,a,b,ang]).all() or min(a,b)<18 or max(a,b)/min(a,b)>1.8: return None
    h=np.zeros(mask.shape,np.uint8); cv2.drawContours(h,[hull],-1,1,-1); h=h.astype(bool)
    f=np.zeros(mask.shape,np.uint8); cv2.ellipse(f,e,1,-1); f=f.astype(bool)
    if (h&f).sum()/max(1,(h|f).sum())<.86: return None
    if (mask&f).sum()<.96*mask.sum() or f.sum()>1.55*mask.sum(): return None
    # Do not infer beyond an image boundary.
    if f[0].any() or f[-1].any() or f[:,0].any() or f[:,-1].any(): return None
    return f|mask


def clean_preview(items, depth, cfg=ContainmentConfig()):
    """Retain original measurements elsewhere; suppress only visually implausible fragments."""
    items=[dict(o) for o in items]; oc=np.zeros(depth.shape,bool)
    for o in items:
        if o['label'] in UTENSILS: oc |= o['visible']
    for o in items:
        if o['label'] not in ROUND or o['kind']=='HOLD': continue
        f=silhouette(o['full'])
        if f is not None and f.sum()>1.015*o['full'].sum():
            o['full']=f; o['kind']='SHAPE'
    order=sorted(range(len(items)),key=lambda i:int(items[i]['full'].sum()),reverse=True)
    removed=set(); audit=[]
    for i in order:
        p=items[i]; pm=p['full']; pa=int(pm.sum())
        if i in removed or p['label'] not in BOWLS or p['kind']=='HOLD' or pa<200: continue
        if _ellipse_iou(pm,hull=True)<.82: continue
        for j in order:
            c=items[j]; cm=c['visible']; ca=int(cm.sum())
            if i==j or j in removed or p['label']!=c['label'] or ca<60 or ca/pa>.65: continue
            if (pm&cm).sum()/ca<.88: continue
            if _ellipse_iou(cm)>=.86: continue  # separately round bowl
            if c['confidence'] is None or p['confidence'] is None or c['confidence']>p['confidence']+.10: continue
            contact=((cm&~_erode(cm,3))&_dilate(oc&pm,11)).sum()/max(1,(cm&~_erode(cm,3)).sum())
            if contact<.06: continue
            reason,steps=_depth_evidence(pm,cm,oc,depth,cfg)
            if reason=='independent_depth_edge': continue
            # Missing/ambiguous depth may permit a visual-only guess, never measurement suppression.
            removed.add(j); audit.append(dict(label=c['label'],reason=reason,preview_only=True,area_ratio=round(ca/pa,3)))
    return [o for i,o in enumerate(items) if i not in removed],audit


def render_clean(rgb, items, stationary, removed=0, measured_removed=0):
    view=rgb.copy()
    # Outer bowls first, inner bowls second, utensils last. Uniform fill for full silhouette.
    ordered=sorted(items,key=lambda o:(o['label'] not in ROUND,-int(o['full'].sum())))
    for o in ordered:
        m=o['full']; color=np.asarray(COLORS.get(o['label'],(200,200,200)))
        view[m]=(.65*rgb[m]+.35*color).astype('uint8')
        contours,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view,contours,-1,tuple(int(x) for x in color),1,cv2.LINE_AA)
    for o in ordered:
        x,y,w,h=box(o['full']); color=COLORS.get(o['label'],(200,200,200))
        cv2.putText(view,o['label'],(max(0,x),max(48,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    cv2.rectangle(view,(0,0),(view.shape[1]-1,31),(25,25,25),-1)
    cv2.putText(view,f'CLEAN V2 PREVIEW ONLY | visual dup: {removed} | measured dup: {measured_removed}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,230,230),1,cv2.LINE_AA)
    return view
