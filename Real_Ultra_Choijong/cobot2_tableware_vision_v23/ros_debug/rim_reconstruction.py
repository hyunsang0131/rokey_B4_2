"""Round-object silhouette completion and click-map guarding (preview ONLY).
All masks provided by the detector and all measured IDs remain read-only.
"""
import cv2
import numpy as np
from amodal_preview import ROUND, COLORS, box, dilate

RESERVED = 65535
UTENSILS = {'spoon', 'fork', 'chopsticks'}


def components(mask):
    m = np.asarray(mask, dtype=np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    sizes = sorted((int(x) for x in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
    floor = max(25, int(.01 * m.sum()))
    return {'components': n-1, 'significant_components': sum(s >= floor for s in sizes),
            'component_pixels': sizes[:12], 'pixels': int(m.sum())}


def _median(depth, mask):
    z = depth[mask]; z = z[np.isfinite(z) & (z > .12) & (z < 2.)]
    return float(np.median(z)) if len(z) >= 20 else None


def _radial(points, e):
    (cx,cy),(a,b),angle = e
    q = points - [cx,cy]; t = np.deg2rad(angle)
    u = (q[:,0]*np.cos(t)+q[:,1]*np.sin(t))/(a/2)
    v = (-q[:,0]*np.sin(t)+q[:,1]*np.cos(t))/(b/2)
    return np.hypot(u,v), np.arctan2(v,u)


def complete_round(visible, occlusion, prior=None):
    """Fit an ellipse to supported outer arcs; fall back to supported convex hull.
    Missing pixels must predominantly be occluded or interior to the observed
    outer hull. Boundary-touching observations are allowed but never extrapolate
    outside the image. Returns (display mask, audit); never measurement pixels.
    """
    v = np.asarray(visible, bool); occ = np.asarray(occlusion, bool)
    audit = components(v); audit.update(method='VISIBLE', added_pixels=0, clipped=False)
    if audit['pixels'] < 100: return v.copy(), audit
    x,y,w,h = box(v)
    if min(w,h) < 14: return v.copy(), audit
    H,W = v.shape; pad = int(.55*max(w,h))+8
    x0,y0=max(0,x-pad),max(0,y-pad); x1,y1=min(W,x+w+pad),min(H,y+h+pad)
    sl=np.s_[y0:y1,x0:x1]; m=v[sl]; o=occ[sl]
    ch,cw=m.shape; count=int(m.sum())
    hull=cv2.convexHull(cv2.findNonZero(m.astype('uint8')))
    hm=np.zeros(m.shape,np.uint8); cv2.fillConvexPoly(hm,hull,1); hm=hm.astype(bool)
    contours,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    pts=np.concatenate([c.reshape(-1,2) for c in contours if len(c)>=5],axis=0) if any(len(c)>=5 for c in contours) else np.empty((0,2),int)
    hp=hull.reshape(-1,2)
    near=dilate(o,7)
    def clean(p):
        if not len(p): return p
        gx,gy=p[:,0]+x0,p[:,1]+y0
        good=(gx>3)&(gx<W-4)&(gy>3)&(gy<H-4)&~near[p[:,1],p[:,0]]
        return p[good]
    # Outer hull supplies broad angular coverage, external contours supply real arcs.
    outer=clean(hp); arc=clean(pts)
    # Keep arc points close to hull boundary, excluding internal split edges.
    if len(arc):
        er=cv2.erode(hm.astype('uint8'),np.ones((9,9),np.uint8)).astype(bool)
        arc=arc[~er[arc[:,1],arc[:,0]]]
    if len(arc)>500: arc=arc[np.linspace(0,len(arc)-1,500).astype(int)]
    evidence=arc if len(arc)>=12 else outer
    samples=[outer,arc,hp]
    rng=np.random.default_rng(17)
    if len(evidence)>=8:
        samples += [evidence[rng.choice(len(evidence),8,replace=False)] for _ in range(20)]
    candidates=[]
    for p in samples:
        if len(p)<5: continue
        try: e=cv2.fitEllipse(p.astype(np.float32))
        except cv2.error: continue
        (cx,cy),(a,b),ang=e
        if not np.isfinite([cx,cy,a,b,ang]).all() or min(a,b)<14 or max(a,b)>1.75*max(w,h) or max(a,b)/min(a,b)>2.2: continue
        if not (-.15*w<=cx<=cw+.15*w and -.15*h<=cy<=ch+.15*h): continue
        if len(evidence)<5: continue
        r,t=_radial(evidence,e); good=abs(r-1)<.13
        bins=len(np.unique(np.floor((t[good]+np.pi)/(2*np.pi)*12).astype(int)%12))
        if bins<5 or good.mean()<.65: continue
        candidates.append((float(good.mean())+.045*bins-float(np.mean(np.minimum(abs(r-1),.4))),e,bins))
    best=None
    def evaluate(f, method, score, bins):
        nonlocal best
        size=int(f.sum()); overlap=int((f&m).sum()); missing=f&~m; n=int(missing.sum())
        if size<1 or overlap<.94*count or count<.19*size or n<max(15,.012*count): return
        # A compact hull may close small gaps/holes; major newly filled areas
        # require an explicit occluder (e.g. upper bowl or spoon).
        unexplained=int((missing&~o).sum()); outside=int((missing&~o&~hm).sum())
        if unexplained>.20*size or outside>.075*size: return
        if n>.25*size and int((missing&o).sum())<.55*n: return
        quality=score+overlap/count+.30*int((missing&o).sum())/max(1,n)-.35*unexplained/size
        if best is None or quality>best[0]: best=(quality,f|m,method,bins,unexplained)
    for score,e,bins in sorted(candidates,key=lambda z:z[0],reverse=True)[:5]:
        f=np.zeros(m.shape,np.uint8); cv2.ellipse(f,e,1,-1)
        evaluate(f.astype(bool),'RIM_ELLIPSE',score,bins)
    # A previous validated template may fill a gap, but only if current support agrees.
    if prior is not None:
        evaluate(np.asarray(prior,bool)[sl], 'TEMPLATE', .95, 0)
    peri=cv2.arcLength(hull,True); area=cv2.contourArea(hull)
    if peri>0 and 4*np.pi*area/peri**2>.73 and max(w,h)/min(w,h)<2.0:
        evaluate(hm,'SUPPORTED_HULL',.70,0)
    if best is None: return v.copy(),audit
    _,f,method,bins,unexplained=best
    out=v.copy(); out[sl]=f
    audit.update(method=method,added_pixels=int((out&~v).sum()),arc_bins=bins,
                 unexplained_pixels=unexplained,
                 clipped=bool(out[0].any() or out[-1].any() or out[:,0].any() or out[:,-1].any()),
                 completed_components=components(out)['significant_components'])
    return out,audit


def reconstruct_items(items, depth, stationary=True):
    """Upgrade previous amodal items individually (no new instance deletion)."""
    out=[dict(o,visible=np.asarray(o['visible'],bool),full=np.asarray(o['full'],bool)) for o in items]
    audits=[]
    for i,item in enumerate(out):
        v=item['visible']; z=_median(depth,v); occ=np.zeros(depth.shape,bool)
        enclosing=np.zeros(v.shape,np.uint8)
        if v.any() and item['label'] in ROUND:
            cv2.fillConvexPoly(enclosing,cv2.convexHull(cv2.findNonZero(v.astype('uint8'))),1)
        enclosing=enclosing.astype(bool)
        for j,other in enumerate(out):
            if i==j or other['kind']=='HOLD': continue
            om=other['visible']; oz=_median(depth,om)
            # Utensils are potential occluders; for bowls require nearer depth.
            # A visible inner bowl may be geometrically contained even when
            # its median Z is farther than the outer rim. This is silhouette
            # evidence only, never proof of physical stack order.
            contained=(other['label'] in ROUND and int(om.sum())>=100 and
                       (om&enclosing).sum()>=.88*om.sum() and
                       om.sum()<.94*enclosing.sum())
            if other['label'] in UTENSILS or contained or (z is not None and oz is not None and oz<z-.004): occ|=om
        occ=dilate(occ,9)
        if stationary and item['label'] in ROUND and item['kind']!='HOLD':
            full,audit=complete_round(v,occ,item['full'])
            # If new fit rejects, keep already validated legacy template/ellipse,
            # but no legacy silhouette is accepted on a moving camera.
            if audit['method']=='VISIBLE' and item['kind'] in ('TEMPLATE','ELLIPSE','SHAPE'):
                full=item['full']|v; audit.update(method='LEGACY_'+item['kind'],added_pixels=int((full&~v).sum()))
            item['full']=full; item['kind']=audit['method']
        else:
            audit=components(v); audit.update(method=item['kind'],added_pixels=int((item['full']&~v).sum()))
        if not stationary:
            item['full']=v.copy(); item['kind']='VISIBLE'; audit.update(method='VISIBLE',added_pixels=0)
        audit.update(label=item['label'], completed_components=components(item['full'])['significant_components'])
        audits.append(audit)
    return out,audits


def render_and_guard(rgb, items, stable_ids, stable_objects, detection_masks, stationary=True):
    """Draw complete silhouettes; click map is a SUBSET of existing stable IDs.
    Full mask areas without matching current stable observed support are 65535.
    Never invent or transfer a measured ID. If group association is ambiguous,
    disable clicks for that item. The original stable map remains unchanged.
    """
    view=rgb.copy(); guarded=stable_ids.copy(); original=stable_ids
    # Preserve all old blocked pixels. Reserve any display footprint not already measured.
    union=np.zeros(original.shape,bool)
    for item in items: union|=item['full']
    guarded[(original!=0)|union]=RESERVED
    # Nested bowls: use outer silhouette size, NOT mask-median Z alone
    # (a raised outer rim may be closer than the inner bowl's bottom).
    # Actual visible support always takes precedence over inferred fill.
    def order_key(o):
        group=0 if o['kind']=='HOLD' else (1 if o['label'] in ROUND else (3 if o['label'] in UTENSILS else 2))
        return (group, -int(o['full'].sum()) if group==1 else -(o.get('z') if o.get('z') is not None else 3.))
    ordered=sorted(items,key=order_key)
    associations=[]
    for item in ordered:
        v=item['visible']; candidates=[]
        if stationary and item['kind']!='HOLD':
            for obj in stable_objects:
                if obj['class']!=item['label']: continue
                idx=int(obj['source_detection_id']); tid=int(obj['track_id'])
                if not 0<=idx<len(detection_masks) or not 0<=tid<65534: continue
                dm=np.asarray(detection_masks[idx],bool); inter=int((dm&v).sum())
                if inter>=max(20,.35*min(int(dm.sum()),int(v.sum()))): candidates.append((tid+1,dm))
        associations.append(candidates[0] if len(candidates)==1 else None)
    def paint(item, region, association):
        color=np.asarray(COLORS.get(item['label'],(200,200,200)))
        view[region]=(.65*rgb[region]+.35*color).astype('uint8')
        guarded[region]=RESERVED
        if association is not None:
            code,dm=association; allowed=region&item['visible']&dm&(original==code)
            guarded[allowed]=code
    for item,association in zip(ordered,associations):
        paint(item,item['full'],association)
    for item,association in zip(ordered,associations):
        paint(item,item['visible'],association)
    # Draw outer outlines last so nested objects keep distinct silhouettes.
    # Outlines are presentation only, never pixel ownership.
    slots=[]
    for item in ordered:
        m=item['full']; color=COLORS.get(item['label'],(200,200,200))
        cs,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view,cs,-1,color,1,cv2.LINE_AA)
        x,y,w,h=box(m); text=item['label']; text+= ' ~' if item['kind']!='VISIBLE' else ''
        (tw,th),bl=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.48,1)
        x=max(2,min(view.shape[1]-tw-3,x)); y=max(42,y-4)
        for _ in range(20):
            rect=(x,y-th-2,x+tw+3,y+bl+1)
            if not any(rect[0]<q[2] and rect[2]>q[0] and rect[1]<q[3] and rect[3]>q[1] for q in slots): break
            y+=th+bl+4
        if y+bl<view.shape[0]:
            slots.append(rect); cv2.rectangle(view,rect[:2],rect[2:],(25,25,25),-1); cv2.putText(view,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    cv2.rectangle(view,(0,0),(view.shape[1]-1,30),(25,25,25),-1)
    cv2.putText(view,'RIM V3 | full shape preview | ~ estimated | clicks: observed only',(7,21),cv2.FONT_HERSHEY_SIMPLEX,.52,(235,235,235),1,cv2.LINE_AA)
    # Hard invariant, independent of association mistakes.
    if not stationary:
        guarded[guarded!=0]=RESERVED
    bad=(guarded!=0)&(guarded!=RESERVED)&(guarded!=original)
    guarded[bad]=RESERVED
    return view,guarded
