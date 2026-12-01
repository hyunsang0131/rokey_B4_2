"""Amodal round-object visualization. Never returns measurement masks or XYZ.
Camera must be stationary for cached silhouettes. Current YOLO masks are read-only.
"""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np

ROUND = {'rice_bowl','soup_bowl','bowl','plate'}
COLORS = {'rice_bowl':(0,220,255),'soup_bowl':(255,130,60),'plate':(210,90,220),
          'spoon':(60,220,80),'fork':(40,150,255),'cup':(220,200,40),
          'bottle':(120,80,255),'magic_block':(255,180,100),'tissue':(220,220,220),
          'tissue_box':(70,100,255)}

def median(depth, m):
    v=depth[m]; v=v[np.isfinite(v)&(v>.12)&(v<2.)]
    return float(np.median(v)) if len(v)>=15 else None

def box(mask):
    x,y,w,h=cv2.boundingRect(mask.astype('uint8')); return x,y,w,h

def dilate(m,n=5):
    return cv2.dilate(m.astype('uint8'),np.ones((n,n),np.uint8)).astype(bool)

def ellipse_from_visible(visible, occ):
    """Fit to outer hull; exclude contour near occlusion and test raster support.
    Returns a full silhouette only if missing pixels are mostly explained by occluders.
    """
    x,y,w,h=box(visible)
    if min(w,h)<12 or visible.sum()<100: return None
    pad=int(max(w,h)*.65)+5
    x0=max(0,x-pad); y0=max(0,y-pad)
    x1=min(visible.shape[1],x+w+pad); y1=min(visible.shape[0],y+h+pad)
    sl=np.s_[y0:y1,x0:x1]; v=visible[sl]; o=occ[sl]
    pts=cv2.findNonZero(v.astype('uint8'))
    hull=cv2.convexHull(pts).reshape(-1,2)
    near=dilate(o,7)
    clean=hull[~near[hull[:,1],hull[:,0]]]
    if len(clean)<5: return None
    # A handful of extreme arc samples can extrapolate a bad ellipse; prefer
    # candidates with broad angular support and low normalized residual.
    rng=np.random.default_rng(42)
    samples=[clean, hull]+[clean[rng.choice(len(clean),5,replace=False)] for _ in range(36)]
    options=[]
    for sample in samples:
        if len(sample)<5: continue
        try: e=cv2.fitEllipse(sample.astype(np.float32))
        except cv2.error: continue
        (cx,cy),(a,b),ang=e
        if not np.isfinite([cx,cy,a,b,ang]).all() or min(a,b)<18 or max(a,b)>1.9*max(w,h) or max(a,b)/min(a,b)>1.75: continue
        if not (0<=cx<v.shape[1] and 0<=cy<v.shape[0]): continue
        q=clean-[cx,cy]; t=np.deg2rad(ang); co,si=np.cos(t),np.sin(t)
        u=(q[:,0]*co+q[:,1]*si)/(a/2); z=(-q[:,0]*si+q[:,1]*co)/(b/2)
        r=np.hypot(u,z); ok=np.abs(r-1)<.12
        bins=np.unique(np.floor((np.arctan2(z[ok],u[ok])+np.pi)/(2*np.pi)*12).astype(int)%12)
        if len(bins)<5 or ok.mean()<.65: continue
        options.append((float(np.mean(np.minimum(abs(r-1),.4)))+.02*(12-len(bins)),e))
    best=None
    for _,e in sorted(options,key=lambda p:p[0])[:10]:
        full=np.zeros(v.shape,np.uint8); cv2.ellipse(full,e,1,-1); full=full.astype(bool)
        area=int(full.sum()); support=int((v&full).sum())
        if not area or support<.90*v.sum() or support<.27*area: continue
        missing=full&~v; n=missing.sum()
        if n<.045*area or (missing&o).sum()<.60*n: continue
        # Reject ellipses extending across unoccluded empty image.
        if (missing&~o).sum()>.16*area: continue
        score=support/max(1,v.sum())+(missing&o).sum()/n-.1*n/area
        if best is None or score>best[0]: best=(score,full)
    if best is None: return None
    out=np.zeros_like(visible); out[sl]=best[1]; return out|visible

@dataclass
class Template:
    label:str
    mask:np.ndarray
    depth:np.ndarray
    stamp:int

class AmodalPreview:
    def __init__(self, template_sec=30., missing_sec=.7):
        self.templates=[]; self.last=None; self.template_ns=int(template_sec*1e9); self.missing_ns=int(missing_sec*1e9)

    def update(self, records, depth, stamp, stationary=True):
        if self.last is not None and (stamp<=self.last or stamp-self.last>1_000_000_000): self.templates=[]
        self.last=stamp
        if not stationary: self.templates=[]
        self.templates=[t for t in self.templates if t.mask.shape==depth.shape and stamp-t.stamp<=self.template_ns]
        masks=[np.asarray(r['mask'],bool) for r in records]
        labels=[r['label'] for r in records]
        depths=[median(depth,m) for m in masks]
        def occluders(indices):
            # Different class or separately observed round object; use coarse
            # depth order when both medians exist. No assumption of measured hidden depth.
            result=np.zeros(depth.shape,bool); zs=[depths[i] for i in indices if depths[i] is not None]
            for j,m in enumerate(masks):
                if j in indices or labels[j] in {labels[i] for i in indices}: continue
                if zs and depths[j] is not None and depths[j]>max(zs)+.012: continue
                result |= m
            return dilate(result,5)
        def proposal(indices):
            v=np.logical_or.reduce([masks[i] for i in indices]); occ=occluders(indices)
            # Prefer real clean silhouette observed earlier. Position is fixed in
            # camera pixels; do not move a template based on an occluded centroid.
            options=[]
            for t in self.templates:
                if t.label!=labels[indices[0]] or not t.mask.any(): continue
                inside=(v&dilate(t.mask,5)).sum()/max(1,v.sum())
                overlap=(v&t.mask).sum()/max(1,t.mask.sum()); missing=t.mask&~v
                if inside<.94 or overlap<.27 or missing.sum()<.04*t.mask.sum(): continue
                if (missing&occ).sum()<.60*missing.sum() or (missing&~occ).sum()>.14*t.mask.sum(): continue
                # Compare same pixels on unoccluded surface, not foreground depth.
                old=t.depth; valid=v&t.mask&~occ&np.isfinite(depth)&(depth>.12)&(depth<2)&np.isfinite(old)&(old>.12)&(old<2)
                if valid.sum()<30 or np.mean(abs(depth[valid]-old[valid])<.018)<.70: continue
                options.append((overlap,t))
            if len(options)==1: return v|options[0][1].mask,'TEMPLATE'
            if len(options)>1: return None,'VISIBLE'
            full=ellipse_from_visible(v,occ) if stationary and occ.any() else None
            return (full,'ELLIPSE') if full is not None else (None,'VISIBLE')
        out=[]; consumed=set(); pairs=[]
        if stationary:
            for i,j in combinations(range(len(records)),2):
                if labels[i]!=labels[j] or labels[i] not in ROUND: continue
                a,b=masks[i],masks[j]; na,nb=a.sum(),b.sum()
                if min(na,nb)<100 or (a&b).sum()>.12*min(na,nb): continue
                if depths[i] is not None and depths[j] is not None and abs(depths[i]-depths[j])>.035: continue
                x,y,w,h=box(a|b)
                if max(w,h)>2.2*max(*box(a)[2:],*box(b)[2:]): continue
                full,kind=proposal([i,j])
                if full is not None: pairs.append((i,j,full,kind))
            for i,j,full,kind in pairs:
                if sum(i in p[:2] or j in p[:2] for p in pairs)!=1: continue
                consumed.update((i,j)); out.append(self._item(records,[i,j],full,masks,kind,depths))
        for i,r in enumerate(records):
            if i in consumed or not masks[i].any(): continue
            v=masks[i]; full=None; kind='VISIBLE'
            if stationary and labels[i] in ROUND:
                full,kind=proposal([i])
                # Cache actual complete masks only: solid round outline, no
                # overlapping foreground and no clipped image boundary.
                x,y,w,h=box(v); occ=occluders([i]); hull=cv2.convexHull(cv2.findNonZero(v.astype('uint8')))
                ha=cv2.contourArea(hull); per=cv2.arcLength(hull,True)
                if full is None and min(w,h)>=22 and max(w,h)/min(w,h)<1.65 and ha>0 and per>0 and 4*np.pi*ha/per**2>.84 and v.sum()/ha>.90 and (v&occ).sum()<.035*v.sum() and x>1 and y>1 and x+w<depth.shape[1]-1 and y+h<depth.shape[0]-1 and r['confidence']>=.55 and depths[i] is not None:
                    self.templates=[t for t in self.templates if t.label!=labels[i] or (t.mask&v).sum()<.30*min(t.mask.sum(),v.sum())]
                    self.templates.append(Template(labels[i],v.copy(),depth.copy(),stamp))
                    self.templates=self.templates[-24:]
            out.append(self._item(records,[i],v if full is None else full,masks,kind,depths))
        # No current detection: only a brief display-only hold with depth support
        # and actual occluder evidence. Never create a measurement object.
        if stationary:
            for t in self.templates:
                if stamp-t.stamp>self.missing_ns: continue
                if any(o['label']==t.label and (o['full']&t.mask).sum()>.15*t.mask.sum() for o in out): continue
                occ=np.zeros(depth.shape,bool)
                for j,m in enumerate(masks):
                    if labels[j]!=t.label: occ|=m
                valid=t.mask&np.isfinite(depth)&(depth>.12)&(depth<2)&np.isfinite(t.depth)&(t.depth>.12)&(t.depth<2)
                same=valid&(abs(depth-t.depth)<.015)&~occ
                front=valid&occ&(depth<t.depth-.002)
                exposed=valid&(depth>t.depth+.025)
                if same.sum()>=.35*t.mask.sum() and front.sum()>=.06*t.mask.sum() and exposed.sum()<.12*t.mask.sum():
                    out.append(dict(label=t.label,confidence=None,visible=np.zeros_like(t.mask),full=t.mask,kind='HOLD',z=median(t.depth,t.mask)))
        return out

    @staticmethod
    def _item(records,indices,full,masks,kind,depths):
        z=[depths[i] for i in indices if depths[i] is not None]
        return dict(label=records[indices[0]]['label'],confidence=max(records[i]['confidence'] for i in indices),visible=np.logical_or.reduce([masks[i] for i in indices]),full=full,kind=kind,z=float(np.median(z)) if z else None)

def render(rgb, items, stationary):
    view=rgb.copy(); occupied=np.zeros(rgb.shape[:2],bool)
    for item in items: occupied |= item['visible']
    # Paint full predicted silhouette first, then measured-looking raw masks.
    # Actual foreground detection wins; full thin outline remains visible.
    ordered=sorted(items,key=lambda o: o['z'] if o['z'] is not None else 3.,reverse=True)
    for o in ordered:
        color=np.asarray(COLORS.get(o['label'],(200,200,200)))
        m=o['full']&~occupied
        view[m]=(.78*view[m]+.22*color).astype('uint8')
    for o in ordered:
        color=np.asarray(COLORS.get(o['label'],(200,200,200)))
        m=o['visible']; view[m]=(.65*rgb[m]+.35*color).astype('uint8')
    for o in ordered:
        color=COLORS.get(o['label'],(200,200,200)); m=o['full']; x,y,w,h=box(m)
        contours,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view,contours,-1,color,1,cv2.LINE_AA)
    slots=[]
    for o in sorted(ordered,key=lambda o:box(o['full'])[1]):
        color=COLORS.get(o['label'],(200,200,200)); x,y,w,h=box(o['full'])
        text=o['label']+(' '+o['kind'] if o['kind']!='VISIBLE' else '')
        (tw,th),bl=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.5,1)
        x=max(1,min(view.shape[1]-tw-4,x)); y=max(48,y-4)
        for _ in range(25):
            rect=(x,y-th-3,x+tw+4,y+bl+2)
            if not any(rect[0]<r[2] and rect[2]>r[0] and rect[1]<r[3] and rect[3]>r[1] for r in slots): break
            y+=th+bl+6
        if y+bl>=view.shape[0]: continue
        slots.append(rect); cv2.rectangle(view,(rect[0],rect[1]),(rect[2],rect[3]),(25,25,25),-1)
        cv2.putText(view,text,(x+2,y),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    cv2.rectangle(view,(0,0),(view.shape[1]-1,31),(25,25,25),-1)
    n=sum(o['kind']!='VISIBLE' for o in items)
    cv2.putText(view,f'AMODAL PREVIEW ONLY | predicted: {n} | stationary: {stationary}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.52,(230,230,230),1,cv2.LINE_AA)
    return view
