"""ADAPT A7: silhouette-initialized registration and hybrid screening audit.
Run in the ADAPT root. Reuses A4 and A6 report scores; no AI fitting or
existing source changes. Reports go to TEMP. Development evidence only.
"""
import argparse
import csv
import json
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from accuracy_audit import DATA, images, normal_split, digest, read_image
from accuracy_shape_color_experiment import summarize, threshold
from src.surface_inspection import _extract_object_mask, _align_sample

SIZE = 384
MIN_IOU = .75
MIN_CORRELATION = .35
PIXEL_THRESHOLD = 25
MIN_AREA = 30  # pixels at the standardized 384x384 canvas


def canvas(im):
    if im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 64:
        raise ValueError('Invalid image')
    h,w = im.shape[:2]
    scale = SIZE/max(h,w)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    resized = cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    out = np.zeros((SIZE,SIZE,3),np.uint8)
    x,y = (SIZE-nw)//2,(SIZE-nh)//2
    out[y:y+nh,x:x+nw] = resized
    return out


def center(mask):
    m=cv2.moments(mask,binaryImage=True)
    if m['m00'] < .04*mask.size or m['m00'] > .9*mask.size:
        raise ValueError('Uncertain component area')
    x,y,w,h=cv2.boundingRect(mask)
    if x<=1 or y<=1 or x+w>=mask.shape[1]-1 or y+h>=mask.shape[0]-1:
        raise ValueError('Clipped silhouette')
    return np.array([m['m10']/m['m00'],m['m01']/m['m00']])


def iou(a,b):
    a,b=a>0,b>0
    n=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/n) if n else 0.


def warp(im, matrix, nearest=False):
    return cv2.warpAffine(im,matrix,(im.shape[1],im.shape[0]),
        flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def candidate_alignment(ref,sample,rm,sm):
    """Coarse silhouette rotations, then ECC from three separated seeds.
    Matrices for coarse search map sample -> reference; ECC uses inverse.
    Overlap and correlation are proxies, not ground-truth registration.
    """
    rc,sc=center(rm),center(sm)
    # Downsample masks for cheap initial angle search.
    small=128; ratio=small/SIZE
    a=cv2.resize(rm,(small,small),interpolation=cv2.INTER_NEAREST)
    b=cv2.resize(sm,(small,small),interpolation=cv2.INTER_NEAREST)
    candidates=[]
    for angle in range(0,360,15):
        matrix=cv2.getRotationMatrix2D(tuple(sc),angle,1.)
        matrix[:,2]+=rc-sc
        m=matrix.copy(); m[:,2]*=ratio
        candidates.append((iou(a,warp(b,m,True)),angle,matrix))
    seeds=[]
    for _,angle,matrix in sorted(candidates,key=lambda t:t[0],reverse=True):
        if all(min(abs(angle-v),360-abs(angle-v))>=45 for v,_ in seeds):
            seeds.append((angle,matrix))
        if len(seeds)==3: break
    rg=cv2.GaussianBlur(cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY),(5,5),0)
    sg=cv2.GaussianBlur(cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY),(5,5),0)
    best=None
    for _,matrix in seeds:
        init=cv2.invertAffineTransform(matrix).astype(np.float32)
        try:
            corr,inv=cv2.findTransformECC(rg,sg,init,cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,80,1e-5),
                None,5)
            if not np.isfinite(corr) or corr<MIN_CORRELATION or not np.isfinite(inv).all(): continue
            forward=cv2.invertAffineTransform(inv)
            aligned_mask=warp(sm,forward,True)
            overlap=iou(rm,aligned_mask)
            # Reject significant cropping by the transform.
            if overlap<MIN_IOU or np.count_nonzero(aligned_mask)<.95*np.count_nonzero(sm): continue
            objective=.7*overlap+.3*float(corr)
            if best is None or objective>best[0]:
                best=(objective,forward,aligned_mask,overlap,float(corr))
        except cv2.error:
            continue
    if best is None: return None,None,None,None
    _,matrix,aligned_mask,overlap,corr=best
    return warp(sample,matrix),aligned_mask,overlap,corr


def surface_score(ref,aligned,rm,am):
    """Common area-filtered difference score for both alignment methods."""
    mask=(rm>0)&(am>0)
    if np.count_nonzero(mask)<100: raise ValueError('Insufficient overlapping surface')
    vals=[]
    for im in (ref,aligned):
        gray=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(9,9),0).astype(np.float32)
        v=gray[mask]; vals.append((gray-v.mean())/max(float(v.std()),1.))
    diff=((np.abs(vals[0]-vals[1])*32>PIXEL_THRESHOLD)&mask).astype(np.uint8)*255
    for op,k in ((cv2.MORPH_OPEN,3),(cv2.MORPH_CLOSE,5)):
        diff=cv2.morphologyEx(diff,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    diff[~mask]=0
    n,lab,stats,_=cv2.connectedComponentsWithStats(diff,connectivity=8)
    keep=np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=MIN_AREA)+1
    return float(np.count_nonzero(np.isin(lab,keep))/np.count_nonzero(mask))


def reports(folder,stem):
    folder=Path(folder)
    meta=json.loads((folder/(stem+'_summary.json')).read_text(encoding='utf-8'))
    with (folder/(stem+'_results.csv')).open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    index={r['image']:r for r in rows}
    if len(index)!=len(rows): raise ValueError('Duplicate report image path')
    return meta,index


def latest(group,stem):
    root=Path(tempfile.gettempdir())/group
    paths=sorted(p.parent for p in root.glob('*/'+stem+'_summary.json') if (p.parent/(stem+'_results.csv')).is_file())
    if not paths: raise FileNotFoundError(f'No complete {stem} reports in {root}')
    return paths[-1]


def number(s):
    if s is None or s=='': return None
    v=float(s)
    if not np.isfinite(v) or v<0: raise ValueError('Invalid cached score')
    return v


def add_fusion(rows):
    keys=['ai_score','shape_score','color_score','old_surface_score','new_surface_score']
    cal=[r for r in rows if r['split']=='normal_calibration']
    t={k:threshold([r[k] for r in cal]) for k in keys}
    policies={'ai_shape_score':('ai_score','shape_score'),
              'ai_color_score':('ai_score','color_score'),
              'ai_shape_color_score':('ai_score','shape_score','color_score'),
              'ai_shape_old_surface_score':('ai_score','shape_score','old_surface_score'),
              'ai_shape_new_surface_score':('ai_score','shape_score','new_surface_score'),
              'all_new_surface_score':('ai_score','shape_score','color_score','new_surface_score')}
    for k,parts in policies.items():
        for r in rows:
            r[k]=max(r[p]/t[p] for p in parts) if all(r[p] is not None for p in parts) else None
        t[k]=threshold([r[k] for r in cal])
    metrics={k:summarize(rows,k,v) for k,v in t.items()}
    for r in rows:
        for k,v in t.items(): r[k+'_decision']='REVIEW' if r[k] is None or r[k]>=v else 'PASS'
    return metrics


def alignment_summary(rows,prefix):
    out={}
    for split in ('normal_calibration','development_test'):
        pool=[r for r in rows if r['split']==split]
        for cat in ['all']+sorted({r['category'] for r in pool}):
            group=[r for r in pool if cat=='all' or r['category']==cat]
            ok=[r for r in group if r[prefix+'_surface_score'] is not None]
            out[split+'/'+cat]=dict(total=len(group),available=len(ok),mean_iou=float(np.mean([r[prefix+'_iou'] for r in ok])) if ok else None)
    return out


def run(data=DATA,foreground_dir=None,shape_dir=None,output_root=None):
    data=Path(data)
    fd=Path(foreground_dir) if foreground_dir else latest('ADAPT_foreground_experiment','foreground')
    sd=Path(shape_dir) if shape_dir else latest('ADAPT_shape_color_experiment','shape_color')
    fm,fg=reports(fd,'foreground'); smeta,shape=reports(sd,'shape_color')
    ref_path=data/'train'/'good'/'002.png'
    fit,cal,hashes=normal_split(images(ref_path.parent),ref_path)
    rel=lambda p:p.relative_to(data).as_posix()
    if [rel(p) for p in fit]!=fm['fit_images'] or [rel(p) for p in cal]!=fm['calibration_images'] or len(fit)!=smeta['fit_count']:
        raise ValueError('Dataset split differs from reports')
    dev=[(p,d.name) for d in sorted((data/'test').iterdir()) if d.is_dir() for p in images(d) if digest(p) not in hashes]
    work=[(p,'normal_calibration','good') for p in cal]+[(p,'development_test',cat) for p,cat in dev]
    if {rel(p) for p,_,_ in work}!=set(fg) or set(fg)!=set(shape): raise ValueError('Report paths differ from dataset')
    for p,split,cat in work:
        a,b=fg[rel(p)],shape[rel(p)]
        if any(r['split']!=split or r['category']!=cat for r in (a,b)) or not np.isclose(number(a['baseline_score']),number(b['ai_score']),atol=1e-7,rtol=1e-6):
            raise ValueError(f'Reports incompatible: {rel(p)}')
    ref=canvas(read_image(ref_path)); rm=_extract_object_mask(ref); center(rm)
    rows=[]
    for i,(p,split,cat) in enumerate(work,1):
        key=rel(p); a,b=fg[key],shape[key]
        row=dict(image=key,split=split,category=cat,ai_score=number(a['repaired_score']),shape_score=number(b['shape_score']),color_score=number(b['color_score']),old_surface_score=None,new_surface_score=None,old_iou=None,new_iou=None,new_correlation=None,old_error='',new_error='')
        sample=canvas(read_image(p)); mask=_extract_object_mask(sample)
        try:
            aligned,am,ok=_align_sample(ref,sample,rm)
            if ok:
                row.update(old_iou=iou(rm,am),old_surface_score=surface_score(ref,aligned,rm,am))
            else: row['old_error']='ECC not confirmed'
        except (ValueError,cv2.error) as e: row['old_error']=str(e)
        try:
            aligned,am,overlap,corr=candidate_alignment(ref,sample,rm,mask)
            if aligned is not None:
                row.update(new_iou=overlap,new_correlation=corr,new_surface_score=surface_score(ref,aligned,rm,am))
            else: row['new_error']='No candidate met overlap/correlation gates'
        except (ValueError,cv2.error) as e: row['new_error']=str(e)
        rows.append(row)
        if i%10==0 or i==len(work): print(f'Alignment comparison {i}/{len(work)}',flush=True)
    metrics=add_fusion(rows)
    summary=dict(fit_count=len(fit),calibration_count=len(cal),development_count=len(dev),reference=rel(ref_path),foreground_report=str(fd),shape_report=str(sd),canvas_size=SIZE,min_candidate_iou=MIN_IOU,min_candidate_correlation=MIN_CORRELATION,pixel_threshold=PIXEL_THRESHOLD,min_component_pixels=MIN_AREA,old_alignment=alignment_summary(rows,'old'),new_alignment=alignment_summary(rows,'new'),metrics=metrics,note='Development only. Registration availability and mask IoU are proxies, not ground truth alignment. Both methods evaluated at 384 pixels with same residual score; old acceptance differs from candidate. Fusion thresholds fitted on normal holdout only; unavailable required branch flags REVIEW. Cached score compatibility checks paths and prior scores, not original image bytes. No production changes.')
    out=(Path(output_root) if output_root else Path(tempfile.gettempdir())/'ADAPT_alignment_experiment')/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    with (out/'alignment_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'alignment_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for k,m in metrics.items(): print(f"{k}: good flagged {m['good_flagged']}/{m['good_total']}, defects missed {m['defect_missed']}/{m['defect_total']}, unavailable {m['development_unavailable']}",flush=True)
    print(f'Reports: {out}',flush=True)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--foreground-dir',type=Path); parser.add_argument('--shape-dir',type=Path)
    a=parser.parse_args(); run(foreground_dir=a.foreground_dir,shape_dir=a.shape_dir)
