"""ADAPT A4: alignment-independent shape/color screening experiment.
Run in project root after accuracy_memory_experiment.py. No project files modified.
Uses the latest complete memory report (or --memory-dir), fits classical feature
banks on the identical fitting paths, calibrates on the same normal holdout.
Development evidence only; not a deployed inspection decision engine.
"""
import argparse
import csv
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path(__file__).resolve().parent / 'data' / 'raw' / 'mvtec-ad-metal-nut' / 'metal_nut'
TEMP = Path(tempfile.gettempdir())
# Floors prevent near-constant normal features from creating infinite scores.
SHAPE_FLOOR = np.array([.005,.005,.005,.005,.005,.005,.005,.005])
COLOR_FLOOR = np.array([1.0]*8)


def read_image(path):
    im = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError('Cannot decode image')
    return im


def extract_features(image):
    """Dark-background metal-nut heuristic; no registration to a reference."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 64:
        raise ValueError('Invalid image')
    h,w = image.shape[:2]
    scale = 384 / max(h,w)
    im = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray,(5,5),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=2)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours: raise ValueError('No component silhouette')
    c = max(contours,key=cv2.contourArea)
    area = cv2.contourArea(c)
    h,w = gray.shape
    x,y,bw,bh = cv2.boundingRect(c)
    if not .04*h*w <= area <= .9*h*w or x<=1 or y<=1 or x+bw>=w-1 or y+bh>=h-1:
        raise ValueError('Uncertain or clipped silhouette')
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    per = cv2.arcLength(c, True)
    hp = cv2.arcLength(hull, True)
    (_, _), (rw,rh), _ = cv2.minAreaRect(c)
    m = cv2.moments(c)
    if min(hull_area,per,hp,rw,rh,m['m00']) <= 0: raise ValueError('Degenerate silhouette')
    cx,cy=m['m10']/m['m00'],m['m01']/m['m00']
    eqr=np.sqrt(area/np.pi)
    radial=np.linalg.norm(c[:,0,:]-np.array([cx,cy]),axis=1)/eqr
    cov=np.array([[m['mu20'],m['mu11']],[m['mu11'],m['mu02']]])/m['m00']
    eig=np.linalg.eigvalsh(cov)
    shape=np.array([area/hull_area, 4*np.pi*area/per**2, hp/per,
                    min(rw,rh)/max(rw,rh), area/(rw*rh),
                    np.sqrt(max(0,eig[0])/max(eig[1],1e-9)),
                    np.std(radial), np.quantile(radial,.95)-np.quantile(radial,.05)])
    # Fill outer contour so dark stains are not discarded by Otsu. Exclude a
    # fixed central disk (approximate bore), and erode the outer boundary.
    outer=np.zeros_like(gray); cv2.drawContours(outer,[c],-1,255,cv2.FILLED)
    k=max(3,2*round(.025*eqr)+1)
    interior=cv2.erode(outer,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    yy,xx=np.ogrid[:h,:w]
    annulus=(interior>0)&((xx-cx)**2+(yy-cy)**2>(.48*eqr)**2)
    if annulus.sum()<200: raise ValueError('Insufficient metal-region pixels')
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    a,b=lab[:,:,1][annulus]-128,lab[:,:,2][annulus]-128
    # Chromaticity, rather than brightness, reduces sensitivity to illumination.
    color=np.array([*np.quantile(a,[.05,.5,.95]),*np.quantile(b,[.05,.5,.95]),
                    np.quantile(np.hypot(a,b),.9),np.quantile(np.hypot(a,b),.99)])
    if not np.isfinite(shape).all() or not np.isfinite(color).all(): raise ValueError('Non-finite features')
    return shape,color


class NormalBank:
    def __init__(self, vectors, floor):
        x=np.asarray(vectors,float)
        if len(x)<10: raise ValueError('Need at least 10 valid fitting images')
        self.center=np.median(x,axis=0)
        self.scale=np.maximum(1.4826*np.median(np.abs(x-self.center),axis=0),floor)
        self.bank=(x-self.center)/self.scale
    def score(self,v):
        d=np.sqrt(np.mean((self.bank-(v-self.center)/self.scale)**2,axis=1))
        return float(np.mean(np.sort(d)[:3]))


def threshold(values):
    v=[float(x) for x in values if x is not None]
    if len(v)<10: raise ValueError('Insufficient valid calibration scores')
    return max(float(np.quantile(v,.95,method='higher')),1e-9)


def summarize(rows,key,t):
    dev=[r for r in rows if r['split']=='development_test']
    cal=[r for r in rows if r['split']=='normal_calibration']
    good=[r for r in dev if r['category']=='good']; bad=[r for r in dev if r['category']!='good']
    # Missing measurement is a review, never an automatic pass.
    flag=lambda r:r[key] is None or r[key]>=t
    valid=[r for r in dev if r[key] is not None]
    def auc(sub):
        y=[int(r['category']!='good') for r in sub]
        return float(roc_auc_score(y,[r[key] for r in sub])) if len(set(y))==2 else None
    y=[int(r['category']!='good') for r in valid]
    return dict(threshold=t,calibration_total=len(cal),calibration_flagged=sum(map(flag,cal)),
                development_valid=len(valid),development_unavailable=len(dev)-len(valid),
                roc_auc_valid_only=auc(valid),average_precision_valid_only=float(average_precision_score(y,[r[key] for r in valid])) if len(set(y))==2 else None,
                good_total=len(good),good_flagged=sum(map(flag,good)),defect_total=len(bad),defect_missed=sum(not flag(r) for r in bad),
                per_defect_class={c:dict(count=len(sub),missed=sum(not flag(r) for r in sub),unavailable=sum(r[key] is None for r in sub),roc_auc_vs_good_valid_only=auc([r for r in valid if r['category'] in ('good',c)])) for c in sorted({r['category'] for r in bad}) for sub in [[r for r in bad if r['category']==c]]})


def locate_memory():
    root=TEMP/'ADAPT_memory_experiment'
    complete=sorted(p.parent for p in root.glob('*/memory_summary.json') if (p.parent/'memory_results.csv').is_file())
    if not complete: raise FileNotFoundError('No complete memory experiment in TEMP; pass --memory-dir with the report folder')
    return complete[-1]


def run(data=DATA,memory_dir=None,output_root=None):
    data=Path(data); memory_dir=Path(memory_dir) if memory_dir else locate_memory()
    meta=json.loads((memory_dir/'memory_summary.json').read_text(encoding='utf-8'))
    with (memory_dir/'memory_results.csv').open(newline='',encoding='utf-8-sig') as f: old=list(csv.DictReader(f))
    fit=meta['fit_images']; cal=meta['calibration_images']
    def safe_path(rel):
        p=(data/rel).resolve()
        if not p.is_relative_to(data.resolve()) or not p.is_file(): raise ValueError(f'Missing/invalid data path: {rel}')
        return p
    paths=[r['image'] for r in old]
    if len(set(paths))!=len(paths) or set(fit)&set(paths) or len(set(fit))!=len(fit): raise ValueError('Duplicate/overlapping experiment paths')
    if len(fit)!=meta['fit_count'] or len(cal)!=meta['calibration_count'] or set(cal)!={r['image'] for r in old if r['split']=='normal_calibration'} or sum(r['split']=='development_test' for r in old)!=meta['development_count'] or len(old)!=len(cal)+meta['development_count']: raise ValueError('Memory report split mismatch')
    for r in old:
        p=safe_path(r['image'])
        if r['split']=='normal_calibration' and (r['category']!='good' or p.parent.name!='good'): raise ValueError('Invalid calibration label')
        if r['split']=='development_test' and (not r['image'].startswith('test/') or p.parent.name!=r['category']): raise ValueError('Invalid test label')
        if not np.isfinite(float(r['foreground_bank_score'])) or float(r['foreground_bank_score'])<0: raise ValueError('Invalid cached anomaly score')
    vectors=[]; fitting_errors=[]
    print(f'Using memory reports: {memory_dir}',flush=True)
    for rel in fit:
        p=safe_path(rel)
        try: vectors.append(extract_features(read_image(p)))
        except (ValueError,cv2.error) as e: fitting_errors.append({'image':rel,'reason':str(e)})
    shape_bank=NormalBank([v[0] for v in vectors],SHAPE_FLOOR)
    color_bank=NormalBank([v[1] for v in vectors],COLOR_FLOOR)
    rows=[]
    for i,r in enumerate(old):
        row=dict(image=r['image'],split=r['split'],category=r['category'],ai_score=float(r['foreground_bank_score']),shape_score=None,color_score=None,error='')
        try:
            shape,color=extract_features(read_image(safe_path(r['image'])))
            row.update(shape_score=shape_bank.score(shape),color_score=color_bank.score(color))
        except (ValueError,cv2.error) as e: row['error']=str(e)
        rows.append(row)
        if (i+1)%25==0 or i+1==len(old): print(f'Classical scoring: {i+1}/{len(old)}',flush=True)
    normal=[r for r in rows if r['split']=='normal_calibration']
    t={k:threshold([r[k] for r in normal]) for k in ('ai_score','shape_score','color_score')}
    if not np.isclose(t['ai_score'],meta['foreground_bank']['threshold'],atol=1e-8): raise ValueError('Cached AI threshold does not match memory summary')
    # Max of calibrated branch ratios, followed by a second normal-only joint
    # calibration to avoid blindly stacking three independent 95% thresholds.
    combinations={'ai_shape_score':('ai_score','shape_score'),'ai_color_score':('ai_score','color_score'),'combined_score':('ai_score','shape_score','color_score')}
    for k,parts in combinations.items():
        for r in rows: r[k]=max(r[p]/t[p] for p in parts) if all(r[p] is not None for p in parts) else None
        t[k]=threshold([r[k] for r in normal])
    metrics={k:summarize(rows,k,v) for k,v in t.items()}
    for r in rows:
        for k,v in t.items(): r[k.replace('_score','_flagged')]=r[k] is None or r[k]>=v
    root=Path(output_root) if output_root else TEMP/'ADAPT_shape_color_experiment'
    out=root/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    summary=dict(fit_count=len(fit),valid_fit_count=len(vectors),fitting_errors=fitting_errors,calibration_count=len(cal),development_count=meta['development_count'],memory_report_folder=str(memory_dir),memory_results_sha256=hashlib.sha256((memory_dir/'memory_results.csv').read_bytes()).hexdigest(),metrics=metrics,note='Exploratory screening only. Shape/color use dark-background silhouette and approximate bore exclusion. Cached AI scores assume unchanged dataset contents; paths/splits checked, original image bytes not independently verified. Unavailable measurements flag review; AUC is valid-score subset only. Joint thresholds calibrated on same normal holdout, no defect labels used for fitting or thresholds. Not a full inspection pipeline or independent validation.')
    with (out/'shape_color_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out/'shape_color_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for k,m in metrics.items(): print(f"{k}: good flagged {m['good_flagged']}/{m['good_total']}, defects missed {m['defect_missed']}/{m['defect_total']}, unavailable {m['development_unavailable']}",flush=True)
    print(f'Reports: {out}',flush=True)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--memory-dir',type=Path); args=parser.parse_args(); run(memory_dir=args.memory_dir)
