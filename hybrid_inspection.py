"""ADAPT consolidated development screener. No production acceptance claims."""
import csv
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np

BRANCHES = ('ai_score', 'shape_score', 'color_score')


def fusion(scores, thresholds):
    ratios = []
    for key in BRANCHES:
        value = scores.get(key)
        limit = thresholds.get(key)
        if value is None or limit is None or not np.isfinite(value) or not np.isfinite(limit) or value < 0 or limit <= 0:
            return None
        ratios.append(value / limit)
    return float(max(ratios))


def screen(scores, thresholds, external=False):
    value = fusion(scores, thresholds)
    limit = thresholds.get('joint')
    if value is None or limit is None or not np.isfinite(limit) or limit <= 0:
        return value, 'REVIEW', 'REVIEW', 'Required evidence unavailable'
    decision = 'REVIEW' if value >= limit else 'PASS'
    if external:
        return value, decision, 'REVIEW', 'External acquisition unvalidated; manual review required'
    reason = 'Joint evidence exceeds calibrated limit' if decision == 'REVIEW' else 'Below exploratory joint limit'
    return value, decision, decision, reason


def validate_image(im):
    if not isinstance(im,np.ndarray) or im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 64:
        raise ValueError('Expected a colour image at least 64 x 64 pixels')
    if im.shape[0]*im.shape[1] > 24_000_000:
        raise ValueError('Image exceeds 24 megapixels; resize before inspection')


def decode_upload(payload):
    if not payload or len(payload)>20*1024*1024:
        raise ValueError('Upload must be nonempty and at most 20 MB')
    im=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
    validate_image(im)
    return im


@dataclass
class HybridInspector:
    detector: object
    shape_bank: object
    color_bank: object
    reference: np.ndarray
    thresholds: dict
    fit_count: int = 0
    calibration_count: int = 0

    def measure(self, image):
        from accuracy_shape_color_experiment import extract_features
        from accuracy_localization_audit import validate_map
        validate_image(image)
        scores=dict.fromkeys(BRANCHES); errors=[]; raw=fg=None
        try:
            r=self.detector._calculate_map(image)
            raw,fg=validate_map(r,self.detector.last_foreground_mask,image.shape[:2])
            scores['ai_score']=float(self.detector._score_from_map(raw,fg))
        except (ValueError,RuntimeError,cv2.error) as exc:
            raw=fg=None; errors.append('AI: '+str(exc))
        try:
            s,c=extract_features(image)
            scores['shape_score']=self.shape_bank.score(s)
            scores['color_score']=self.color_bank.score(c)
        except (ValueError,RuntimeError,cv2.error) as exc:
            errors.append('Geometry/colour: '+str(exc))
        return scores,raw,fg,errors

    def inspect(self,image,external=False,alignment=False):
        start=time.perf_counter()
        scores,raw,fg,errors=self.measure(image)
        joint,candidate,decision,reason=screen(scores,self.thresholds,external)
        result=dict(**scores,joint_score=joint,candidate_decision=candidate,decision=decision,reason=reason,errors=errors,
                    raw_map=raw,foreground=fg,defect_mask=None,overlay=None,aligned=None,alignment_iou=None,alignment_correlation=None,surface_score=None)
        if raw is not None:
            mask=(raw>=self.thresholds['pixel']) & fg
            overlay=image.copy()
            overlay[mask]=np.round(.45*image[mask]+.55*np.array([0,0,255])).astype(np.uint8)
            result.update(defect_mask=mask,overlay=overlay)
        if alignment:
            from accuracy_alignment_experiment import canvas, candidate_alignment, surface_score
            from src.surface_inspection import _extract_object_mask
            try:
                ref=canvas(self.reference); sample=canvas(image)
                rm,sm=_extract_object_mask(ref),_extract_object_mask(sample)
                aligned,am,overlap,corr=candidate_alignment(ref,sample,rm,sm)
                if aligned is None: raise ValueError('Alignment not confirmed')
                result.update(aligned=aligned,alignment_iou=overlap,alignment_correlation=corr,surface_score=surface_score(ref,aligned,rm,am))
            except (ValueError,RuntimeError,cv2.error) as exc:
                errors.append('Optional surface evidence: '+str(exc))
        result['inspection_ms']=(time.perf_counter()-start)*1000
        return result


def build(data=None, detector_cls=None):
    from accuracy_audit import DATA, images, normal_split, read_image
    from accuracy_shape_color_experiment import extract_features, NormalBank, SHAPE_FLOOR, COLOR_FLOOR, threshold
    from accuracy_localization_audit import calibrated_threshold, PIXEL_QUANTILE
    if detector_cls is None:
        from accuracy_foreground_experiment import candidate_class
        from accuracy_memory_experiment import ForegroundBankDetector
        detector_cls=candidate_class(ForegroundBankDetector)
    data=Path(DATA if data is None else data)
    ref=data/'train'/'good'/'002.png'
    fit,cal,hashes=normal_split(images(ref.parent),ref)
    vectors=[extract_features(read_image(p)) for p in fit]
    detector=detector_cls(device='cpu')
    with tempfile.TemporaryDirectory(prefix='adapt_hybrid_fit_') as folder:
        for i,p in enumerate(fit): shutil.copyfile(p,Path(folder)/f'{i:05d}{p.suffix.lower()}')
        if detector.fit(folder)!=len(fit) or len(detector.memory_bank)!=4000:
            raise RuntimeError('Incomplete AI fit or unexpected patch budget')
    engine=HybridInspector(detector,NormalBank([v[0] for v in vectors],SHAPE_FLOOR),NormalBank([v[1] for v in vectors],COLOR_FLOOR),read_image(ref),{},len(fit),len(cal))
    rows=[]; pixel=[]
    for p in cal:
        s,raw,fg,errors=engine.measure(read_image(p))
        if errors or any(s[k] is None or not np.isfinite(s[k]) for k in BRANCHES):
            raise RuntimeError(f'Calibration measurement unavailable: {p.name}: {errors}')
        rows.append(s); pixel.append(float(np.quantile(raw[fg],PIXEL_QUANTILE)))
    engine.thresholds={k:threshold([r[k] for r in rows]) for k in BRANCHES}
    engine.thresholds['joint']=threshold([fusion(r,engine.thresholds) for r in rows])
    engine.thresholds['pixel']=calibrated_threshold(pixel)
    return engine,hashes


def benchmark(data=None):
    from accuracy_audit import DATA, images, digest, read_image
    data=Path(DATA if data is None else data)
    print('Fitting and calibrating consolidated model...',flush=True)
    engine,hashes=build(data)
    print('Thresholds:',engine.thresholds,flush=True)
    work=[(p,d.name) for d in sorted((data/'test').iterdir()) if d.is_dir() for p in images(d) if digest(p) not in hashes]
    rows=[]
    for i,(p,cat) in enumerate(work,1):
        r=engine.inspect(read_image(p))
        rows.append(dict(image=p.relative_to(data).as_posix(),category=cat,**{k:r[k] for k in (*BRANCHES,'joint_score','decision','reason','inspection_ms')},errors='; '.join(r['errors'])))
        if i%10==0 or i==len(work): print(f'Inspected {i}/{len(work)}',flush=True)
    if not rows: raise RuntimeError('No eligible development images')
    good=[r for r in rows if r['category']=='good']; bad=[r for r in rows if r['category']!='good']
    if not good or not bad: raise RuntimeError('Need both good and defective development images')
    summary=dict(fit_count=engine.fit_count,calibration_count=engine.calibration_count,thresholds=engine.thresholds,
        good_total=len(good),good_flagged=sum(r['decision']=='REVIEW' for r in good),defect_total=len(bad),defect_missed=sum(r['decision']=='PASS' for r in bad),
        median_inspection_ms=float(np.median([r['inspection_ms'] for r in rows])),p95_inspection_ms=float(np.percentile([r['inspection_ms'] for r in rows],95)),
        per_category={c:dict(total=len(g),review=sum(r['decision']=='REVIEW' for r in g)) for c in sorted({r['category'] for r in rows}) for g in [[r for r in rows if r['category']==c]]},
        note='Recomputed development screening, not independent validation. Timing includes core measurement and overlay; optional alignment, fit and file loading excluded. PASS is a development screening outcome only.')
    out=Path(tempfile.gettempdir())/'ADAPT_hybrid_benchmark'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    with (out/'hybrid_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'hybrid_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Reports:',out)
    return summary

if __name__=='__main__':
    benchmark()
