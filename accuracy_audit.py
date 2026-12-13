"""ADAPT accuracy audit A1: normal-only calibration and exploratory policy comparison.

Run from the ADAPT project root. No source or dataset files are modified.
Outputs go to the system temp folder to avoid OneDrive write restrictions.
The existing MVTec test set is DEVELOPMENT evidence, not a new blind test.
"""
import csv
import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.inspection_pipeline import inspect_part

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'raw' / 'mvtec-ad-metal-nut' / 'metal_nut'
OUT = Path(tempfile.gettempdir()) / 'ADAPT_accuracy_audit'
EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
SEED = 42
PIXEL_THRESHOLD = 25
MIN_AREA = 100
BASELINE_THRESHOLD = 0.30


def images(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXT)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal_split(paths, reference):
    """Keep exact file duplicates together; use reference only in the fit split."""
    groups = {}
    for p in paths:
        groups.setdefault(digest(p), []).append(p)
    ref_hash = digest(reference)
    keys = sorted(k for k in groups if k != ref_hash)
    random.Random(SEED).shuffle(keys)
    count = max(1, round(len(keys) * 0.20))
    val_keys = set(keys[:count])
    fit = sorted(p for k, group in groups.items() if k not in val_keys for p in group)
    # One per duplicate group avoids overweighting exact duplicate files.
    val = sorted(groups[k][0] for k in val_keys)
    if len(fit) < 10 or len(val) < 10:
        raise ValueError('Insufficient distinct normal images for an exploratory split.')
    return fit, val, set(groups)


def read_image(path):
    # imdecode supports Windows paths containing non-ASCII characters.
    arr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError(f'Cannot decode {path}')
    return arr


def retained_difference_ratio(surface):
    """Fraction of overlapping foreground in retained (area-filtered) regions.

    The existing difference_ratio includes small regions omitted from candidate
    boxes. Infer the retained fraction using the same denominator as that ratio.
    This is an exploratory image signal, not a confirmed defect area.
    """
    if surface is None or not surface.valid or surface.difference_mask is None:
        return None
    mask = surface.difference_mask
    n = cv2.countNonZero(mask)
    if not n:
        return 0.0
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
    selected = np.zeros_like(mask)
    if keep:
        cv2.drawContours(selected, keep, -1, 255, cv2.FILLED)
    retained = cv2.countNonZero(cv2.bitwise_and(mask, selected))
    return float(surface.difference_ratio * retained / n)


def inspect_row(path, split, category, reference, detector, dataset):
    row = dict(split=split, category=category, image=path.relative_to(dataset).as_posix(),
               raw_score=None, aligned_score=None, alignment_used=False,
               surface_valid=False, geometry_valid=False, candidate_count=None,
               difference_ratio=None, retained_difference_ratio=None,
               baseline_decision='REVIEW', baseline_reason='', inspection_ms=None,
               raw_error='', input_duplicate_of_training=False)
    try:
        sample = read_image(path)
    except Exception as exc:
        row['baseline_reason'] = f'Input error: {exc}'
        row['raw_error'] = str(exc)
        return row
    try:
        score = float(detector.score_image(sample))
        if not np.isfinite(score) or score < 0:
            raise ValueError('Invalid raw score')
        row['raw_score'] = score
    except Exception as exc:
        row['raw_error'] = str(exc)
    result = inspect_part(reference, sample, detector, pixel_threshold=PIXEL_THRESHOLD,
                          min_component_area=MIN_AREA, anomaly_threshold=BASELINE_THRESHOLD)
    row.update(baseline_decision=result.decision, baseline_reason=result.reason,
               aligned_score=result.anomaly_score, inspection_ms=result.elapsed_ms,
               geometry_valid=bool(result.geometry is not None and result.geometry.valid_image))
    surface = result.surface
    if surface is not None and surface.valid:
        row.update(surface_valid=True, alignment_used=bool(surface.alignment_used),
                   candidate_count=int(surface.candidate_count),
                   difference_ratio=float(surface.difference_ratio),
                   retained_difference_ratio=retained_difference_ratio(surface))
    return row


def upper_quantile(values):
    if len(values) < 10:
        return None
    return float(np.quantile(values, 0.95, method='higher'))


def thresholds(rows):
    normal = [r for r in rows if r['split'] == 'normal_calibration']
    raw = [r['raw_score'] for r in normal if r['raw_score'] is not None]
    aligned = [r['aligned_score'] for r in normal if r['alignment_used'] and r['aligned_score'] is not None]
    surface = [r['retained_difference_ratio'] for r in normal if r['alignment_used'] and r['retained_difference_ratio'] is not None]
    return dict(raw_threshold=upper_quantile(raw), aligned_threshold=upper_quantile(aligned),
                surface_threshold=upper_quantile(surface), raw_count=len(raw),
                aligned_count=len(aligned), surface_count=len(surface), normal_count=len(normal))


def candidate_decisions(r, t):
    # These are comparison policies only. They do not change production decisions.
    ready = (r['surface_valid'] and r['alignment_used'] and r['geometry_valid']
             and r['raw_score'] is not None and r['aligned_score'] is not None
             and r['retained_difference_ratio'] is not None)
    raw_t, surface_t = t['raw_threshold'], t['surface_threshold']
    raw = 'UNAVAILABLE' if raw_t is None else ('PASS' if r['raw_score'] is not None and r['raw_score'] < raw_t else 'REVIEW')
    # Raw-only omits geometry/registration checks solely to isolate model behavior.
    combined = 'UNAVAILABLE' if raw_t is None or surface_t is None else (
        'PASS' if ready and r['raw_score'] < raw_t and r['retained_difference_ratio'] <= surface_t else 'REVIEW')
    return raw, combined


def summarize(rows, column):
    good = [r for r in rows if r['category'] == 'good']
    bad = [r for r in rows if r['category'] != 'good']
    if not rows or any(r[column] not in {'PASS', 'REVIEW', 'FAIL'} for r in rows):
        return {'available': False}
    return dict(available=True, good_total=len(good), good_flagged=sum(r[column] != 'PASS' for r in good),
                defect_total=len(bad), defect_passed=sum(r[column] == 'PASS' for r in bad))


def ranking(rows, score):
    eligible = [r for r in rows if r[score] is not None and
                (score != 'aligned_score' or r['alignment_used'])]
    y = [int(r['category'] != 'good') for r in eligible]
    if len(set(y)) < 2:
        return {'count': len(y), 'roc_auc': None, 'average_precision': None}
    scores = [r[score] for r in eligible]
    return dict(count=len(y), roc_auc=float(roc_auc_score(y, scores)),
                average_precision=float(average_precision_score(y, scores)))


def main():
    from src.anomaly_model import AnomalyDetector
    train = DATA / 'train' / 'good'
    test = DATA / 'test'
    paths = images(train)
    if not paths or not test.is_dir():
        raise FileNotFoundError(f'Check dataset path: {DATA}')
    reference_path = train / '002.png'
    if not reference_path.is_file():
        raise FileNotFoundError('Expected the baseline reference train/good/002.png.')
    fit, val, train_hashes = normal_split(paths, reference_path)
    ref = read_image(reference_path)
    test_paths = [(p, folder.name) for folder in sorted(test.iterdir()) if folder.is_dir() for p in images(folder)]
    if not test_paths:
        raise ValueError('No development test images found.')
    run_dir = OUT / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f'Fit normals: {len(fit)} | Held-out calibration normals: {len(val)} | Development images: {len(test_paths)}', flush=True)
    print(f'Output directory: {run_dir}', flush=True)
    # Copy only the fit images, not calibration images, into a temporary bank input.
    with tempfile.TemporaryDirectory(prefix='adapt_fit_') as temp:
        for i, path in enumerate(fit):
            shutil.copyfile(path, Path(temp) / f'{i:05d}{path.suffix.lower()}')
        detector = AnomalyDetector(device='cpu')
        fitted = detector.fit(temp)
    if fitted != len(fit):
        raise RuntimeError(f'Only {fitted}/{len(fit)} fit images processed; investigate before calibration.')
    rows = []
    work = [(p, 'normal_calibration', 'good') for p in val] + [(p, 'development_test', cat) for p, cat in test_paths]
    for i, (path, split, cat) in enumerate(work, 1):
        r = inspect_row(path, split, cat, ref, detector, DATA)
        if split == 'development_test':
            r['input_duplicate_of_training'] = digest(path) in train_hashes
        rows.append(r)
        if i % 10 == 0 or i == len(work):
            print(f'Processed {i}/{len(work)}', flush=True)
    t = thresholds(rows)
    for r in rows:
        r['candidate_raw_only'], r['candidate_combined'] = candidate_decisions(r, t)
    dev = [r for r in rows if r['split'] == 'development_test' and not r['input_duplicate_of_training']]
    paired = [r for r in dev if r['alignment_used'] and r['raw_score'] is not None and r['aligned_score'] is not None]
    policies = ['baseline_decision', 'candidate_raw_only', 'candidate_combined']
    summary = dict(reference=reference_path.relative_to(DATA).as_posix(), seed=SEED,
                   fit_count=len(fit), fit_images=[p.relative_to(DATA).as_posix() for p in fit],
                   calibration_count=len(val), development_count=len(test_paths),
                   excluded_exact_train_duplicates=len(test_paths)-len(dev),
                   thresholds=t, baseline_threshold=BASELINE_THRESHOLD,
                   raw_all=ranking(dev, 'raw_score'), raw_paired=ranking(paired, 'raw_score'),
                   aligned_paired=ranking(paired, 'aligned_score'),
                   calibration_policies={c:summarize([r for r in rows if r['split']=='normal_calibration'],c) for c in policies},
                   development_policies={c:summarize(dev,c) for c in policies},
                   development_reasons=dict(Counter(r['baseline_reason'] for r in dev)),
                   note='Exploratory normal-only 95th percentile calibration; not an independent final test or validated operating threshold. Raw-only policy is not a full inspection policy.')
    with (run_dir / 'audit_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (run_dir / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nThreshold candidates:', json.dumps(t, indent=2))
    print('Raw vs aligned ranking (same aligned-success subset):', summary['raw_paired'], summary['aligned_paired'])
    print('Exploratory development results:', json.dumps(summary['development_policies'], indent=2))
    print(f'Files saved in: {run_dir}')


if __name__ == '__main__':
    main()
