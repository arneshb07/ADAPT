"""ADAPT A2: controlled layer1+layer2 vs layer2-only feature experiment.

Run at the ADAPT root, with accuracy_audit.py and original src modules intact.
Writes reports to TEMP; does not change existing inspection or conveyor code.
Existing MVTec test images are development evidence, not blind validation.
"""
import csv
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from accuracy_audit import DATA, images, normal_split, digest, read_image, upper_quantile
from src.anomaly_model import AnomalyDetector


class MultiLayerDetector(AnomalyDetector):
    """One experimental change: equal-weight normalized layer1+layer2 features.

    Inherits the existing foreground preprocessing, 4000-patch sampling,
    nearest-neighbor distances, restored map and top-5% image score.
    """

    @torch.inference_mode()
    def _extract_features(self, image):
        tensor, original_size, transform, foreground_mask = self._prepare_tensor(image)
        # Original extractor: conv1, bn1, relu, maxpool, layer1, layer2.
        fine = self.feature_extractor[:5](tensor)
        deep = self.feature_extractor[5](fine)
        # Match the existing layer2 grid so patch count and map size stay fixed.
        fine = F.adaptive_avg_pool2d(fine, deep.shape[-2:])
        features = torch.cat((F.normalize(fine, p=2, dim=1),
                              F.normalize(deep, p=2, dim=1)), dim=1)
        features = F.normalize(features, p=2, dim=1)
        patches = features[0].permute(1, 2, 0).reshape(-1, features.shape[1])
        return patches, features.shape[-2:], original_size, transform, foreground_mask


def summarize(rows, key):
    cal = [r[key] for r in rows if r['split'] == 'normal_calibration']
    threshold = upper_quantile(cal)
    if threshold is None:
        raise RuntimeError('Insufficient calibration images.')
    dev = [r for r in rows if r['split'] == 'development_test']
    good = [r for r in dev if r['category'] == 'good']
    bad = [r for r in dev if r['category'] != 'good']
    if not good or not bad:
        raise ValueError('Both good and defective development images are required.')
    y = [int(r['category'] != 'good') for r in dev]
    score = [r[key] for r in dev]
    good_flagged = sum(r[key] >= threshold for r in good)
    defect_missed = sum(r[key] < threshold for r in bad)
    per_class = {}
    for category in sorted({r['category'] for r in bad}):
        subset = [r for r in bad if r['category'] == category]
        per_class[category] = {
            'count': len(subset),
            'roc_auc_vs_good': float(roc_auc_score([0]*len(good) + [1]*len(subset),
                                                    [r[key] for r in good + subset])),
            'flagged': sum(r[key] >= threshold for r in subset),
            'missed': sum(r[key] < threshold for r in subset),
        }
    ms = [r[key.replace('_score', '_ms')] for r in dev]
    return dict(roc_auc=float(roc_auc_score(y, score)),
                average_precision=float(average_precision_score(y, score)),
                normal_calibration_count=len(cal), threshold=threshold,
                calibration_flagged=sum(s >= threshold for s in cal),
                good_total=len(good), good_flagged=good_flagged,
                good_not_flagged=len(good)-good_flagged,
                defect_total=len(bad), defect_missed=defect_missed,
                defect_flagged=len(bad)-defect_missed,
                sensitivity=(len(bad)-defect_missed)/len(bad),
                specificity=(len(good)-good_flagged)/len(good),
                median_score_ms=float(np.median(ms)),
                p95_score_ms=float(np.percentile(ms, 95)),
                per_defect_class=per_class)


def run_experiment(data=DATA, output_root=None, baseline_cls=AnomalyDetector,
                   candidate_cls=MultiLayerDetector):
    data = Path(data)
    reference = data / 'train' / 'good' / '002.png'
    fit, val, hashes = normal_split(images(reference.parent), reference)
    test_dir = data / 'test'
    test = [(p, folder.name) for folder in sorted(test_dir.iterdir())
            if folder.is_dir() for p in images(folder)]
    excluded = [p.relative_to(data).as_posix() for p, _ in test if digest(p) in hashes]
    dev = [(p, cat) for p, cat in test if digest(p) not in hashes]
    work = [(p, 'normal_calibration', 'good') for p in val] + [
        (p, 'development_test', cat) for p, cat in dev]
    if not dev:
        raise ValueError('No eligible development images.')
    root = Path(output_root) if output_root is not None else Path(tempfile.gettempdir()) / 'ADAPT_feature_experiment'
    out = root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    rows = [dict(image=p.relative_to(data).as_posix(), split=split, category=cat)
            for p, split, cat in work]
    print(f'Fit {len(fit)} | Calibration {len(val)} | Development {len(dev)}', flush=True)
    print(f'Output: {out}', flush=True)
    with tempfile.TemporaryDirectory(prefix='adapt_feature_fit_') as temp:
        for i, p in enumerate(fit):
            shutil.copyfile(p, Path(temp) / f'{i:05d}{p.suffix.lower()}')
        for key, cls in [('baseline', baseline_cls), ('multilayer', candidate_cls)]:
            print(f'\nFitting {key}...', flush=True)
            detector = cls(device='cpu')
            fitted = detector.fit(temp)
            if fitted != len(fit):
                raise RuntimeError(f'{key}: fitted {fitted}/{len(fit)}; comparison invalid.')
            # One untimed warmup on a fitting image; identical for both models.
            detector.score_image(read_image(fit[0]))
            for i, (p, _, _) in enumerate(work):
                sample = read_image(p)
                start = time.perf_counter()
                score = float(detector.score_image(sample))
                elapsed = (time.perf_counter() - start) * 1000
                if not np.isfinite(score) or score < 0:
                    raise ValueError(f'{key}: invalid score on {p}')
                rows[i][key + '_score'] = score
                rows[i][key + '_ms'] = elapsed
                if (i+1) % 10 == 0 or i+1 == len(work):
                    print(f'{key}: {i+1}/{len(work)}', flush=True)
            del detector
    summary = dict(fit_count=len(fit), calibration_count=len(val), development_count=len(dev),
                   reference=reference.relative_to(data).as_posix(),
                   fit_images=[p.relative_to(data).as_posix() for p in fit],
                   calibration_images=[p.relative_to(data).as_posix() for p in val],
                   excluded_exact_train_duplicates=excluded,
                   torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
                   baseline=summarize(rows, 'baseline_score'),
                   multilayer=summarize(rows, 'multilayer_score'),
                   note='Raw anomaly model only; 95th percentile normal-only calibration. Development comparison, not independent validation. Timing is CPU score call only; not conveyor cycle time.')
    for r in rows:
        for key in ('baseline', 'multilayer'):
            r[key + '_flagged'] = r[key + '_score'] >= summary[key]['threshold']
    with (out / 'feature_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / 'feature_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for key in ('baseline', 'multilayer'):
        s = summary[key]
        print(f"{key}: AUC={s['roc_auc']:.4f}, AP={s['average_precision']:.4f}, threshold={s['threshold']:.4f}, good flagged={s['good_flagged']}/{s['good_total']}, defects missed={s['defect_missed']}/{s['defect_total']}", flush=True)
    print(f'Files saved in: {out}', flush=True)
    return summary


if __name__ == '__main__':
    run_experiment()
