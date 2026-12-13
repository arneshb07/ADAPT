"""ADAPT A3: compare random all-patch memory bank with foreground-only bank.

Run from ADAPT root with accuracy_audit.py and accuracy_feature_experiment.py.
No existing source files are modified; reports are written to TEMP.
"""
import csv
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from accuracy_audit import DATA, images, normal_split, digest, read_image
from accuracy_feature_experiment import MultiLayerDetector, summarize


def foreground_patch_mask(foreground, transform, feature_size):
    """Map original foreground onto the square canvas and then to patch grid."""
    x0, y0, x1, y1, pad_x, pad_y, side = transform
    canvas = np.zeros((side, side), dtype=np.float32)
    canvas[pad_y:pad_y+y1-y0, pad_x:pad_x+x1-x0] = foreground[y0:y1, x0:x1]
    fh, fw = feature_size
    occupancy = cv2.resize(canvas, (fw, fh), interpolation=cv2.INTER_AREA)
    return (occupancy >= 0.5).reshape(-1)


class ForegroundBankDetector(MultiLayerDetector):
    """Change only fitting patch eligibility; retain the original score/map path."""
    _building_bank = False

    def fit(self, training_folder):
        self._building_bank = True
        try:
            return super().fit(training_folder)
        finally:
            self._building_bank = False

    @torch.inference_mode()
    def _extract_features(self, image):
        patches, grid, size, transform, mask = super()._extract_features(image)
        if self._building_bank:
            eligible = foreground_patch_mask(mask, transform, grid)
            if not eligible.any():
                raise ValueError('No foreground-dominated fitting patches')
            patches = patches[torch.from_numpy(eligible).to(patches.device)]
        return patches, grid, size, transform, mask


def run_experiment(data=DATA, output_root=None, baseline_cls=MultiLayerDetector,
                   candidate_cls=ForegroundBankDetector):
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
    root = Path(output_root) if output_root is not None else Path(tempfile.gettempdir()) / 'ADAPT_memory_experiment'
    out = root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    rows = [dict(image=p.relative_to(data).as_posix(), split=split, category=cat)
            for p, split, cat in work]
    print(f'Fit {len(fit)} | Calibration {len(val)} | Development {len(dev)}', flush=True)
    print(f'Output: {out}', flush=True)
    with tempfile.TemporaryDirectory(prefix='adapt_memory_fit_') as temp:
        for i, p in enumerate(fit):
            shutil.copyfile(p, Path(temp) / f'{i:05d}{p.suffix.lower()}')
        for key, cls in [('baseline', baseline_cls), ('foreground_bank', candidate_cls)]:
            print(f'\nFitting {key}...', flush=True)
            detector = cls(device='cpu')
            fitted = detector.fit(temp)
            if fitted != len(fit):
                raise RuntimeError(f'{key}: fitted {fitted}/{len(fit)}; comparison invalid.')
            if len(detector.memory_bank) != 4000:
                raise RuntimeError(f'{key}: memory bank did not reach 4000 patches; comparison invalid.')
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
                   foreground_bank=summarize(rows, 'foreground_bank_score'),
                   patch_budget=4000, foreground_min_fraction=0.5, note='Raw anomaly model only; both models use layer1+layer2. Candidate filters fitting patches by foreground occupancy; scoring unchanged; 95th percentile normal-only calibration. Development comparison, not independent validation. Timing is CPU score call only; not conveyor cycle time.')
    for r in rows:
        for key in ('baseline', 'foreground_bank'):
            r[key + '_flagged'] = r[key + '_score'] >= summary[key]['threshold']
    with (out / 'memory_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / 'memory_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for key in ('baseline', 'foreground_bank'):
        s = summary[key]
        print(f"{key}: AUC={s['roc_auc']:.4f}, AP={s['average_precision']:.4f}, threshold={s['threshold']:.4f}, good flagged={s['good_flagged']}/{s['good_total']}, defects missed={s['defect_missed']}/{s['defect_total']}", flush=True)
    print(f'Files saved in: {out}', flush=True)
    return summary


if __name__ == '__main__':
    run_experiment()
