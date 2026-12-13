"""ADAPT A5: audit defect localization and compare relative vs calibrated maps.
Run from the ADAPT root. Existing code and dataset are not modified.
Uses the same normal split and foreground-aware detector as A3.
Ground-truth masks are used only for development evaluation, never fitting.
"""
import csv
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

RELATIVE_CUTOFF = 230
PIXEL_QUANTILE = .99
IMAGE_QUANTILE = .95


def read_mask(path, shape):
    if not path.is_file():
        raise FileNotFoundError(f"Missing mask: {path}")
    arr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None or arr.shape != shape:
        raise ValueError(f"Invalid mask or size mismatch: {path}")
    mask = arr > 0
    if not mask.any():
        raise ValueError(f"Empty defect mask: {path}")
    return mask


def validate_map(raw, fg, image_shape):
    raw = np.asarray(raw)
    fg = np.asarray(fg, dtype=bool)
    if raw.shape != image_shape or fg.shape != image_shape or not fg.any():
        raise ValueError("Invalid anomaly map/foreground shape or empty foreground")
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Invalid raw anomaly map")
    return raw, fg


def mask_metrics(pred, truth):
    intersection = int(np.count_nonzero(pred & truth))
    union = int(np.count_nonzero(pred | truth))
    return dict(iou=intersection / union if union else None,
                recall=intersection / int(truth.sum()) if truth.any() else None,
                precision=intersection / int(pred.sum()) if pred.any() else 0.0)


def calibrated_threshold(values):
    if len(values) < 10 or not np.isfinite(values).all():
        raise ValueError("Insufficient valid normal maps")
    threshold = float(np.quantile(values, IMAGE_QUANTILE, method="higher"))
    if threshold <= 0:
        raise ValueError("Degenerate calibration threshold")
    return threshold


def analyze_map(raw, fg, display, cutoff, truth=None):
    relative = (display >= RELATIVE_CUTOFF) & fg
    calibrated = (raw >= cutoff) & fg
    row = dict(foreground_pixels=int(fg.sum()),
               relative_foreground_fraction=float(relative.sum()/fg.sum()),
               calibrated_foreground_fraction=float(calibrated.sum()/fg.sum()))
    if truth is not None:
        row["ground_truth_pixels"] = int(truth.sum())
        row["ground_truth_foreground_coverage"] = float((truth & fg).sum()/truth.sum())
        # Full-image pixel metrics; include pixels outside the model foreground
        # so any defect lost during segmentation is not silently excluded.
        y = truth.ravel()
        if y.any() and not y.all():
            row["pixel_roc_auc"] = float(roc_auc_score(y, raw.ravel()))
            row["pixel_average_precision"] = float(average_precision_score(y, raw.ravel()))
        for key, pred in (("relative", relative), ("calibrated", calibrated)):
            for name, value in mask_metrics(pred, truth).items():
                row[key + "_" + name] = value
    return row, relative, calibrated


def save_preview(out, path, category, sample, display, raw, fg, cutoff, relative, calibrated, truth):
    """Example panel: original, relative heatmap, fixed-scale map, both masks, GT."""
    def heat(gray):
        color = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        color[~fg] = 0
        return color
    # Same absolute colour scale across images. Red end = calibration cutoff
    # or above, not a confirmed defect or calibrated probability.
    fixed = np.clip(raw / cutoff, 0, 1)
    fixed = np.rint(fixed * 255).astype(np.uint8)
    def binary(mask):
        return cv2.cvtColor(mask.astype(np.uint8)*255, cv2.COLOR_GRAY2BGR)
    blank = np.zeros_like(fg) if truth is None else truth
    panels = [("Original", sample), ("Relative heatmap", heat(display)),
              ("Fixed-scale heatmap", heat(fixed)), ("Relative >= 230", binary(relative)),
              ("Calibrated mask", binary(calibrated)),
              ("GT (good: empty)" if category == "good" else "Ground truth", binary(blank))]
    tiles = []
    for label, panel in panels:
        tile = cv2.resize(panel, (300, 300), interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25,25,25))
        cv2.putText(tile, label, (8,22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(tile)
    board = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    filename = out / f"{category}_{path.stem}_localization.png"
    ok, encoded = cv2.imencode(".png", board)
    if not ok:
        raise RuntimeError("Cannot encode preview")
    filename.write_bytes(encoded.tobytes())


def summarize(rows):
    def mean(key, rr):
        vals = [r[key] for r in rr if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    good = [r for r in rows if r["category"] == "good"]
    defects = [r for r in rows if r["category"] != "good"]
    valid = [r for r in defects if r["status"] == "ok"]
    def defect_stats(rr):
        vv = [r for r in rr if r["status"] == "ok"]
        keys = ["pixel_roc_auc", "pixel_average_precision", "ground_truth_foreground_coverage",
                "relative_iou", "calibrated_iou", "relative_recall", "calibrated_recall",
                "relative_precision", "calibrated_precision"]
        return dict(total=len(rr), valid=len(vv), **{key:mean(key,vv) for key in keys})
    return dict(good_count=len(good), good_valid=sum(r["status"]=="ok" for r in good),
                good_mean_relative_foreground_fraction=mean("relative_foreground_fraction",good),
                good_mean_calibrated_foreground_fraction=mean("calibrated_foreground_fraction",good),
                defects=defect_stats(defects),
                per_defect_class={c:defect_stats([r for r in defects if r["category"]==c])
                                  for c in sorted({r["category"] for r in defects})})


def run(data=None, output_root=None, detector_cls=None):
    from accuracy_audit import DATA, images, normal_split, digest, read_image
    if detector_cls is None:
        from accuracy_memory_experiment import ForegroundBankDetector
        detector_cls = ForegroundBankDetector
    data = Path(DATA if data is None else data)
    ref = data / "train" / "good" / "002.png"
    fit, cal, hashes = normal_split(images(ref.parent), ref)
    dev = [(p, folder.name) for folder in sorted((data/"test").iterdir())
           if folder.is_dir() for p in images(folder) if digest(p) not in hashes]
    if not dev:
        raise ValueError("No eligible development images")
    root = Path(output_root) if output_root else Path(tempfile.gettempdir()) / "ADAPT_localization_audit"
    out = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Fit {len(fit)} | Calibration {len(cal)} | Development {len(dev)}", flush=True)
    detector = detector_cls(device="cpu")
    with tempfile.TemporaryDirectory(prefix="adapt_localization_fit_") as temp:
        for i,p in enumerate(fit):
            shutil.copyfile(p, Path(temp)/f"{i:05d}{p.suffix.lower()}")
        if detector.fit(temp) != len(fit) or len(detector.memory_bank) != 4000:
            raise RuntimeError("Incomplete fitting or wrong patch budget")
    def get_maps(sample):
        raw = detector._calculate_map(sample)
        raw, fg = validate_map(raw, detector.last_foreground_mask, sample.shape[:2])
        display = detector._to_display_map(raw, fg)
        return raw, fg, display
    normal_quantiles = []
    for i,p in enumerate(cal):
        raw,fg,_ = get_maps(read_image(p))
        normal_quantiles.append(float(np.quantile(raw[fg], PIXEL_QUANTILE)))
        if (i+1)%10 == 0 or i+1 == len(cal):
            print(f"Calibrating maps: {i+1}/{len(cal)}", flush=True)
    cutoff = calibrated_threshold(normal_quantiles)
    print(f"Fixed raw-map cutoff: {cutoff:.6f}", flush=True)
    rows = []
    examples = set()
    for i,(p,category) in enumerate(dev):
        row = dict(image=p.relative_to(data).as_posix(), category=category, status="ok", error="")
        try:
            sample = read_image(p)
            raw,fg,display = get_maps(sample)
            truth = None if category == "good" else read_mask(
                data/"ground_truth"/category/(p.stem+"_mask.png"), sample.shape[:2])
            metrics, relative, calibrated = analyze_map(raw, fg, display, cutoff, truth)
            row.update(metrics)
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            row.update(status="unavailable", error=str(exc))
        else:
            if category not in examples:
                save_preview(out,p,category,sample,display,raw,fg,cutoff,relative,calibrated,truth)
                examples.add(category)
        rows.append(row)
        if (i+1)%10 == 0 or i+1 == len(dev):
            print(f"Evaluating maps: {i+1}/{len(dev)}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out/"localization_results.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(fit_count=len(fit), calibration_count=len(cal), development_count=len(dev),
                   fit_images=[p.relative_to(data).as_posix() for p in fit],
                   calibration_images=[p.relative_to(data).as_posix() for p in cal],
                   raw_pixel_cutoff=cutoff, relative_display_cutoff=RELATIVE_CUTOFF,
                   calibration_pixel_quantile=PIXEL_QUANTILE, calibration_image_quantile=IMAGE_QUANTILE,
                   calibration_image_quantiles=normal_quantiles,
                   unavailable_count=sum(r["status"]!="ok" for r in rows),
                   metrics=summarize(rows),
                   note="Same foreground-bank model; no model or image decision changes. "
                        "Per-image pixel AUC/AP averaged across valid defective images; full image evaluated. "
                        "Fixed cutoff derived only from normal calibration maps; not a guaranteed false-positive rate. "
                        "Relative >=230 is an illustrative display cutoff, not a matched operating point. "
                        "Masks are development evidence only. Missing/invalid masks are unavailable, not negatives.")
    (out/"localization_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary["metrics"],indent=2),flush=True)
    print(f"Unavailable: {summary['unavailable_count']} | Reports: {out}",flush=True)
    return summary


if __name__ == "__main__":
    run()
