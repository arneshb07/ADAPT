"""ADAPT A6: repair enclosed dark foreground holes without changing image crops.
Run from ADAPT root. Uses existing A1-A5 helpers. Outputs go to TEMP.
Development evidence only; no deployed model or thresholds are modified.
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


def repair_foreground(mask):
    """Fill enclosed dark regions, except a plausible central bore.

    If the bore cannot be identified confidently, preserve the original mask.
    No ground-truth masks or defect labels are used. Exterior-connected missing
    material is deliberately not filled. Only intended for the metal-nut profile.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any() or mask.all():
        return mask.copy(), "uncertain_foreground"
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return mask.copy(), "uncertain_outline"
    contour = contours[0]
    outer = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(outer, [contour], -1, 1, cv2.FILLED)
    area = int(outer.sum())
    if area <= 0:
        return mask.copy(), "uncertain_outline"
    m = cv2.moments(contour)
    if m["m00"] <= 0:
        return mask.copy(), "uncertain_outline"
    cx, cy = m["m10"]/m["m00"], m["m01"]/m["m00"]
    radius = np.sqrt(area/np.pi)
    holes = ((outer > 0) & ~mask).astype(np.uint8)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(holes, connectivity=8)
    candidates = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        hx, hy = centers[i]
        frac = a/area
        # Bore must be substantial, near the outer silhouette center, and
        # actually contain the center (within pixel discretization).
        center_x = int(np.clip(round(cx), 0, mask.shape[1]-1))
        center_y = int(np.clip(round(cy), 0, mask.shape[0]-1))
        if (.03 <= frac <= .40 and np.hypot(hx-cx, hy-cy) <= .25*radius
                and labels[center_y, center_x] == i):
            candidates.append(i)
    if len(candidates) != 1:
        return mask.copy(), "uncertain_bore"
    repaired = (outer > 0) & (labels != candidates[0])
    # Preserve any original foreground pixels even in unusual contour cases.
    repaired |= mask
    return repaired, "repaired" if np.any(repaired & ~mask) else "unchanged"


def candidate_class(base):
    class RepairedForegroundDetector(base):
        @staticmethod
        def _find_foreground_crop(rgb):
            square, bounds, transform, mask = base._find_foreground_crop(rgb)
            repaired, _ = repair_foreground(mask)
            return square, bounds, transform, repaired
    return RepairedForegroundDetector


def run(data=None, output_root=None, baseline_cls=None):
    from accuracy_audit import DATA, images, normal_split, digest, read_image
    from accuracy_feature_experiment import summarize as image_summary
    from accuracy_localization_audit import (read_mask, validate_map, analyze_map,
        calibrated_threshold, save_preview, summarize as pixel_summary, PIXEL_QUANTILE)
    if baseline_cls is None:
        from accuracy_memory_experiment import ForegroundBankDetector
        baseline_cls = ForegroundBankDetector
    data = Path(DATA if data is None else data)
    ref = data/"train"/"good"/"002.png"
    fit, cal, hashes = normal_split(images(ref.parent), ref)
    dev = [(p, folder.name) for folder in sorted((data/"test").iterdir())
           if folder.is_dir() for p in images(folder) if digest(p) not in hashes]
    if not dev:
        raise ValueError("No development images")
    out = (Path(output_root) if output_root else Path(tempfile.gettempdir())/"ADAPT_foreground_experiment") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    work = [(p,"normal_calibration","good") for p in cal]+[(p,"development_test",cat) for p,cat in dev]
    rows = [dict(image=p.relative_to(data).as_posix(),split=split,category=cat) for p,split,cat in work]
    summary = dict(fit_count=len(fit),calibration_count=len(cal),development_count=len(dev),
                   fit_images=[p.relative_to(data).as_posix() for p in fit],
                   calibration_images=[p.relative_to(data).as_posix() for p in cal])
    with tempfile.TemporaryDirectory(prefix="adapt_fg_fit_") as temp:
        for i,p in enumerate(fit):
            shutil.copyfile(p,Path(temp)/f"{i:05d}{p.suffix.lower()}")
        for name, cls in (("baseline",baseline_cls),("repaired",candidate_class(baseline_cls))):
            print(f"Fitting {name}: {len(fit)} normals",flush=True)
            detector = cls(device="cpu")
            if detector.fit(temp)!=len(fit) or len(detector.memory_bank)!=4000:
                raise RuntimeError("Incomplete fit or wrong memory bank size")
            def maps(sample):
                raw=detector._calculate_map(sample)
                return validate_map(raw,detector.last_foreground_mask,sample.shape[:2])
            maps(read_image(fit[0]))
            quantiles=[]
            for i,p in enumerate(cal):
                sample=read_image(p)
                start=time.perf_counter()
                raw,fg=maps(sample)
                rows[i][name+"_score"]=float(detector._score_from_map(raw,fg))
                rows[i][name+"_ms"]=(time.perf_counter()-start)*1000
                quantiles.append(float(np.quantile(raw[fg],PIXEL_QUANTILE)))
            cutoff=calibrated_threshold(quantiles)
            preview=out/name
            preview.mkdir()
            seen=set()
            pixels=[]
            for j,(p,cat) in enumerate(dev):
                i=len(cal)+j
                sample=read_image(p)
                start=time.perf_counter()
                raw,fg=maps(sample)
                rows[i][name+"_score"]=float(detector._score_from_map(raw,fg))
                rows[i][name+"_ms"]=(time.perf_counter()-start)*1000
                # Record candidate mask-repair availability separately from AI.
                if name=="repaired":
                    rgb=detector._load_image(sample)
                    _,_,_,old=baseline_cls._find_foreground_crop(rgb)
                    fixed,status=repair_foreground(old)
                    if not np.array_equal(fixed,fg):
                        raise RuntimeError("Unexpected mask mismatch")
                    rows[i]["repair_status"]=status
                    rows[i]["added_pixels"]=int((fg&~old).sum())
                pixel=dict(image=rows[i]["image"],category=cat,status="ok",error="")
                try:
                    truth=None if cat=="good" else read_mask(data/"ground_truth"/cat/(p.stem+"_mask.png"),sample.shape[:2])
                    display=detector._to_display_map(raw,fg)
                    measures,relative,calibrated=analyze_map(raw,fg,display,cutoff,truth)
                    pixel.update(measures)
                    if cat not in seen:
                        save_preview(preview,p,cat,sample,display,raw,fg,cutoff,relative,calibrated,truth)
                        seen.add(cat)
                except (OSError,ValueError,cv2.error) as exc:
                    pixel.update(status="unavailable",error=str(exc))
                pixels.append(pixel)
                if (j+1)%10==0 or j+1==len(dev):
                    print(f"{name}: {j+1}/{len(dev)}",flush=True)
            for i,pixel in enumerate(pixels,len(cal)):
                rows[i].update({name+"_"+k:v for k,v in pixel.items() if k not in ("image","category")})
            summary[name]=dict(image_metrics=image_summary(rows,name+"_score"),
                               pixel_cutoff=cutoff,pixel_metrics=pixel_summary(pixels),
                               unavailable_masks=sum(r["status"]!="ok" for r in pixels))
            del detector
    summary["repair_status_counts"]={k:sum(r.get("repair_status")==k for r in rows)
                                    for k in sorted({r["repair_status"] for r in rows if "repair_status" in r})}
    summary["note"]="Same crops, feature layers, patch budget and scoring; only foreground mask repair changes training eligibility and score/map masking. Bore heuristic can fall back to original; no repair of exterior-connected gaps. Pixel cutoffs and image cutoffs separately calibrated on normal holdout. Pixel metrics average across images; development evidence only."
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/"foreground_results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    (out/"foreground_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    for name in ("baseline","repaired"):
        m=summary[name]["image_metrics"];q=summary[name]["pixel_metrics"]["defects"]
        print(f"{name}: AUC={m['roc_auc']:.4f}, missed={m['defect_missed']}/{m['defect_total']}, good flagged={m['good_flagged']}/{m['good_total']}, foreground coverage={q['ground_truth_foreground_coverage']}",flush=True)
    print(f"Reports: {out}",flush=True)
    return summary


if __name__=="__main__":
    run()
