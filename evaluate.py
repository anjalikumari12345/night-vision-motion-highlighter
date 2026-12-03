"""Measure the pipeline on synthetic scenes.

1. Tune a few parameters on tuning scenes (seed 1).
2. Report baseline vs tuned pipeline on held-out scenes (seed 2).
3. Compare the edge detectors on the held-out scenes.

Usage: python evaluate.py            (writes results/metrics.json)
       python evaluate.py --reuse    (reuse the tuned parameters from the last run)
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from nightvision import EDGE_DETECTORS, MotionHighlighter, Params, detect_edges, preprocess
from nightvision.synthetic import make_scene

# Baseline = plain frame subtraction: no blur, no CLAHE, no morphology.
BASELINE = Params(blur_ksize=0, use_clahe=False, use_morph=False, diff_thresh=25)
MOVING = ("wildlife", "human")


def prf(pred: np.ndarray, truth: np.ndarray) -> tuple[int, int, int]:
    p, t = pred > 0, truth > 0
    return int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())  # tp, fp, fn


def f1_from(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def score_scene(kind: str, params: Params, seed: int) -> dict:
    """Pixel-level detection quality of the motion mask on one scene."""
    frames, masks = make_scene(kind, seed=seed)
    hl = MotionHighlighter(params)
    tp = fp = fn = 0
    flagged = total = 0
    for i, (frame, truth) in enumerate(zip(frames, masks)):
        _, mask, _ = hl.process(frame)
        if i < params.frame_gap:
            continue
        a, b, c = prf(mask, truth)
        tp, fp, fn = tp + a, fp + b, fn + c
        flagged += int((mask > 0).sum())
        total += mask.size
    out = f1_from(tp, fp, fn)
    out["flagged_pixel_rate"] = round(flagged / total, 5)
    return out


def summarise(params: Params, seed: int) -> dict:
    per = {k: score_scene(k, params, seed) for k in ("wildlife", "human", "static")}
    mean_f1 = float(np.mean([per[k]["f1"] for k in MOVING]))
    return {"mean_f1": round(mean_f1, 4), "false_alarm_rate": per["static"]["flagged_pixel_rate"], "scenes": per}


def tune(seed: int) -> Params:
    """Small grid search. Objective: mean F1 on moving scenes minus false alarms on the static scene."""
    grid = itertools.product(
        (5, 7),               # blur_ksize
        (2.0, 3.0),           # clip_limit
        (1, 2, 4),            # frame_gap
        (10, 15, 20),         # diff_thresh
        (3,),                 # morph_ksize
        (2, 3),               # dilate_iter
    )
    best, best_score = None, -1.0
    for blur, clip, gap, thr, mk, dil in grid:
        p = Params(blur_ksize=blur, clip_limit=clip, frame_gap=gap, diff_thresh=thr, morph_ksize=mk, dilate_iter=dil)
        s = summarise(p, seed)
        score = s["mean_f1"] - s["false_alarm_rate"]
        if score > best_score:
            best, best_score = p, score
    return best


def compare_detectors(params: Params, seed: int, tolerance: int = 2, detectors=EDGE_DETECTORS) -> dict:
    """Edge quality: how well the moving edges (edges inside the motion mask)
    match the true object outline. Timing is for the edge detector alone."""
    results = {}
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    for det in detectors:
        tp = fp = fn = 0
        elapsed, n = 0.0, 0
        for kind in MOVING:
            frames, masks = make_scene(kind, seed=seed)
            hl = MotionHighlighter(replace(params, detector=det))
            for i, (frame, truth) in enumerate(zip(frames, masks)):
                _, _, edges = hl.process(frame)
                gray = preprocess(frame, params)
                start = time.perf_counter()
                detect_edges(gray, det, params)
                elapsed += time.perf_counter() - start
                n += 1
                if i < params.frame_gap:
                    continue
                outline = cv2.morphologyEx(truth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                band = cv2.dilate(outline, kernel)            # outline with a pixel tolerance
                tp += int(((edges > 0) & (band > 0)).sum())
                fp += int(((edges > 0) & (band == 0)).sum())
                # an outline pixel is "found" if an edge lies within the tolerance
                near_edge = cv2.dilate(edges, kernel)
                fn += int(((outline > 0) & (near_edge == 0)).sum())
        r = f1_from(tp, fp, fn)
        r["ms_per_frame"] = round(1000 * elapsed / n, 3)
        results[det] = r
    return results


def tune_canny(params: Params, seed: int) -> Params:
    """Pick Canny thresholds on the tuning scenes. Defaults meant for daylight are too high for dark frames."""
    best, best_f1 = params, -1.0
    for low, high in ((10, 30), (15, 45), (20, 60), (30, 90), (50, 150)):
        p = replace(params, canny_low=low, canny_high=high)
        f1 = compare_detectors(p, seed, detectors=("canny",))["canny"]["f1"]
        if f1 > best_f1:
            best, best_f1 = p, f1
    return best


def main() -> None:
    previous = Path("results/metrics.json")
    if "--reuse" in sys.argv and previous.exists():      # skip the slow grid search
        tuned = Params(**json.loads(previous.read_text())["tuned_params"])
    else:
        tuned = tune(seed=1)
    tuned = tune_canny(tuned, seed=1)
    report = {
        "note": "Synthetic scenes; tuned on seed 1, reported on held-out seed 2.",
        "tuned_params": asdict(tuned),
        "baseline": summarise(BASELINE, seed=2),
        "tuned": summarise(tuned, seed=2),
        "ablation": {
            "no_clahe": summarise(replace(tuned, use_clahe=False), seed=2),
            "no_morphology": summarise(replace(tuned, use_morph=False), seed=2),
            "no_blur": summarise(replace(tuned, blur_ksize=0), seed=2),
        },
        "edge_detectors": compare_detectors(tuned, seed=2),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
