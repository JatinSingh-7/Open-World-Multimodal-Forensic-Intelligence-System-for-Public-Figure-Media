"""Exact pure-Python classification, calibration, temporal localization, and CI metrics."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

from src.calibration.calibrator import compute_brier_score, compute_ece


def confusion_matrix_at_threshold(
    probs: list[float], labels: list[int], threshold: float = 0.5
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for p, y in zip(probs, labels):
        pred = 1 if p >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Exact AUROC via Mann-Whitney U statistic with average tie ranks."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    indexed = sorted(zip(scores, labels), key=lambda x: x[0])
    ranks = [0.0] * len(indexed)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(r for r, (_, y) in zip(ranks, indexed) if y == 1)
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(auc, 6)


def compute_auprc(scores: list[float], labels: list[int]) -> float | None:
    """Average Precision (AUPRC) sorted descending by score."""
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return None
    ordered = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    for _, y in ordered:
        if y == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / float(tp + fp)
        recall = tp / float(n_pos)
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    return round(ap, 6)


def compute_eer(scores: list[float], labels: list[int]) -> float | None:
    """Equal Error Rate where FPR ≈ FNR (higher score = more fake/positive)."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    thresholds = sorted(set(scores))
    best_diff = float("inf")
    best_eer = 0.5
    for thr in thresholds:
        fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= thr)
        fn = sum(1 for s, y in zip(scores, labels) if y == 1 and s < thr)
        fpr = fp / n_neg
        fnr = fn / n_pos
        diff = abs(fpr - fnr)
        if diff < best_diff:
            best_diff = diff
            best_eer = 0.5 * (fpr + fnr)
    return round(best_eer, 6)


def bootstrap_ci(
    scores: list[float],
    labels: list[int],
    metric_fn: Any,
    n_bootstrap: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | None]:
    rng = random.Random(seed)
    n = len(labels)
    vals: list[float] = []
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        bs_scores = [scores[i] for i in idxs]
        bs_labels = [labels[i] for i in idxs]
        v = metric_fn(bs_scores, bs_labels)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return {"low": None, "high": None}
    vals.sort()
    lo_i = max(0, int(math.floor((alpha / 2.0) * len(vals))))
    hi_i = min(len(vals) - 1, int(math.floor((1.0 - alpha / 2.0) * len(vals))))
    return {"low": round(vals[lo_i], 6), "high": round(vals[hi_i], 6)}


def compute_classification_metrics(
    probs: list[float],
    labels: list[int],
    threshold: float = 0.5,
    with_ci: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length.")
    cm = confusion_matrix_at_threshold(probs, labels, threshold=threshold)
    auroc = compute_auroc(probs, labels)
    auprc = compute_auprc(probs, labels)
    eer = compute_eer(probs, labels)
    brier = round(compute_brier_score(probs, labels), 6)
    ece = round(compute_ece(probs, labels), 6)
    out: dict[str, Any] = {
        "n_samples": len(labels),
        "auroc": auroc,
        "auprc": auprc,
        "eer": eer,
        "brier": brier,
        "ece": ece,
        **cm,
    }
    if with_ci:
        out["auroc_ci95"] = bootstrap_ci(probs, labels, compute_auroc, seed=seed)
        out["auprc_ci95"] = bootstrap_ci(probs, labels, compute_auprc, seed=seed)
    return out


def compute_sliced_metrics(
    rows: list[dict[str, Any]],
    group_key: str,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        k = str(row.get(group_key) or "unknown")
        buckets[k].append(row)
    return {
        k: compute_classification_metrics(
            [float(r["prob"]) for r in items],
            [int(r["label"]) for r in items],
            threshold=threshold,
        )
        for k, items in sorted(buckets.items())
    }


def temporal_iou(seg_a: tuple[float, float], seg_b: tuple[float, float]) -> float:
    inter = max(0.0, min(seg_a[1], seg_b[1]) - max(seg_a[0], seg_b[0]))
    union = max(seg_a[1], seg_b[1]) - min(seg_a[0], seg_b[0])
    return inter / union if union > 0.0 else 0.0


def compute_temporal_localization_metrics(
    predictions_by_video: dict[str, list[tuple[float, float, float]]],  # vid -> [(start, end, score)]
    ground_truth_by_video: dict[str, list[tuple[float, float]]],
    iou_thresholds: tuple[float, ...] = (0.5, 0.75, 0.95),
    ar_limits: tuple[int, ...] = (10, 20, 50, 100),
) -> dict[str, Any]:
    """Compute Temporal AP@IoU, AR@K, and boundary MAE (LAV-DF-compatible convention)."""
    total_gt = sum(len(v) for v in ground_truth_by_video.values())
    if total_gt == 0:
        return {"total_gt_segments": 0, "ap": {}, "ar": {}, "boundary_mae_sec": None}

    all_preds: list[tuple[str, float, float, float]] = []
    for vid, segs in predictions_by_video.items():
        for s, e, sc in segs:
            all_preds.append((vid, float(s), float(e), float(sc)))
    all_preds.sort(key=lambda x: x[3], reverse=True)

    ap_results: dict[str, float] = {}
    boundary_errs: list[float] = []
    for thr in iou_thresholds:
        matched: dict[str, set[int]] = defaultdict(set)
        tp = 0
        fp = 0
        ap = 0.0
        prev_rec = 0.0
        for vid, ps, pe, _ in all_preds:
            gts = ground_truth_by_video.get(vid, [])
            best_iou = 0.0
            best_gi = -1
            for gi, (gs, ge) in enumerate(gts):
                if gi in matched[vid]:
                    continue
                iou = temporal_iou((ps, pe), (gs, ge))
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= thr:
                matched[vid].add(best_gi)
                tp += 1
                if thr == iou_thresholds[0]:
                    gs, ge = gts[best_gi]
                    boundary_errs.append(0.5 * (abs(ps - gs) + abs(pe - ge)))
            else:
                fp += 1
            prec = tp / float(tp + fp)
            rec = tp / float(total_gt)
            ap += prec * (rec - prev_rec)
            prev_rec = rec
        ap_results[f"AP@{thr}"] = round(ap, 6)

    ar_results: dict[str, float] = {}
    for k in ar_limits:
        rec_sum = 0.0
        for thr in iou_thresholds:
            hits = 0
            for vid, gts in ground_truth_by_video.items():
                preds = sorted(predictions_by_video.get(vid, []), key=lambda x: x[2], reverse=True)[:k]
                used: set[int] = set()
                for gi, gt_seg in enumerate(gts):
                    for pi, (ps, pe, _) in enumerate(preds):
                        if pi in used:
                            continue
                        if temporal_iou((ps, pe), gt_seg) >= thr:
                            used.add(pi)
                            hits += 1
                            break
            rec_sum += hits / float(total_gt)
        ar_results[f"AR@{k}"] = round(rec_sum / len(iou_thresholds), 6)

    return {
        "total_gt_segments": total_gt,
        "ap": ap_results,
        "ar": ar_results,
        "boundary_mae_sec": round(sum(boundary_errs) / len(boundary_errs), 4) if boundary_errs else None,
    }
