"""Precision from the visual audit of a random, type-stratified sample of national detections.

Input: the audit table (one row per sampled detection, with column `label` in {kiln, not_kiln, unsure}) and
the national kiln list for the same season. Unsure items count as not-kiln in the headline (conservative) figure.
Per type: Wilson 95% interval. National: stratified estimate weighted by each type's share of detections, with a
Wilson interval computed at the Kish effective sample size.
"""
import argparse
import json

import numpy as np
import pandas as pd

Z = 1.959964
VALID_LABELS = frozenset({"kiln", "not_kiln", "unsure"})


def wilson(k, n):
    if not (np.isfinite(k) and np.isfinite(n)):
        raise ValueError("wilson inputs k and n must be finite")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return (float("nan"),) * 2
    if k < -1e-12 or k > n + 1e-12:
        raise ValueError(f"k must lie in [0, n], got k={k}, n={n}")
    p = float(np.clip(k / n, 0.0, 1.0))
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * np.sqrt(max(0.0, p * (1 - p) / n + Z**2 / (4 * n**2))) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def summarise(audit, kilns):
    if not audit.empty:
        if audit["type"].isna().any():
            raise ValueError("audit table contains missing 'type' values")
        labels = set(audit["label"].dropna().unique())
        if audit["label"].isna().any() or not labels.issubset(VALID_LABELS):
            invalid = sorted(labels - VALID_LABELS)
            raise ValueError(f"audit labels must be in {sorted(VALID_LABELS)}, got invalid={invalid}")
    if not kilns.empty and kilns["type"].isna().any():
        raise ValueError("detections table contains missing 'type' values")
    share = kilns["type"].value_counts()
    total_dets = int(share.sum())
    out = {"per_type": {}, "sample_size": len(audit)}
    est, var, var_fpc = 0.0, 0.0, 0.0
    sum_w, sum_w2_over_n = 0.0, 0.0
    audited_types = set()
    for t, g in audit.groupby("type"):
        audited_types.add(t)
        n = len(g)
        k = int((g.label == "kiln").sum())
        u = int((g.label == "unsure").sum())
        p = k / n
        lo, hi = wilson(k, n)
        det_t = int(share.get(t, 0))
        w = det_t / total_dets if total_dets > 0 else 0.0
        est += w * p
        var += w**2 * p * (1 - p) / n
        if w > 0.0:
            sum_w += w
            sum_w2_over_n += (w**2) / n
        if det_t > 0 and n > 1:
            fpc = max(0.0, (det_t - n) / det_t)
            var_fpc += (det_t**2) * fpc * p * (1 - p) / (n - 1)
        out["per_type"][t] = {
            "sampled": n,
            "kiln": k,
            "unsure": u,
            "not_kiln": n - k - u,
            "precision": round(p, 3),
            "wilson95": [round(lo, 3), round(hi, 3)],
            "precision_if_unsure_are_kilns": round((k + u) / n, 3),
            "detections": det_t,
            "adjusted_count": round(det_t * p),
        }
    unaudited = {str(t): int(c) for t, c in share.items() if t not in audited_types}
    out["unaudited_detection_types"] = unaudited
    if total_dets == 0 or len(audit) == 0 or sum_w == 0.0:
        out["national_precision"] = None
        out["national_wilson95_kish"] = [None, None]
        out["n_effective"] = 0.0
        out["detections"] = len(kilns)
        out["adjusted_count"] = 0
        out["adjusted_count_exact"] = 0.0
        out["adjusted_count_wilson95_kish"] = [0, 0]
        out["stratified_se_fpc"] = 0.0
        return out
    n_eff = est * (1 - est) / var if var > 0 else (sum_w**2) / sum_w2_over_n
    lo, hi = wilson(est * n_eff, n_eff)
    out["national_precision"] = round(est, 3)
    out["national_wilson95_kish"] = [round(lo, 3), round(hi, 3)]
    out["n_effective"] = round(float(n_eff), 1)
    out["detections"] = len(kilns)
    out["adjusted_count"] = sum(v["adjusted_count"] for v in out["per_type"].values())
    out["adjusted_count_exact"] = round(total_dets * est, 2)
    out["adjusted_count_wilson95_kish"] = [round(total_dets * lo), round(total_dets * hi)]
    out["stratified_se_fpc"] = round(float(np.sqrt(var_fpc)), 2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compute type-stratified audit precision and Kish Wilson 95% CI.")
    ap.add_argument("audit_csv", help="Path to audit_<season>.csv")
    ap.add_argument("detections_parquet", help="Path to detections_<season>.parquet")
    args = ap.parse_args(argv)
    audit = pd.read_csv(args.audit_csv)
    kilns = pd.read_parquet(args.detections_parquet)
    print(json.dumps(summarise(audit, kilns), indent=1))


if __name__ == "__main__":
    main()
