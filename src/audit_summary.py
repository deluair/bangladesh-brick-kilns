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


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / d
    return (float(c - h), float(c + h))


def summarise(audit, kilns):
    share = kilns["type"].value_counts()
    total_dets = int(share.sum())
    out = {"per_type": {}, "sample_size": len(audit)}
    est, var = 0.0, 0.0
    for t, g in audit.groupby("type"):
        n = len(g)
        k = int((g.label == "kiln").sum())
        u = int((g.label == "unsure").sum())
        p = k / n
        lo, hi = wilson(k, n)
        det_t = int(share.get(t, 0))
        w = det_t / total_dets if total_dets > 0 else 0.0
        est += w * p
        var += w**2 * p * (1 - p) / n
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
    n_eff = est * (1 - est) / var if var > 0 else len(audit)
    lo, hi = wilson(est * n_eff, n_eff)
    out["national_precision"] = round(est, 3)
    out["national_wilson95_kish"] = [round(lo, 3), round(hi, 3)]
    out["n_effective"] = round(float(n_eff), 1)
    out["detections"] = len(kilns)
    out["adjusted_count"] = sum(v["adjusted_count"] for v in out["per_type"].values())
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
