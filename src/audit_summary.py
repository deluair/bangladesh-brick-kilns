"""Precision from the visual audit of a random, type-stratified sample of national detections.

Input: the audit table (one row per sampled detection, with column `label` in {kiln, not_kiln, unsure}) and
the national kiln list for the same season. Unsure items count as not-kiln in the headline (conservative) figure.
Per type: Wilson 95% interval. National: stratified estimate weighted by each type's share of detections, with a
Wilson interval computed at the Kish effective sample size.
"""
import json, sys
import numpy as np, pandas as pd

Z = 1.959964


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / d
    return (c - h, c + h)


def summarise(audit, kilns):
    share = kilns["type"].value_counts()
    out = {"per_type": {}, "sample_size": int(len(audit))}
    est, var = 0.0, 0.0
    for t, g in audit.groupby("type"):
        n = len(g); k = int((g.label == "kiln").sum()); u = int((g.label == "unsure").sum())
        p = k / n
        lo, hi = wilson(k, n)
        w = share.get(t, 0) / share.sum()
        est += w * p; var += w**2 * p * (1 - p) / n
        out["per_type"][t] = {"sampled": n, "kiln": k, "unsure": u, "not_kiln": n - k - u,
                              "precision": round(p, 3), "wilson95": [round(lo, 3), round(hi, 3)],
                              "precision_if_unsure_are_kilns": round((k + u) / n, 3),
                              "detections": int(share.get(t, 0)),
                              "adjusted_count": int(round(share.get(t, 0) * p))}
    n_eff = est * (1 - est) / var if var > 0 else len(audit)
    lo, hi = wilson(est * n_eff, n_eff)
    out["national_precision"] = round(est, 3)
    out["national_wilson95_kish"] = [round(lo, 3), round(hi, 3)]
    out["n_effective"] = round(float(n_eff), 1)
    out["detections"] = int(len(kilns))
    out["adjusted_count"] = int(sum(v["adjusted_count"] for v in out["per_type"].values()))
    return out


if __name__ == "__main__":
    audit = pd.read_csv(sys.argv[1]); kilns = pd.read_parquet(sys.argv[2])
    print(json.dumps(summarise(audit, kilns), indent=1))
