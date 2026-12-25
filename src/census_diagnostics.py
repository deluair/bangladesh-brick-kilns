"""Design-based statistical inference, post-stratification variance, spatial concentration, and calibration diagnostics.

All quantities are computed deterministically from the committed release tables in data/ without altering the
SHA-256-locked v0.1.0 outputs.

References
----------
- Cochran, W. G. (1977). Sampling Techniques (3rd ed.), Theorem 5.3 (FPC stratified variance), eq. 5.15
  (Satterthwaite effective degrees of freedom), and eq. 5A.42 (post-stratification unconditional variance).
- Holt, D., & Smith, T. M. F. (1979). Post stratification. JRSS Series A, 142(1), 33-46.
- Särndal, C.-E., Swensson, B., & Wretman, J. (1992). Model Assisted Survey Sampling, §7.6 (conditional FPC
  post-stratification variance, eq. 7.6.5).

usage: python src/census_diagnostics.py [--data-dir data] [--seasons 2024-25 2018-19]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from audit_summary import VALID_LABELS, summarise
from release_table import MIN_CELL

Z95 = float(norm.ppf(0.975))
GREATER_DHAKA_DISTRICTS = frozenset(
    {"Dhaka", "Gazipur", "Narayanganj", "Munshiganj", "Manikganj", "Tangail", "Narsingdi"}
)


def _validate_labels(series):
    if series.isna().any():
        raise ValueError("audit labels contain missing values")
    found = set(series.unique())
    if not found.issubset(VALID_LABELS):
        raise ValueError(f"unexpected audit labels: {sorted(found - VALID_LABELS)}")


def _bool_mask(series, name):
    """Return a strict numpy bool array from a boolean-like Series, rejecting nulls or non-booleans."""
    if series.isna().any():
        raise ValueError(f"detections table contains missing '{name}' values")
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    vals = series.tolist()
    if not all(isinstance(v, (bool, np.bool_)) for v in vals):
        raise ValueError(f"'{name}' column must contain boolean values only")
    return np.asarray(vals, dtype=bool)


def stratified_fpc_inference(audit_df, detections_df):
    """Exact Cochran (1977) FPC stratified variance and Satterthwaite Student-t 95% CI."""
    if not audit_df.empty:
        if audit_df["type"].isna().any():
            raise ValueError("audit table contains missing 'type' values")
        _validate_labels(audit_df["label"])
    if not detections_df.empty and detections_df["type"].isna().any():
        raise ValueError("detections table contains missing 'type' values")
    base = summarise(audit_df, detections_df)
    share = detections_df["type"].value_counts()
    total_dets = int(share.sum())
    if total_dets == 0 or audit_df.empty or base["national_precision"] is None:
        return {
            "estimator": "type_stratified",
            "detections": total_dets,
            "total_exact": 0.0,
            "total_rounded": 0,
            "precision_exact": None,
            "se_fpc": 0.0,
            "variance_fpc": 0.0,
            "satterthwaite_df": None,
            "ci95_normal": [0.0, 0.0],
            "ci95_t": [0.0, 0.0],
            "ci95_kish_wilson": [0, 0],
            "n_effective_kish": 0.0,
            "per_type": {},
        }

    total_est = 0.0
    var_total = 0.0
    denom_df = 0.0
    per_type = {}
    for typ, grp in audit_df.groupby("type"):
        n_h = len(grp)
        k_h = int((grp["label"] == "kiln").sum())
        p_h = k_h / n_h
        n_pop = int(share.get(typ, 0))
        t_h = n_pop * p_h
        if n_pop > 0 and n_h > 1:
            fpc_h = max(0.0, (n_pop - n_h) / n_pop)
            v_h = (n_pop**2) * fpc_h * p_h * (1.0 - p_h) / (n_h - 1)
        else:
            fpc_h = 0.0
            v_h = 0.0
        total_est += t_h
        var_total += v_h
        if v_h > 0 and n_h > 1:
            denom_df += (v_h**2) / (n_h - 1)
        per_type[str(typ)] = {
            "N_h": n_pop,
            "n_h": n_h,
            "k_h": k_h,
            "precision": round(p_h, 4),
            "fpc": round(fpc_h, 4),
            "total": round(t_h, 2),
            "se_fpc": round(float(np.sqrt(v_h)), 2),
        }

    se = float(np.sqrt(var_total))
    df_eff = float((var_total**2) / denom_df) if denom_df > 0 else None
    t_crit = float(student_t.ppf(0.975, df=df_eff)) if df_eff is not None else Z95
    lo_n, hi_n = max(0.0, total_est - Z95 * se), min(float(total_dets), total_est + Z95 * se)
    lo_t, hi_t = max(0.0, total_est - t_crit * se), min(float(total_dets), total_est + t_crit * se)
    return {
        "estimator": "type_stratified",
        "detections": total_dets,
        "total_exact": round(total_est, 2),
        "total_rounded": int(base["adjusted_count"]),
        "precision_exact": round(total_est / total_dets, 6),
        "se_fpc": round(se, 2),
        "variance_fpc": round(var_total, 2),
        "satterthwaite_df": round(df_eff, 2) if df_eff is not None else None,
        "ci95_normal": [round(lo_n, 1), round(hi_n, 1)],
        "ci95_t": [round(lo_t, 1), round(hi_t, 1)],
        "ci95_kish_wilson": base["adjusted_count_wilson95_kish"],
        "n_effective_kish": base["n_effective"],
        "per_type": per_type,
    }


def post_stratified_inference(detections_df, min_cell=MIN_CELL):
    """Exact post-stratified (type x in_skdb_footprint) variance with MIN_CELL fallback covariance.

    Computes both standard design-based variance estimators without double-counting the O(1/n_t^2) term:
    1. Conditional FPC variance (Holt & Smith 1979; Särndal et al. 1992, eq. 7.6.5), evaluated at the
       realized post-stratum sample sizes n_{t,f} (also unconditionally unbiased for Var(T_hat)), with
       exact linear-combination covariance when one cell falls back to its parent type.
    2. Cochran's (1977, eq. 5A.42) unconditional approximation: proportional-allocation leading term
       at expected cell sizes E[n_{t,f}] = n_t * W_{t,f}, plus the finite-population O(1/n_t^2)
       random-cell-size penalty.
    """
    if min_cell < 1:
        raise ValueError(f"min_cell must be >= 1, got {min_cell}")
    total_dets = len(detections_df)
    if total_dets > 0:
        if detections_df["type"].isna().any():
            raise ValueError("detections table contains missing 'type' values")
        fp_all = _bool_mask(detections_df["in_skdb_footprint"], "in_skdb_footprint")
        detections_df = detections_df.assign(in_skdb_footprint=fp_all)
    audited = detections_df[detections_df["audit_item"].notna()].copy()
    if total_dets == 0 or audited.empty:
        return {
            "estimator": "post_stratified",
            "min_cell": min_cell,
            "detections": total_dets,
            "audited": len(audited),
            "total_exact": 0.0,
            "total_from_4dp_weights": 0.0,
            "weight_rounding_delta": 0.0,
            "se_conditional_fpc": 0.0,
            "se_unconditional_cochran": 0.0,
            "variance_conditional_fpc": 0.0,
            "variance_proportional_fpc": 0.0,
            "variance_random_cell_penalty": 0.0,
            "variance_unconditional_cochran": 0.0,
            "ci95_conditional_normal": [0.0, 0.0],
            "ci95_unconditional_normal": [0.0, 0.0],
            "per_type": {},
        }
    _validate_labels(audited["audit_label"])
    audited["ok"] = (audited["audit_label"] == "kiln").astype(float)

    total_exact = 0.0
    var_cond = 0.0
    var_prop = 0.0
    var_rand_penalty = 0.0
    per_type = {}

    for typ, det_t in detections_df.groupby("type"):
        n_pop_t = len(det_t)
        au_t = audited[audited["type"] == typ]
        n_t = len(au_t)
        if n_t == 0:
            raise ValueError(f"detection type {typ!r} has no audited rows")
        k_t = int(au_t["ok"].sum())
        p_bar_t = k_t / n_t

        cells_t = {}
        for fp in (True, False):
            n_pop_c = int((det_t["in_skdb_footprint"] == fp).sum())
            au_c = au_t[au_t["in_skdb_footprint"] == fp]
            n_c = len(au_c)
            k_c = int(au_c["ok"].sum())
            cells_t[fp] = {"N": n_pop_c, "n": n_c, "k": k_c, "p": (k_c / n_c) if n_c > 0 else None}

        active_fps = [fp for fp in (True, False) if cells_t[fp]["N"] > 0]
        meets = [fp for fp in active_fps if cells_t[fp]["n"] >= min_cell]
        falls = [fp for fp in active_fps if cells_t[fp]["n"] < min_cell]

        if len(active_fps) == 2 and len(meets) == 2:
            # Disjoint post-strata:
            # - Conditional FPC (realized n_c): sum N_c^2 * (1 - n_c/N_c) * s_c^2 / n_c
            # - Cochran (1977, eq. 5A.42) unconditional: proportional leading term at expected n_t*W_c
            #   plus exact hypergeometric O(1/n_t^2) random-cell-size penalty
            t_est = 0.0
            v_c = 0.0
            s2_prop = 0.0
            s2_pen = 0.0
            for fp in active_fps:
                N_c, n_c, p_c = cells_t[fp]["N"], cells_t[fp]["n"], cells_t[fp]["p"]
                w_c = N_c / n_pop_t
                t_est += N_c * p_c
                s2_c = (n_c / (n_c - 1)) * p_c * (1.0 - p_c) if n_c > 1 else 0.0
                fpc_c = max(0.0, (N_c - n_c) / N_c)
                v_c += (N_c**2) * fpc_c * (s2_c / n_c)
                s2_prop += w_c * s2_c
                s2_pen += (1.0 - w_c) * s2_c
            fpc_t = max(0.0, (n_pop_t - n_t) / n_pop_t)
            fpc_hg = max(0.0, (n_pop_t - n_t) / (n_pop_t - 1)) if n_pop_t > 1 else 0.0
            v_p = (n_pop_t**2) * (fpc_t / n_t) * s2_prop
            v_r = ((n_pop_t**2) / (n_t**2)) * fpc_hg * s2_pen
            mode = "full_post_stratified"
        elif len(active_fps) == 2 and len(meets) == 1 and len(falls) == 1:
            # One cell falls back to parent type: T_t = (N_1/n_1 + N_0/n_t)*k_1 + (N_0/n_t)*k_0
            f1, f0 = meets[0], falls[0]
            N1, n1, p1 = cells_t[f1]["N"], cells_t[f1]["n"], cells_t[f1]["p"]
            N0, n0, k0 = cells_t[f0]["N"], cells_t[f0]["n"], cells_t[f0]["k"]
            t_est = N1 * p1 + N0 * p_bar_t
            c1 = (N1 / n1) + (N0 / n_t)
            c0 = N0 / n_t
            fpc1 = max(0.0, (N1 - n1) / N1)
            if n1 > 1:
                var_k1 = (n1**2) * fpc1 * p1 * (1.0 - p1) / (n1 - 1)
            elif n1 == 1 and N1 > 1:
                var_k1 = p_bar_t * (1.0 - p_bar_t)
            else:
                var_k1 = 0.0
            if n0 > 1:
                p0 = k0 / n0
                fpc0 = max(0.0, (N0 - n0) / N0)
                var_k0 = (n0**2) * fpc0 * p0 * (1.0 - p0) / (n0 - 1)
            elif n0 == 1 and N0 > 1:
                # For SRS of size n0=1, hypergeometric factor (N0 - 1)/(N0 - 1) = 1 exactly
                var_k0 = p_bar_t * (1.0 - p_bar_t)
            else:
                var_k0 = 0.0
            v_c = (c1**2) * var_k1 + (c0**2) * var_k0
            v_p = v_c
            v_r = 0.0
            mode = "fallback_linear_combination"
        else:
            # No cell meets min_cell (or single active cell): reduces to parent type stratum
            t_est = n_pop_t * p_bar_t
            fpc_t = max(0.0, (n_pop_t - n_t) / n_pop_t)
            v_c = (n_pop_t**2) * fpc_t * p_bar_t * (1.0 - p_bar_t) / (n_t - 1) if n_t > 1 else 0.0
            v_p = v_c
            v_r = 0.0
            mode = "parent_type_only"

        total_exact += t_est
        var_cond += v_c
        var_prop += v_p
        var_rand_penalty += v_r
        per_type[str(typ)] = {
            "mode": mode,
            "N_t": n_pop_t,
            "n_t": n_t,
            "total_exact": round(t_est, 2),
            "se_conditional_fpc": round(float(np.sqrt(v_c)), 2),
            "se_unconditional_cochran": round(float(np.sqrt(v_p + v_r)), 2),
        }

    var_uncond = var_prop + var_rand_penalty
    se_cond = float(np.sqrt(var_cond))
    se_uncond = float(np.sqrt(var_uncond))
    lo_c = max(0.0, total_exact - Z95 * se_cond)
    hi_c = min(float(total_dets), total_exact + Z95 * se_cond)
    lo_u = max(0.0, total_exact - Z95 * se_uncond)
    hi_u = min(float(total_dets), total_exact + Z95 * se_uncond)
    w_sum = float(detections_df["audit_weight"].sum()) if "audit_weight" in detections_df.columns else total_exact
    return {
        "estimator": "post_stratified",
        "min_cell": min_cell,
        "detections": total_dets,
        "audited": len(audited),
        "total_exact": round(total_exact, 2),
        "total_from_4dp_weights": round(w_sum, 2),
        "weight_rounding_delta": round(w_sum - total_exact, 2),
        "se_conditional_fpc": round(se_cond, 2),
        "se_unconditional_cochran": round(se_uncond, 2),
        "variance_conditional_fpc": round(var_cond, 2),
        "variance_proportional_fpc": round(var_prop, 2),
        "variance_random_cell_penalty": round(var_rand_penalty, 2),
        "variance_unconditional_cochran": round(var_uncond, 2),
        "ci95_conditional_normal": [round(lo_c, 1), round(hi_c, 1)],
        "ci95_unconditional_normal": [round(lo_u, 1), round(hi_u, 1)],
        "per_type": per_type,
    }


def two_season_difference_test(inf_new, inf_old):
    """Formal two-sample difference test (H0: T_new - T_old = 0) using FPC stratified variances."""
    diff = float(inf_new["total_exact"] - inf_old["total_exact"])
    v_new = float(inf_new.get("variance_fpc", inf_new["se_fpc"] ** 2))
    v_old = float(inf_old.get("variance_fpc", inf_old["se_fpc"] ** 2))
    if not (np.isfinite(diff) and np.isfinite(v_new) and np.isfinite(v_old)):
        raise ValueError("two_season_difference_test requires finite totals and variances")
    if v_new < 0.0 or v_old < 0.0:
        raise ValueError(f"variances must be non-negative, got v_new={v_new}, v_old={v_old}")
    v_sum = v_new + v_old
    se_diff = float(np.sqrt(v_sum))
    if se_diff == 0.0:
        return {
            "delta": round(diff, 2),
            "se_diff": 0.0,
            "z_stat": 0.0 if diff == 0.0 else float(np.sign(diff) * np.inf),
            "p_value_normal": 1.0 if diff == 0.0 else 0.0,
            "welch_df": None,
            "p_value_t": 1.0 if diff == 0.0 else 0.0,
            "ci95_normal": [round(diff, 1), round(diff, 1)],
            "reject_at_05": diff != 0.0,
        }
    z_stat = diff / se_diff
    p_norm = float(2.0 * norm.sf(abs(z_stat)))
    df_new = inf_new.get("satterthwaite_df")
    df_old = inf_old.get("satterthwaite_df")
    has_df_new = v_new == 0.0 or (df_new is not None and np.isfinite(df_new) and df_new > 0.0)
    has_df_old = v_old == 0.0 or (df_old is not None and np.isfinite(df_old) and df_old > 0.0)
    if has_df_new and has_df_old and (v_new > 0.0 or v_old > 0.0):
        denom = (v_new**2 / float(df_new) if v_new > 0.0 else 0.0) + (
            v_old**2 / float(df_old) if v_old > 0.0 else 0.0
        )
        welch_df = float((v_sum**2) / denom) if denom > 0.0 else None
    else:
        welch_df = None
    p_t = float(2.0 * student_t.sf(abs(z_stat), df=welch_df)) if welch_df else p_norm
    return {
        "delta": round(diff, 2),
        "se_diff": round(se_diff, 2),
        "z_stat": round(z_stat, 4),
        "p_value_normal": round(p_norm, 4),
        "welch_df": round(welch_df, 2) if welch_df is not None else None,
        "p_value_t": round(p_t, 4),
        "ci95_normal": [round(diff - Z95 * se_diff, 1), round(diff + Z95 * se_diff, 1)],
        "reject_at_05": bool(p_t < 0.05),
    }


def gini_coefficient(values):
    """Exact finite-sample Gini coefficient for non-negative values; returns 0.0 if empty or all-zero."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if not np.isfinite(arr).all():
        raise ValueError("gini_coefficient requires finite values")
    if (arr < 0).any():
        raise ValueError("gini_coefficient requires non-negative values")
    total = float(arr.sum())
    if total == 0.0:
        return 0.0
    s = np.sort(arr)
    n = s.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = (2.0 * float(np.sum(idx * s)) / (n * total)) - (n + 1.0) / n
    return float(np.clip(g, 0.0, 1.0))


def spatial_concentration(upazila_df, season=None):
    """Upazila spatial concentration, Greater Dhaka brick-belt location quotient, and division summary."""
    if season is None and "season" in upazila_df.columns and upazila_df["season"].nunique(dropna=True) > 1:
        raise ValueError("upazila_df contains multiple seasons; specify season=")
    df = upazila_df[upazila_df["season"] == season].copy() if season is not None else upazila_df.copy()
    if df.empty:
        return {
            "upazilas": 0,
            "total_area_sqkm": 0.0,
            "total_detections": 0,
            "total_kilns_adjusted": 0.0,
            "national_density_per_100km2": None,
            "gini": 0.0,
            "hhi": 0.0,
            "effective_upazilas": 0.0,
            "top10_share": 0.0,
            "top50_share": 0.0,
            "zero_detection_upazilas": 0,
            "greater_dhaka_7_district_belt": {
                "districts": sorted(GREATER_DHAKA_DISTRICTS),
                "kilns_adjusted": 0.0,
                "kiln_share": 0.0,
                "area_sqkm": 0.0,
                "area_share": 0.0,
                "location_quotient": None,
                "density_per_100km2": None,
            },
            "divisions": {},
        }
    if df["adm3_pcode"].isna().any() or df["adm3_pcode"].duplicated().any():
        raise ValueError("upazila_df contains missing or duplicate adm3_pcode entries within a season")
    vals = df["kilns_adjusted"].to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all() or (vals < 0).any():
        raise ValueError("kilns_adjusted must be finite and non-negative")
    areas = df["area_sqkm"].to_numpy(dtype=np.float64)
    if not np.isfinite(areas).all() or (areas < 0).any():
        raise ValueError("area_sqkm must be finite and non-negative")
    total_kilns = float(vals.sum())
    total_area = float(areas.sum())
    if total_kilns > 0:
        shares = vals / total_kilns
        hhi = float(np.sum(shares**2))
        eff_n = float(1.0 / hhi) if hhi > 0 else 0.0
        sorted_desc = np.sort(vals)[::-1]
        top10 = float(sorted_desc[:10].sum() / total_kilns)
        top50 = float(sorted_desc[:50].sum() / total_kilns)
    else:
        hhi, eff_n, top10, top50 = 0.0, 0.0, 0.0, 0.0

    belt = df[df["adm2_name"].isin(GREATER_DHAKA_DISTRICTS)]
    belt_kilns = float(belt["kilns_adjusted"].sum())
    belt_area = float(belt["area_sqkm"].sum())
    belt_kiln_share = (belt_kilns / total_kilns) if total_kilns > 0 else 0.0
    belt_area_share = (belt_area / total_area) if total_area > 0 else 0.0
    belt_lq = (belt_kiln_share / belt_area_share) if (total_kilns > 0 and belt_area_share > 0) else None

    div_grp = (
        df.groupby("adm1_name")
        .agg(
            upazilas=("adm3_pcode", "count"),
            area_sqkm=("area_sqkm", "sum"),
            detections=("detections", "sum"),
            kilns_adjusted=("kilns_adjusted", "sum"),
        )
        .sort_values("kilns_adjusted", ascending=False)
    )
    divisions = {}
    for name, row in div_grp.iterrows():
        area = float(row["area_sqkm"])
        kilns = float(row["kilns_adjusted"])
        divisions[str(name)] = {
            "upazilas": int(row["upazilas"]),
            "area_sqkm": round(area, 2),
            "detections": int(row["detections"]),
            "kilns_adjusted": round(kilns, 1),
            "share_pct": round(100.0 * kilns / total_kilns, 2) if total_kilns > 0 else 0.0,
            "density_per_100km2": round(100.0 * kilns / area, 2) if area > 0 else None,
        }

    return {
        "upazilas": len(df),
        "total_area_sqkm": round(total_area, 2),
        "total_detections": int(df["detections"].sum()),
        "total_kilns_adjusted": round(total_kilns, 1),
        "national_density_per_100km2": round(100.0 * total_kilns / total_area, 2) if total_area > 0 else None,
        "gini": round(gini_coefficient(vals), 4),
        "hhi": round(hhi, 5),
        "effective_upazilas": round(eff_n, 1),
        "top10_share": round(top10, 4),
        "top50_share": round(top50, 4),
        "zero_detection_upazilas": int((df["detections"] == 0).sum()),
        "greater_dhaka_7_district_belt": {
            "districts": sorted(GREATER_DHAKA_DISTRICTS),
            "kilns_adjusted": round(belt_kilns, 1),
            "kiln_share": round(belt_kiln_share, 4),
            "area_sqkm": round(belt_area, 2),
            "area_share": round(belt_area_share, 4),
            "location_quotient": round(belt_lq, 2) if belt_lq is not None else None,
            "density_per_100km2": round(100.0 * belt_kilns / belt_area, 2) if belt_area > 0 else None,
        },
        "divisions": divisions,
    }


def score_calibration(detections_df):
    """Audited precision across detector score quartiles (raw and HT design-weighted), Brier score, and separation."""
    if not detections_df.empty:
        if detections_df["type"].isna().any():
            raise ValueError("detections table contains missing 'type' values")
        fp_mask = _bool_mask(detections_df["in_skdb_footprint"], "in_skdb_footprint")
        med_in = detections_df.loc[fp_mask, "score"].median()
        med_out = detections_df.loc[~fp_mask, "score"].median()
    else:
        med_in = np.nan
        med_out = np.nan
    au = detections_df[detections_df["audit_item"].notna()].copy()
    if au.empty:
        return {
            "audited": 0,
            "brier_score": None,
            "brier_score_ht": None,
            "median_score_inside_footprint": round(float(med_in), 4) if pd.notna(med_in) else None,
            "median_score_outside_footprint": round(float(med_out), 4) if pd.notna(med_out) else None,
            "quartiles": [],
        }
    _validate_labels(au["audit_label"])
    scores = au["score"].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or (scores < 0.0).any() or (scores > 1.0).any():
        raise ValueError("audited detection scores must be finite values in [0, 1]")
    au["ok"] = (au["audit_label"] == "kiln").astype(float)
    pop_counts = detections_df["type"].value_counts()
    aud_counts = au["type"].value_counts()
    au["ht_w"] = au["type"].map(lambda t: float(pop_counts.get(t, 0)) / float(aud_counts[t]))
    sq_err = (scores - au["ok"].to_numpy(dtype=np.float64)) ** 2
    brier = float(np.mean(sq_err))
    w_arr = au["ht_w"].to_numpy(dtype=np.float64)
    brier_ht = float(np.average(sq_err, weights=w_arr)) if w_arr.sum() > 0 else None
    quartiles = []
    if au["score"].nunique() >= 4:
        au["q"] = pd.qcut(au["score"], 4, duplicates="drop")
        for interval, grp in au.groupby("q", observed=False):
            if grp.empty:
                continue
            gw = grp["ht_w"].to_numpy(dtype=np.float64)
            p_ht = float(np.average(grp["ok"].to_numpy(dtype=np.float64), weights=gw)) if gw.sum() > 0 else None
            quartiles.append(
                {
                    "score_min": round(float(interval.left), 4),
                    "score_max": round(float(interval.right), 4),
                    "n": len(grp),
                    "kilns": int(grp["ok"].sum()),
                    "precision": round(float(grp["ok"].mean()), 3),
                    "precision_ht": round(p_ht, 3) if p_ht is not None else None,
                }
            )
    return {
        "audited": len(au),
        "brier_score": round(brier, 4),
        "brier_score_ht": round(brier_ht, 4) if brier_ht is not None else None,
        "median_score_inside_footprint": round(float(med_in), 4) if pd.notna(med_in) else None,
        "median_score_outside_footprint": round(float(med_out), 4) if pd.notna(med_out) else None,
        "quartiles": quartiles,
    }


def audit_scene_overpasses(scenes_jsonl_path):
    """Detect duplicate Sentinel-2 satellite overpasses (e.g. PB 02.12 + PB 05.00 of the same pass) in scenes.jsonl."""
    rows = [json.loads(ln) for ln in Path(scenes_jsonl_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    dup_tiles = {}
    for row in rows:
        # Sentinel-2 L2A ID: S2X_MSIL2A_YYYYMMDDTHHMMSS_RXXX_TXXXXX_YYYYMMDDTHHMMSS
        keys = ["_".join(sid.split("_")[:5]) for sid in row["scenes"]]
        n_dups = len(keys) - len(set(keys))
        if n_dups > 0:
            dup_tiles[row["tile"]] = {
                "duplicate_overpasses": n_dups,
                "unique_overpasses": len(set(keys)),
                "scenes_selected": len(keys),
            }
    return {
        "tiles": len(rows),
        "total_scenes": sum(len(r["scenes"]) for r in rows),
        "tiles_with_duplicate_overpasses": len(dup_tiles),
        "details": dup_tiles,
    }


def run_diagnostics(data_dir="data", seasons=("2024-25", "2018-19")):
    """Run the full deterministic statistical, spatial, calibration, and scene-integrity suite."""
    root = Path(data_dir)
    upazila_df = pd.read_csv(root / "upazila_kilns.csv")
    report = {"seasons": {}}

    for season in seasons:
        audit_df = pd.read_csv(root / f"audit_{season}.csv")
        dets_df = pd.read_parquet(root / f"detections_{season}.parquet")
        strat = stratified_fpc_inference(audit_df, dets_df)
        post = post_stratified_inference(dets_df)
        var_red_cond_pct = (
            round(100.0 * (1.0 - post["variance_conditional_fpc"] / strat["variance_fpc"]), 2)
            if strat.get("variance_fpc", 0) > 0
            else 0.0
        )
        se_red_cond_pct = (
            round(100.0 * (1.0 - post["se_conditional_fpc"] / strat["se_fpc"]), 2)
            if strat.get("se_fpc", 0) > 0
            else 0.0
        )
        var_red_pct = (
            round(100.0 * (1.0 - post["variance_unconditional_cochran"] / strat["variance_fpc"]), 2)
            if strat.get("variance_fpc", 0) > 0
            else 0.0
        )
        se_red_pct = (
            round(100.0 * (1.0 - post["se_unconditional_cochran"] / strat["se_fpc"]), 2)
            if strat.get("se_fpc", 0) > 0
            else 0.0
        )
        spatial = spatial_concentration(upazila_df, season=season)
        scenes_path = root / f"scenes_{season}.jsonl"
        report["seasons"][season] = {
            "type_stratified": strat,
            "post_stratified": post,
            "post_stratification_gain": {
                "variance_reduction_conditional_pct": var_red_cond_pct,
                "se_reduction_conditional_pct": se_red_cond_pct,
                "variance_reduction_pct": var_red_pct,
                "se_reduction_pct": se_red_pct,
            },
            "upazila_rounding_conservation_drift": round(
                spatial["total_kilns_adjusted"] - post["total_from_4dp_weights"], 2
            ),
            "spatial": spatial,
            "calibration": score_calibration(dets_df),
            "scenes": audit_scene_overpasses(scenes_path) if scenes_path.exists() else None,
        }

    if len(seasons) >= 2:
        s_new, s_old = seasons[0], seasons[1]
        report["inter_season_test"] = {
            "comparison": f"{s_new} minus {s_old}",
            "type_stratified_fpc": two_season_difference_test(
                report["seasons"][s_new]["type_stratified"],
                report["seasons"][s_old]["type_stratified"],
            ),
            "note": (
                "Inter-season testing uses the design-unbiased type-stratified estimator; "
                "post-stratified 2018-19 totals rely on 2024-25 SentinelKilnDB footprints "
                "and are confounded by out-of-time domain shift."
            ),
        }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Compute FPC stratified and post-stratified SEs, two-season test, "
            "spatial concentration, and score calibration."
        )
    )
    ap.add_argument("--data-dir", default="data", help="Directory containing release CSV/Parquet/JSONL files")
    ap.add_argument("--seasons", nargs="+", default=["2024-25", "2018-19"], help="Seasons to analyse")
    args = ap.parse_args(argv)
    print(json.dumps(run_diagnostics(args.data_dir, tuple(args.seasons)), indent=1))


if __name__ == "__main__":
    main()
