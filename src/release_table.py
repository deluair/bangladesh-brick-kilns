"""Release tables for one season: every detection with its audit context, audit-adjusted upazila counts, and a
threshold sensitivity table on the validation split.

Outputs in --out:
  detections_<season>.parquet   every detection at or above the threshold inside Bangladesh (not a kiln list):
                                lon, lat, type, score, season, in_skdb_footprint, skdb_match_id, skdb_match_dist_m,
                                audit_item, audit_label, audit_weight
  upazila_kilns_<season>.csv    per upazila: raw detections by type and in total, audit-adjusted kilns
  audit_cells_<season>.json     audited precision per (type, inside/outside SentinelKilnDB footprint)
  threshold_val_<season>.csv    recall / precision on the validation-split footprints and national detections
                                at several thresholds (validation split only; the audit is never used to tune)

Audit adjustment: each detection is weighted by the audited precision of its cell (predicted type x inside or
outside a SentinelKilnDB chip footprint); unsure counts as not kiln. A cell with fewer than 5 audited items falls
back to the precision of its type. The weights sum to the post-stratified national estimate.

usage: python release_table.py --raw raw_dets.parquet --season 2024-25 --thr 0.328 --audit audit.csv
       --adm /content/raw --skdb /content/skdb --out /content/out/data
"""
import argparse
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geo_split import CLASSES
from postprocess import DEDUPE_M, EDGE_PX, MATCH_M, label_kilns, split_areas, validate
from season import dedupe

MIN_CELL = 5


VALID_LABELS = frozenset({"kiln", "not_kiln", "unsure"})


def xy(g):
    g = g.to_crs(32646)
    return np.c_[g.geometry.x, g.geometry.y]


def _validate_footprint_bool(series):
    if series.isna().any():
        raise ValueError("detections table contains missing 'in_skdb_footprint' values")
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    vals = series.tolist()
    if not all(isinstance(v, (bool, np.bool_)) for v in vals):
        raise ValueError("'in_skdb_footprint' column must contain boolean values only")
    return np.asarray(vals, dtype=bool)


def apply_audit_weights(k, au, min_cell=MIN_CELL):
    """Attach audit labels and post-stratified precision weights to detections DataFrame `k`."""
    if min_cell < 1:
        raise ValueError(f"min_cell must be >= 1, got {min_cell}")
    k = k.copy()
    au = au.copy()
    if not k.empty:
        if k["type"].isna().any():
            raise ValueError("detections table contains missing 'type' values")
        k["in_skdb_footprint"] = _validate_footprint_bool(k["in_skdb_footprint"])
    if "audit_item" not in k.columns:
        k["audit_item"] = pd.array([pd.NA] * len(k), dtype="Int64")
    if "audit_label" not in k.columns:
        k["audit_label"] = None
    if au.empty:
        k["audit_weight"] = np.nan
        counts = k.groupby(["type", "in_skdb_footprint"]).size()
        return k, {
            "cells": {},
            "min_cell": min_cell,
            "detections": {f"{t}|{'inside' if f else 'outside'}": int(v) for (t, f), v in counts.items()},
            "post_stratified_total": None,
        }
    if k.empty:
        raise ValueError("audit items must be detections from this file (detections table is empty)")
    if au["type"].isna().any():
        raise ValueError("audit table contains missing 'type' values")
    labels = set(au["label"].dropna().unique())
    if au["label"].isna().any() or not labels.issubset(VALID_LABELS):
        invalid = sorted(labels - VALID_LABELS)
        raise ValueError(f"audit labels must be in {sorted(VALID_LABELS)}, got invalid={invalid}")
    k_coords = np.c_[k.lon.to_numpy(dtype=np.float64), k.lat.to_numpy(dtype=np.float64)]
    au_coords = np.c_[au.lon.to_numpy(dtype=np.float64), au.lat.to_numpy(dtype=np.float64)]
    if not (np.isfinite(k_coords).all() and np.isfinite(au_coords).all()):
        raise ValueError("detection and audit coordinates must be finite")
    dd, ii = cKDTree(k_coords).query(au_coords)
    if not (dd < 1e-7).all():
        raise ValueError("audit items must be detections from this file")
    if len(np.unique(ii)) != len(ii):
        raise ValueError("duplicate audit items matched the same detection")
    if au["item"].isna().any() or au["item"].duplicated().any():
        raise ValueError("audit table contains missing or duplicate 'item' values")
    if not (au["type"].values == k["type"].values[ii]).all():
        raise ValueError("audit item types do not match matched detections")
    item_col = k.columns.get_loc("audit_item")
    label_col = k.columns.get_loc("audit_label")
    k.iloc[ii, item_col] = au["item"].to_numpy()
    k.iloc[ii, label_col] = au["label"].to_numpy()
    au["in_skdb_footprint"] = k.in_skdb_footprint.values[ii]
    au["ok"] = au.label == "kiln"
    by_type = au.groupby("type").ok.mean()
    cell_stats = {}
    for (t, f), gg in au.groupby(["type", "in_skdb_footprint"]):
        cell_stats[f"{t}|{'inside' if f else 'outside'}"] = {
            "audited": len(gg),
            "kiln": int(gg.ok.sum()),
            "precision": round(float(gg.ok.mean()), 4),
        }

    def weight_for(row):
        c = cell_stats.get(f"{row.type}|{'inside' if row.in_skdb_footprint else 'outside'}")
        return c["precision"] if c and c["audited"] >= min_cell else float(by_type.get(row.type, np.nan))

    k["audit_weight"] = [weight_for(r) for r in k.itertuples()]
    counts = k.groupby(["type", "in_skdb_footprint"]).size()
    cells = {
        "cells": cell_stats,
        "min_cell": min_cell,
        "detections": {f"{t}|{'inside' if f else 'outside'}": int(v) for (t, f), v in counts.items()},
        "post_stratified_total": round(float(k.audit_weight.sum()), 1),
    }
    return k, cells


def aggregate_upazilas(k, adm3, season):
    """Spatially join detections to adm3 upazila polygons and compute raw & adjusted counts."""
    if adm3["adm3_pcode"].isna().any() or adm3["adm3_pcode"].duplicated().any():
        raise ValueError("adm3 contains missing or duplicate adm3_pcode entries")
    base = adm3[["adm1_name", "adm2_name", "adm3_name", "adm3_pcode", "area_sqkm"]].set_index("adm3_pcode")
    if k.empty:
        u = base.copy()
        for t in CLASSES:
            u[t] = 0
        u["detections"] = 0
        u["kilns_adjusted"] = 0.0
        safe_area = u["area_sqkm"].where(u["area_sqkm"] > 0)
        u["kilns_adjusted_per_100km2"] = (u["kilns_adjusted"] / safe_area * 100).round(2)
        u.insert(0, "season", season)
        return u.reset_index().rename(columns={"CFCBK": "det_cfcbk", "FCBK": "det_fcbk", "Zigzag": "det_zigzag"})
    if k["type"].isna().any() or not set(k["type"].unique()).issubset(CLASSES):
        bad = sorted(set(k["type"].dropna().unique()) - set(CLASSES))
        raise ValueError(f"unexpected or missing detection types: {bad}")
    if k.crs is not None and adm3.crs is not None and k.crs != adm3.crs:
        k = k.to_crs(adm3.crs)
    j = gpd.sjoin(
        k[["type", "audit_weight", "geometry"]],
        adm3[["adm3_pcode", "geometry"]],
        predicate="within",
        how="left",
    )
    c = j.pivot_table(index="adm3_pcode", columns="type", aggfunc="size", fill_value=0)
    for t in CLASSES:
        if t not in c:
            c[t] = 0
    u = base.join(c[CLASSES]).fillna(0)
    u[CLASSES] = u[CLASSES].astype(int)
    u["detections"] = u[CLASSES].sum(axis=1)
    if k["audit_weight"].isna().all():
        u["kilns_adjusted"] = np.nan
    else:
        u["kilns_adjusted"] = j.groupby("adm3_pcode").audit_weight.sum().reindex(u.index).fillna(0.0).round(1)
    safe_area = u["area_sqkm"].where(u["area_sqkm"] > 0)
    u["kilns_adjusted_per_100km2"] = (u["kilns_adjusted"] / safe_area * 100).round(2)
    u.insert(0, "season", season)
    return u.reset_index().rename(columns={"CFCBK": "det_cfcbk", "FCBK": "det_fcbk", "Zigzag": "det_zigzag"})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--season", required=True)
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--audit", default=None)
    ap.add_argument("--adm", required=True)
    ap.add_argument("--skdb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    adm0 = gpd.read_file(f"{a.adm}/bgd_admin0.shp").to_crs(4326).union_all()
    adm3 = gpd.read_file(f"{a.adm}/bgd_admin3.shp").to_crs(4326)
    raw = pd.read_parquet(a.raw)
    labels = label_kilns(a.skdb, adm0)
    labels["skdb_id"] = [f"{la:.5f}_{lo:.5f}" for la, lo in zip(labels.lat, labels.lon)]
    areas, blocks = split_areas(a.skdb, adm0)
    cover = areas["train"].union(areas["val"]).union(areas["test"])

    if not (np.isfinite(a.thr) and 0.0 <= a.thr <= 1.0):
        raise ValueError(f"threshold must be finite and in [0, 1], got {a.thr!r}")
    d0 = dedupe(raw[raw.edge_px >= EDGE_PX], DEDUPE_M)
    g0 = gpd.GeoDataFrame(d0, geometry=gpd.points_from_xy(d0.lon, d0.lat), crs=4326)
    g0 = g0[g0.within(adm0)].copy()
    cls_map = dict(enumerate(CLASSES))
    if not g0.empty and not g0.cls.isin(cls_map).all():
        bad = sorted(set(g0.cls.unique()) - set(cls_map))
        raise ValueError(f"unexpected class ids in detections: {bad}")
    g0["type"] = g0.cls.map(cls_map)

    # threshold sensitivity on the validation split only
    rows = []
    for t in [0.10, 0.20, 0.25, 0.30, 0.328, 0.35, 0.40, 0.50, 0.60, 0.70]:
        k = g0[g0.score >= t]
        v = validate(k, labels, areas, blocks).get("val", {})
        rows.append({"threshold": t, "national_detections": len(k), "val_detections": v.get("detections"),
                     "val_labelled_kilns": v.get("labelled_kilns"), "val_recall": v.get("recall"),
                     "val_precision": v.get("precision")})
    pd.DataFrame(rows).to_csv(f"{a.out}/threshold_val_{a.season}.csv", index=False)

    k = g0[g0.score >= a.thr].copy().reset_index(drop=True)
    k["season"] = a.season
    k["in_skdb_footprint"] = k.within(cover).values
    if len(labels) and len(k):
        dist, idx = cKDTree(xy(labels)).query(xy(k))
        k["skdb_match_dist_m"] = np.where(dist <= MATCH_M, dist.round(1), np.nan)
        k["skdb_match_id"] = np.where(dist <= MATCH_M, labels.skdb_id.values[idx], None)
    else:
        k["skdb_match_dist_m"] = np.nan
        k["skdb_match_id"] = None
    k["audit_item"] = pd.array([pd.NA] * len(k), dtype="Int64")
    k["audit_label"] = None
    cells = {}
    if a.audit:
        au = pd.read_csv(a.audit)
        k, cells = apply_audit_weights(k, au)
    else:
        k["audit_weight"] = np.nan
    with open(f"{a.out}/audit_cells_{a.season}.json", "w") as fh:
        json.dump(cells, fh, indent=1)
    cols = ["lon", "lat", "type", "score", "season", "in_skdb_footprint", "skdb_match_id", "skdb_match_dist_m",
            "audit_item", "audit_label", "audit_weight"]
    k[cols].to_parquet(f"{a.out}/detections_{a.season}.parquet", index=False)

    u = aggregate_upazilas(k, adm3, a.season)
    u.to_csv(f"{a.out}/upazila_kilns_{a.season}.csv", index=False)
    print(json.dumps({"season": a.season, "detections": len(k), "inside_footprint": int(k.in_skdb_footprint.sum()),
                      "matched_to_skdb": int(k.skdb_match_id.notna().sum()), "audit": cells,
                      "upazila_adjusted_total": round(float(u.kilns_adjusted.sum()), 1),
                      "unassigned_to_upazila": int(len(k) - u.detections.sum())}, indent=1))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
