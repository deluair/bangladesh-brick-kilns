"""Cross-check the visual audit against SentinelKilnDB where the two overlap.

Every audited detection is placed in one of three groups: inside a SentinelKilnDB chip footprint (any split) and
within 60 m of a labelled kiln, inside but unmatched, or outside every footprint. Inside matched items measure
how often the visual labels agree with the benchmark labels.
usage: python audit_crosscheck.py audit.csv [detections.parquet] [--adm0 PATH] [--skdb DIR]
"""
import argparse
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from audit_summary import VALID_LABELS
from postprocess import MATCH_M, label_kilns, split_areas


def _to_utm(gdf):
    projected = gdf.to_crs(32646)
    return np.c_[projected.geometry.x, projected.geometry.y]


def crosscheck(audit_df, adm0_path, skdb_root, detections_path=None):
    """Cross-check audit table against SentinelKilnDB footprints and labelled kilns."""
    if not audit_df.empty:
        labels_found = set(audit_df["label"].dropna().unique())
        if audit_df["label"].isna().any() or not labels_found.issubset(VALID_LABELS):
            invalid = sorted(labels_found - VALID_LABELS)
            raise ValueError(f"audit labels must be in {sorted(VALID_LABELS)}, got invalid={invalid}")
        lon = audit_df["lon"].to_numpy(dtype=np.float64)
        lat = audit_df["lat"].to_numpy(dtype=np.float64)
        if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
            raise ValueError("audit coordinates must be finite WGS84 lon/lat values")
        if not ((lon >= -180.0).all() and (lon <= 180.0).all() and (lat >= -90.0).all() and (lat <= 90.0).all()):
            raise ValueError("audit coordinates must lie within valid WGS84 bounds")
    adm0 = gpd.read_file(adm0_path).to_crs(4326).union_all()
    labels = label_kilns(skdb_root, adm0)
    areas, _ = split_areas(skdb_root, adm0)
    cover = areas["train"].union(areas["val"]).union(areas["test"])
    g = gpd.GeoDataFrame(audit_df.copy(), geometry=gpd.points_from_xy(audit_df.lon, audit_df.lat), crs=4326)
    g["in_skdb_footprint"] = g.within(cover)
    if len(labels) and len(g):
        g["skdb_kiln_within_60m"] = cKDTree(_to_utm(labels)).query(_to_utm(g))[0] <= MATCH_M
    else:
        g["skdb_kiln_within_60m"] = False
    g["where"] = np.where(
        ~g.in_skdb_footprint,
        "outside",
        np.where(g.skdb_kiln_within_60m, "inside_matched", "inside_unmatched"),
    )

    post_strat = None
    in_footprint_total = None
    if detections_path:
        det_str = str(detections_path)
        k = gpd.read_parquet(det_str) if det_str.endswith(".geoparquet") else pd.read_parquet(det_str)
        k = gpd.GeoDataFrame(k, geometry=gpd.points_from_xy(k.lon, k.lat), crs=4326)
        k["in_skdb_footprint"] = k.within(cover)
        n_det = k.groupby(["type", "in_skdb_footprint"]).size()
        p_aud = g.assign(ok=g.label == "kiln").groupby(["type", "in_skdb_footprint"]).ok.agg(["sum", "size"])
        t = pd.concat(
            [n_det.rename("detections"), p_aud.rename(columns={"sum": "audit_kiln", "size": "audit_n"})],
            axis=1,
        ).fillna(0)
        t["precision"] = (t.audit_kiln / t.audit_n.where(t.audit_n > 0)).round(3)
        t["adjusted"] = (t.detections * t.precision).round(0)
        post_strat = t
        in_footprint_total = int(k.in_skdb_footprint.sum())
    return g, post_strat, in_footprint_total


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-check visual audit labels against SentinelKilnDB.")
    ap.add_argument("audit_csv", help="Path to audit_<season>.csv")
    ap.add_argument("detections", nargs="?", default=None, help="Optional detections parquet for post-stratification")
    ap.add_argument("--adm0", default="/content/raw/bgd_admin0.shp", help="Path to Bangladesh adm0 shapefile")
    ap.add_argument("--skdb", default="/content/skdb", help="Path to SentinelKilnDB root folder")
    ap.add_argument("--out", default=None, help="Output crosscheck CSV (default: <audit>_crosscheck.csv)")
    args = ap.parse_args(argv)

    audit_df = pd.read_csv(args.audit_csv)
    g, post_strat, in_footprint_total = crosscheck(audit_df, args.adm0, args.skdb, args.detections)
    print("audited", len(g), "| inside SKDB footprint", int(g.in_skdb_footprint.sum()))
    print(pd.crosstab([g["type"], g["where"]], g["label"], margins=True).to_string())
    default_out = (
        re.sub(r"\.csv$", "_crosscheck.csv", args.audit_csv)
        if args.audit_csv.endswith(".csv")
        else f"{args.audit_csv}_crosscheck.csv"
    )
    out_csv = args.out or default_out
    g.drop(columns="geometry").to_csv(out_csv, index=False)
    if post_strat is not None:
        print(post_strat.to_string())
        print(
            "post-stratified adjusted count",
            int(post_strat.adjusted.sum()),
            "| detections inside footprint",
            in_footprint_total,
        )


if __name__ == "__main__":
    main()
