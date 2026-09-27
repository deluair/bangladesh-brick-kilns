"""Cross-check the visual audit against SentinelKilnDB where the two overlap.

Every audited detection is placed in one of three groups: inside a SentinelKilnDB chip footprint (any split) and
within 60 m of a labelled kiln, inside but unmatched, or outside every footprint. Inside matched items measure
how often the visual labels agree with the benchmark labels.
usage: python audit_crosscheck.py audit.csv
"""
import sys
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
from postprocess import label_kilns, split_areas, MATCH_M

a = pd.read_csv(sys.argv[1])
adm0 = gpd.read_file("/content/raw/bgd_admin0.shp").to_crs(4326).union_all()
labels = label_kilns("/content/skdb", adm0)
areas, _ = split_areas("/content/skdb", adm0)
cover = areas["train"].union(areas["val"]).union(areas["test"])
g = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.lon, a.lat), crs=4326)
g["in_skdb_footprint"] = g.within(cover)
xy = lambda d: np.c_[d.to_crs(32646).geometry.x, d.to_crs(32646).geometry.y]
g["skdb_kiln_within_60m"] = cKDTree(xy(labels)).query(xy(g))[0] <= MATCH_M
g["where"] = np.where(~g.in_skdb_footprint, "outside",
                      np.where(g.skdb_kiln_within_60m, "inside_matched", "inside_unmatched"))
print("audited", len(g), "| inside SKDB footprint", int(g.in_skdb_footprint.sum()))
print(pd.crosstab([g["type"], g["where"]], g["label"], margins=True).to_string())
g.drop(columns="geometry").to_csv(sys.argv[1].replace(".csv", "_crosscheck.csv"), index=False)

# Sensitivity: post-stratify by (type, inside SentinelKilnDB footprint). Precision per cell from the audit,
# unsure counted as not kiln; cell sizes from the national kiln list (optional second argument).
if len(sys.argv) > 2:
    k = gpd.read_parquet(sys.argv[2]) if sys.argv[2].endswith(".geoparquet") else pd.read_parquet(sys.argv[2])
    k = gpd.GeoDataFrame(k, geometry=gpd.points_from_xy(k.lon, k.lat), crs=4326)
    k["in_skdb_footprint"] = k.within(cover)
    N = k.groupby(["type", "in_skdb_footprint"]).size()
    P = g.assign(ok=g.label == "kiln").groupby(["type", "in_skdb_footprint"]).ok.agg(["sum", "size"])
    t = pd.concat([N.rename("detections"), P.rename(columns={"sum": "audit_kiln", "size": "audit_n"})], axis=1).fillna(0)
    t["precision"] = (t.audit_kiln / t.audit_n.where(t.audit_n > 0)).round(3)
    t["adjusted"] = (t.detections * t.precision).round(0)
    print(t.to_string())
    print("post-stratified adjusted count", int(t.adjusted.sum()), "| detections inside footprint", int(k.in_skdb_footprint.sum()))
