"""Turn raw window detections into a kiln list, validate it against SentinelKilnDB, count by upazila.

Steps
1. Drop boxes centred within EDGE_PX of a window edge (the overlapping window sees them whole).
2. Greedy score-ordered suppression within DEDUPE_M metres. This removes duplicates from
   overlapping windows and from overlapping Sentinel-2 tiles.
3. Keep detections at or above the score threshold and inside the Bangladesh adm0 polygon.
4. Validate against SentinelKilnDB kilns inside the chip footprints of each geographic split.
"""
import argparse
import glob
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from geo_split import BLOCK, CLASSES, PX, assign, chip_table, parse_chip_stem
from season import dedupe

EDGE_PX = 8
DEDUPE_M = 40.0
MATCH_M = 60.0


def _to_utm(gdf):
    projected = gdf.to_crs(32646)
    return np.c_[projected.geometry.x, projected.geometry.y]


def kiln_list(raw, adm0, thr):
    if not (np.isfinite(thr) and 0.0 <= thr <= 1.0):
        raise ValueError(f"threshold must be finite and in [0, 1], got {thr!r}")
    d = raw[raw.edge_px >= EDGE_PX]
    d = dedupe(d, DEDUPE_M)
    d = d[d.score >= thr]
    g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lon, d.lat), crs=4326)
    g = g[g.within(adm0)].copy()
    cls_map = dict(enumerate(CLASSES))
    if not g.empty and not g.cls.isin(cls_map).all():
        bad = sorted(set(g.cls.unique()) - set(cls_map))
        raise ValueError(f"unexpected class ids in detections: {bad}")
    g["type"] = g.cls.map(cls_map)
    return g


def label_kilns(skdb_root, adm0):
    """Deduplicated SentinelKilnDB kilns in Bangladesh, each tagged with its geographic split."""
    rows = []
    for split in ["train", "val", "test"]:
        for f in sorted(glob.glob(f"{skdb_root}/{split}/dota_labels/*.txt")):
            lat_c, lon_c = parse_chip_stem(os.path.basename(f)[:-4])
            with open(f) as fh:
                for ln in fh:
                    p = ln.split()
                    if len(p) < 9:
                        continue
                    xs = np.array(p[0:8:2], float)
                    ys = np.array(p[1:8:2], float)
                    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
                        raise ValueError(f"non-finite DOTA polygon coordinates in {f}")
                    rows.append((p[8], lon_c + (xs.mean() - 64) * PX, lat_c - (ys.mean() - 64) * PX))
    if not rows:
        return gpd.GeoDataFrame(
            {
                "type": pd.Series(dtype=object),
                "lon": pd.Series(dtype="float64"),
                "lat": pd.Series(dtype="float64"),
            },
            geometry=gpd.GeoSeries([], crs=4326),
            crs=4326,
        )
    b = pd.DataFrame(rows, columns=["type", "lon", "lat"])
    g = gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b.lon, b.lat), crs=4326).to_crs(32646)
    xy = np.c_[g.geometry.x, g.geometry.y]
    pairs = cKDTree(xy).query_pairs(20, output_type="ndarray")
    n = len(g)
    _, lab = connected_components(
        coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
        directed=False,
    )
    g["k"] = lab
    k = g.groupby("k").agg(type=("type", "first"), lon=("lon", "mean"), lat=("lat", "mean")).reset_index(drop=True)
    k = gpd.GeoDataFrame(k, geometry=gpd.points_from_xy(k.lon, k.lat), crs=4326)
    k = k[k.within(adm0)].copy()
    return k


def split_areas(skdb_root, adm0):
    """Footprints of every SentinelKilnDB chip (labelled or empty) in Bangladesh, by geographic split."""
    from shapely.geometry import box

    ct = chip_table(skdb_root)
    sp = assign(ct)
    blocks = sp.groupby(["bx", "by"]).split.first()
    ct["bx"] = np.floor(ct.lon / BLOCK).astype(int)
    ct["by"] = np.floor(ct.lat / BLOCK).astype(int)
    ct = ct.join(blocks, on=["bx", "by"])
    h = 64 * PX
    ct = gpd.GeoDataFrame(ct, geometry=[box(x - h, y - h, x + h, y + h) for x, y in zip(ct.lon, ct.lat)], crs=4326)
    ct = ct[ct.intersects(adm0)]
    return {s: ct[ct.split == s].union_all() for s in ["train", "val", "test"]}, blocks


def validate(kilns, labels, areas, blocks):
    if kilns.crs is not None and kilns.crs.to_epsg() != 4326:
        kilns = kilns.to_crs(4326)
    labels = labels.to_crs(4326).copy() if (labels.crs is not None and labels.crs.to_epsg() != 4326) else labels.copy()
    labels["bx"] = np.floor(labels.lon / BLOCK).astype(int)
    labels["by"] = np.floor(labels.lat / BLOCK).astype(int)
    labels = labels.join(blocks, on=["bx", "by"])
    out = {}
    for s in ["test", "val", "train"]:
        area = areas.get(s)
        if area is None or area.is_empty:
            continue
        lbl = labels[(labels.split == s) & labels.within(area)]
        det = kilns[kilns.within(area)]
        if len(lbl) == 0:
            continue
        if len(det) == 0:
            r = {"labelled_kilns": len(lbl), "detections": 0, "recall": 0.0, "precision": None}
            for t in CLASSES:
                if (lbl["type"] == t).any():
                    r[f"recall_{t}"] = 0.0
                    r[f"type_agreement_{t}"] = None
            out[s] = r
            continue
        dl, il = cKDTree(_to_utm(det)).query(_to_utm(lbl))
        hit = dl <= MATCH_M
        dd, _ = cKDTree(_to_utm(lbl)).query(_to_utm(det))
        r = {"labelled_kilns": len(lbl), "detections": len(det),
             "recall": round(float(hit.mean()), 3), "precision": round(float((dd <= MATCH_M).mean()), 3)}
        for t in CLASSES:
            m = (lbl["type"] == t).values
            if m.sum():
                r[f"recall_{t}"] = round(float(hit[m].mean()), 3)
                if (hit & m).sum():
                    r[f"type_agreement_{t}"] = round(float((det["type"].values[il[hit & m]] == t).mean()), 3)
                else:
                    r[f"type_agreement_{t}"] = None
        out[s] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--season", required=True)
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--adm", required=True, help="folder with bgd_admin0.shp and bgd_admin3.shp")
    ap.add_argument("--skdb", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    adm0 = gpd.read_file(f"{a.adm}/bgd_admin0.shp").to_crs(4326).union_all()
    raw = pd.read_parquet(a.raw)
    k = kiln_list(raw, adm0, a.thr)
    # the released detection file and the upazila table are written by release_table.py
    labels = label_kilns(a.skdb, adm0)
    areas, blocks = split_areas(a.skdb, adm0)
    v = validate(k, labels, areas, blocks)
    summary = {"season": a.season, "threshold": a.thr, "kilns": len(k),
               "by_type": k["type"].value_counts().to_dict(), "raw_detections": len(raw),
               "validation_vs_sentinelkilndb": v}
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/summary_{a.season}.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
