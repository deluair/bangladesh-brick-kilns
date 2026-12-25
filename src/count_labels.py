"""Count SentinelKilnDB kilns in Bangladesh by type.

Each chip PNG is named <lat>_<lon> of its centre; a pixel is 10 m / 111,319.49 m per degree
(the EPSG:4326 grid of the Google Earth Engine export). A kiln that falls inside several
overlapping chips is counted once: boxes within 20 m of each other are merged.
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

from geo_split import PX, parse_chip_stem


def count_labels(root, adm0_path):
    """Deduplicate SentinelKilnDB DOTA boxes and count kilns across all countries and inside Bangladesh."""
    rows = []
    for split in ["train", "val", "test"]:
        for f in sorted(glob.glob(f"{root}/{split}/dota_labels/*.txt")):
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
                    rows.append((split, p[8], lon_c + (xs.mean() - 64) * PX, lat_c - (ys.mean() - 64) * PX))
    if not rows:
        return {
            "boxes": 0,
            "boxes_by_type": {},
            "unique_kilns_merge_20m": 0,
            "unique_kilns_merge_30m": 0,
            "unique_kilns_merge_50m": 0,
            "kilns_with_conflicting_types": 0,
            "kilns_in_more_than_one_official_split": 0,
            "all_countries_by_type": {},
            "bangladesh_by_type": {},
            "bangladesh_total": 0,
            "outside_bangladesh_within_2km": 0,
        }
    b = pd.DataFrame(rows, columns=["split", "type", "lon", "lat"])
    g = gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b.lon, b.lat), crs=4326).to_crs(32646)
    xy = np.c_[g.geometry.x, g.geometry.y]
    out = {"boxes": len(b), "boxes_by_type": b.type.value_counts().to_dict()}
    for radius in (20, 30, 50):
        pr = cKDTree(xy).query_pairs(radius, output_type="ndarray")
        n = len(g)
        nc, lab = connected_components(
            coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)),
            directed=False,
        )
        out[f"unique_kilns_merge_{radius}m"] = int(nc)
        if radius == 20:
            g["k"] = lab
    k = g.groupby("k").agg(
        type=("type", "first"),
        ntypes=("type", "nunique"),
        lon=("lon", "mean"),
        lat=("lat", "mean"),
        splits=("split", lambda s: len(set(s))),
    )
    out["kilns_with_conflicting_types"] = int((k.ntypes > 1).sum())
    out["kilns_in_more_than_one_official_split"] = int((k.splits > 1).sum())
    k = gpd.GeoDataFrame(k, geometry=gpd.points_from_xy(k.lon, k.lat), crs=4326)
    out["all_countries_by_type"] = k["type"].value_counts().to_dict()
    bd = gpd.read_file(adm0_path).to_crs(4326).union_all()
    inbd = k.within(bd)
    out["bangladesh_by_type"] = k[inbd]["type"].value_counts().to_dict()
    out["bangladesh_total"] = int(inbd.sum())
    bd_utm = gpd.GeoSeries([bd], crs=4326).to_crs(32646).iloc[0]
    out["outside_bangladesh_within_2km"] = int(((~inbd) & (k.to_crs(32646).distance(bd_utm) < 2000)).sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Count deduplicated SentinelKilnDB kilns inside Bangladesh.")
    ap.add_argument("skdb_root", help="Path to SentinelKilnDB root directory")
    ap.add_argument("adm0_path", help="Path to Bangladesh adm0 shapefile")
    args = ap.parse_args(argv)
    print(json.dumps(count_labels(args.skdb_root, args.adm0_path), indent=1))


if __name__ == "__main__":
    main()
