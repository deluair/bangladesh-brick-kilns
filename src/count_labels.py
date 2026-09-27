"""Count SentinelKilnDB kilns in Bangladesh by type.

Each chip PNG is named <lat>_<lon> of its centre; a pixel is 10 m / 111,319.49 m per degree
(the EPSG:4326 grid of the Google Earth Engine export). A kiln that falls inside several
overlapping chips is counted once: boxes within 20 m of each other are merged.
"""
import glob, os, sys, json
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from geo_split import PX

root, adm0_path = sys.argv[1], sys.argv[2]
rows = []
for split in ["train", "val", "test"]:
    for f in glob.glob(f"{root}/{split}/dota_labels/*.txt"):
        lat_c, lon_c = map(float, os.path.basename(f)[:-4].split("_"))
        for ln in open(f):
            p = ln.split()
            if len(p) < 9:
                continue
            xs = np.array(p[0:8:2], float); ys = np.array(p[1:8:2], float)
            rows.append((split, p[8], lon_c + (xs.mean() - 64) * PX, lat_c - (ys.mean() - 64) * PX))
b = pd.DataFrame(rows, columns=["split", "type", "lon", "lat"])
g = gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b.lon, b.lat), crs=4326).to_crs(32646)
xy = np.c_[g.geometry.x, g.geometry.y]
out = {"boxes": int(len(b)), "boxes_by_type": b.type.value_counts().to_dict()}
for R in (20, 30, 50):
    pr = cKDTree(xy).query_pairs(R, output_type="ndarray")
    n = len(g)
    nc, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
    out[f"unique_kilns_merge_{R}m"] = int(nc)
    if R == 20:
        g["k"] = lab
k = g.groupby("k").agg(type=("type", "first"), ntypes=("type", "nunique"), lon=("lon", "mean"), lat=("lat", "mean"),
                       splits=("split", lambda s: len(set(s))))
out["kilns_with_conflicting_types"] = int((k.ntypes > 1).sum())
out["kilns_in_more_than_one_official_split"] = int((k.splits > 1).sum())
k = gpd.GeoDataFrame(k, geometry=gpd.points_from_xy(k.lon, k.lat), crs=4326)
out["all_countries_by_type"] = k["type"].value_counts().to_dict()
bd = gpd.read_file(adm0_path).to_crs(4326).union_all()
inbd = k.within(bd)
out["bangladesh_by_type"] = k[inbd]["type"].value_counts().to_dict()
out["bangladesh_total"] = int(inbd.sum())
out["outside_bangladesh_within_2km"] = int(((~inbd) & (k.to_crs(32646).distance(gpd.GeoSeries([bd], crs=4326).to_crs(32646).iloc[0]) < 2000)).sum())
print(json.dumps(out, indent=1))
