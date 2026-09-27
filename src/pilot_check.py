"""Recall and precision of the national inference path on one composite tile, against SentinelKilnDB kilns."""
import json, sys
import geopandas as gpd, pandas as pd, rasterio
from shapely.geometry import box
from postprocess import kiln_list, label_kilns, split_areas, validate

raw_path, tif, thr = sys.argv[1], sys.argv[2], float(sys.argv[3])
adm0 = gpd.read_file("/content/raw/bgd_admin0.shp").to_crs(4326).union_all()
with rasterio.open(tif) as s:
    fp = gpd.GeoSeries([box(*s.bounds)], crs=s.crs).to_crs(4326).iloc[0].buffer(-0.01)
k = kiln_list(pd.read_parquet(raw_path), adm0, thr)
labels = label_kilns("/content/skdb", adm0)
areas, blocks = split_areas("/content/skdb", adm0)
areas = {s: a.intersection(fp) for s, a in areas.items()}
print(json.dumps({"tile": tif.split("/")[-1], "threshold": thr, "kilns_detected_in_tile": int(k.within(fp).sum()),
                  "validation": validate(k[k.within(fp)], labels[labels.within(fp)], areas, blocks)}, indent=1))
