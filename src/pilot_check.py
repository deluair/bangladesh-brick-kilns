"""Recall and precision of the national inference path on one composite tile, against SentinelKilnDB kilns."""
import argparse
import json
import os

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from postprocess import kiln_list, label_kilns, split_areas, validate


def pilot_check(raw_path, tif_path, thr, adm0_path="/content/raw/bgd_admin0.shp", skdb_root="/content/skdb"):
    """Validate detections within a single Sentinel-2 tile footprint against SentinelKilnDB."""
    import rasterio

    adm0 = gpd.read_file(adm0_path).to_crs(4326).union_all()
    with rasterio.open(tif_path) as s:
        fp = gpd.GeoSeries([box(*s.bounds)], crs=s.crs).to_crs(4326).iloc[0].buffer(-0.01)
    k = kiln_list(pd.read_parquet(raw_path), adm0, thr)
    labels = label_kilns(skdb_root, adm0)
    areas, blocks = split_areas(skdb_root, adm0)
    areas = {s: a.intersection(fp) for s, a in areas.items()}
    return {
        "tile": os.path.basename(tif_path),
        "threshold": thr,
        "kilns_detected_in_tile": int(k.within(fp).sum()),
        "validation": validate(k[k.within(fp)], labels[labels.within(fp)], areas, blocks),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate detections on a single composite tile against SentinelKilnDB.")
    ap.add_argument("raw_path", help="Raw detections parquet path")
    ap.add_argument("tif_path", help="Composite GeoTIFF tile path")
    ap.add_argument("thr", type=float, help="Detection score threshold")
    ap.add_argument("--adm0", default="/content/raw/bgd_admin0.shp", help="Path to Bangladesh adm0 shapefile")
    ap.add_argument("--skdb", default="/content/skdb", help="Path to SentinelKilnDB root directory")
    args = ap.parse_args(argv)
    print(json.dumps(pilot_check(args.raw_path, args.tif_path, args.thr, args.adm0, args.skdb), indent=1))


if __name__ == "__main__":
    main()
