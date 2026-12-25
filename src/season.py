"""Dry-season Sentinel-2 composites and national kiln detection for Bangladesh.

composite: for every Sentinel-2 MGRS tile that touches Bangladesh, take the K least-cloudy
           L2A scenes of the dry season (1 Nov to 31 Mar) from Microsoft Planetary Computer,
           mask cloud, shadow and cirrus with the scene classification layer (SCL), and write a
           per-pixel median of B04, B03, B02 (the red, green, blue order of SentinelKilnDB).
detect:    cut each composite into 128 x 128 pixel windows (stride 96), give each window the
           same per-window, per-band min-max stretch to 8 bits that SentinelKilnDB used, run the
           oriented-box detector, and write every detection with its score.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import time

import numpy as np

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("VSI_CACHE", "TRUE")

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
BD_BBOX = [88.0, 20.6, 92.7, 26.7]
BANDS = ["B04", "B03", "B02"]
VALID_SCL = {2, 4, 5, 6, 7, 11}   # dark area, vegetation, bare, water, unclassified, snow
K = 5                             # scenes per tile per season
CHIP, STRIDE = 128, 96
_SEASON_RE = re.compile(r"^(\d{4})-(\d{2})$")


def season_dates(season):
    m = _SEASON_RE.match(str(season))
    if not m:
        raise ValueError(f"season must match YYYY-YY (e.g. '2024-25'), got {season!r}")
    y0 = int(m.group(1))
    y1_short = int(m.group(2))
    if (y0 + 1) % 100 != y1_short:
        raise ValueError(f"season end year does not follow start year: {season!r}")
    return f"{y0}-11-01/{y0 + 1}-03-31"


def bd_polygon(adm0_path):
    import geopandas as gpd
    return gpd.read_file(adm0_path).to_crs(4326).union_all()


def select_scenes(season, bd):
    import planetary_computer
    import pystac_client
    from shapely.geometry import shape

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=BD_BBOX,
                            datetime=season_dates(season)).items())
    by_tile = {}
    for it in items:
        if not shape(it.geometry).intersects(bd):
            continue
        by_tile.setdefault(it.properties["s2:mgrs_tile"], []).append(it)
    picks = {}
    for tile, its in by_tile.items():
        its.sort(key=lambda i: (i.properties.get("s2:nodata_pixel_percentage", 0) > 40,
                                i.properties["eo:cloud_cover"]))
        picks[tile] = its[:K]
    return picks


def _read(href, out_shape=None):
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(href) as src:
        if out_shape is None:
            return src.read(1), src.profile
        return src.read(1, out_shape=out_shape, resampling=Resampling.nearest), None


def _masks(items, height, width):
    with cf.ThreadPoolExecutor(8) as ex:
        scls = list(ex.map(lambda it: _read(it.assets["SCL"].href, (height, width))[0], items))
    valid = np.stack([np.isin(s, list(VALID_SCL)) for s in scls])
    anydata = np.stack([s > 0 for s in scls])
    return valid, anydata


def _meta(tile, items, valid, t0):
    return {"tile": tile, "scenes": [i.id for i in items],
            "dates": [i.properties["datetime"][:10] for i in items],
            "cloud_cover": [i.properties["eo:cloud_cover"] for i in items],
            "processing_baseline": [i.properties.get("s2:processing_baseline") for i in items],
            "clear_obs_mean": round(float(valid.sum(0).mean()), 4),
            "no_clear_share": float((~valid.any(0)).mean()),
            "seconds": round(time.time() - t0, 1)}


def composite_tile(tile, items, out_dir):
    """Write <tile>.tif and return its metadata. Existing composites are kept; only metadata is rebuilt."""
    import rasterio

    out = f"{out_dir}/{tile}.tif"
    t0 = time.time()
    if os.path.exists(out):
        with rasterio.open(out) as src:
            height, width = src.height, src.width
        valid, _ = _masks(items, height, width)
        return out, _meta(tile, items, valid, t0)
    ref, prof = _read(items[0].assets["B04"].href)
    height, width = ref.shape
    del ref
    valid, anydata = _masks(items, height, width)
    # pixels with no clear observation fall back to every observation that has data
    use = valid | ((~valid.any(0))[None] & anydata)
    del anydata
    cnt = use.sum(0)
    n = len(items)
    comp = np.zeros((3, height, width), np.uint16)
    for bi, b in enumerate(BANDS):
        with cf.ThreadPoolExecutor(8) as ex:
            arrs = list(ex.map(lambda it, band=b: _read(it.assets[band].href)[0], items))
        stack = np.empty((n, height, width), np.uint16)
        for k, (it, a) in enumerate(zip(items, arrs)):
            a = a.astype(np.int32)
            if float(it.properties.get("s2:processing_baseline", "0")) >= 4.0:
                a -= 1000          # PB 04.00+ adds a +1000 DN offset
            stack[k] = np.where(use[k], np.clip(a, 1, 65534), 65535)
        del arrs
        stack.sort(axis=0)
        lo = np.take_along_axis(stack, np.clip((cnt - 1) // 2, 0, n - 1)[None], 0)[0].astype(np.uint32)
        hi = np.take_along_axis(stack, np.clip(cnt // 2, 0, n - 1)[None], 0)[0].astype(np.uint32)
        med = ((lo + hi) // 2).astype(np.uint16)
        med[cnt == 0] = 0
        comp[bi] = med
        del stack, lo, hi, med
    prof.update(count=3, dtype="uint16", compress="deflate", predictor=2, tiled=True,
                blockxsize=512, blockysize=512, nodata=0, BIGTIFF="IF_SAFER")
    with rasterio.open(out + ".part", "w", **prof) as dst:
        dst.write(comp)
    os.replace(out + ".part", out)
    return out, _meta(tile, items, valid, t0)


def stretch(chip):
    """SentinelKilnDB normalisation: per chip, per band (x - min) / (max - min + 1e-5) * 255."""
    c = chip.astype(np.float64)
    mn = c.min(axis=(1, 2), keepdims=True)
    mx = c.max(axis=(1, 2), keepdims=True)
    return ((c - mn) / (mx - mn + 1e-5) * 255).astype(np.uint8)


def detect_tile(model, path, bd_buf_utm, conf=0.05, batch=512, half=True):
    """Return rows (lon, lat, x_utm, y_utm, epsg, cls, score, w_m, h_m, angle, edge_px) and window count."""
    import rasterio
    from pyproj import Transformer
    from shapely.geometry import Point
    from shapely.prepared import prep

    with rasterio.open(path) as src:
        img = src.read()
        tr = src.transform
        epsg = src.crs.to_epsg()
    to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
    area = prep(bd_buf_utm[epsg])
    height, width = img.shape[1:]
    wins = []
    for r0 in range(0, height - CHIP + 1, STRIDE):
        for c0 in range(0, width - CHIP + 1, STRIDE):
            x, y = tr * (c0 + CHIP / 2, r0 + CHIP / 2)
            if not area.contains(Point(x, y)):
                continue
            chip = img[:, r0:r0 + CHIP, c0:c0 + CHIP]
            if (chip == 0).all(0).mean() > 0.2:
                continue
            wins.append((r0, c0))
    rows = []
    for i in range(0, len(wins), batch):
        part = wins[i:i + batch]
        # ultralytics reads numpy arrays as BGR, like cv2.imread of the training PNGs
        ims = [np.ascontiguousarray(stretch(img[:, r0:r0 + CHIP, c0:c0 + CHIP]).transpose(1, 2, 0)[:, :, ::-1])
               for r0, c0 in part]
        res = model.predict(ims, imgsz=512, conf=conf, verbose=False, half=half)
        for (r0, c0), rr in zip(part, res):
            if rr.obb is None or len(rr.obb) == 0:
                continue
            xywhr = rr.obb.xywhr.cpu().numpy()
            cl = rr.obb.cls.cpu().numpy()
            sc = rr.obb.conf.cpu().numpy()
            for (cx, cy, w, h, a), c, s in zip(xywhr, cl, sc):
                # record distance to nearest window edge; postprocess.py drops boxes with edge_px < EDGE_PX (8 px)
                edge = min(cx, cy, CHIP - cx, CHIP - cy)
                x, y = tr * (c0 + cx, r0 + cy)
                lon, lat = to_ll.transform(x, y)
                rows.append(
                    (lon, lat, x, y, epsg, int(c), float(s), float(w * 10), float(h * 10), float(a), float(edge))
                )
    return rows, len(wins)


def dedupe(df, radius_m=40.0):
    """Greedy suppression by score within radius_m, in a single metric CRS (UTM 46N)."""
    if df.empty:
        return df.reset_index(drop=True)
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    t = Transformer.from_crs(4326, 32646, always_xy=True)
    x, y = t.transform(df.lon.values, df.lat.values)
    order = np.argsort(-df.score.values)
    xy = np.c_[x, y][order]
    tree = cKDTree(xy)
    keep = np.ones(len(xy), bool)
    for i in range(len(xy)):
        if not keep[i]:
            continue
        for j in tree.query_ball_point(xy[i], radius_m):
            if j > i:
                keep[j] = False
    return df.iloc[order[keep]].reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["composite", "detect"])
    ap.add_argument("--season", required=True)            # e.g. 2024-25
    ap.add_argument("--adm0", default="/content/raw/bgd_admin0.shp")
    ap.add_argument("--tiles", default="all")
    ap.add_argument("--work", default="/content/work")
    ap.add_argument("--weights", default="/content/runs/kiln/weights/best.pt")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None, help="detections parquet (default work/raw_dets_<season>.parquet)")
    a = ap.parse_args(argv)
    bd = bd_polygon(a.adm0)
    cdir = f"{a.work}/comp_{a.season}"
    os.makedirs(cdir, exist_ok=True)
    if a.step == "composite":
        picks = select_scenes(a.season, bd)
        tiles = sorted(picks) if a.tiles == "all" else a.tiles.split(",")
        print(a.season, "tiles", len(tiles), flush=True)
        done = set()
        mpath = f"{cdir}/scenes.jsonl"
        if os.path.exists(mpath):
            with open(mpath) as fh:
                done = {json.loads(line)["tile"] for line in fh if line.strip()}
        with cf.ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(composite_tile, t, picks[t], cdir): t for t in tiles if t not in done}
            for f in cf.as_completed(futs):
                _path, meta = f.result()
                with open(mpath, "a") as fh:
                    fh.write(json.dumps(meta) + "\n")
                print(json.dumps(meta), flush=True)
    else:
        import geopandas as gpd
        import pandas as pd
        from ultralytics import YOLO

        model = YOLO(a.weights)
        bdg = gpd.GeoSeries([bd], crs=4326)
        buf = {e: bdg.to_crs(e).buffer(2000).iloc[0] for e in (32645, 32646)}
        tiles = sorted(p[:-4] for p in os.listdir(cdir) if p.endswith(".tif"))
        if a.tiles != "all":
            tiles = [t for t in tiles if t in a.tiles.split(",")]
        allrows = []
        nwin = 0
        for t in tiles:
            t0 = time.time()
            rows, nw = detect_tile(model, f"{cdir}/{t}.tif", buf)
            nwin += nw
            allrows += [(t, *r) for r in rows]
            print(t, "windows", nw, "raw dets", len(rows), round(time.time() - t0, 1), "s", flush=True)
        df = pd.DataFrame(
            allrows,
            columns=["tile", "lon", "lat", "x", "y", "epsg", "cls", "score", "w_m", "h_m", "angle", "edge_px"],
        )
        df.to_parquet(a.out or f"{a.work}/raw_dets_{a.season}.parquet")
        print("windows", nwin, "raw detections", len(df))


if __name__ == "__main__":
    main()
