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
_SEASON_RE = re.compile(r"^(\d{4})-(\d{2})\Z")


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


def _parse_baseline(raw):
    try:
        val = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
    return val if np.isfinite(val) else 0.0


def _processing_baseline(item):
    return _parse_baseline(item.properties.get("s2:processing_baseline"))


def _finite_pct(raw, default=100.0):
    try:
        val = float(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default
    return val if np.isfinite(val) else default


def _overpass_key(item):
    """Canonical key for one Sentinel-2 overpass: (MGRS tile, acquisition timestamp).

    Planetary Computer retains both legacy PB 02.xx and ESA Collection-1 reprocessed PB 05.00
    items for the same pass; deduplicating on this key prevents double-weighting one date in
    the K-scene dry-season median composite.
    """
    tile = item.properties.get("s2:mgrs_tile") or ""
    raw_dt = item.properties.get("datetime")
    dt_str = str(raw_dt).strip() if raw_dt is not None else ""
    dt = re.sub(r"[-:]", "", dt_str[:19]) if dt_str else ""
    if not dt:
        parts = str(item.id).split("_")
        dt = parts[2] if len(parts) >= 3 else str(item.id)
    return (tile, dt)


def dedupe_overpasses(items):
    """Keep one STAC item per satellite overpass, preferring highest processing baseline."""
    best = {}
    for it in items:
        key = _overpass_key(it)
        nodata = _finite_pct(it.properties.get("s2:nodata_pixel_percentage"), default=100.0)
        cloud = _finite_pct(it.properties.get("eo:cloud_cover"), default=100.0)
        rank = (-_processing_baseline(it), nodata > 40.0, cloud, str(it.id))
        if key not in best or rank < best[key][0]:
            best[key] = (rank, it)
    return [pair[1] for pair in best.values()]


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
        unique_its = dedupe_overpasses(its)
        unique_its.sort(
            key=lambda i: (
                _finite_pct(i.properties.get("s2:nodata_pixel_percentage"), default=100.0) > 40.0,
                _finite_pct(i.properties.get("eo:cloud_cover"), default=100.0),
                -_processing_baseline(i),
                str(i.id),
            )
        )
        picks[tile] = unique_its[:K]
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


def median_composite_band(arrays, baselines, use_mask):
    """Compute baseline-harmonised uint16 per-pixel median for one spectral band across N scenes.

    Scenes with ESA processing baseline >= 04.00 have their +1000 DN offset removed before
    taking the median across valid observations; pixels with zero valid observations return 0.
    """
    n = len(arrays)
    if n == 0:
        raise ValueError("median_composite_band requires at least one scene array")
    mask = np.asarray(use_mask, dtype=bool)
    first = np.asarray(arrays[0])
    if first.ndim != 2:
        raise ValueError(f"scene arrays must be 2D (H, W), got shape {first.shape}")
    height, width = first.shape
    if len(baselines) != n or mask.shape != (n, height, width):
        raise ValueError("arrays, baselines, and use_mask must share the same scene count and 2D shape")
    cnt = mask.sum(axis=0)
    stack = np.empty((n, height, width), np.uint16)
    for k, (arr, pb) in enumerate(zip(arrays, baselines)):
        raw_arr = np.asarray(arr)
        if raw_arr.shape != (height, width):
            raise ValueError(f"scene array {k} shape {raw_arr.shape} does not match {(height, width)}")
        if np.issubdtype(raw_arr.dtype, np.floating):
            if not np.isfinite(raw_arr[mask[k]]).all():
                raise ValueError(f"scene array {k} contains non-finite values in valid pixels")
            a = np.where(mask[k], raw_arr, 0.0).astype(np.float64)
            if _parse_baseline(pb) >= 4.0:
                a = a - 1000.0  # PB 04.00+ adds a +1000 DN offset
            clamped = np.clip(a, 1.0, 65534.0).astype(np.uint16)
        else:
            a = np.where(mask[k], raw_arr, 0).astype(np.int64)
            if _parse_baseline(pb) >= 4.0:
                a = a - 1000  # PB 04.00+ adds a +1000 DN offset
            clamped = np.clip(a, 1, 65534).astype(np.uint16)
        stack[k] = np.where(mask[k], clamped, 65535)
    stack.sort(axis=0)
    lo = np.take_along_axis(stack, np.clip((cnt - 1) // 2, 0, n - 1)[None], 0)[0].astype(np.uint32)
    hi = np.take_along_axis(stack, np.clip(cnt // 2, 0, n - 1)[None], 0)[0].astype(np.uint32)
    med = ((lo + hi) // 2).astype(np.uint16)
    med[cnt == 0] = 0
    return med


def composite_tile(tile, items, out_dir):
    """Write <tile>.tif and return its metadata. Existing composites are kept; only metadata is rebuilt."""
    import rasterio

    if not items:
        raise ValueError(f"composite_tile({tile!r}) requires at least one STAC item")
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
    baselines = [_processing_baseline(it) for it in items]
    comp = np.zeros((3, height, width), np.uint16)
    for bi, b in enumerate(BANDS):
        with cf.ThreadPoolExecutor(8) as ex:
            arrs = list(ex.map(lambda it, band=b: _read(it.assets[band].href)[0], items))
        comp[bi] = median_composite_band(arrs, baselines, use)
        del arrs
    prof.update(count=3, dtype="uint16", compress="deflate", predictor=2, tiled=True,
                blockxsize=512, blockysize=512, nodata=0, BIGTIFF="IF_SAFER")
    with rasterio.open(out + ".part", "w", **prof) as dst:
        dst.write(comp)
    os.replace(out + ".part", out)
    return out, _meta(tile, items, valid, t0)


def stretch(chip):
    """SentinelKilnDB normalisation: per chip, per band (x - min) / (max - min + 1e-5) * 255."""
    arr = np.asarray(chip)
    if arr.ndim != 3 or arr.size == 0:
        raise ValueError(f"chip must be a non-empty 3D (C, H, W) array, got shape {arr.shape}")
    c = arr.astype(np.float64, copy=False)
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(c).all():
        raise ValueError("chip contains NaN or infinite values")
    mn = c.min(axis=(1, 2), keepdims=True)
    mx = c.max(axis=(1, 2), keepdims=True)
    span = mx - mn
    if not np.isfinite(span).all():
        raise ValueError("chip value range overflows float64")
    return np.clip((c - mn) / (span + 1e-5) * 255.0, 0.0, 255.0).astype(np.uint8)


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
    if not np.isfinite(radius_m) or radius_m < 0:
        raise ValueError(f"radius_m must be finite and non-negative, got {radius_m!r}")
    if df.empty:
        return df.reset_index(drop=True)
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    lon = np.asarray(df.lon.values, dtype=np.float64)
    lat = np.asarray(df.lat.values, dtype=np.float64)
    score = np.asarray(df.score.values, dtype=np.float64)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all() and np.isfinite(score).all()):
        raise ValueError("dedupe requires finite lon, lat, and score values")
    if not ((lon >= -180.0).all() and (lon <= 180.0).all() and (lat >= -90.0).all() and (lat <= 90.0).all()):
        raise ValueError("dedupe requires valid WGS84 lon in [-180, 180] and lat in [-90, 90]")
    t = Transformer.from_crs(4326, 32646, always_xy=True)
    x, y = t.transform(lon, lat)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("UTM 46N projection produced non-finite coordinates")
    order = np.argsort(-score, kind="mergesort")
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
