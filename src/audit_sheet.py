"""Contact sheets for visual review of detections.

Each item shows the 128 x 128 pixel window centred on the detection, with the same per-window stretch the
detector saw, upsampled 3x, and small ticks marking the centre (no box and no type are drawn, so the reviewer
is not led by the model). A second set of sheets shows the central 64 x 64 pixels at 6x; the audit labels were
made from those. Items are numbered; the sampled table is written next to the sheets.

usage: python audit_sheet.py detections.parquet <season> <thr> <n_per_type> <seed> <out_prefix>
                             [--nodet N] [--work DIR] [--adm0 PATH]
  detections.parquet is the raw window-detection file from season.py detect.
  --nodet N adds N random windows (inside Bangladesh) that contain no detection at or above thr.
"""
import argparse
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point

from postprocess import kiln_list
from season import stretch


def generate_sheets(
    raw_path,
    season,
    thr,
    n_per,
    seed,
    prefix,
    nodet=0,
    work="/content/work",
    adm0_path="/content/raw/bgd_admin0.shp",
):
    """Sample type-stratified detections and render full + 6x zoom review contact sheets."""
    import rasterio
    from PIL import Image, ImageDraw

    if not (np.isfinite(thr) and 0.0 <= thr <= 1.0):
        raise ValueError(f"threshold must be finite and in [0, 1], got {thr!r}")
    if n_per <= 0:
        raise ValueError(f"n_per must be positive, got {n_per}")
    if nodet < 0:
        raise ValueError(f"nodet must be non-negative, got {nodet}")
    adm0 = gpd.read_file(adm0_path).to_crs(4326).union_all()
    raw = pd.read_parquet(raw_path)
    k = kiln_list(raw, adm0, thr)
    if k.empty:
        raise ValueError("no detections found above threshold inside adm0")
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))[:n_per]] for _, g in k.groupby("type")]
    s = pd.concat(parts)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["kind"] = "detection"
    if nodet:
        rows = []
        tiles = sorted(raw.tile.unique())
        if not tiles:
            raise ValueError("cannot sample nodet windows: no tiles found in raw detections")
        hi = raw[raw.score >= thr]
        transformers = {}
        max_attempts = max(nodet * 200, 1000)
        attempts = 0
        while len(rows) < nodet:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"sampled only {len(rows)}/{nodet} no-detection windows after {max_attempts} attempts"
                )
            t = tiles[rng.integers(len(tiles))]
            with rasterio.open(f"{work}/comp_{season}/{t}.tif") as src:
                if src.height <= 128 or src.width <= 128:
                    continue
                r0, c0 = rng.integers(64, src.height - 64), rng.integers(64, src.width - 64)
                x, y = src.transform * (c0, r0)
                epsg = src.crs.to_epsg()
            if epsg not in transformers:
                transformers[epsg] = Transformer.from_crs(epsg, 4326, always_xy=True)
            lon, lat = transformers[epsg].transform(x, y)
            if not adm0.contains(Point(lon, lat)):
                continue
            h = hi[hi.tile == t]
            if len(h) and (np.hypot(h.x - x, h.y - y) < 900).any():
                continue
            rows.append(
                {
                    "tile": t,
                    "x": x,
                    "y": y,
                    "lon": lon,
                    "lat": lat,
                    "type": "-",
                    "score": np.nan,
                    "kind": "no_detection",
                }
            )
        s = pd.concat([s, pd.DataFrame(rows)], ignore_index=True)
    s["item"] = np.arange(1, len(s) + 1)

    out_dir = os.path.dirname(prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ims = []
    for r in s.itertuples():
        with rasterio.open(f"{work}/comp_{season}/{r.tile}.tif") as src:
            row, col = src.index(r.x, r.y)
            chip = src.read(window=((row - 64, row + 64), (col - 64, col + 64)), boundless=True, fill_value=0)
        im = Image.fromarray(stretch(chip).transpose(1, 2, 0)).resize((384, 384), Image.NEAREST)
        d = ImageDraw.Draw(im)
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            d.line([(192 + dx * 30, 192 + dy * 30), (192 + dx * 55, 192 + dy * 55)], fill=(255, 255, 0), width=2)
        d.rectangle([0, 0, 60, 22], fill=(0, 0, 0))
        d.text((4, 5), f"#{r.item}", fill=(255, 255, 255))
        ims.append(im)

    per = 20
    for p in range(0, len(ims), per):
        grid = Image.new("RGB", (5 * 388, 4 * 388), (255, 255, 255))
        for i, im in enumerate(ims[p:p + per]):
            grid.paste(im, ((i % 5) * 388, (i // 5) * 388))
        grid.save(f"{prefix}_{p // per + 1:02d}.png")

    # review sheets: the central 64 x 64 pixels (640 m) of each window at 6x, 10 items per sheet
    for p in range(0, len(ims), 10):
        grid = Image.new("RGB", (5 * 388, 2 * 388), (255, 255, 255))
        for i, im in enumerate(ims[p:p + 10]):
            z = im.crop((96, 96, 288, 288)).resize((384, 384), Image.NEAREST)
            d = ImageDraw.Draw(z)
            d.rectangle([0, 0, 60, 22], fill=(0, 0, 0))
            d.text((4, 5), f"#{p + i + 1}", fill=(255, 255, 255))
            grid.paste(z, ((i % 5) * 388, (i // 5) * 388))
        grid.save(f"{prefix}_zoom_{p // 10 + 1:02d}.png")

    s.drop(columns=[c for c in ["geometry"] if c in s], errors="ignore").to_csv(f"{prefix}_items.csv", index=False)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate blind visual-audit contact sheets.")
    ap.add_argument("raw_path", help="Raw window detections parquet from season.py detect")
    ap.add_argument("season", help="Season label (e.g. 2024-25)")
    ap.add_argument("thr", type=float, help="Detection score threshold")
    ap.add_argument("n_per_type", type=int, help="Detections to sample per predicted type")
    ap.add_argument("seed", type=int, help="Random seed")
    ap.add_argument("out_prefix", help="Output path prefix for PNG contact sheets and _items.csv")
    ap.add_argument("--nodet", type=int, default=0, help="Add N random no-detection control windows")
    ap.add_argument("--work", default="/content/work", help="Working directory holding comp_<season>/")
    ap.add_argument("--adm0", default="/content/raw/bgd_admin0.shp", help="Path to Bangladesh adm0 shapefile")
    args = ap.parse_args(argv)
    s = generate_sheets(
        args.raw_path,
        args.season,
        args.thr,
        args.n_per_type,
        args.seed,
        args.out_prefix,
        nodet=args.nodet,
        work=args.work,
        adm0_path=args.adm0,
    )
    print(len(s), "items;", s.groupby(["kind", "type"]).size().to_dict())


if __name__ == "__main__":
    main()
