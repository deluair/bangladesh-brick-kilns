"""Contact sheets for visual review of detections.

Each item shows the 128 x 128 pixel window centred on the detection, with the same per-window stretch the
detector saw, upsampled 3x, and small ticks marking the centre (no box and no type are drawn, so the reviewer
is not led by the model). A second set of sheets shows the central 64 x 64 pixels at 6x; the audit labels were
made from those. Items are numbered; the sampled table is written next to the sheets.

usage: python audit_sheet.py detections.parquet <season> <thr> <n_per_type> <seed> <out_prefix> [--nodet N]
  detections.parquet is the raw window-detection file from season.py detect.
  --nodet N adds N random windows (inside Bangladesh) that contain no detection at or above thr.
"""
import sys, os
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from PIL import Image, ImageDraw
from season import stretch
from postprocess import kiln_list

raw_path, season, thr, n_per, seed, prefix = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
nodet = int(sys.argv[sys.argv.index("--nodet") + 1]) if "--nodet" in sys.argv else 0
work = "/content/work"
adm0 = gpd.read_file("/content/raw/bgd_admin0.shp").to_crs(4326).union_all()
raw = pd.read_parquet(raw_path)
k = kiln_list(raw, adm0, thr)
rng = np.random.default_rng(seed)
parts = []
for t, g in k.groupby("type"):
    parts.append(g.iloc[rng.permutation(len(g))[:n_per]])
s = pd.concat(parts)
s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
s["kind"] = "detection"
if nodet:
    rows = []
    tiles = sorted(raw.tile.unique())
    hi = raw[raw.score >= thr]
    while len(rows) < nodet:
        t = tiles[rng.integers(len(tiles))]
        with rasterio.open(f"{work}/comp_{season}/{t}.tif") as src:
            r0, c0 = rng.integers(64, src.height - 64), rng.integers(64, src.width - 64)
            x, y = src.transform * (c0, r0)
            from pyproj import Transformer
            lon, lat = Transformer.from_crs(src.crs.to_epsg(), 4326, always_xy=True).transform(x, y)
        from shapely.geometry import Point
        if not adm0.contains(Point(lon, lat)):
            continue
        h = hi[hi.tile == t]
        if len(h) and (np.hypot(h.x - x, h.y - y) < 900).any():
            continue
        rows.append({"tile": t, "x": x, "y": y, "lon": lon, "lat": lat, "type": "-", "score": np.nan, "kind": "no_detection"})
    s = pd.concat([s, pd.DataFrame(rows)], ignore_index=True)
s["item"] = np.arange(1, len(s) + 1)
ims = []
for r in s.itertuples():
    with rasterio.open(f"{work}/comp_{season}/{r.tile}.tif") as src:
        row, col = src.index(r.x, r.y)
        chip = src.read(window=((row - 64, row + 64), (col - 64, col + 64)), boundless=True, fill_value=0)
    im = Image.fromarray(stretch(chip).transpose(1, 2, 0)).resize((384, 384), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        d.line([(192 + dx * 30, 192 + dy * 30), (192 + dx * 55, 192 + dy * 55)], fill=(255, 255, 0), width=2)
    d.rectangle([0, 0, 60, 22], fill=(0, 0, 0)); d.text((4, 5), f"#{r.item}", fill=(255, 255, 255))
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
        d = ImageDraw.Draw(z); d.rectangle([0, 0, 60, 22], fill=(0, 0, 0)); d.text((4, 5), f"#{p + i + 1}", fill=(255, 255, 255))
        grid.paste(z, ((i % 5) * 388, (i // 5) * 388))
    grid.save(f"{prefix}_zoom_{p // 10 + 1:02d}.png")
s.drop(columns=[c for c in ["geometry"] if c in s], errors="ignore").to_csv(f"{prefix}_items.csv", index=False)
print(len(s), "items;", s.groupby(["kind", "type"]).size().to_dict())
