"""Geographic train/val/test split for SentinelKilnDB chips.

The official SentinelKilnDB split assigns chips at random, and because chips overlap
(128 px windows on a 98 px stride) the same kiln appears in train and test. Here every
chip is assigned by the 0.5-degree block that contains its centre; blocks are shuffled
with a fixed seed and filled to 70/15/15 of labelled kilns. Chips whose footprint
crosses a block edge are dropped, so no pixel is shared between splits.
"""
import glob
import os

import numpy as np
import pandas as pd

BLOCK = 0.5                      # degrees
PX = 10 / 111319.49079327357     # GEE EPSG:4326 pixel at 10 m, in degrees
HALF = 64 * PX                   # half chip width in degrees
SEED = 20260927
CLASSES = ["CFCBK", "FCBK", "Zigzag"]  # yolo ids 0, 1, 2


def parse_chip_stem(stem):
    """Parse a '<lat>_<lon>' chip stem into finite WGS84 coordinates."""
    parts = str(stem).split("_")
    if len(parts) != 2:
        raise ValueError(f"chip stem must be '<lat>_<lon>', got {stem!r}")
    try:
        lat, lon = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError(f"chip stem must contain numeric '<lat>_<lon>', got {stem!r}") from exc
    if not (np.isfinite(lat) and np.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"chip stem coordinates must be finite WGS84 lat/lon, got {stem!r}")
    return lat, lon


def chip_table(root):
    rows = []
    for split in ["train", "val", "test"]:
        for p in sorted(glob.glob(f"{root}/{split}/images/*.png")):
            stem = os.path.basename(p)[:-4]
            lat, lon = parse_chip_stem(stem)
            lab = f"{root}/{split}/yolo_obb_labels/{stem}.txt"
            n = [0, 0, 0]
            if os.path.exists(lab):
                with open(lab) as fh:
                    for ln in fh:
                        if ln.strip():
                            cid = int(ln.split()[0])
                            if not (0 <= cid < len(CLASSES)):
                                raise ValueError(f"invalid class id {cid} in {lab}")
                            n[cid] += 1
            rows.append((split, stem, lat, lon, *n))
    if not rows:
        return pd.DataFrame(
            {
                "orig_split": pd.Series(dtype=object),
                "stem": pd.Series(dtype=object),
                "lat": pd.Series(dtype="float64"),
                "lon": pd.Series(dtype="float64"),
                **{c: pd.Series(dtype="int64") for c in CLASSES},
            }
        )
    return pd.DataFrame(rows, columns=["orig_split", "stem", "lat", "lon", *CLASSES])


def assign(df, bd_bbox=(88.0, 20.5, 92.7, 26.7)):
    df = df.copy()
    if df.empty:
        for col in ("n", "bx", "by", "split", "in_bd_bbox"):
            df[col] = pd.Series(dtype=object if col == "split" else (bool if col == "in_bd_bbox" else int))
        return df
    if not (
        np.isfinite(df.lat.values).all()
        and np.isfinite(df.lon.values).all()
        and df.lat.between(-90.0, 90.0).all()
        and df.lon.between(-180.0, 180.0).all()
    ):
        raise ValueError("chip coordinates must be finite WGS84 lat/lon values")
    counts = df[CLASSES].to_numpy(dtype=np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("class kiln counts must be finite and non-negative")
    df["n"] = df[CLASSES].sum(axis=1)
    df["bx"] = np.floor(df.lon / BLOCK).astype(int)
    df["by"] = np.floor(df.lat / BLOCK).astype(int)
    # drop chips whose footprint crosses a block edge
    fx = df.lon / BLOCK - df.bx
    fy = df.lat / BLOCK - df.by
    edge = HALF / BLOCK
    df = df[(fx > edge) & (fx < 1 - edge) & (fy > edge) & (fy < 1 - edge)].copy()
    if df.empty:
        df["split"] = pd.Series(dtype=object)
        df["in_bd_bbox"] = pd.Series(dtype=bool)
        return df
    blocks = df.groupby(["bx", "by"]).n.sum().reset_index()
    rng = np.random.default_rng(SEED)
    blocks = blocks.iloc[rng.permutation(len(blocks))].reset_index(drop=True)
    total_kilns = blocks.n.sum()
    cum = blocks.n.cumsum() / total_kilns if total_kilns > 0 else np.arange(1, len(blocks) + 1) / len(blocks)
    blocks["split"] = np.where(cum <= 0.70, "train", np.where(cum <= 0.85, "val", "test"))
    df = df.merge(blocks[["bx", "by", "split"]], on=["bx", "by"])
    df["in_bd_bbox"] = df.lon.between(bd_bbox[0], bd_bbox[2]) & df.lat.between(bd_bbox[1], bd_bbox[3])
    return df
