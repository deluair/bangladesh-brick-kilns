"""Unit tests for geographic block splitting (src/geo_split.py)."""
from pathlib import Path

import pandas as pd
import pytest

import geo_split


def _make_chip_dir(root: Path):
    """Build a tiny synthetic SentinelKilnDB layout across multiple 0.5-degree blocks."""
    for split in ("train", "val", "test"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "yolo_obb_labels").mkdir(parents=True, exist_ok=True)

    # Interior chips across 10 distinct 0.5-deg blocks + 1 edge-straddling chip at lon=90.0001
    specs = [
        ("train", "23.25000_89.25000", "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n1 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6\n"),
        ("train", "23.75000_89.25000", "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("train", "24.25000_89.25000", "1 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("val", "24.75000_89.25000", "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("val", "23.25000_90.25000", "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("test", "23.75000_90.25000", "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("test", "24.25000_90.25000", "1 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("train", "24.75000_90.25000", "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),
        ("train", "25.25000_90.25000", ""),  # background chip (empty label file)
        ("val", "25.75000_90.25000", None),  # background chip (missing label file)
        ("train", "23.25000_90.00010", "2 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"),  # straddles lon=90.0 block edge
    ]
    for split, stem, label in specs:
        (root / split / "images" / f"{stem}.png").write_bytes(b"")
        if label is not None:
            (root / split / "yolo_obb_labels" / f"{stem}.txt").write_text(label)


def test_chip_table_parses_classes_and_backgrounds(tmp_path):
    _make_chip_dir(tmp_path)
    df = geo_split.chip_table(str(tmp_path))
    assert len(df) == 11
    row = df.set_index("stem").loc["23.25000_89.25000"]
    assert (row["CFCBK"], row["FCBK"], row["Zigzag"]) == (0, 1, 1)
    bg_empty = df.set_index("stem").loc["25.25000_90.25000"]
    bg_missing = df.set_index("stem").loc["25.75000_90.25000"]
    assert int(bg_empty[geo_split.CLASSES].sum()) == 0
    assert int(bg_missing[geo_split.CLASSES].sum()) == 0


def test_assign_drops_straddling_chips_and_isolates_blocks(tmp_path):
    _make_chip_dir(tmp_path)
    raw = geo_split.chip_table(str(tmp_path))
    sp1 = geo_split.assign(raw)
    sp2 = geo_split.assign(raw)

    # Edge-straddling chip at lon=90.0001 must be dropped
    assert "23.25000_90.00010" not in set(sp1["stem"])
    assert len(sp1) == 10

    # Deterministic given SEED
    pd.testing.assert_frame_equal(sp1, sp2)

    # Zero spatial block overlap across train / val / test
    block_splits = sp1.groupby(["bx", "by"])["split"].nunique()
    assert (block_splits == 1).all()
    assert set(sp1["split"]).issubset({"train", "val", "test"})
    assert sp1["in_bd_bbox"].all()


def test_assign_handles_empty_and_zero_kiln_inputs():
    empty = pd.DataFrame(columns=["orig_split", "stem", "lat", "lon", *geo_split.CLASSES])
    res_empty = geo_split.assign(empty)
    assert res_empty.empty
    assert {"split", "in_bd_bbox", "bx", "by", "n"}.issubset(res_empty.columns)

    # Zero-kiln chips across 10 blocks should not all collapse into 'test'
    rows = [("train", f"{23.25 + 0.5 * i:.5f}_90.25000", 23.25 + 0.5 * i, 90.25, 0, 0, 0) for i in range(10)]
    zeros = pd.DataFrame(rows, columns=["orig_split", "stem", "lat", "lon", *geo_split.CLASSES])
    res_zeros = geo_split.assign(zeros)
    assert len(res_zeros) == 10
    assert set(res_zeros["split"]) == {"train", "val", "test"}


def test_chip_table_rejects_negative_or_out_of_range_class_id(tmp_path):
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "yolo_obb_labels").mkdir(parents=True)
    (tmp_path / "train" / "images" / "23.25000_90.25000.png").write_bytes(b"")
    (tmp_path / "train" / "yolo_obb_labels" / "23.25000_90.25000.txt").write_text(
        "-1 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"
    )
    with pytest.raises(ValueError, match="invalid class id"):
        geo_split.chip_table(str(tmp_path))


def test_geo_split_empty_dtypes_malformed_stem_and_negative_counts(tmp_path):
    # Empty directory returns strictly typed numeric columns (never object dtype for lat/lon/counts)
    empty_df = geo_split.chip_table(str(tmp_path))
    assert empty_df.empty
    assert empty_df["lat"].dtype == "float64"
    assert empty_df["lon"].dtype == "float64"
    for c in geo_split.CLASSES:
        assert empty_df[c].dtype == "int64"

    # Malformed stem raises clear ValueError
    with pytest.raises(ValueError, match="chip stem"):
        geo_split.parse_chip_stem("not_a_valid_coord_stem")
    with pytest.raises(ValueError, match="WGS84"):
        geo_split.parse_chip_stem("95.0_90.25")

    # Negative kiln counts in assign() must raise ValueError
    bad_counts = pd.DataFrame(
        [
            {
                "orig_split": "train",
                "stem": "23.25_90.25",
                "lat": 23.25,
                "lon": 90.25,
                "CFCBK": -1,
                "FCBK": 1,
                "Zigzag": 0,
            }
        ]
    )
    with pytest.raises(ValueError, match="non-negative"):
        geo_split.assign(bad_counts)
