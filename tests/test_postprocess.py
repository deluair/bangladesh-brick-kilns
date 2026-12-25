"""Unit tests for post-processing, label deduplication, validation, crosscheck, and dataset prep."""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

import audit_crosscheck
import count_labels
import geo_split
import postprocess
import prepare_dataset


def _build_synthetic_skdb(root: Path):
    """Create a synthetic SentinelKilnDB folder with overlapping chips and DOTA + YOLO-OBB labels."""
    for split in ("train", "val", "test"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "dota_labels").mkdir(parents=True, exist_ok=True)
        (root / split / "yolo_obb_labels").mkdir(parents=True, exist_ok=True)

    # Kiln A appears in two overlapping chips across train & val (testing 20 m merge + cross-split count)
    # Center of chip 1: (23.75, 90.25), box at pixel (64, 64) -> exact (23.75, 90.25)
    # Center of chip 2: shifted +5 px (~50 m) east, box at pixel (59, 64) -> same ground kiln (~0 m apart)
    lat_a, lon_a = 23.75000, 90.25000
    lon_a2 = lon_a + 5 * geo_split.PX
    dota_center = "60 60 68 60 68 68 60 68 Zigzag 0\n"
    dota_shifted = "55 60 63 60 63 68 55 68 Zigzag 0\n"
    yolo_zz = "2 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6\n"

    # Chip 1 & 2 (same kiln A, inside Bangladesh box)
    s1 = f"{lat_a:.5f}_{lon_a:.5f}"
    s2 = f"{lat_a:.5f}_{lon_a2:.5f}"
    (root / "train" / "images" / f"{s1}.png").write_bytes(b"")
    (root / "train" / "dota_labels" / f"{s1}.txt").write_text(dota_center)
    (root / "train" / "yolo_obb_labels" / f"{s1}.txt").write_text(yolo_zz)

    (root / "val" / "images" / f"{s2}.png").write_bytes(b"")
    (root / "val" / "dota_labels" / f"{s2}.txt").write_text(dota_shifted)
    (root / "val" / "yolo_obb_labels" / f"{s2}.txt").write_text(yolo_zz)

    # Kiln B in another block (FCBK, inside Bangladesh box)
    s3 = "24.25000_89.75000"
    (root / "test" / "images" / f"{s3}.png").write_bytes(b"")
    (root / "test" / "dota_labels" / f"{s3}.txt").write_text("60 60 68 60 68 68 60 68 FCBK 0\n")
    (root / "test" / "yolo_obb_labels" / f"{s3}.txt").write_text("1 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6\n")

    # Kiln C outside Bangladesh box (~1.0 km east of lon=91.0 -> < 2 km border distance, interior to [91.0, 91.5])
    s4 = "23.75000_91.01000"
    (root / "train" / "images" / f"{s4}.png").write_bytes(b"")
    (root / "train" / "dota_labels" / f"{s4}.txt").write_text("60 60 68 60 68 68 60 68 FCBK 0\n")
    (root / "train" / "yolo_obb_labels" / f"{s4}.txt").write_text("1 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6\n")


def test_kiln_list_filters_edge_dedupes_thresholds_and_clips():
    adm0 = box(89.0, 23.0, 91.0, 25.0)
    raw = pd.DataFrame(
        [
            # Near edge (edge_px=4 < 8) -> dropped
            {"lon": 90.2500, "lat": 23.7500, "score": 0.90, "cls": 2, "edge_px": 4.0},
            # Good Zigzag detection -> kept
            {"lon": 90.2500, "lat": 23.7500, "score": 0.70, "cls": 2, "edge_px": 20.0},
            # Duplicate within 40 m -> suppressed
            {"lon": 90.2501, "lat": 23.7500, "score": 0.55, "cls": 1, "edge_px": 25.0},
            # Below threshold 0.328 -> dropped
            {"lon": 89.7500, "lat": 24.2500, "score": 0.25, "cls": 1, "edge_px": 30.0},
            # Outside adm0 polygon -> dropped
            {"lon": 92.5000, "lat": 23.7500, "score": 0.85, "cls": 0, "edge_px": 30.0},
            # Valid FCBK inside adm0 -> kept
            {"lon": 89.8000, "lat": 24.2000, "score": 0.61, "cls": 1, "edge_px": 15.0},
        ]
    )
    out = postprocess.kiln_list(raw, adm0, thr=0.328)
    assert len(out) == 2
    assert set(out["type"]) == {"Zigzag", "FCBK"}
    assert (out["score"] >= 0.328).all()


def test_label_kilns_validate_and_count_labels_end_to_end(tmp_path):
    skdb = tmp_path / "skdb"
    _build_synthetic_skdb(skdb)
    adm0_poly = box(89.0, 23.0, 91.0, 25.0)
    adm0_shp = tmp_path / "bgd_admin0.shp"
    gpd.GeoDataFrame({"id": [1]}, geometry=[adm0_poly], crs=4326).to_file(adm0_shp)

    # label_kilns merges the 2 overlapping boxes for Kiln A and excludes Kiln C outside adm0
    labels = postprocess.label_kilns(str(skdb), adm0_poly)
    assert len(labels) == 2
    assert set(labels["type"]) == {"Zigzag", "FCBK"}

    # count_labels reproduces exact counts including cross-split leakage and 2 km border kiln
    summary = count_labels.count_labels(str(skdb), str(adm0_shp))
    assert summary["boxes"] == 4
    assert summary["unique_kilns_merge_20m"] == 3
    assert summary["kilns_with_conflicting_types"] == 0
    assert summary["kilns_in_more_than_one_official_split"] == 1
    assert summary["bangladesh_total"] == 2
    assert summary["outside_bangladesh_within_2km"] == 1

    # split_areas + validate: 1 matched Zigzag (correct type) + 1 matched FCBK (misclassified as Zigzag)
    areas, blocks = postprocess.split_areas(str(skdb), adm0_poly)
    dets = gpd.GeoDataFrame(
        [
            {"lon": 90.25000, "lat": 23.75000, "type": "Zigzag", "score": 0.8},
            {"lon": 89.75000, "lat": 24.25000, "type": "Zigzag", "score": 0.6},
        ],
        geometry=gpd.points_from_xy([90.25000, 89.75000], [23.75000, 24.25000]),
        crs=4326,
    )
    metrics = postprocess.validate(dets, labels, areas, blocks)
    assert len(metrics) >= 1
    for split_metrics in metrics.values():
        assert split_metrics["recall"] == 1.0
        assert split_metrics["precision"] == 1.0

    # Zero detections inside labelled split must report recall = 0.0 and precision = None (not omit split)
    empty_dets = dets.iloc[0:0].copy()
    zero_metrics = postprocess.validate(empty_dets, labels, areas, blocks)
    assert len(zero_metrics) >= 1
    for split_metrics in zero_metrics.values():
        assert split_metrics["detections"] == 0
        assert split_metrics["recall"] == 0.0
        assert split_metrics["precision"] is None


def test_audit_crosscheck_classifies_inside_matched_unmatched_and_outside(tmp_path):
    skdb = tmp_path / "skdb"
    _build_synthetic_skdb(skdb)
    adm0_shp = tmp_path / "bgd_admin0.shp"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(89.0, 23.0, 91.0, 25.0)], crs=4326).to_file(adm0_shp)

    audit_df = pd.DataFrame(
        [
            # Exact match to Kiln A inside chip footprint -> inside_matched
            {"item": 1, "type": "Zigzag", "lon": 90.25000, "lat": 23.75000, "label": "kiln"},
            # Inside chip 1 (~200 m east of Kiln A, within 640 m half-chip, > 60 m from kiln) -> inside_unmatched
            {"item": 2, "type": "Zigzag", "lon": 90.25200, "lat": 23.75000, "label": "unsure"},
            # Far from any chip footprint -> outside
            {"item": 3, "type": "FCBK", "lon": 89.20000, "lat": 23.20000, "label": "not_kiln"},
        ]
    )
    dets_path = tmp_path / "dets.parquet"
    audit_df[["type", "lon", "lat"]].to_parquet(dets_path, index=False)

    g, post_strat, in_fp = audit_crosscheck.crosscheck(audit_df, str(adm0_shp), str(skdb), str(dets_path))
    assert list(g["where"]) == ["inside_matched", "inside_unmatched", "outside"]
    assert in_fp == 2
    assert post_strat is not None
    assert int(post_strat["adjusted"].sum()) == 1


def test_prepare_dataset_builds_symlinks_and_exact_dropped_count(tmp_path):
    skdb = tmp_path / "skdb"
    _build_synthetic_skdb(skdb)
    # Add 1 edge-straddling chip so dropped == 1 (NOT hardcoded 114300 - len(df))
    (skdb / "train" / "images" / "23.75000_90.00010.png").write_bytes(b"")
    (skdb / "train" / "yolo_obb_labels" / "23.75000_90.00010.txt").write_text("2 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6\n")

    adm0_shp = tmp_path / "bgd_admin0.shp"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(89.0, 23.0, 91.0, 25.0)], crs=4326).to_file(adm0_shp)
    ds = tmp_path / "ds"
    splits_out = tmp_path / "out" / "chip_splits.csv"

    df, dropped = prepare_dataset.prepare_dataset(str(skdb), str(ds), str(adm0_shp), str(splits_out))
    assert dropped == 1
    assert len(df) == 4
    assert splits_out.exists()
    assert (ds / "kilns.yaml").exists()
    assert (ds / "kilns_bd.yaml").exists()
    assert (ds / "lists" / "test_bd.txt").exists()
    # Every symlinked image target must resolve cleanly
    for img in ds.glob("images/*/*.png"):
        assert img.is_symlink()
        assert img.resolve().exists()


def test_kiln_list_and_crosscheck_adversarial_edge_cases(tmp_path):
    adm0_poly = box(89.0, 23.0, 91.0, 25.0)
    raw = pd.DataFrame([{"lon": 90.25, "lat": 23.75, "score": 0.8, "cls": 2, "edge_px": 20.0}])
    # NaN or out-of-range thresholds must raise ValueError rather than silently returning 0 detections
    for bad_thr in (float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError, match="threshold"):
            postprocess.kiln_list(raw, adm0_poly, thr=bad_thr)

    # audit_crosscheck must reject invalid audit labels and accept pathlib.Path for detections_path
    skdb = tmp_path / "skdb"
    _build_synthetic_skdb(skdb)
    adm0_shp = tmp_path / "bgd_admin0.shp"
    gpd.GeoDataFrame({"id": [1]}, geometry=[adm0_poly], crs=4326).to_file(adm0_shp)

    bad_audit = pd.DataFrame([{"item": 1, "type": "Zigzag", "lon": 90.25, "lat": 23.75, "label": "maybe"}])
    with pytest.raises(ValueError, match="audit labels"):
        audit_crosscheck.crosscheck(bad_audit, str(adm0_shp), str(skdb))

    good_audit = pd.DataFrame([{"item": 1, "type": "Zigzag", "lon": 90.25, "lat": 23.75, "label": "kiln"}])
    dets_path = tmp_path / "dets.parquet"
    good_audit[["type", "lon", "lat"]].to_parquet(dets_path, index=False)
    g, post_strat, in_fp = audit_crosscheck.crosscheck(good_audit, adm0_shp, skdb, dets_path)
    assert len(g) == 1
    assert in_fp == 1
    assert post_strat is not None


def test_validate_reprojects_utm_inputs_and_crosscheck_rejects_nan_coords(tmp_path):
    skdb = tmp_path / "skdb"
    _build_synthetic_skdb(skdb)
    adm0_poly = box(89.0, 23.0, 91.0, 25.0)
    adm0_shp = tmp_path / "bgd_admin0.shp"
    gpd.GeoDataFrame({"id": [1]}, geometry=[adm0_poly], crs=4326).to_file(adm0_shp)

    labels_wgs = postprocess.label_kilns(str(skdb), adm0_poly)
    areas, blocks = postprocess.split_areas(str(skdb), adm0_poly)
    dets_wgs = gpd.GeoDataFrame(
        [
            {"lon": 90.25000, "lat": 23.75000, "type": "Zigzag", "score": 0.8},
            {"lon": 89.75000, "lat": 24.25000, "type": "FCBK", "score": 0.6},
        ],
        geometry=gpd.points_from_xy([90.25000, 89.75000], [23.75000, 24.25000]),
        crs=4326,
    )
    # Passing UTM 46N GeoDataFrames to validate() must reproduce WGS84 metrics exactly
    metrics_wgs = postprocess.validate(dets_wgs, labels_wgs, areas, blocks)
    metrics_utm = postprocess.validate(dets_wgs.to_crs(32646), labels_wgs.to_crs(32646), areas, blocks)
    assert metrics_utm == metrics_wgs
    assert len(metrics_utm) >= 1

    # Non-finite or out-of-range coordinates in audit_crosscheck must raise ValueError
    nan_audit = pd.DataFrame([{"item": 1, "type": "Zigzag", "lon": float("nan"), "lat": 23.75, "label": "kiln"}])
    with pytest.raises(ValueError, match="finite WGS84"):
        audit_crosscheck.crosscheck(nan_audit, str(adm0_shp), str(skdb))

    oob_audit = pd.DataFrame([{"item": 1, "type": "Zigzag", "lon": 190.0, "lat": 23.75, "label": "kiln"}])
    with pytest.raises(ValueError, match="WGS84 bounds"):
        audit_crosscheck.crosscheck(oob_audit, str(adm0_shp), str(skdb))
