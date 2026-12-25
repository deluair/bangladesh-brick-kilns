"""Unit tests for audit statistics, post-stratified weights, upazila aggregation, and CLI modules."""
import importlib
import math
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import audit_summary
import evaluate
import release_table


def test_wilson_interval_bounds_and_edge_cases():
    lo0, hi0 = audit_summary.wilson(0, 0)
    assert math.isnan(lo0) and math.isnan(hi0)

    lo_zero, hi_zero = audit_summary.wilson(0, 50)
    assert lo_zero == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < hi_zero < 0.1

    lo_one, hi_one = audit_summary.wilson(50, 50)
    assert 0.9 < lo_one < 1.0
    assert hi_one == pytest.approx(1.0, abs=1e-12)

    lo_half, hi_half = audit_summary.wilson(25, 50)
    assert lo_half + hi_half == pytest.approx(1.0, abs=1e-12)
    assert round(lo_half, 3) == 0.366
    assert round(hi_half, 3) == 0.634


def test_summarise_stratified_and_empty_detections():
    audit = pd.DataFrame(
        [
            {"type": "Zigzag", "label": "kiln"},
            {"type": "Zigzag", "label": "not_kiln"},
            {"type": "FCBK", "label": "kiln"},
            {"type": "FCBK", "label": "unsure"},
        ]
    )
    kilns = pd.DataFrame({"type": ["Zigzag"] * 80 + ["FCBK"] * 20})
    out = audit_summary.summarise(audit, kilns)
    assert out["sample_size"] == 4
    assert out["detections"] == 100
    assert out["national_precision"] == 0.5
    assert out["adjusted_count"] == 50
    assert out["per_type"]["FCBK"]["precision_if_unsure_are_kilns"] == 1.0

    # Must not raise ZeroDivisionError on empty detections and must return None precision
    empty_out = audit_summary.summarise(audit, pd.DataFrame(columns=["type"]))
    assert empty_out["detections"] == 0
    assert empty_out["adjusted_count"] == 0
    assert empty_out["national_precision"] is None
    assert empty_out["national_wilson95_kish"] == [None, None]

    # Invalid audit labels must raise ValueError rather than silently folding into not_kiln
    bad_audit = audit.copy()
    bad_audit.loc[0, "label"] = "maybe"
    with pytest.raises(ValueError, match="audit labels"):
        audit_summary.summarise(bad_audit, kilns)

    # Out-of-range wilson inputs must raise ValueError
    with pytest.raises(ValueError):
        audit_summary.wilson(-1, 10)
    with pytest.raises(ValueError):
        audit_summary.wilson(11, 10)
    with pytest.raises(ValueError):
        audit_summary.wilson(1, -5)


def test_apply_audit_weights_and_min_cell_fallback():
    # 6 Zigzag inside (all audited >= 5), 2 CFCBK inside (only 1 audited < MIN_CELL=5 -> fallback to type precision)
    dets = pd.DataFrame(
        [
            {"lon": 90.0 + i * 0.01, "lat": 23.5, "type": "Zigzag", "in_skdb_footprint": True}
            for i in range(6)
        ]
        + [
            {"lon": 90.5 + i * 0.01, "lat": 23.5, "type": "CFCBK", "in_skdb_footprint": False}
            for i in range(5)
        ]
        + [{"lon": 90.9, "lat": 23.5, "type": "CFCBK", "in_skdb_footprint": True}]
    )
    dets["audit_item"] = pd.array([pd.NA] * len(dets), dtype="Int64")
    dets["audit_label"] = None

    # Audit: 5 Zigzag inside (4 kiln -> 0.8), 5 CFCBK outside (1 kiln -> 0.2),
    # 1 CFCBK inside (0 kiln; n=1 < 5 -> fallback to overall CFCBK precision 1/6)
    audit_rows = [
        {"item": i + 1, "lon": 90.0 + i * 0.01, "lat": 23.5, "type": "Zigzag", "label": "kiln" if i < 4 else "not_kiln"}
        for i in range(5)
    ] + [
        {"item": 6 + i, "lon": 90.5 + i * 0.01, "lat": 23.5, "type": "CFCBK", "label": "kiln" if i == 0 else "not_kiln"}
        for i in range(5)
    ] + [{"item": 11, "lon": 90.9, "lat": 23.5, "type": "CFCBK", "label": "unsure"}]
    au = pd.DataFrame(audit_rows)

    weighted, cells = release_table.apply_audit_weights(dets, au, min_cell=5)
    assert weighted.loc[0, "audit_weight"] == pytest.approx(0.8)
    assert weighted.loc[6, "audit_weight"] == pytest.approx(0.2)
    # Fallback cell CFCBK|inside uses overall CFCBK precision = 1/6
    assert weighted.loc[11, "audit_weight"] == pytest.approx(1.0 / 6.0)
    expected_total = 6 * 0.8 + 5 * 0.2 + 1.0 / 6.0
    assert cells["post_stratified_total"] == round(expected_total, 1)

    # Non-contiguous index on detections must still align audit labels positionally (regression test)
    dets_reindexed = dets.copy()
    dets_reindexed.index = np.arange(100, 100 + len(dets))
    w_reindexed, _ = release_table.apply_audit_weights(dets_reindexed, au, min_cell=5)
    assert w_reindexed.loc[100, "audit_item"] == 1
    assert w_reindexed.loc[100, "audit_label"] == "kiln"
    assert w_reindexed.loc[111, "audit_item"] == 11

    # Duplicate audit items matching the same detection must raise ValueError
    dup_au = pd.concat([au.iloc[[0]], au.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate audit items"):
        release_table.apply_audit_weights(dets, dup_au)

    # Mismatched coordinate must raise ValueError (not assert)
    bad_au = au.copy()
    bad_au.loc[0, "lon"] = 80.0
    with pytest.raises(ValueError, match="audit items must be detections"):
        release_table.apply_audit_weights(dets, bad_au)


def test_aggregate_upazilas_preserves_zero_detection_polygons():
    adm3 = gpd.GeoDataFrame(
        [
            {
                "adm1_name": "Dhaka",
                "adm2_name": "Dhaka",
                "adm3_name": "Alpha",
                "adm3_pcode": "BD01",
                "area_sqkm": 200.0,
            },
            {
                "adm1_name": "Dhaka",
                "adm2_name": "Dhaka",
                "adm3_name": "Beta",
                "adm3_pcode": "BD02",
                "area_sqkm": 100.0,
            },
        ],
        geometry=[box(90.0, 23.0, 90.5, 23.5), box(90.5, 23.0, 91.0, 23.5)],
        crs=4326,
    )
    k = gpd.GeoDataFrame(
        [
            {"type": "Zigzag", "audit_weight": 0.8},
            {"type": "FCBK", "audit_weight": 0.5},
        ],
        geometry=gpd.points_from_xy([90.2, 90.3], [23.2, 23.3]),
        crs=4326,
    )
    out = release_table.aggregate_upazilas(k, adm3, "2024-25").set_index("adm3_pcode")
    assert len(out) == 2
    assert out.loc["BD01", "detections"] == 2
    assert out.loc["BD01", "det_zigzag"] == 1
    assert out.loc["BD01", "det_fcbk"] == 1
    assert out.loc["BD01", "det_cfcbk"] == 0
    assert out.loc["BD01", "kilns_adjusted"] == pytest.approx(1.3)
    assert out.loc["BD01", "kilns_adjusted_per_100km2"] == pytest.approx(0.65)
    assert out.loc["BD02", "detections"] == 0
    assert out.loc["BD02", "kilns_adjusted"] == 0.0

    # Zero-area polygon must produce NaN density (never inf)
    adm3_zero = adm3.copy()
    adm3_zero.loc[0, "area_sqkm"] = 0.0
    out_zero = release_table.aggregate_upazilas(k, adm3_zero, "2024-25").set_index("adm3_pcode")
    assert pd.isna(out_zero.loc["BD01", "kilns_adjusted_per_100km2"])

    # Unaudited detections (all-NaN audit_weight) must yield NaN kilns_adjusted, not 0.0
    k_no_audit = k.copy()
    k_no_audit["audit_weight"] = np.nan
    out_na = release_table.aggregate_upazilas(k_no_audit, adm3, "2024-25").set_index("adm3_pcode")
    assert out_na.loc["BD01", "detections"] == 2
    assert pd.isna(out_na.loc["BD01", "kilns_adjusted"])

    # Empty detections table must return zero counts cleanly
    k_empty = k.iloc[0:0].copy()
    out_empty = release_table.aggregate_upazilas(k_empty, adm3, "2024-25").set_index("adm3_pcode")
    assert (out_empty["detections"] == 0).all()
    assert (out_empty["kilns_adjusted"] == 0.0).all()


def test_evaluate_at_extracts_nearest_threshold():
    fake_box = SimpleNamespace(
        px=np.array([0.1, 0.328, 0.5]),
        map50=0.80921,
        map=0.57531,
        ap_class_index=[0, 1, 2],
        p_curve=np.array([[0.8, 0.932, 0.95], [0.6, 0.7215, 0.8], [0.6, 0.7088, 0.85]]),
        r_curve=np.array([[0.9, 0.6962, 0.5], [0.9, 0.7966, 0.6], [0.9, 0.7966, 0.6]]),
        ap50=np.array([0.8222, 0.7917, 0.8136]),
        f1_curve=np.array([[0.84, 0.79, 0.65], [0.72, 0.76, 0.68], [0.72, 0.75, 0.70]]),
    )
    res = evaluate.at(fake_box, 0.328)
    assert res["mAP50"] == 0.8092
    assert res["per_type"]["FCBK"]["recall"] == 0.7966
    assert res["per_type"]["Zigzag"]["AP50"] == 0.8136
    assert evaluate.select_threshold(fake_box) == pytest.approx(0.328)


def test_summarise_adversarial_nan_types_disjoint_strata_and_kish_zero_var():
    # Missing type in audit or detections must raise rather than silently dropping rows
    au_nan = pd.DataFrame([{"type": "Zigzag", "label": "kiln"}, {"type": None, "label": "not_kiln"}])
    dets_ok = pd.DataFrame({"type": ["Zigzag", "Zigzag"]})
    with pytest.raises(ValueError, match="missing 'type'"):
        audit_summary.summarise(au_nan, dets_ok)
    with pytest.raises(ValueError, match="missing 'type'"):
        audit_summary.summarise(
            pd.DataFrame([{"type": "Zigzag", "label": "kiln"}]),
            pd.DataFrame({"type": ["Zigzag", None]}),
        )

    # Disjoint audited vs detected strata (zero overlap) must return None precision, not 0.0 with bogus CI
    au_zz = pd.DataFrame([{"type": "Zigzag", "label": "kiln"}, {"type": "Zigzag", "label": "not_kiln"}])
    dets_fcbk = pd.DataFrame({"type": ["FCBK"] * 50})
    disjoint = audit_summary.summarise(au_zz, dets_fcbk)
    assert disjoint["unaudited_detection_types"] == {"FCBK": 50}
    assert disjoint["national_precision"] is None
    assert disjoint["national_wilson95_kish"] == [None, None]
    assert disjoint["n_effective"] == 0.0
    assert disjoint["adjusted_count_wilson95_kish"] == [0, 0]

    # Zero-variance strata with unequal weights + irrelevant 0-weight audit stratum:
    # Kish n_eff must be (sum w_h)^2 / sum(w_h^2 / n_h), NOT len(audit)
    au_zero_var = pd.DataFrame(
        [{"type": "Zigzag", "label": "kiln"}] * 50
        + [{"type": "FCBK", "label": "kiln"}] * 50
        + [{"type": "CFCBK", "label": "not_kiln"}] * 50  # 0 detections -> must not inflate n_eff
    )
    dets_unequal = pd.DataFrame({"type": ["Zigzag"] * 900 + ["FCBK"] * 100})
    zv = audit_summary.summarise(au_zero_var, dets_unequal)
    expected_neff = 1.0 / ((0.9**2) / 50 + (0.1**2) / 50)
    assert zv["national_precision"] == 1.0
    assert zv["n_effective"] == pytest.approx(round(expected_neff, 1))
    assert zv["n_effective"] < 65.0  # strictly smaller than len(audit)=150


def test_apply_audit_weights_type_mismatch_and_evaluate_adversarial():
    dets = pd.DataFrame(
        [
            {"lon": 90.0, "lat": 23.5, "type": "Zigzag", "in_skdb_footprint": True},
            {"lon": 90.1, "lat": 23.5, "type": "FCBK", "in_skdb_footprint": False},
        ]
    )
    au_wrong_type = pd.DataFrame(
        [{"item": 1, "lon": 90.0, "lat": 23.5, "type": "FCBK", "label": "kiln"}]
    )
    with pytest.raises(ValueError, match="types do not match"):
        release_table.apply_audit_weights(dets, au_wrong_type)

    # Duplicate adm3_pcode must raise ValueError
    dup_adm3 = gpd.GeoDataFrame(
        [
            {"adm1_name": "Dhaka", "adm2_name": "Dhaka", "adm3_name": "A", "adm3_pcode": "BD01", "area_sqkm": 100.0},
            {"adm1_name": "Dhaka", "adm2_name": "Dhaka", "adm3_name": "B", "adm3_pcode": "BD01", "area_sqkm": 100.0},
        ],
        geometry=[box(90.0, 23.0, 90.5, 23.5), box(90.5, 23.0, 91.0, 23.5)],
        crs=4326,
    )
    k = gpd.GeoDataFrame(
        [{"type": "Zigzag", "audit_weight": 0.5}],
        geometry=gpd.points_from_xy([90.2], [23.2]),
        crs=4326,
    )
    with pytest.raises(ValueError, match="duplicate adm3_pcode"):
        release_table.aggregate_upazilas(k, dup_adm3, "2024-25")

    # evaluate.select_threshold ignores NaN entries and rejects all-NaN curves; evaluate.at rejects bad px / class id
    nan_f1_box = SimpleNamespace(
        px=np.array([0.2, 0.4, 0.6]),
        f1_curve=np.array([[np.nan, 0.5, 0.8], [np.nan, 0.6, 0.7]]),
        map50=0.5,
        map=0.3,
        ap_class_index=[-1],
        p_curve=np.array([[0.5, 0.5, 0.5]]),
        r_curve=np.array([[0.5, 0.5, 0.5]]),
        ap50=np.array([0.5]),
    )
    assert evaluate.select_threshold(nan_f1_box) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="out of range"):
        evaluate.at(nan_f1_box, 0.4)

    all_nan_box = SimpleNamespace(px=np.array([0.2, 0.5]), f1_curve=np.array([[np.nan, np.nan]]))
    with pytest.raises(ValueError, match="no finite values"):
        evaluate.select_threshold(all_nan_box)

    nan_px_box = SimpleNamespace(
        px=np.array([0.2, np.nan]),
        map50=0.5,
        map=0.3,
        ap_class_index=[0],
        p_curve=np.array([[0.5, 0.5]]),
        r_curve=np.array([[0.5, 0.5]]),
        ap50=np.array([0.5]),
    )
    with pytest.raises(ValueError, match="px must be finite"):
        evaluate.at(nan_px_box, 0.2)


def test_apply_audit_weights_duplicate_index_missing_footprint_and_dup_items():
    # Duplicate index labels on detections must align strictly positionally (never crash or overwrite duplicates)
    dets_dup_idx = pd.DataFrame(
        [
            {"lon": 90.0, "lat": 23.5, "type": "Zigzag", "in_skdb_footprint": True},
            {"lon": 90.1, "lat": 23.5, "type": "Zigzag", "in_skdb_footprint": False},
        ],
        index=[0, 0],
    )
    au = pd.DataFrame([{"item": 1, "lon": 90.0, "lat": 23.5, "type": "Zigzag", "label": "kiln"}])
    weighted, _ = release_table.apply_audit_weights(dets_dup_idx, au, min_cell=1)
    assert weighted.iloc[0]["audit_item"] == 1
    assert weighted.iloc[0]["audit_label"] == "kiln"
    assert pd.isna(weighted.iloc[1]["audit_item"])
    assert weighted.iloc[1]["audit_label"] is None

    # Missing in_skdb_footprint must raise ValueError rather than silently classifying NaN as 'inside'
    dets_nan_fp = pd.DataFrame(
        [
            {"lon": 90.0, "lat": 23.5, "type": "Zigzag", "in_skdb_footprint": True},
            {"lon": 90.1, "lat": 23.5, "type": "Zigzag", "in_skdb_footprint": np.nan},
        ]
    )
    with pytest.raises(ValueError, match="in_skdb_footprint"):
        release_table.apply_audit_weights(dets_nan_fp, au, min_cell=1)

    # Duplicate audit item IDs across distinct coordinates must raise ValueError
    au_dup_id = pd.DataFrame(
        [
            {"item": 1, "lon": 90.0, "lat": 23.5, "type": "Zigzag", "label": "kiln"},
            {"item": 1, "lon": 90.1, "lat": 23.5, "type": "Zigzag", "label": "not_kiln"},
        ]
    )
    with pytest.raises(ValueError, match="duplicate 'item'"):
        release_table.apply_audit_weights(dets_dup_idx.reset_index(drop=True), au_dup_id, min_cell=1)

    # aggregate_upazilas must reject missing adm3_pcode or unknown detection types
    adm3_missing = gpd.GeoDataFrame(
        [{"adm1_name": "Dhaka", "adm2_name": "Dhaka", "adm3_name": "A", "adm3_pcode": None, "area_sqkm": 100.0}],
        geometry=[box(90.0, 23.0, 90.5, 23.5)],
        crs=4326,
    )
    k_ok = gpd.GeoDataFrame(
        [{"type": "Zigzag", "audit_weight": 0.5}],
        geometry=gpd.points_from_xy([90.2], [23.2]),
        crs=4326,
    )
    with pytest.raises(ValueError, match="missing or duplicate adm3_pcode"):
        release_table.aggregate_upazilas(k_ok, adm3_missing, "2024-25")

    adm3_ok = adm3_missing.assign(adm3_pcode="BD01")
    k_bad_type = k_ok.assign(type="UnknownKiln")
    with pytest.raises(ValueError, match="unexpected or missing detection types"):
        release_table.aggregate_upazilas(k_bad_type, adm3_ok, "2024-25")


@pytest.mark.parametrize(
    "module_name",
    [
        "audit_crosscheck",
        "audit_sheet",
        "audit_summary",
        "census_diagnostics",
        "count_labels",
        "evaluate",
        "geo_split",
        "pilot_check",
        "postprocess",
        "prepare_dataset",
        "release_table",
        "season",
    ],
)
def test_all_src_modules_import_without_side_effects(module_name):
    mod = importlib.import_module(module_name)
    assert mod is not None
