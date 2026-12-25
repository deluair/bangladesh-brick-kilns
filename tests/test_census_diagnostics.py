"""Unit, statistical-invariant, and release-reproduction tests for src/census_diagnostics.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import census_diagnostics as cd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def test_stratified_fpc_zero_variance_on_full_census():
    # When n_h == N_h (100% of detections audited), FPC = 0 => SE = 0 exactly
    audit = pd.DataFrame(
        [
            {"type": "Zigzag", "label": "kiln"},
            {"type": "Zigzag", "label": "not_kiln"},
            {"type": "FCBK", "label": "kiln"},
            {"type": "FCBK", "label": "not_kiln"},
        ]
    )
    dets = pd.DataFrame({"type": ["Zigzag", "Zigzag", "FCBK", "FCBK"]})
    res = cd.stratified_fpc_inference(audit, dets)
    assert res["total_exact"] == pytest.approx(2.0)
    assert res["se_fpc"] == 0.0
    assert res["per_type"]["Zigzag"]["fpc"] == 0.0
    assert res["per_type"]["FCBK"]["fpc"] == 0.0


def test_stratified_fpc_matches_textbook_cochran_formula():
    # Single stratum N=1000, n=50, k=25 => p=0.5, fpc=0.95, var = 1000^2 * 0.95 * 0.25 / 49
    audit = pd.DataFrame({"type": ["Zigzag"] * 50, "label": ["kiln"] * 25 + ["not_kiln"] * 25})
    dets = pd.DataFrame({"type": ["Zigzag"] * 1000})
    res = cd.stratified_fpc_inference(audit, dets)
    expected_var = (1000**2) * (950 / 1000) * 0.25 / 49
    assert res["total_exact"] == pytest.approx(500.0)
    assert res["variance_fpc"] == pytest.approx(expected_var, abs=0.05)
    assert res["se_fpc"] == pytest.approx(np.sqrt(expected_var), abs=0.05)
    assert res["satterthwaite_df"] == pytest.approx(49.0)


def test_post_stratified_reduces_variance_when_strata_separate_precision():
    # Inside precision = 0.9 (N=500, n=25), outside precision = 0.1 (N=500, n=25) -> sharp variance reduction
    n_in, n_out = 500, 500
    dets = pd.DataFrame(
        {
            "type": ["Zigzag"] * (n_in + n_out),
            "in_skdb_footprint": [True] * n_in + [False] * n_out,
            "audit_item": pd.array([pd.NA] * (n_in + n_out), dtype="Int64"),
            "audit_label": [None] * (n_in + n_out),
            "audit_weight": [0.9] * n_in + [0.1] * n_out,
        }
    )
    # 25 audited inside (22 kiln, 3 not_kiln -> 0.88), 25 audited outside (3 kiln, 22 not_kiln -> 0.12)
    dets.loc[:24, "audit_item"] = np.arange(1, 26)
    dets.loc[:21, "audit_label"] = "kiln"
    dets.loc[22:24, "audit_label"] = "not_kiln"
    dets.loc[500:524, "audit_item"] = np.arange(26, 51)
    dets.loc[500:502, "audit_label"] = "kiln"
    dets.loc[503:524, "audit_label"] = "not_kiln"

    au = dets[dets["audit_item"].notna()][["type", "audit_label"]].rename(columns={"audit_label": "label"})
    strat = cd.stratified_fpc_inference(au, dets)
    post = cd.post_stratified_inference(dets, min_cell=5)

    assert post["per_type"]["Zigzag"]["mode"] == "full_post_stratified"
    assert post["total_exact"] == pytest.approx(500.0)
    assert post["se_unconditional_cochran"] > post["se_conditional_fpc"]
    assert post["se_unconditional_cochran"] < strat["se_fpc"] * 0.75


def test_post_stratified_fallback_linear_combination_no_double_counting():
    # CFCBK-like fallback: 100 outside (10 audited, 2 kiln), 10 inside (1 audited, 0 kiln < min_cell=5)
    dets = pd.DataFrame(
        {
            "type": ["CFCBK"] * 110,
            "in_skdb_footprint": [False] * 100 + [True] * 10,
            "audit_item": pd.array([pd.NA] * 110, dtype="Int64"),
            "audit_label": [None] * 110,
        }
    )
    dets.loc[:9, "audit_item"] = np.arange(1, 11)
    dets.loc[:1, "audit_label"] = "kiln"
    dets.loc[2:9, "audit_label"] = "not_kiln"
    dets.loc[100, "audit_item"] = 11
    dets.loc[100, "audit_label"] = "not_kiln"

    res = cd.post_stratified_inference(dets, min_cell=5)
    assert res["per_type"]["CFCBK"]["mode"] == "fallback_linear_combination"
    expected_total = 100 * (2 / 10) + 10 * (2 / 11)
    assert res["total_exact"] == pytest.approx(expected_total, abs=0.02)
    # Exact analytic variance: c1 = 100/10 + 10/11, c0 = 10/11; n0=1 has no (N0-1)/N0 attenuation
    p1 = 2 / 10
    p_bar = 2 / 11
    c1 = 100 / 10 + 10 / 11
    c0 = 10 / 11
    var_k1 = (10**2) * ((100 - 10) / 100) * p1 * (1 - p1) / 9
    var_k0 = p_bar * (1 - p_bar)
    expected_se = np.sqrt((c1**2) * var_k1 + (c0**2) * var_k0)
    assert res["se_conditional_fpc"] == pytest.approx(expected_se, abs=0.02)
    assert res["se_unconditional_cochran"] == pytest.approx(expected_se, abs=0.02)


def test_post_stratified_cochran_5a42_uses_expected_cell_sizes_on_unbalanced_draw():
    # Unbalanced realized draw: N1=600, N2=400 (W1=0.6, W2=0.4), n=50 -> E[n1]=30, E[n2]=20.
    # Realized sample over-samples cell 1 (n1=35, n2=15) where cell 1 has variance and cell 2 has 0 variance.
    # Exact Cochran eq. 5A.42 uses expected E[n1]=30 (so v_uncond > v_cond here), proving no double-counting on v_cond.
    n1_pop, n2_pop = 600, 400
    n_tot = n1_pop + n2_pop
    dets = pd.DataFrame(
        {
            "type": ["Zigzag"] * n_tot,
            "in_skdb_footprint": [True] * n1_pop + [False] * n2_pop,
            "audit_item": pd.array([pd.NA] * n_tot, dtype="Int64"),
            "audit_label": [None] * n_tot,
        }
    )
    dets.loc[:34, "audit_item"] = np.arange(1, 36)
    dets.loc[:17, "audit_label"] = "kiln"
    dets.loc[18:34, "audit_label"] = "not_kiln"
    dets.loc[n1_pop : n1_pop + 14, "audit_item"] = np.arange(36, 51)
    dets.loc[n1_pop : n1_pop + 14, "audit_label"] = "not_kiln"

    res = cd.post_stratified_inference(dets, min_cell=5)
    p1 = 18 / 35
    s2_1 = (35 / 34) * p1 * (1 - p1)
    expected_v_cond = (n1_pop**2) * ((n1_pop - 35) / n1_pop) * (s2_1 / 35)
    expected_v_prop = (n_tot**2) * (((n_tot - 50) / n_tot) / 50) * ((n1_pop / n_tot) * s2_1)
    expected_v_pen = ((n_tot**2) / (50**2)) * ((n_tot - 50) / (n_tot - 1)) * ((1 - n1_pop / n_tot) * s2_1)
    assert res["variance_conditional_fpc"] == pytest.approx(expected_v_cond, abs=0.05)
    assert res["variance_proportional_fpc"] == pytest.approx(expected_v_prop, abs=0.05)
    assert res["variance_random_cell_penalty"] == pytest.approx(expected_v_pen, abs=0.05)
    assert res["variance_unconditional_cochran"] == pytest.approx(expected_v_prop + expected_v_pen, abs=0.05)
    assert res["variance_unconditional_cochran"] > res["variance_conditional_fpc"]


def test_two_season_difference_test_symmetry_and_zero_delta():
    a = {"total_exact": 6000.0, "se_fpc": 500.0, "variance_fpc": 250000.0, "satterthwaite_df": 60.0}
    b = {"total_exact": 5500.0, "se_fpc": 600.0, "variance_fpc": 360000.0, "satterthwaite_df": 70.0}
    ab = cd.two_season_difference_test(a, b)
    ba = cd.two_season_difference_test(b, a)
    assert ab["delta"] == -ba["delta"]
    assert ab["z_stat"] == -ba["z_stat"]
    assert ab["p_value_t"] == ba["p_value_t"]
    assert ab["reject_at_05"] is False

    same = cd.two_season_difference_test(a, a)
    assert same["delta"] == 0.0
    assert same["p_value_t"] == 1.0


def test_gini_coefficient_invariants_and_edge_cases():
    assert cd.gini_coefficient([]) == 0.0
    assert cd.gini_coefficient([0.0, 0.0, 0.0]) == 0.0
    assert cd.gini_coefficient([5.0, 5.0, 5.0, 5.0]) == pytest.approx(0.0)
    # Maximum inequality for n=100: (n - 1) / n = 0.99
    vec = [0.0] * 99 + [100.0]
    assert cd.gini_coefficient(vec) == pytest.approx(0.99)
    # Scale invariance
    x = [1.0, 2.0, 5.0, 10.0, 40.0]
    assert cd.gini_coefficient(x) == pytest.approx(cd.gini_coefficient([17.3 * v for v in x]))

    with pytest.raises(ValueError, match="non-negative"):
        cd.gini_coefficient([-1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        cd.gini_coefficient([1.0, np.nan])


def test_run_diagnostics_reproduces_verified_release_invariants():
    rep = cd.run_diagnostics(str(DATA), ("2024-25", "2018-19"))

    s24 = rep["seasons"]["2024-25"]
    assert s24["type_stratified"]["total_rounded"] == 6712
    assert s24["type_stratified"]["se_fpc"] == pytest.approx(705.71, abs=0.05)
    assert s24["post_stratified"]["total_exact"] == pytest.approx(6950.06, abs=0.05)
    assert s24["post_stratified"]["se_conditional_fpc"] == pytest.approx(590.33, abs=0.05)
    assert s24["post_stratified"]["se_unconditional_cochran"] == pytest.approx(580.60, abs=0.05)
    assert s24["post_stratification_gain"]["variance_reduction_conditional_pct"] == pytest.approx(30.03, abs=0.1)
    assert s24["post_stratification_gain"]["variance_reduction_pct"] == pytest.approx(32.31, abs=0.1)
    assert s24["spatial"]["gini"] == pytest.approx(0.4961, abs=1e-4)
    assert s24["spatial"]["greater_dhaka_7_district_belt"]["location_quotient"] == pytest.approx(1.99, abs=0.01)
    assert s24["scenes"]["tiles_with_duplicate_overpasses"] == 0

    # Score calibration in 2024-25 must rise strictly monotonically across quartiles (both raw and HT-weighted)
    assert s24["calibration"]["brier_score"] == pytest.approx(0.2008, abs=1e-4)
    assert s24["calibration"]["brier_score_ht"] == pytest.approx(0.1823, abs=1e-4)
    q_precs = [q["precision"] for q in s24["calibration"]["quartiles"]]
    q_ht = [q["precision_ht"] for q in s24["calibration"]["quartiles"]]
    assert len(q_precs) == 4
    assert q_precs == sorted(q_precs)
    assert q_ht == sorted(q_ht)
    assert q_precs[0] < 0.2 and q_precs[-1] > 0.8
    assert q_ht[0] < 0.2 and q_ht[-1] > 0.85

    s18 = rep["seasons"]["2018-19"]
    assert s18["type_stratified"]["total_rounded"] == 5416
    assert s18["post_stratified"]["se_conditional_fpc"] == pytest.approx(582.92, abs=0.05)
    assert s18["post_stratified"]["se_unconditional_cochran"] == pytest.approx(590.69, abs=0.05)
    assert s18["scenes"]["tiles_with_duplicate_overpasses"] == 3
    assert set(s18["scenes"]["details"]) == {"45RYK", "46QCJ", "46QDJ"}

    diff = rep["inter_season_test"]["type_stratified_fpc"]
    assert diff["delta"] == pytest.approx(1295.74, abs=0.1)
    assert diff["p_value_t"] > 0.2
    assert diff["reject_at_05"] is False


def test_two_season_difference_one_full_census_and_tail_precision():
    # One sampled season (df=49, z=2.0) vs one full-census season (v=0, df=None):
    # Welch df must remain 49.0 (NOT fall back to None/normal), giving p_t = 0.0511 > 0.05 (reject_at_05 is False)
    sampled = {"total_exact": 6000.0, "se_fpc": 500.0, "variance_fpc": 250000.0, "satterthwaite_df": 49.0}
    full_census = {"total_exact": 5000.0, "se_fpc": 0.0, "variance_fpc": 0.0, "satterthwaite_df": None}
    res = cd.two_season_difference_test(sampled, full_census)
    assert res["welch_df"] == pytest.approx(49.0)
    assert res["p_value_normal"] == pytest.approx(0.0455, abs=1e-4)
    assert res["p_value_t"] == pytest.approx(0.0511, abs=1e-4)
    assert res["reject_at_05"] is False

    # Extreme z=12 must not raise or underflow to NaN via 1 - cdf
    extreme = {"total_exact": 12000.0, "se_fpc": 500.0, "variance_fpc": 250000.0, "satterthwaite_df": 49.0}
    res_ext = cd.two_season_difference_test(extreme, full_census)
    assert res_ext["z_stat"] == pytest.approx(14.0)
    assert res_ext["reject_at_05"] is True

    # Negative variance must raise ValueError
    with pytest.raises(ValueError, match="non-negative"):
        cd.two_season_difference_test(
            {"total_exact": 100.0, "se_fpc": 0.0, "variance_fpc": -10.0},
            full_census,
        )


def test_empty_and_unaudited_schemas_and_adversarial_validation():
    # Empty / unaudited detections must preserve full variance & spatial schema keys (no KeyError downstream)
    dets_unaudited = pd.DataFrame(
        {
            "type": ["Zigzag"] * 6,
            "in_skdb_footprint": [True, True, True, False, False, False],
            "score": [0.7, 0.8, 0.9, 0.4, 0.5, 0.6],
            "audit_item": pd.array([pd.NA] * 6, dtype="Int64"),
            "audit_label": [None] * 6,
            "audit_weight": [np.nan] * 6,
        }
    )
    post_empty = cd.post_stratified_inference(dets_unaudited)
    assert post_empty["variance_conditional_fpc"] == 0.0
    assert post_empty["variance_unconditional_cochran"] == 0.0
    assert post_empty["weight_rounding_delta"] == 0.0

    strat_empty = cd.stratified_fpc_inference(pd.DataFrame(columns=["type", "label"]), dets_unaudited)
    assert strat_empty["variance_fpc"] == 0.0

    cal_empty = cd.score_calibration(dets_unaudited)
    assert cal_empty["audited"] == 0
    assert cal_empty["median_score_inside_footprint"] == pytest.approx(0.8)
    assert cal_empty["median_score_outside_footprint"] == pytest.approx(0.5)

    # Zero-kiln upazila frame must yield location_quotient is None (0/0 undefined, not 0.0)
    zero_upazilas = pd.DataFrame(
        [
            {
                "season": "2024-25",
                "adm1_name": "Dhaka",
                "adm2_name": "Dhaka",
                "adm3_name": "Savar",
                "adm3_pcode": "BD01",
                "area_sqkm": 280.0,
                "detections": 0,
                "kilns_adjusted": 0.0,
            }
        ]
    )
    sp_zero = cd.spatial_concentration(zero_upazilas, season="2024-25")
    assert sp_zero["greater_dhaka_7_district_belt"]["location_quotient"] is None
    sp_empty = cd.spatial_concentration(zero_upazilas, season="2099-00")
    assert sp_empty["divisions"] == {}
    assert sp_empty["greater_dhaka_7_district_belt"]["location_quotient"] is None

    # Missing in_skdb_footprint or out-of-range audited score must raise ValueError
    bad_fp = dets_unaudited.copy()
    bad_fp["in_skdb_footprint"] = bad_fp["in_skdb_footprint"].astype(object)
    bad_fp.loc[0, "in_skdb_footprint"] = None
    with pytest.raises(ValueError, match="in_skdb_footprint"):
        cd.post_stratified_inference(bad_fp)

    bad_score = dets_unaudited.copy()
    bad_score.loc[0, "audit_item"] = 1
    bad_score.loc[0, "audit_label"] = "kiln"
    bad_score.loc[0, "score"] = 1.5
    with pytest.raises(ValueError, match="finite values in"):
        cd.score_calibration(bad_score)


def test_score_calibration_and_post_stratified_handle_object_bool_footprint():
    # Object-dtype booleans (e.g. after JSON/CSV round-trip) must NOT trigger bitwise ~True == -2 KeyError
    dets_bool = pd.DataFrame(
        {
            "type": ["Zigzag"] * 12,
            "in_skdb_footprint": [True] * 6 + [False] * 6,
            "score": [0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.45, 0.43, 0.41, 0.39, 0.37, 0.35],
            "audit_item": pd.array([1, 2, 3, 4, 5, pd.NA, 6, 7, 8, 9, 10, pd.NA], dtype="Int64"),
            "audit_label": ["kiln"] * 4 + ["not_kiln", None, "kiln"] + ["not_kiln"] * 4 + [None],
        }
    )
    dets_obj = dets_bool.copy()
    dets_obj["in_skdb_footprint"] = dets_obj["in_skdb_footprint"].astype(object)

    assert cd.score_calibration(dets_obj) == cd.score_calibration(dets_bool)
    assert cd.post_stratified_inference(dets_obj, min_cell=5) == cd.post_stratified_inference(dets_bool, min_cell=5)

    # Non-boolean string values ("False") must raise ValueError rather than silently coercing to True
    dets_str = dets_bool.copy()
    dets_str["in_skdb_footprint"] = ["False"] * 12
    with pytest.raises(ValueError, match="boolean values only"):
        cd.score_calibration(dets_str)
    with pytest.raises(ValueError, match="boolean values only"):
        cd.post_stratified_inference(dets_str)


def test_spatial_concentration_rejects_multi_season_and_invalid_area():
    # Multi-season upazila table without season= must raise rather than doubling national area & upazila count
    upazila_all = pd.read_csv(DATA / "upazila_kilns.csv")
    with pytest.raises(ValueError, match="multiple seasons"):
        cd.spatial_concentration(upazila_all)

    u24 = upazila_all[upazila_all["season"] == "2024-25"].copy()
    # Duplicate adm3_pcode within one season must raise
    with pytest.raises(ValueError, match="duplicate adm3_pcode"):
        cd.spatial_concentration(pd.concat([u24, u24.iloc[[0]]], ignore_index=True), season="2024-25")

    # Negative or NaN area_sqkm or kilns_adjusted must raise cleanly
    bad_area = u24.copy()
    bad_area.iloc[0, bad_area.columns.get_loc("area_sqkm")] = -5.0
    with pytest.raises(ValueError, match="area_sqkm"):
        cd.spatial_concentration(bad_area, season="2024-25")

    bad_kilns = u24.copy()
    bad_kilns.iloc[0, bad_kilns.columns.get_loc("kilns_adjusted")] = np.nan
    with pytest.raises(ValueError, match="kilns_adjusted"):
        cd.spatial_concentration(bad_kilns, season="2024-25")
