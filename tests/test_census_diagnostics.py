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
    assert res["se_conditional_fpc"] > 0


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
    assert s24["post_stratified"]["se_unconditional_cochran"] == pytest.approx(595.97, abs=0.05)
    assert s24["post_stratification_gain"]["variance_reduction_pct"] == pytest.approx(28.68, abs=0.1)
    assert s24["spatial"]["gini"] == pytest.approx(0.4961, abs=1e-4)
    assert s24["spatial"]["greater_dhaka_7_district_belt"]["location_quotient"] == pytest.approx(1.99, abs=0.01)
    assert s24["scenes"]["tiles_with_duplicate_overpasses"] == 0

    # Score calibration in 2024-25 must rise strictly monotonically across quartiles
    q_precs = [q["precision"] for q in s24["calibration"]["quartiles"]]
    assert len(q_precs) == 4
    assert q_precs == sorted(q_precs)
    assert q_precs[0] < 0.2 and q_precs[-1] > 0.8

    s18 = rep["seasons"]["2018-19"]
    assert s18["type_stratified"]["total_rounded"] == 5416
    assert s18["scenes"]["tiles_with_duplicate_overpasses"] == 3
    assert set(s18["scenes"]["details"]) == {"45RYK", "46QCJ", "46QDJ"}

    diff = rep["inter_season_test"]["type_stratified_fpc"]
    assert diff["delta"] == pytest.approx(1295.74, abs=0.1)
    assert diff["p_value_t"] > 0.2
    assert diff["reject_at_05"] is False
