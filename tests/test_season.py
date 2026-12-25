"""Unit tests for dry-season composite helpers and spatial deduplication (src/season.py)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import season


def test_season_dates_valid_and_invalid():
    assert season.season_dates("2024-25") == "2024-11-01/2025-03-31"
    assert season.season_dates("2018-19") == "2018-11-01/2019-03-31"
    assert season.season_dates("1999-00") == "1999-11-01/2000-03-31"

    with pytest.raises(ValueError):
        season.season_dates("2024")
    with pytest.raises(ValueError):
        season.season_dates("2024-26")
    with pytest.raises(ValueError):
        season.season_dates("bad-season")


def test_stretch_matches_sentinelkilndb_per_band_minmax():
    chip = np.array(
        [
            [[100, 200], [300, 500]],   # range 400 -> 0, 63.75, 127.5, 255
            [[50, 50], [50, 50]],       # constant band -> all zeros (no NaN/div0)
            [[0, 1000], [500, 250]],    # independent scaling from band 0
        ],
        dtype=np.uint16,
    )
    out = season.stretch(chip)
    assert out.dtype == np.uint8
    assert out.shape == chip.shape
    assert out[0, 0, 0] == 0
    assert out[0, 1, 1] == 254  # (400 / 400.00001) * 255 truncates to 254 as uint8
    assert np.all(out[1] == 0)
    assert out[2, 0, 0] == 0
    assert out[2, 0, 1] == 254
    assert out[2, 1, 0] == 127


def test_dedupe_suppresses_within_radius_in_score_order():
    # Two points ~11 m apart (0.0001 deg lat ~ 11.1 m) and one point ~1.1 km away
    df = pd.DataFrame(
        [
            {"lon": 90.2000, "lat": 23.8000, "score": 0.45, "cls": 2},
            {"lon": 90.2000, "lat": 23.8001, "score": 0.82, "cls": 2},  # highest in cluster -> kept
            {"lon": 90.2001, "lat": 23.80005, "score": 0.60, "cls": 1},  # within 40 m of best -> dropped
            {"lon": 90.2100, "lat": 23.8000, "score": 0.50, "cls": 1},  # ~1 km away -> kept
        ]
    )
    out = season.dedupe(df, radius_m=40.0)
    assert len(out) == 2
    assert list(out["score"]) == [0.82, 0.50]


def test_dedupe_empty_dataframe():
    empty = pd.DataFrame(columns=["lon", "lat", "score", "cls"])
    out = season.dedupe(empty, radius_m=40.0)
    assert out.empty
    assert list(out.columns) == ["lon", "lat", "score", "cls"]


def test_dedupe_rejects_invalid_radius_and_nonfinite_inputs():
    df = pd.DataFrame([{"lon": 90.2, "lat": 23.8, "score": 0.5, "cls": 2}])
    with pytest.raises(ValueError, match="radius_m"):
        season.dedupe(df, radius_m=-1.0)
    bad = pd.DataFrame([{"lon": 90.2, "lat": np.nan, "score": 0.5, "cls": 2}])
    with pytest.raises(ValueError, match="finite"):
        season.dedupe(bad, radius_m=40.0)


def test_dedupe_tie_breaking_is_stable_and_deterministic():
    df = pd.DataFrame(
        [
            {"lon": 90.2000, "lat": 23.8000, "score": 0.75, "cls": 2, "tag": "first"},
            {"lon": 90.20005, "lat": 23.8000, "score": 0.75, "cls": 1, "tag": "second"},
        ]
    )
    out = season.dedupe(df, radius_m=40.0)
    assert len(out) == 1
    assert out.loc[0, "tag"] == "first"


def test_stretch_rejects_nonfinite_and_invalid_shapes():
    bad = np.array([[[1.0, np.nan], [2.0, 3.0]]])
    with pytest.raises(ValueError, match="NaN or infinite"):
        season.stretch(bad)
    with pytest.raises(ValueError, match="3D"):
        season.stretch(np.zeros((4, 4), dtype=np.uint16))


def test_dedupe_overpasses_prefers_higher_processing_baseline():
    def fake_item(item_id, tile, dt, pb, cloud, nodata=0.0):
        return SimpleNamespace(
            id=item_id,
            properties={
                "s2:mgrs_tile": tile,
                "datetime": dt,
                "s2:processing_baseline": pb,
                "eo:cloud_cover": cloud,
                "s2:nodata_pixel_percentage": nodata,
            },
        )

    items = [
        fake_item(
            "S2B_MSIL2A_20190315T041549_R090_T46QCJ_20201007T070112",
            "46QCJ",
            "2019-03-15T04:15:49Z",
            "02.12",
            0.003,
        ),
        fake_item(
            "S2B_MSIL2A_20190315T041549_R090_T46QCJ_20221118T122306",
            "46QCJ",
            "2019-03-15T04:15:49Z",
            "05.00",
            0.004,
        ),
        fake_item(
            "S2B_MSIL2A_20190104T042149_R090_T46QCJ_20201007T224537",
            "46QCJ",
            "2019-01-04T04:21:49Z",
            "02.12",
            0.005,
        ),
    ]
    deduped = season.dedupe_overpasses(items)
    assert len(deduped) == 2
    by_dt = {it.properties["datetime"]: it for it in deduped}
    assert by_dt["2019-03-15T04:15:49Z"].properties["s2:processing_baseline"] == "05.00"

    # Explicit datetime=None must fall back to the acquisition timestamp in item.id, not collapse onto "None"
    null_dt_items = [
        fake_item("S2B_MSIL2A_20190315T041549_R090_T46QCJ_20201007T070112", "46QCJ", None, "02.12", 0.01),
        fake_item("S2B_MSIL2A_20190104T042149_R090_T46QCJ_20201007T224537", "46QCJ", None, "02.12", 0.02),
    ]
    assert len(season.dedupe_overpasses(null_dt_items)) == 2


def test_median_composite_band_harmonises_pb04_offset_and_masks():
    # Scene 0 (PB 02.12): 1000, 500
    # Scene 1 (PB 05.00): 2200 -> 1200 after -1000 offset; 900 -> clamped to 1
    # Scene 2 (PB None -> 0.0): 1400, masked out at (0, 1)
    # Pixel (1, 1): all masked -> 0 nodata
    a0 = np.array([[1000, 500], [2000, 3000]], dtype=np.uint16)
    a1 = np.array([[2200, 900], [3400, 4000]], dtype=np.uint16)
    a2 = np.array([[1400, 9999], [2800, 5000]], dtype=np.uint16)
    use = np.array(
        [
            [[True, True], [True, False]],
            [[True, True], [True, False]],
            [[True, False], [False, False]],
        ]
    )
    med = season.median_composite_band([a0, a1, a2], ["02.12", "05.00", None], use)
    assert med.dtype == np.uint16
    assert med[0, 0] == 1200  # median([1000, 1200, 1400])
    assert med[0, 1] == 250   # median([500, 1]) = (500 + 1) // 2 = 250
    assert med[1, 0] == 2200  # median([2000, 2400]) = 2200
    assert med[1, 1] == 0     # cnt == 0 -> nodata 0


def test_dedupe_overpasses_iso_vs_compact_timestamp_and_nan_cloud():
    def fake_item(item_id, tile, dt, pb, cloud, nodata=0.0):
        return SimpleNamespace(
            id=item_id,
            properties={
                "s2:mgrs_tile": tile,
                "datetime": dt,
                "s2:processing_baseline": pb,
                "eo:cloud_cover": cloud,
                "s2:nodata_pixel_percentage": nodata,
            },
        )

    # Same overpass: one carries ISO datetime with hyphens/colons, other has datetime=None (falls back to compact id)
    items = [
        fake_item(
            "S2B_MSIL2A_20190315T041549_R090_T46QCJ_20201007T070112",
            "46QCJ",
            "2019-03-15T04:15:49Z",
            "02.12",
            0.5,
        ),
        fake_item(
            "S2B_MSIL2A_20190315T041549_R090_T46QCJ_20221118T122306",
            "46QCJ",
            None,
            "05.00",
            0.6,
        ),
    ]
    out = season.dedupe_overpasses(items)
    assert len(out) == 1
    assert out[0].properties["s2:processing_baseline"] == "05.00"

    # NaN cloud_cover must sort strictly worse than finite cloud_cover regardless of input order
    a_nan = fake_item(
        "S2A_MSIL2A_20250101T040000_R033_T45QXE_A",
        "45QXE",
        "2025-01-01T04:00:00Z",
        "05.11",
        float("nan"),
    )
    b_ok = fake_item("S2A_MSIL2A_20250101T040000_R033_T45QXE_B", "45QXE", "2025-01-01T04:00:00Z", "05.11", 5.0)
    assert season.dedupe_overpasses([a_nan, b_ok])[0].id == b_ok.id
    assert season.dedupe_overpasses([b_ok, a_nan])[0].id == b_ok.id


def test_median_composite_band_permutation_invariance_and_adversarial_inputs():
    rng = np.random.default_rng(42)
    arrays = [
        np.array([[65534, 1000], [2000, 1200]], dtype=np.uint16),
        np.array([[66534, 2400], [3000, 1800]], dtype=np.int32),  # PB 05.00 -> 65534, 1400, 2000, 800
        np.array([[65534, 1800], [2600, 1500]], dtype=np.uint16),
        np.array([[65534, 9999], [2200, 500]], dtype=np.uint16),
    ]
    pbs = ["02.12", "05.00", "02.12", None]
    mask = np.array(
        [
            [[True, True], [True, True]],
            [[True, True], [True, True]],
            [[True, True], [False, True]],
            [[True, False], [True, False]],
        ]
    )
    baseline_med = season.median_composite_band(arrays, pbs, mask.tolist())
    # Must not overflow uint16 when averaging 65534 + 65534
    assert baseline_med[0, 0] == 65534

    # Permutation invariance property across shuffled scene orders
    for _ in range(5):
        perm = rng.permutation(len(arrays))
        perm_med = season.median_composite_band([arrays[i] for i in perm], [pbs[i] for i in perm], mask[perm])
        np.testing.assert_array_equal(perm_med, baseline_med)

    # Shape mismatch and unmasked float NaN must raise ValueError
    with pytest.raises(ValueError, match="does not match"):
        season.median_composite_band([arrays[0], np.zeros((3, 3), dtype=np.uint16)], ["02.12", "02.12"], mask[:2])
    nan_arr = np.array([[np.nan, 100.0], [200.0, 300.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="non-finite"):
        season.median_composite_band([nan_arr], ["02.12"], np.ones((1, 2, 2), dtype=bool))


def test_dedupe_out_of_range_wgs84_and_radius_zero_invariance():
    # Out-of-range WGS84 must raise a clear domain ValueError before projection/KDTree
    with pytest.raises(ValueError, match="valid WGS84"):
        season.dedupe(pd.DataFrame([{"lon": 200.0, "lat": 23.5, "score": 0.9, "cls": 2}]))
    with pytest.raises(ValueError, match="valid WGS84"):
        season.dedupe(pd.DataFrame([{"lon": 90.0, "lat": 95.0, "score": 0.9, "cls": 2}]))

    # radius_m=0 keeps all spatially distinct points and sorts strictly descending by score
    df = pd.DataFrame(
        [
            {"lon": 90.2000, "lat": 23.8000, "score": 0.4, "cls": 2},
            {"lon": 90.20001, "lat": 23.8000, "score": 0.9, "cls": 1},
            {"lon": 90.20002, "lat": 23.8000, "score": 0.7, "cls": 2},
        ]
    )
    out = season.dedupe(df, radius_m=0.0)
    assert len(out) == 3
    assert list(out["score"]) == [0.9, 0.7, 0.4]


def test_season_dates_newline_and_median_composite_large_float_no_warning(recwarn):
    # Trailing newline must NOT pass season regex ($ vs \Z)
    with pytest.raises(ValueError, match="YYYY-YY"):
        season.season_dates("2024-25\n")

    # Whitespace-only datetime must fall back to acquisition timestamp in item.id
    blank_dt = SimpleNamespace(
        id="S2A_MSIL2A_20250101T040000_R033_T45QXE_20250101T090000",
        properties={"s2:mgrs_tile": "45QXE", "datetime": "   "},
    )
    assert season._overpass_key(blank_dt) == ("45QXE", "20250101T040000")

    # Large positive/negative float64 inputs must clamp cleanly to [1, 65534] with zero RuntimeWarning
    arr = np.array([[1e12, -1e12], [2500.0, np.nan]], dtype=np.float64)
    mask = np.array([[[True, True], [True, False]]])
    med = season.median_composite_band([arr], ["05.00"], mask)
    assert med.dtype == np.uint16
    assert med[0, 0] == 65534
    assert med[0, 1] == 1
    assert med[1, 0] == 1500
    assert med[1, 1] == 0
    runtime_warnings = [w for w in recwarn.list if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []

    # Extreme float64 span overflow in stretch() must raise ValueError cleanly
    huge = np.array([[[-1e308, 1e308], [0.0, 1.0]]], dtype=np.float64)
    with pytest.raises(ValueError, match="overflows"):
        season.stretch(huge)
