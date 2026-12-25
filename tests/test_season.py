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
