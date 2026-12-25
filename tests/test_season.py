"""Unit tests for dry-season composite helpers and spatial deduplication (src/season.py)."""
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
