"""Executable integrity tests over all committed release data, checksums, and notebooks."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import audit_summary

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def test_release_asset_sha256_and_byte_sizes():
    assets_md = (ROOT / "release" / "ASSETS.md").read_text()
    rows = re.findall(r"\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|", assets_md)
    assert len(rows) == 4
    checked = 0
    for filename, size_str, expected_sha in rows:
        path = DATA / filename
        if not path.exists():
            # best.pt is attached to the GitHub release rather than tracked in git
            assert filename == "best.pt"
            continue
        blob = path.read_bytes()
        assert len(blob) == int(size_str), f"{filename} size mismatch"
        assert hashlib.sha256(blob).hexdigest() == expected_sha, f"{filename} SHA-256 mismatch"
        checked += 1
    assert checked == 3


@pytest.mark.parametrize(
    ("season", "expected_dets", "expected_adj", "expected_prec", "expected_ci", "expected_neff"),
    [
        ("2024-25", 13306, 6712, 0.504, [0.403, 0.605], 90.1),
        ("2018-19", 16323, 5416, 0.332, [0.248, 0.428], 101.5),
    ],
)
def test_audit_summary_reproduces_published_headlines(
    season, expected_dets, expected_adj, expected_prec, expected_ci, expected_neff
):
    audit = pd.read_csv(DATA / f"audit_{season}.csv")
    dets = pd.read_parquet(DATA / f"detections_{season}.parquet")
    out = audit_summary.summarise(audit, dets)

    assert len(audit) == 150
    assert set(audit["label"].unique()) == {"kiln", "not_kiln", "unsure"}
    assert out["detections"] == expected_dets
    assert out["adjusted_count"] == expected_adj
    assert out["national_precision"] == expected_prec
    assert out["national_wilson95_kish"] == expected_ci
    assert out["n_effective"] == expected_neff


@pytest.mark.parametrize("season", ["2024-25", "2018-19"])
def test_detections_parquet_audit_cells_summary_and_thresholds_agree(season):
    dets = pd.read_parquet(DATA / f"detections_{season}.parquet")
    summary = json.loads((DATA / f"summary_{season}.json").read_text())
    cells = json.loads((DATA / f"audit_cells_{season}.json").read_text())
    thresh = pd.read_csv(DATA / f"threshold_val_{season}.csv")

    expected_cols = [
        "lon",
        "lat",
        "type",
        "score",
        "season",
        "in_skdb_footprint",
        "skdb_match_id",
        "skdb_match_dist_m",
        "audit_item",
        "audit_label",
        "audit_weight",
    ]
    assert list(dets.columns) == expected_cols
    assert len(dets) == summary["kilns"]
    assert dets["type"].value_counts().to_dict() == summary["by_type"]
    assert (dets["score"] >= summary["threshold"]).all()
    assert (dets["season"] == season).all()
    assert dets["lon"].between(88.0, 92.7).all()
    assert dets["lat"].between(20.5, 26.7).all()
    assert int(dets["audit_item"].notna().sum()) == 150
    assert round(float(dets["audit_weight"].sum()), 1) == cells["post_stratified_total"]

    row_thr = thresh[thresh["threshold"] == summary["threshold"]].iloc[0]
    assert int(row_thr["national_detections"]) == summary["kilns"]
    assert int(row_thr["val_detections"]) == summary["validation_vs_sentinelkilndb"]["val"]["detections"]
    assert float(row_thr["val_recall"]) == summary["validation_vs_sentinelkilndb"]["val"]["recall"]
    assert float(row_thr["val_precision"]) == summary["validation_vs_sentinelkilndb"]["val"]["precision"]


def test_upazila_table_consistency():
    u = pd.read_csv(DATA / "upazila_kilns.csv")
    assert len(u) == 1014
    assert u["season"].value_counts().to_dict() == {"2024-25": 507, "2018-19": 507}
    assert ((u["det_cfcbk"] + u["det_fcbk"] + u["det_zigzag"]) == u["detections"]).all()
    totals = u.groupby("season")["detections"].sum().to_dict()
    assert totals == {"2024-25": 13306, "2018-19": 16323}
    u24 = u[u["season"] == "2024-25"]
    assert round(float(u24["kilns_adjusted"].sum()), 1) == 6950.4
    top1 = u24.nlargest(1, "kilns_adjusted").iloc[0]
    assert top1["adm3_name"] == "Dhamrai"
    assert float(top1["kilns_adjusted"]) == 133.3


@pytest.mark.parametrize(
    ("season", "start_date", "end_date"),
    [("2024-25", "2024-11-01", "2025-03-31"), ("2018-19", "2018-11-01", "2019-03-31")],
)
def test_scenes_jsonl_coverage_and_date_window(season, start_date, end_date):
    lines = [json.loads(line) for line in (DATA / f"scenes_{season}.jsonl").read_text().splitlines() if line.strip()]
    assert len(lines) == 36
    assert len({row["tile"] for row in lines}) == 36
    assert sum(len(row["scenes"]) for row in lines) == 180
    for row in lines:
        assert len(row["scenes"]) == 5
        for dt in row["dates"]:
            assert start_date <= dt <= end_date


def test_metrics_train_results_and_notebooks_valid():
    metrics = json.loads((DATA / "metrics.json").read_text())
    assert metrics["threshold_from_val"] == 0.328
    assert metrics["val"]["mAP50"] == 0.804
    assert metrics["test"]["mAP50"] == 0.8092
    assert metrics["test_bangladesh"]["mAP50"] == 0.4853

    train_log = pd.read_csv(DATA / "train_results.csv")
    assert len(train_log) == 16
    assert list(train_log["epoch"]) == list(range(1, 17))

    nbs = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(nbs) == 3
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text())
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 3
