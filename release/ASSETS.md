# Release v0.1.0 · assets

Attach these files to the GitHub release. Each SHA-256 was computed on the file as published.

| File | Bytes | SHA-256 | Licence |
|---|---|---|---|
| `best.pt` | 19745928 | `f8760f497019521017e483ac7f751399677a17763b8f757b3d10a0eaf8a0a6a5` | CC BY-NC 4.0 |
| `detections_2024-25.parquet` | 382701 | `a823eb7a8a21d856f4973bf17c5fd371426547334294e8ce2b81068964e6cc34` | CC BY-NC 4.0 |
| `detections_2018-19.parquet` | 439117 | `23d6c43dc481c95f28db9d422d9b891b764011bed8073d31ebfef41caf064ff1` | CC BY-NC 4.0 |
| `upazila_kilns.csv` | 80688 | `2001db8e525d36e272e0b42227944e045f5b9c59f4bf034f65633b9c0ef8c64a` | CC BY-NC 4.0 |

## Release notes

- **Headline.** About 6,700 kilns are visible in the 2024-25 dry-season Sentinel-2 imagery of Bangladesh
  (audit-adjusted; 95% range about 5,400–8,100). This is consistent with SentinelKilnDB's 6,701 labelled kilns.
- **Detections are not a kiln list.** `detections_<season>.parquet` holds every detection at or above the 0.328
  threshold: 13,306 for 2024-25 and 16,323 for 2018-19.
  - A visual audit found about half of the 2024-25 detections are kilns.
  - Outside SentinelKilnDB footprints, only about 18% are.
  - Filter by `in_skdb_footprint`, `skdb_match_id` or `score` before use.
- **2018-19 is out of time.** Its audited precision is 0.33, and no change between seasons is claimed.
- **The type split is indicative only.** FCBK recall on Bangladesh test chips is 0.52, and the CFCBK class is mostly
  noise.
- **The audit labels were made by an AI model** (Claude, by Anthropic) looking at 10 m chips, not by a human expert.
- **Weights.** `best.pt` holds YOLO11s-OBB weights trained on SentinelKilnDB, which is licensed CC BY-NC 4.0. The
  weights were trained on non-commercial data and are offered for non-commercial use only.
- **Licences.** Code is AGPL-3.0. Data and weights are CC BY-NC 4.0. No SentinelKilnDB chips or labels are
  redistributed.
- **Cite:** R. Mondal, J. Parab, H. Kubadia, S. Dubey, S. Junagade, Z. B. Patel, N. Batra, "SentinelKilnDB: A
  Large-Scale Dataset and Benchmark for OBB Brick Kiln Detection in South Asia Using Satellite Imagery", NeurIPS 2025
  Datasets and Benchmarks Track, https://openreview.net/forum?id=efGzsxVSEC.
- Contains modified Copernicus Sentinel data (2018–2025). Boundaries: OCHA COD-AB Bangladesh (source: BBS),
  CC BY-IGO.
