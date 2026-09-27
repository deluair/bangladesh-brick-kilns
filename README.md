# Bangladesh brick kilns from space, season by season

An open, repeatable count of brick kilns in Bangladesh, by upazila. It uses free Sentinel-2 imagery and an
oriented-box detector trained on SentinelKilnDB.

**Headline: about 6,700 kilns are visible in the 2024-25 dry-season imagery** (audit-adjusted; 95% range
about 5,400–8,100). This is consistent with SentinelKilnDB's 6,701 labelled kilns in Bangladesh. The detector
itself returns 13,306 detections. A visual audit of a random sample found that about half of them are kilns.

This first release covers two dry seasons. 2024-25 is validated. 2018-19 is counted and audited, but its
precision is too low for a change claim. The code takes any dry season as input; only these two have been run.

All counts below were produced by the code in this repository and computed on 2026-09-27.

---

## Part 1 · Plain language

### The question

- How many brick kilns stand in Bangladesh each dry season, and where?
- Is the industry moving from the older fixed-chimney Bull's trench kiln (FCBK) to the zigzag design?

Official figures are rare and hard to compare:

- Brooks et al. ([NBER Working Paper 32794](https://www.nber.org/papers/w32794)) cite the Department of Environment's
  2023 list of registered kilns: zigzag kilns are 81% of registered kilns (p. 3), and there are 6,352 of them (p. 10).
  This is second-hand: the Department's own report was not read for this release.
- No one publishes a yearly count by upazila that anyone can check.

### Why kilns matter

- **Air.** Kilns fire during the dry months, when Bangladesh's air is already at its worst.
  - Brooks et al. give the firing season as November to May (working-paper p. 11, [NBER Working Paper 32794](https://www.nber.org/papers/w32794);
    also in *Science*, [doi:10.1126/science.adr7394](https://www.science.org/doi/10.1126/science.adr7394)).
  - In their randomised trial across 276 zigzag kilns, better operating practice cut PM2.5 emissions by 0.45 t per
    kiln per year (abstract). The main text gives the same 0.45 t as a 9.0% fall over the firing season (p. 5).
- **Health.** A systematic review and meta-analysis of brick-kiln pollution (Nicolaou et al. 2024, *Environmental
  Research* 257, 119220; [CDC Stacks 208208](https://stacks.cdc.gov/view/cdc/208208)) summarises source-apportionment
  studies in South Asia. Depending on location and model, kilns contributed 20% to 41% of ambient PM2.5 (section 3.5,
  p. 5).
- **Technology.** Zigzag kilns burn less fuel per brick than FCBKs.
  - The same review (section 3.9, pp. 15–16) cites a study of 18 kilns in Greater Dhaka (Haque et al. 2018), in
    which FCBKs had the highest fuel-based emission factors for black carbon and PM2.5.
  - It also cites a Kathmandu Valley study of 4 FCBKs and 3 zigzag kilns (Nepal et al. 2019). That study suggests
    converting FCBKs to zigzag could cut emissions per kilogram of fired brick by about 40% for PM2.5 and about 55%
    for black carbon.
  - A map of kiln types over time would therefore also show how far the cleaner design has spread. This release
    can only hint at that, because the detector is weak at telling the types apart (see below).

### What 10 m imagery can and cannot see

Sentinel-2 pixels are 10 m across. The median labelled kiln box in SentinelKilnDB is about 10 × 5 pixels, or roughly
100 m × 50 m. That is enough to see a kiln and often enough to separate the rectangular trench of a zigzag kiln from the
oval trench of an FCBK. The two shapes differ by only a few pixels.

The imagery cannot see:

- **Firing.** A cold kiln and a working kiln look alike from above. The counts are of kiln structures visible in
  the dry-season image, not of kilns in operation.
- Smoke, fuel type (coal or wood), chimney height, or licensing status.
- Kilns under persistent cloud. This is rare in the dry season: see the clear-view figures in Part 2.
- The difference between the rare circular FCBK (CFCBK) and the ordinary FCBK. The training data hold only
  2 CFCBK kilns in Bangladesh, and the audit found most CFCBK detections are not kilns. Treat that class as noise.

This release says nothing about whether any kiln meets the siting rules of the Brick Manufacturing and Kiln
Construction (Control) Act 2013. Those rules were not checked.

### The journey of one number

Take the 2024-25 headline of **about 6,700 kilns**.

1. **Imagery.** ESA's Sentinel-2 satellites photograph Bangladesh every few days. Microsoft Planetary Computer hosts
   the atmospherically corrected (L2A) scenes.
2. **One clear image per tile.** For each of the 36 Sentinel-2 tiles that touch Bangladesh, the code picks the 5
   clearest scenes between November 2024 and March 2025. It masks cloud and shadow, then keeps the median of the clear
   views for every pixel.
3. **Windows.** Each tile image is cut into overlapping 128 × 128 pixel windows (1.28 km on a side); 234,440 of them cover Bangladesh.
   Each window gets the same contrast stretch that the training chips had.
4. **Detection.** The detector draws a rotated box around anything it scores as a kiln. That gives 141,149 raw boxes.
5. **Merging.** Windows overlap, and so do neighbouring tiles, so one kiln is often found several times. Boxes within
   40 m of a higher-scoring box are merged. Boxes below the score threshold are dropped; that threshold was fixed
   in advance on validation data. Points outside the Bangladesh boundary are also dropped. **13,306 detections** remain.
6. **Audit.** 150 of those detections were drawn at random, 50 of each predicted type, and each was judged from its
   image chip: kiln, not kiln, or unsure.
   - Only about half were kilns (precision 0.504, 95% interval 0.403–0.605).
   - 13,306 × 0.504 gives **6,712**, or about 6,700, with a 95% range of about 5,400–8,100.

### Where AI is used, and where it is not

- **Detection.** One computer-vision model finds kilns and names their type: a YOLO11 oriented-box detector.
- **Audit labels.** The labels in the precision audit (`data/audit_2024-25.csv` and `data/audit_2018-19.csv`) were made by an AI
  model (Claude, by Anthropic) looking at the 10 m image chips, not by a human expert. Those labels set the headline
  adjustment.
  - The labeller saw each chip without the detector's box or predicted type.
  - Where the 2024-25 audit overlaps SentinelKilnDB's labelled footprints, its labels agree with the benchmark on 39
    of 46 confirmed kilns. Of the other 7, it marked 5 unsure and 2 not kiln.
  - A human re-audit of the same 150 chips is the obvious next check.
- **No invented numbers.** No language model produced any number in this README directly. Compositing, merging,
  thresholding, validation, audit arithmetic and upazila counts are ordinary, deterministic code in `src/`.

### Failure modes and safety nets

| What can go wrong | What guards against it |
|---|---|
| Training chips and national imagery look different ("domain shift") | The national windows copy the training chips' band order and per-window min-max stretch exactly. Recall and precision are measured on the real national composites, against held-out labelled kilns, not only on benchmark chips. |
| Overlapping train and test data flatter the scores | The official SentinelKilnDB split is by random chip, and 14,554 kilns appear in more than one official split. This repository splits by 0.5° geographic block and drops chips that straddle a block edge. |
| One kiln counted twice | Detections within 40 m of each other, from overlapping windows and tiles, are merged. |
| **False alarms far from known kilns** | The main weakness. In 2024-25, inside SentinelKilnDB's labelled footprints, about 8 in 10 detections are kilns. Outside them, only about 18% are (17 of 97 audited). Ponds with bare banks, red roofs and bare yards fool the detector. The headline therefore uses the audited precision, never the raw detections. |
| Kiln types confused | On Bangladesh test chips the detector finds only 52% of FCBKs. On the national imagery, 61% of the FCBKs it finds are called FCBK. The type split is indicative only. |
| An older season looks different from the 2024-25 training imagery | The labels come from 2024-25 imagery. The 2018-19 count is out of time. Its own audit found a precision of only 0.33, so it is reported, but no change from 2018-19 to 2024-25 is claimed. |

---

## Part 2 · Technical reference

### Data

| Source | What is used | Licence |
|---|---|---|
| SentinelKilnDB (Mondal et al., NeurIPS 2025 Datasets and Benchmarks), Kaggle `rishabhsnip/sentinelkiln-dataset` v4 | 128 × 128 RGB chips with oriented-box labels, for training and validation. Not redistributed here. | CC BY-NC 4.0 |
| Sentinel-2 L2A, Microsoft Planetary Computer STAC `sentinel-2-l2a` | B04, B03, B02 and the SCL scene classification | Copernicus open licence (attribution) |
| OCHA COD-AB Bangladesh v03 (source: Bangladesh Bureau of Statistics), via HDX | adm0 outline and 507 upazila (adm3) polygons | CC BY-IGO |

**Chip format.** Reverse-engineered from the release and its generation script. Each chip is named `<lat>_<lon>` of its
centre and spans 128 pixels of 10/111,319.49 degrees. Each band was stretched per chip,
`(x − min) / (max − min + 1e-5) × 255`, and the bands are stored in B4, B3, B2 order. The public generation script
draws imagery from January 2024 to February 2025. The dataset README gives a different window; the exact date per
chip could not be confirmed.

**Label count, Bangladesh.** Boxes were placed on the map from chip centres, and copies of one kiln seen in
overlapping chips were merged within 20 m. That leaves **6,701 kilns** inside the COD-AB boundary: 2 CFCBK, 1,417 FCBK
and 5,282 zigzag. The project page table gives 6,903 (2 / 1,461 / 5,440), which is 202 more (2.9%). Across all four
countries the same method gives 60,266 against a published 62,671 (3.8% fewer). No kiln carries conflicting types.
The gap could not be traced to one cause; this repository uses its own re-derived count.

### Geographic split

- **Blocks.** The land is cut into 0.5° blocks. Blocks are shuffled with seed 20260927 and assigned to train /
  validation / test until each split holds 70 / 15 / 15% of kilns.
- **Straddling chips.** 5,554 chips that straddle a block edge are dropped.
- **Boxes per split, all countries:** 64,988 / 13,983 / 14,318.
- **Boxes per split, Bangladesh:** 7,229 / 1,205 / 1,948. The test split holds 1 CFCBK, 360 FCBK and 1,587 zigzag.

### Detector

- **Model.** Ultralytics YOLO11s-OBB, initialised from the DOTA-pretrained checkpoint.
- **Training.** 512 px input (chips upsampled 4×), batch 128, vertical flips added, one-hour budget on one A100.
  The run finished 16 epochs.
- **Threshold.** The score threshold is chosen on validation (maximum mean F1): **0.328**. It is then applied
  unchanged everywhere.

| Split | mAP50 | mAP50-95 | CFCBK P / R | FCBK P / R | Zigzag P / R |
|---|---|---|---|---|---|
| Validation, all countries | 0.804 | 0.578 | 0.905 / 0.776 | 0.694 / 0.752 | 0.710 / 0.823 |
| Test, all countries | 0.809 | 0.575 | 0.932 / 0.696 | 0.722 / 0.797 | 0.709 / 0.797 |
| Test, Bangladesh chips | 0.485 | 0.307 | 1 instance, not found | 0.568 / 0.516 | 0.789 / 0.894 |

The Bangladesh test mAP50 is pulled down by the single CFCBK instance, which scores 0 AP. The FCBK and zigzag mean is 0.728.

### Seasonal composites

- **Season.** 1 November to 31 March.
- **Scene choice.** For each MGRS tile that touches Bangladesh: the 5 scenes with the lowest cloud cover, preferring
  scenes with at most 40% nodata.
- **Masking.** Pixels with SCL classes 2, 4, 5, 6, 7 and 11 count as clear. The median uses clear views only. A pixel
  with no clear view falls back to every view that has data.
- **Offset.** Scenes from processing baseline 04.00 onward carry a +1000 DN offset, which is subtracted before the
  median. The per-window min-max stretch would cancel a common offset anyway, but a mix of baselines inside one
  median would not.

| Season | Tiles | Scenes | First / last scene | Processing baselines | Mean share of tile with no clear view |
|---|---|---|---|---|---|
| 2024-25 | 36 | 180 | 2024-11-09 / 2025-03-28 | 05.11 (all) | 2.9% (max 25.1%, tile 45RWJ) |
| 2018-19 | 36 | 180 | 2018-11-01 / 2019-03-30 | 02.12 (173 scenes); 05.00 (7 reprocessed scenes, offset removed) | 2.3% (max 25.1%, tile 45RWJ) |

The no-clear share counts tile pixels outside the imaged swath as well, so it overstates cloud loss over land.

### National detection and cleaning

- **Windows.** 128 × 128 pixels on a 96 px stride. Only windows centred inside Bangladesh plus a 2 km buffer are run,
  and windows with more than 20% nodata are skipped. Each window gets the per-window stretch and is passed to the
  detector as BGR, the same as the training PNGs.
- **Stored scores.** Every box with a score of at least 0.05 is kept in the raw file.
- **Cleaning order:**
  1. Drop boxes centred within 8 px of a window edge.
  2. Greedy score-ordered merge within 40 m (UTM 46N).
  3. Apply the 0.328 threshold.
  4. Clip to the adm0 polygon.

| Season | Windows | Raw boxes | Detections (≥ 0.328, merged, in Bangladesh) | Zigzag | FCBK | CFCBK |
|---|---|---|---|---|---|---|
| 2024-25 | 234,440 | 141,149 | 13,306 | 9,115 | 3,904 | 287 |
| 2018-19 | 237,464 | 187,759 | 16,323 | 9,052 | 6,972 | 299 |

### Validation on the national 2024-25 composite

Detections are matched within 60 m to SentinelKilnDB kilns that lie inside the chip footprints of each geographic
split. The matched distance has a median of 8.2 m, which confirms that the georeferencing lines up.

| Footprints of | Labelled kilns | Detections | Recall | Precision | FCBK recall | FCBK type agreement | Zigzag recall | Zigzag type agreement |
|---|---|---|---|---|---|---|---|---|
| Test blocks | 1,238 | 1,394 | 0.910 | 0.809 | 0.819 | 0.611 | 0.931 | 0.909 |
| Validation blocks | 742 | 790 | 0.880 | 0.827 | 0.865 | 0.550 | 0.883 | 0.890 |
| Train blocks (seen in training) | 4,699 | 5,006 | 0.926 | 0.870 | 0.898 | 0.792 | 0.935 | 0.893 |

Across the country, 6,150 of the 6,701 SentinelKilnDB kilns (91.8%) are the nearest labelled kiln, within 60 m, of
at least one 2024-25 detection. This figure includes train-block kilns.

**Threshold sensitivity (validation-block footprints only; the audit is never used to tune the threshold).**
Source: `data/threshold_val_2024-25.csv`.

| Threshold | National detections | Validation recall | Validation precision |
|---|---|---|---|
| 0.10 | 35,325 | 0.914 | 0.729 |
| 0.20 | 21,425 | 0.908 | 0.778 |
| 0.30 | 14,650 | 0.892 | 0.814 |
| **0.328** | **13,306** | **0.880** | **0.827** |
| 0.40 | 10,405 | 0.844 | 0.841 |
| 0.50 | 7,411 | 0.752 | 0.864 |
| 0.60 | 4,932 | 0.569 | 0.887 |

Precision inside the labelled footprints stays above 0.7 at every threshold. The national count swings far more,
because most detections added at low thresholds fall where no kiln is labelled.

### Precision audit, 2024-25

**Design:**
- 150 detections, drawn at random from the 13,306 (seed 20260927), 50 per predicted type.
- Each is judged from the central 64 × 64 pixels (640 m) of its detection window, with the detector's stretch,
  enlarged 6×, with the centre marked, no box and no type.
- Labels: kiln / not kiln / unsure. Unsure counts as not kiln in the headline.
- Script: `src/audit_sheet.py`. Labels: `data/audit_2024-25.csv`.

| Predicted type | Detections | Audited | Kiln | Unsure | Not kiln | Precision | Wilson 95% | Precision if unsure = kiln |
|---|---|---|---|---|---|---|---|---|
| Zigzag | 9,115 | 50 | 25 | 10 | 15 | 0.50 | 0.37–0.63 | 0.70 |
| FCBK | 3,904 | 50 | 27 | 6 | 17 | 0.54 | 0.40–0.67 | 0.66 |
| CFCBK | 287 | 50 | 8 | 24 | 18 | 0.16 | 0.08–0.29 | 0.64 |
| **All (weighted by detections)** | 13,306 | 150 | | | | **0.504** | **0.403–0.605** | |

The national interval is a Wilson interval at the Kish effective sample size, 90.1.

**Where the audited detections sit** relative to SentinelKilnDB. "Inside, matched" means inside a chip footprint and
within 60 m of a labelled kiln.

| Predicted type | Where | Kiln | Unsure | Not kiln | Total |
|---|---|---|---|---|---|
| FCBK | inside, matched | 23 | 1 | 1 | 25 |
| FCBK | inside, unmatched | 1 | 1 | 1 | 3 |
| FCBK | outside | 3 | 4 | 15 | 22 |
| Zigzag | inside, matched | 16 | 4 | 1 | 21 |
| Zigzag | inside, unmatched | 3 | 0 | 0 | 3 |
| Zigzag | outside | 6 | 6 | 14 | 26 |
| CFCBK | inside, unmatched | 0 | 1 | 0 | 1 |
| CFCBK | outside | 8 | 23 | 18 | 49 |
| **All** | | 60 | 40 | 50 | 150 |

**Three ways to count 2024-25:**

| Count | Kilns | How |
|---|---|---|
| Raw detections | 13,306 | Detector output after merging and threshold |
| **Audit-adjusted (headline)** | **6,712** (about 5,400–8,100) | Detections by type × audited precision by type |
| Audit-adjusted, post-stratified | 6,950 | Precision per cell of type × (inside / outside SentinelKilnDB footprint). A cell with fewer than 5 audited items uses its type's precision. |
| SentinelKilnDB comparison | 6,701 labelled; 6,150 of them matched by a detection within 60 m | Benchmark labels, Bangladesh |

### Upazila table

`data/upazila_kilns.csv` has one row per upazila and season:
- raw detections by type (`det_zigzag`, `det_fcbk`, `det_cfcbk`, `detections`);
- `kilns_adjusted`, the sum of each detection's audited precision. This uses the **post-stratified** cells above, so
  a 2024-25 detection outside SentinelKilnDB footprints counts for about 0.14–0.23 of a kiln and one inside for
  about 0.79–0.86 (CFCBK: 0.16 everywhere, because only one inside CFCBK was audited);
- `kilns_adjusted_per_100km2`.

The adjustment applies national precision to every upazila. Local precision varies, so small upazila counts are rough.
For 2024-25 the table's adjusted total is 6,950; the headline is 6,712. 2018-19 rows use that season's own audit
cells, and are not comparable with 2024-25 (see below).

**Top 10 upazilas, 2024-25, by audit-adjusted kilns:**

| Division | District | Upazila | Detections | Adjusted kilns | Adjusted per 100 km² |
|---|---|---|---|---|---|
| Dhaka | Dhaka | Dhamrai | 187 | 133.3 | 43.65 |
| Dhaka | Tangail | Mirzapur | 121 | 78.3 | 21.15 |
| Dhaka | Dhaka | Savar | 112 | 75.8 | 26.55 |
| Chattogram | Chattogram | Rangunia | 99 | 72.9 | 20.58 |
| Rajshahi | Chapainababganj | Chapainawabganj Sadar | 90 | 63.4 | 14.47 |
| Chattogram | Lakshmipur | Lakshmipur Sadar | 96 | 62.5 | 11.30 |
| Dhaka | Narayanganj | Rupganj | 76 | 54.4 | 29.43 |
| Dhaka | Manikganj | Singair | 73 | 52.7 | 24.12 |
| Chattogram | Chattogram | Satkania | 81 | 52.5 | 19.00 |
| Mymensingh | Mymensingh | Trishal | 73 | 52.2 | 15.53 |

By division (adjusted, 2024-25): Dhaka 1,429; Chattogram 1,325; Rajshahi 1,035; Khulna 927; Rangpur 910;
Mymensingh 552; Barishal 503; Sylhet 269.

### 2018-19: counted and audited, not validated for change

2018-19 went through the same pipeline, with the same weights and the same 0.328 threshold. No labels from 2018-19
exist here. The comparison below therefore uses the 2024-25-era SentinelKilnDB labels: kilns built after 2019 count
as misses, and kilns demolished before 2024 count as false alarms.

| Footprints of | Labelled kilns (2024-25 era) | Detections | Recall | Precision |
|---|---|---|---|---|
| Test blocks | 1,238 | 1,412 | 0.827 | 0.727 |
| Validation blocks | 742 | 804 | 0.836 | 0.771 |
| Train blocks | 4,699 | 5,157 | 0.868 | 0.791 |

**Audit.** The 2018-19 audit uses the same design as 2024-25: 150 detections, 50 per predicted type, seed 20260928.
The labels are in `data/audit_2018-19.csv`.

| Predicted type | Detections | Kiln | Unsure | Not kiln | Precision | Wilson 95% |
|---|---|---|---|---|---|---|
| Zigzag | 9,052 | 19 | 10 | 21 | 0.38 | 0.26–0.52 |
| FCBK | 6,972 | 14 | 10 | 26 | 0.28 | 0.17–0.42 |
| CFCBK | 299 | 4 | 20 | 26 | 0.08 | 0.03–0.19 |
| **All (weighted)** | 16,323 | | | | **0.332** | **0.248–0.428** (Kish n_eff 101.5) |

**Where the audited detections sit:**

| Where | Kiln | Unsure | Not kiln | Total |
|---|---|---|---|---|
| Inside a SentinelKilnDB footprint, matched | 28 | 6 | 6 | 40 |
| Inside, unmatched | 3 | 5 | 0 | 8 |
| Outside | 6 | 29 | 67 | 102 |

**Counts:**

| Count | Detections or kilns |
|---|---|
| Raw detections | 16,323 |
| Audit-adjusted | 5,416 (about 4,000–7,000) |
| Post-stratified | 5,251 |

**No change is claimed between 2018-19 and 2024-25.**

- The 2018-19 detector precision is much lower: 0.33, against 0.50.
- The two 95% ranges overlap: about 4,000–7,000, against 5,400–8,100.
- None of the 30 audited 2018-19 FCBK detections outside known kiln areas was a kiln.
- The FCBK-heavy 2018-19 type mix (6,972 FCBK detections, against 3,904 in 2024-25) is therefore largely false
  alarms. It must not be read as evidence of a shift to zigzag.

### Outputs

| File | What |
|---|---|
| `data/detections_<season>.parquet` | Every detection at or above 0.328 inside Bangladesh. **This is not a kiln list**: about half are not kilns. Columns: `lon`, `lat`, `type`, `score`, `season`, `in_skdb_footprint`, `skdb_match_id` (the matched SentinelKilnDB kiln, `lat_lon` of its merged centre), `skdb_match_dist_m`, `audit_item`, `audit_label` (for the 150 audited), `audit_weight` (the post-stratified precision). |
| `data/upazila_kilns.csv` | Upazila counts, all seasons |
| `data/audit_<season>.csv` | The audit sample and its labels |
| `data/audit_cells_<season>.json` | Audited precision per (type, inside / outside footprint) cell, and cell sizes |
| `data/threshold_val_<season>.csv` | Threshold sensitivity on validation-block footprints |
| `data/summary_<season>.json` | Detection counts and validation against SentinelKilnDB, per split |
| `data/metrics.json` | Detector metrics on validation, test and Bangladesh test chips |
| `data/train_results.csv` | Per-epoch training log |
| `data/scenes_<season>.jsonl` | Scene IDs, dates, cloud cover, processing baselines and clear-view shares per tile |
| `release/ASSETS.md` | Release assets (weights, detection files) with SHA-256 |

**Using the detections.** Outside SentinelKilnDB footprints only about 18% of detections are kilns. Before using
points as kilns, filter them, for example `in_skdb_footprint`, `skdb_match_id` not null, or a higher `score` (see the
threshold table). The CFCBK class is mostly noise.

### Reproduce

The chain runs on a Colab A100 runtime from the three notebooks, which are committed in executed form.

1. `notebooks/01_labels_and_split.ipynb`
   - Downloads SentinelKilnDB. This needs a Kaggle API token in Colab secrets as `KAGGLE_API_TOKEN`.
   - Counts the Bangladesh labels and builds the geographic split.
2. `notebooks/02_train_and_evaluate.ipynb`
   - Trains, or skips training when `best.pt` exists, and evaluates.
   - To reuse the released weights, place `best.pt` at `/content/runs/kiln/weights/best.pt`.
3. `notebooks/03_national_census.ipynb`
   - Composites, detection, cleaning, validation, release tables and the audit summary for each season.
   - Composites take about 4 minutes per tile. Detection takes 20 to 30 minutes per season on an A100.

The audit labels are an input, not an output: to redo the audit, run `src/audit_sheet.py`, label the sheets, and save
them as `data/audit_<season>.csv`.

The A100 session for this release ran 3.16 hours in all: dataset preparation, training, pilots, two seasons of
composites and detection, audit sheets and notebook execution.

### Licences

- **Code:** AGPL-3.0 (`LICENSE`), because it builds on Ultralytics, which is AGPL-3.0.
- **Data and weights:** CC BY-NC 4.0 (`DATA_LICENSE.md`). This covers the detections, upazila tables, audit files
  and model weights.
  - The weights were trained on SentinelKilnDB, which is licensed CC BY-NC 4.0 (VERIFIED on its Kaggle and Hugging
    Face dataset cards). The weights are therefore offered for non-commercial use only.
  - No SentinelKilnDB chips or label files are redistributed.
- **Cite SentinelKilnDB** when using any output: R. Mondal, J. Parab, H. Kubadia, S. Dubey, S. Junagade, Z. B. Patel,
  N. Batra, "SentinelKilnDB: A Large-Scale Dataset and Benchmark for OBB Brick Kiln Detection in South Asia Using
  Satellite Imagery", NeurIPS 2025 Datasets and Benchmarks Track, https://openreview.net/forum?id=efGzsxVSEC.
- Contains modified Copernicus Sentinel data (2018–2025), accessed through Microsoft Planetary Computer.
- Boundaries: OCHA COD-AB Bangladesh (source: Bangladesh Bureau of Statistics), CC BY-IGO, via HDX.

### Open issues

- **Precision outside known kiln areas is low** (about 18%). A hard-negative round (ponds, red roofs, bare yards) from
  the national composites would help most.
- **Types.** FCBK recall and type agreement are weak, so the type split is indicative only. CFCBK should be merged
  into FCBK or dropped.
- **The audit is small, and was labelled by an AI model.** A human audit of the same chips, and a larger sample
  stratified by footprint, would tighten the interval.
- **The 202-kiln gap** between the re-derived SentinelKilnDB count and the published table is unexplained.
- **Seasons not run:** 2019-20 to 2023-24, and any season before 2018-19.

---

## Glossary

- **FCBK**: fixed-chimney Bull's trench kiln. It has an oval trench and a tall fixed chimney, and is the older design.
- **CFCBK**: the circular variant of the FCBK.
- **Zigzag kiln**: bricks are stacked so that hot air follows a zigzag path. It is more fuel-efficient than the FCBK,
  and its trench is rectangular.
- **Sentinel-2 L2A**: surface-reflectance imagery from the EU Copernicus Sentinel-2 satellites, with 10 m pixels for
  red, green and blue.
- **MGRS tile**: the 110 × 110 km grid square in which Sentinel-2 data are delivered.
- **Processing baseline**: the version of ESA's processing software. From 04.00 (January 2022) on, a +1000 offset is
  added to reflectance values.
- **Median composite**: for each pixel, the middle value across several clear views, which removes transient cloud and haze.
- **Oriented bounding box (OBB)**: a rotated rectangle drawn tight around an object.
- **mAP50**: mean average precision, counting a detection as correct when it overlaps the true box by at least 50%.
- **Precision / recall**: precision is the share of detections that are real kilns; recall is the share of real kilns
  that are detected.
- **Wilson interval**: a confidence interval for a proportion that behaves well with small samples.
- **Post-stratification**: estimating a total by weighting each group (here, type × inside/outside known kiln areas)
  by its own measured rate.
- **SentinelKilnDB footprint**: the ground covered by SentinelKilnDB's image chips. Chips there were labelled for
  kilns, so they serve as ground truth.
- **Upazila**: sub-district, the third administrative level (adm3) in the OCHA COD-AB boundaries.
- **Geographic split**: train, validation and test data come from different places, so a score measures how well the
  model transfers to new ground.
