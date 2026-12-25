# Bangladesh Brick Kilns from Space, Season by Season

An open, repeatable census of brick kilns in Bangladesh by upazila, built from free 10 m Sentinel-2 L2A imagery and a
YOLO11s-OBB oriented-box detector trained on SentinelKilnDB.

**Headline (2024-25 dry season): ~6,700 brick kilns are visible in Bangladesh** (type-stratified audit-adjusted estimate:
**6,712** [`6,711.6` exact]; finite-population-corrected stratified SE **705.7**; 95% Kish-adjusted Wilson range
**5,362–8,050** from 3-dp bounds / **5,364–8,055** unrounded, Student-*t* range **5,303–8,121**). Footprint
post-stratification (`type × SentinelKilnDB footprint`, `MIN_CELL = 5`) yields **6,950.4** (`6,950.1` exact; conditional
FPC SE **590.3**, `-30.0%` variance reduction, 95% normal CI **5,793–8,107**; Cochran eq. 5A.42 unconditional SE
**580.6**, `-32.3%` variance reduction, 95% normal CI **5,812–8,088**). Both align with SentinelKilnDB's **6,701**
deduplicated labelled kilns in Bangladesh. The detector itself produces **13,306** merged detections at the
validation-selected threshold (`0.328`); a blind visual audit of 150 detections found **0.504** weighted precision.

This release (`v0.1.0`) covers two dry seasons (1 November to 31 March):

- **2024-25**: in-period with SentinelKilnDB imagery, validated against held-out geographic blocks, and audited.
- **2018-19**: counted and audited (`16,323` raw detections; `5,416` audit-adjusted, FPC SE `768.4`, 95% Kish-Wilson
  range `4,048–6,986` from 3-dp bounds / `4,045–6,987` unrounded), but audited precision drops to `0.332` and a formal
  two-season test fails to reject zero change (`Δ = +1,296`, `SE = 1,043`, Welch-*t* `p = 0.216`). **No inter-season
  change is claimed.**

All census tables are deterministic outputs of `src/` (`v0.1.0`, SHA-256 locked in [release/ASSETS.md](release/ASSETS.md));
policy, climate-risk, and air-quality benchmarks are grounded in the sealed 15-part primary atlas
(`deluair/bd-open-data@115a61c`, freshly verified against official portals on **2026-12-25**), and all code,
statistical invariants, and integrity checks are verified locally via [scripts/verify.sh](scripts/verify.sh).

---

## Architecture & Pipeline

```mermaid
flowchart TD
    SKDB["SentinelKilnDB v4 (114,300 10 m RGB chips)"] --> COUNT["src/count_labels.py (20 m merge -> 6,701 BD kilns)"]
    SKDB --> SPLIT["src/geo_split.py & src/prepare_dataset.py (0.5 deg blocks, 70/15/15, drop 5,554 edge chips)"]
    SPLIT --> TRAIN["YOLO11s-OBB (512 px, batch 128, 16 epochs, A100)"]
    TRAIN --> EVAL["src/evaluate.py (max val mean-F1 -> thr = 0.328)"]

    S2["Sentinel-2 L2A STAC (36 MGRS tiles, K = 5 clearest scenes, Nov-Mar)"] --> COMP["src/season.py composite (SCL clear mask, PB >= 04.00 -1000 DN, median B04/B03/B02)"]
    COMP --> DET["src/season.py detect (128x128 windows, stride 96, per-window stretch, conf >= 0.05)"]
    EVAL --> DET

    DET --> CLEAN["src/postprocess.py (edge >= 8 px, 40 m UTM 46N dedupe, score >= 0.328, adm0 clip)"]
    CLEAN --> SHEET["src/audit_sheet.py (150 blind chips: 50 per class, 6x zoom)"]
    SHEET --> AUDIT["src/audit_summary.py & src/audit_crosscheck.py (Kish Wilson & FPC SE, SKDB overlap)"]
    CLEAN --> REL["src/release_table.py (MIN_CELL = 5 post-stratified weights, 507 OCHA adm3 upazilas)"]
    AUDIT --> REL
    REL --> DIAG["src/census_diagnostics.py (Cochran PS variance, two-season test, Gini/HHI, calibration)"]
    REL --> OUT["Committed Outputs (data/detections_*.parquet, data/upazila_kilns.csv, data/audit_cells_*.json)"]
```

---

## Part 1 · Plain Language

### The Problem

- How many brick kilns stand in Bangladesh each dry season, and where are they concentrated?
- How reliably can 10 m open satellite imagery separate older fixed-chimney Bull's trench kilns (FCBKs) from zigzag kilns?

Official registries are infrequent and difficult to verify independently:

- **Historical registry baseline (2023 DoE list, via Brooks et al.) & regulatory readiness (`B-READY 2025`, checked `2026-12-25`):** Brooks et al.
  ([NBER Working Paper 32794](https://www.nber.org/papers/w32794); *Science*,
  [doi:10.1126/science.adr7394](https://www.science.org/doi/10.1126/science.adr7394)) cite the Department of
  Environment's 2023 list of registered kilns: zigzag kilns represent 81% of registered kilns (p. 3), totalling 6,352
  zigzag kilns (p. 10). This remains a second-hand 2023 baseline because DoE's full kiln registry PDF is not publicly
  linked on `doe.gov.bd` as of `2026-12-25`. In the World Bank's **B-READY 2025** assessment (`101` economies, Dec 2025
  release; [B-READY 2025 ZIP](https://www.worldbank.org/content/dam/sites/b-ready/documents/excel/B-READY_ALL_DATA_2025.zip)),
  Bangladesh scores **53.01** on Regulatory Framework (`#90/101`), **45.14** on Public Services (`#68/101`), and
  **57.77** on Operational Efficiency (`#59/101`) — trailing Viet Nam (**67.03 / 53.93 / 70.44**) across every pillar —
  underscoring why open, satellite-repeatable monitoring is essential alongside administrative registries.
- No public, repeatable yearly upazila census exists that third parties can inspect end to end.

### Why Kilns Matter (Live Primary-Source Policy Context, Checked `2026-12-25`)

- **Peak dry-season air quality vs. monsoon baseline (DoE primary telemetry & PDFs, checked `2026-12-25`).** Kilns fire
  during the November–May dry season (Brooks et al., p. 11), driving acute winter particulate spikes in the Greater
  Dhaka kiln belt (**1,028.6** adjusted kilns across Dhaka, Gazipur, Narayanganj, Munshiganj, Manikganj, Tangail, and
  Narsingdi — **14.8%** of national kilns on **7.4%** of land area, location quotient **1.99**):
  - *Live peak-season telemetry (`2026-12-25 09:05 BST`)*: DoE's real-time CAMS network recorded a **328.3 (Hazardous)**
    active 3-station Dhaka PM2.5 AQI mean — DoE Agargaon **373** (Hazardous), BARC Farmgate **327** (Hazardous), and BUET
    **285** (Very Unhealthy), with Savar (Bangladesh's #3 kiln upazila, **75.8** adjusted kilns / **26.55 per 100 km²**)
    at **163** (Unhealthy; Darussalam PM2.5 sensor offline) ([DoE Real-Time AQI Portal](http://180.211.164.219:85/)).
  - *Newest official DoE Daily AQI PDF (`2026-12-17`, pub. `2026-12-20`)*: Dhaka PM2.5 AQI **194** (Unhealthy, station
    range `185–209`), BSRM Chattogram **287**, Rangpur **281**, Gazipur **246**, Gopalganj **238**, Brahmanbaria **223**,
    and Savar **151**
    ([DoE Daily AQI PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-doe/2026/11/c2f25b87-652c-401b-8ebb-9d36e93d38b9.pdf)).
  - *Monsoon baseline (`June 2026`, pub. `2026-09-14`, 31-station network)*: Dhaka's June daily AQI mean was **118.0**
    (range `84–156`)
    ([DoE Monthly Report PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-doe/2026/8/57e0d102-4086-4c05-a2a8-fd1126bace59.pdf)) —
    placing the Dec 25 firing-season Dhaka reading at **2.78×** the monsoon mean.
  - *Abatement leverage*: In Brooks et al.'s randomised trial across 276 zigzag kilns, improved firing practice cut PM2.5
    emissions by **0.45 t/kiln/yr** (abstract), a **9.0%** reduction over the firing season (p. 5).
- **Health burden, peri-urban demand & household financial exposure (WHO GHO `2026-12-15`, WDI `2026-12-16` & UN WPP 2024, checked `2026-12-25`).** A systematic
  review of South Asian source-apportionment studies (Nicolaou et al. 2024, *Environmental Research* 257, 119220;
  [CDC Stacks 208208](https://stacks.cdc.gov/view/cdc/208208), sec. 3.5, p. 5) finds brick kilns contribute **20%–41%**
  of ambient PM2.5. Because Bangladesh's out-of-pocket health expenditure reached **80.49%** of current health
  expenditure in 2024 (WHO GHO `GHED_OOPSCHE_SHA2011`,
  [WHO GHO API](https://ghoapi.azureedge.net/api/GHED_OOPSCHE_SHA2011?$filter=SpatialDim%20eq%20%27BGD%27%20or%20SpatialDim%20eq%20%27IND%27%20or%20SpatialDim%20eq%20%27PAK%27%20or%20SpatialDim%20eq%20%27LKA%27%20or%20SpatialDim%20eq%20%27VNM%27),
  vs. India **50.14%** and Viet Nam **34.01%**), pollution-induced respiratory and cardiovascular morbidity falls
  overwhelmingly on household cash budgets across a population of **175.69M** (`2025`, WDI `SP.POP.TOTL`,
  [WDI API](https://api.worldbank.org/v2/country/BGD;VNM;IND;IDN;KHM;PAK;LKA/indicator/SP.POP.TOTL?date=2015:2026&format=json&per_page=1000);
  `2026` UN WPP Medium projection **177.82M**). Rapid urbanisation (**33.24%** urban share in 2025, `+0.56 pp` YoY,
  [WDI `SP.URB.TOTL.IN.ZS`](https://api.worldbank.org/v2/country/BGD/indicator/SP.URB.TOTL.IN.ZS?format=json&mrv=5)) and
  a **65.83%** working-age (`15–64`) population (median age **26.30 yrs**, total dependency **51.90%**,
  [UN WPP 2024 CSV](https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/WPP2024_Demographic_Indicators_Medium.csv.gz))
  sustain residential and infrastructure brick demand around Greater Dhaka even as infant mortality remains stalled at
  **24.4** per 1,000 live births (`2022–2024`,
  [WDI `SP.DYN.IMRT.IN`](https://api.worldbank.org/v2/country/BGD/indicator/SP.DYN.IMRT.IN?format=json&mrv=5); under-5
  mortality **30.50**,
  [WHO GHO `MDG_0000000007`](https://ghoapi.azureedge.net/api/MDG_0000000007?$filter=SpatialDim%20eq%20%27BGD%27%20and%20TimeDim%20eq%202024);
  life expectancy **74.93 yrs**,
  [WDI `SP.DYN.LE00.IN`](https://api.worldbank.org/v2/country/BGD/indicator/SP.DYN.LE00.IN?format=json&mrv=5)).
- **Alluvial cropland competition & low-carbon baseline (BBS `2026-12-21`, WDI `2026-12-16` & WB Pink Sheet `Nov 2026`, checked `2026-12-25`).**
  Bangladesh's final FY 2025-26 clean rice harvest reached **41.106 MMT** (`41,105,900 MT`, `+1.17%` YoY) across
  **11.520M ha** (`115,197 km²` gross cropped across Aus `945,170 ha`, Aman `5,735,186 ha`, and Boro `4,839,381 ha`;
  [BBS Agriculture Wing](https://bbs.gov.bd/pages/static-pages/6922e0f6933eb65569e29564),
  [Signed Boro PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/11/a30d5ec2-282f-4c01-a939-d34976665b16.pdf)),
  with agriculture contributing **11.42%** of GDP in 2025 (`NV.AGR.TOTL.ZS`,
  [WDI API](https://api.worldbank.org/v2/country/BGD;VNM;IND;IDN;KHM;PAK;LKA/indicator/NV.AGR.TOTL.ZS?date=2015:2026&format=json&per_page=1000)).
  With global Thai 5% broken rice surging **+39.13% YoY** to **$512.00/mt** in November 2026 (while urea eased
  **-51.64%** from its April peak to **$414.40/mt**,
  [World Bank Pink Sheet Dec 2026 PDF](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Pink-Sheet-December-2026.pdf)),
  protecting fertile alluvial floodplain topsoil from clay brickfield excavation directly guards domestic rice supply
  and import-parity costs. Although national per-capita CO2 remains low at **0.7155 t CO2e/capita** (`2024`,
  `EN.GHG.CO2.PC.CE.AR5`; total GHG excl. LULUCF **1.2723 t CO2e/capita**, `EN.GHG.ALL.PC.CE.AR5`;
  [CO2 WDI API](https://api.worldbank.org/v2/country/BGD;VNM;IND;IDN;KHM;PAK;LKA/indicator/EN.GHG.CO2.PC.CE.AR5?date=2010:2026&format=json&per_page=1000),
  [Total GHG WDI API](https://api.worldbank.org/v2/country/BGD;VNM;IND;IDN;KHM;PAK;LKA/indicator/EN.GHG.ALL.PC.CE.AR5?date=2010:2026&format=json&per_page=1000)),
  clay brickfields emit concentrated black carbon and PM2.5 directly into densely populated peri-urban corridors.
- **Climate-mitigation fiscal context, climate-risk ranks & global finance gap (MoF FY26–27, ND-GAIN 2026, WRI 2026, CRI 2027, WB Carbon Pricing 2026 & GCF, checked `2026-12-25`).** Bangladesh's
  FY 2026-27 climate-relevant allocation across 25 ministries rose **+25.57% YoY** to **BDT 51,746.16 cr** (`11.03%` of
  the 25-ministry budget / `0.76%` of GDP), led by a **+69.66% YoY** surge in the Mitigation & Low-Carbon Development
  pillar (**BDT 9,924.92 cr**, `19.18%` of climate spending), against NDC 3.0 (`2026–2035`) financing needs of
  **USD 116.18B** on a `2022` base emissions inventory of **252.04 MtCO2eq**
  ([MoF Climate Budget Report FY26–27 PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-mof/2026/5/ac6146fa-82a5-4c46-9036-52503d62b9d7.pdf),
  Tables 1, 2, 28):
  - *Acute vulnerability & readiness deficit*: **ND-GAIN 2026** (data year `2024`) scores Bangladesh **37.04** (rank
    **#159**; vulnerability **0.5435** [`#30` most vulnerable] vs. readiness **0.2843** [`#156`], gap **-0.2593**,
    [ND-GAIN 2026 ZIP](https://gain.nd.edu/assets/647440/ndgain_countryindex_2026.zip)); **WorldRiskIndex 2026** ranks
    Bangladesh **#14/193** (**25.70**, [WRI 2026 XLSX](https://weltrisikobericht.de/download/5125/)); and
    **Germanwatch CRI 2027** ranks Bangladesh **#16** long-term (`1996–2025`; **#34** for `2025`,
    [CRI 2027 PDF](https://www.germanwatch.org/sites/default/files/2026-11/CRI-2027-Full%20Report-English%20%286MB%29.pdf)).
  - *Global carbon-pricing & climate-finance constraint*: Global direct carbon pricing reached **>$107B** in 2025
    revenues (`$80B` ETS + `$27B` carbon tax), covering **29%** of global GHG across **87** policies at
    **~$21/tCO2e**
    ([World Bank State and Trends of Carbon Pricing 2026](https://openknowledge.worldbank.org/bitstreams/b7a972c0-ef36-4fd7-99b2-c391595d83f8/download));
    UNFCCC's **NCQG** sets a **≥$300B/yr** core / **≥$1.3T/yr** all-sources 2035 target, yet COP31 Antalya closed
    `2026-11-22` without a final pact amid an assessed **$840B/yr** trajectory shortfall
    ([UN News COP31](https://news.un.org/en/story/2026/11/1168802)); and the **Green Climate Fund** approved portfolio
    stands at **$22.0B** committed (**$85.5B** incl. co-financing across **379** projects as of `2026-12-15`,
    [GCF Dashboard](https://www.greenclimate.fund/portfolio/dashboard)). Constrained concessional finance elevates the
    value of low-cost, satellite-monitored brick-kiln abatement (improved firing and non-fired blocks).
- **Dry-season optical window (BMD `2026-12-25`).** On `2026-12-25`, **51/51** Bangladesh Meteorological Department
  synoptic stations recorded `00 mm` 24-hour rain ([BMD 120h Forecast PDF](https://server6.bmd.gov.bd/file/2026/12/25/pdf/214365.pdf)),
  following `5.28 hrs/day` average sunshine during 15–21 Dec ([BMD Agromet PDF](https://server6.bmd.gov.bd/file/2026/12/22/pdf/214213.pdf)) —
  the dry winter meteorology that makes cloud-free Sentinel-2 brick-kiln compositing repeatable every season.
- **Technology.** Zigzag kilns burn less fuel per brick than FCBKs.
  - Nicolaou et al. (2024, section 3.9, pp. 15–16) cite a study of 18 kilns in Greater Dhaka (Haque et al. 2018), where
    FCBKs had the highest fuel-based emission factors for black carbon and PM2.5, and a Kathmandu Valley study of 4 FCBKs
    and 3 zigzag kilns (Nepal et al. 2019), suggesting FCBK-to-zigzag conversion cuts emissions per kilogram of fired
    brick by roughly 40% for PM2.5 and 55% for black carbon.
  - Tracking kiln design across seasons would track adoption of cleaner kilns, but this release treats the type split
    as indicative only because FCBK classification recall is weak.

### What 10 m Imagery Can and Cannot See

Sentinel-2 RGB pixels are 10 m across. The median labelled kiln box in SentinelKilnDB is roughly 10 × 5 pixels
(~100 m × 50 m) — enough to locate a kiln structure and often separate a rectangular zigzag trench from an oval FCBK
trench, though the two geometries differ by only a few pixels.

The imagery cannot see:

- **Active firing.** Idle and firing kilns look identical in optical reflectance. Counts measure visible kiln structures,
  not active operation.
- Smoke plumes, fuel mix (coal vs wood), chimney height, or licensing status.
- Kilns hidden under persistent cloud (rare in the dry season; see composite clear-view shares in Part 2).
- The circular FCBK (CFCBK) class reliably. SentinelKilnDB contains only 2 CFCBK kilns in Bangladesh, and audited CFCBK
  detections are mostly false alarms; treat CFCBK predictions as noise.
- Siting compliance under the Brick Manufacturing and Kiln Construction (Control) Act 2013 (not evaluated here).

### The Journey of One Number (6,712 Kilns)

1. **Imagery.** ESA Sentinel-2 L2A surface-reflectance scenes are queried from Microsoft Planetary Computer STAC.
2. **Dry-season composites.** For each of the 36 MGRS tiles touching Bangladesh, `src/season.py composite` selects the
   5 least-cloudy scenes (1 November 2024 – 31 March 2025), masks cloud/shadow/cirrus via SCL, subtracts the +1000 DN
   processing-baseline offset (`>= 04.00`), and computes the per-pixel median across clear observations.
3. **Sliding windows.** Each composite is tiled into `128 × 128` pixel windows (`1.28 km` square, stride `96 px`);
   **234,440** windows cover Bangladesh (+2 km buffer, ≤ 20% nodata). Each window receives SentinelKilnDB's exact
   per-window, per-band min-max stretch.
4. **Detection.** YOLO11s-OBB (`src/season.py detect`) emits **141,149** raw rotated boxes (`conf >= 0.05`).
5. **Cleaning.** `src/postprocess.py` drops boxes centred within `8 px` of a window edge, greedily merges boxes within
   `40 m` in UTM 46N by score, applies the validation-fixed threshold (`0.328`), and clips to the OCHA COD-AB adm0
   polygon, leaving **13,306 detections** (`9,115` Zigzag, `3,904` FCBK, `287` CFCBK).
6. **Precision audit.** 150 detections (50 per predicted type, seed `20260927`) were judged blind from 6×-enlarged
   `64 × 64 px` (`640 m`) chips as `kiln`, `not_kiln`, or `unsure` (counted conservatively as `not_kiln`):
   - Per-type precision: Zigzag `0.50` (`9,115 × 0.50 = 4,558`), FCBK `0.54` (`3,904 × 0.54 = 2,108`), CFCBK `0.16`
     (`287 × 0.16 = 46`).
   - Weighted national precision: `0.5044` (reported `0.504`; Kish-adjusted Wilson 95% interval `0.403–0.605`,
     `n_eff = 90.1`), giving **6,712 kilns** (95% interval `5,362–8,050`, or about `5,400–8,100`).

### Where AI Is Used, and Where It Is Not

- **Object detection:** YOLO11s-OBB locates oriented kiln boxes and assigns a class.
- **Audit labels:** Labels in [data/audit_2024-25.csv](data/audit_2024-25.csv) and
  [data/audit_2018-19.csv](data/audit_2018-19.csv) were assigned by an AI vision model (Claude, by Anthropic) inspecting
  blind 10 m contact sheets without predicted boxes or classes — **not** by a human remote-sensing analyst.
  - Where the 2024-25 audit overlaps SentinelKilnDB footprints and lies within `60 m` of a labelled kiln, the AI audit
    agrees on **39 of 46** confirmed kilns (marking 5 `unsure` and 2 `not_kiln`).
  - A human re-audit of the same 150 chips is the highest-leverage next validation step.
- **Deterministic statistics:** No language model generated any table, count, interval, or metric directly. Every figure
  in this README is computed deterministically by `src/` and checked by `tests/test_data_integrity.py`.

### Failure Modes and Safety Nets

| Failure mode | Guardrail in this repository |
|---|---|
| Domain shift between training chips and national composites | National windows replicate SentinelKilnDB's exact band order (`B04, B03, B02`) and per-window min-max stretch. Recall and precision are measured on the national composites themselves, not only benchmark chips. |
| Spatial leakage inflating benchmark scores | SentinelKilnDB's official random split places **14,554** kilns in multiple splits. `src/geo_split.py` splits by `0.5°` blocks and drops **5,554** edge-straddling chips so zero pixels cross splits. |
| Double-counting across windows and overlapping MGRS tiles | Greedy score-ordered suppression merges boxes within `40 m` in a single metric projection (EPSG:32646 / UTM 46N). |
| **False positives outside known kiln clusters** | Main limitation. In 2024-25, precision inside SentinelKilnDB footprints is **81.1%** (`43/53`), but outside footprints only **17.5%** (`17/97`): ponds with bare embankments, red roofs, and bare yards trigger false alarms. Raw detections are never reported as the kiln count. |
| Kiln-type confusion | On Bangladesh test chips, FCBK recall is `0.516`; on national composites, test-block FCBK type agreement is `0.611`. Type splits are indicative only. |
| Out-of-time drift (2018-19 vs 2024-25 training labels) | 2018-19 is audited independently (`precision = 0.332`, `0/30` outside-footprint FCBK detections confirmed) and explicitly barred from change claims. |

---

## Part 2 · Technical Reference

### Primary Data Sources

| Source | Usage | Licence |
|---|---|---|
| SentinelKilnDB (Mondal et al., NeurIPS 2025 Datasets & Benchmarks), Kaggle `rishabhsnip/sentinelkiln-dataset` v4 | `128 × 128` RGB chips and OBB labels for training and validation. **Not redistributed here.** | CC BY-NC 4.0 |
| Sentinel-2 L2A, Microsoft Planetary Computer STAC (`sentinel-2-l2a`) | `B04`, `B03`, `B02` (10 m) and `SCL` scene classification | Copernicus open licence (attribution) |
| OCHA COD-AB Bangladesh v03 (source: Bangladesh Bureau of Statistics), via HDX | `adm0` national outline and 507 `adm3` upazila polygons | CC BY-IGO |

**Chip georeferencing & stretch.** Reverse-engineered from the v4 release and generation script: each chip is named
`<lat>_<lon>` at its centre and spans `128` pixels at `10 / 111,319.49079327357` degrees/pixel (GEE EPSG:4326 export).
Each band is stretched per chip via `(x - min) / (max - min + 1e-5) * 255` in `B04, B03, B02` order. The public script
draws imagery from January 2024 to February 2025 (exact acquisition date per chip is not published).

**Deduplicated Bangladesh label count (`src/count_labels.py`).** Projecting all `97,648` DOTA OBB boxes to EPSG:32646
and merging connected components within `20 m` yields **60,266** unique kilns across all four countries (`0` conflicting
types; `14,554` appearing in more than one official split) and **6,701** inside the Bangladesh `adm0` polygon (`2` CFCBK,
`1,417` FCBK, `5,282` Zigzag; plus `68` within `2 km` outside the border). Relative to the SentinelKilnDB project-page
table (`6,903` in Bangladesh: `2 / 1,461 / 5,440`; `62,671` across all four countries), the v4 Kaggle files reproduce
`202` fewer kilns in Bangladesh (`-2.9%`) and `2,405` fewer overall (`-3.8%`). This repository uses its re-derived counts.

### Geographic Split (`src/geo_split.py`, `src/prepare_dataset.py`)

- **Blocks:** `0.5° × 0.5°` grid cells shuffled with `SEED = 20260927`, cumulatively assigned to `train / val / test` at
  `70% / 15% / 15%` of labelled kilns.
- **Boundary isolation:** **5,554** of `114,300` chips whose `128 × 128 px` footprint crosses a block boundary are dropped.
- **Labelled boxes (all countries):** `64,988` train (`77,034` chips) / `13,983` val (`15,749` chips) / `14,318` test
  (`15,963` chips).
- **Labelled boxes (Bangladesh):** `7,229` train (`7,673` chips) / `1,205` val (`1,608` chips) / `1,948` test (`2,464`
  chips: `1` CFCBK, `360` FCBK, `1,587` Zigzag).

### Detector Training & Chip-Level Evaluation (`src/evaluate.py`, [data/metrics.json](data/metrics.json))

- **Architecture:** Ultralytics `YOLO11s-OBB` (`9,699,948` parameters, `22.4 GFLOPs`), DOTA-pretrained initialisation.
- **Training:** `imgsz=512` (4× upsampling), `batch=128`, `flipud=0.5`, 1-hour A100 budget (`16` epochs completed in
  `3,662.5 s`; log in [data/train_results.csv](data/train_results.csv)).
- **Threshold selection:** Maximising validation mean F1 gives **`0.328`**, held fixed across all test splits and seasons.

| Split | mAP50 | mAP50-95 | CFCBK P / R | FCBK P / R | Zigzag P / R |
|---|---:|---:|---:|---:|---:|
| Validation, all countries | 0.804 | 0.578 | 0.905 / 0.776 | 0.694 / 0.752 | 0.710 / 0.823 |
| Test, all countries | 0.809 | 0.575 | 0.932 / 0.696 | 0.722 / 0.797 | 0.709 / 0.797 |
| Test, Bangladesh chips | 0.485 | 0.307 | 1 instance, not found | 0.568 / 0.516 | 0.789 / 0.894 |

Bangladesh test `mAP50` (`0.485`) is pulled down by the single CFCBK instance (`0.0` AP); the two-class FCBK + Zigzag
mean AP50 is `0.728` (`(0.5479 + 0.9082) / 2`).

### Seasonal Composites (`src/season.py composite`)

- **Window:** 1 November – 31 March; `K = 5` lowest-cloud scenes per intersecting MGRS tile, preferring `<= 40%` nodata.
- **Cloud mask & baseline offset:** Clear SCL classes `{2, 4, 5, 6, 7, 11}`; pixels with zero clear observations fall back
  to all valid-data observations. Processing baseline `>= 04.00` scenes have `1000` DN subtracted before the median so
  mixed baselines (present in 2018-19) remain radiometrically consistent.

| Season | Tiles | Scenes | First / last scene | Processing baselines | Mean no-clear pixel share |
|---|---:|---:|---|---|---:|
| 2024-25 | 36 | 180 | 2024-11-09 / 2025-03-28 | `05.11` (180) | 2.9% (max 25.1%, tile `45RWJ`) |
| 2018-19 | 36 | 180 | 2018-11-01 / 2019-03-30 | `02.12` (173); `05.00` (7, offset removed) | 2.3% (max 25.1%, tile `45RWJ`) |

The no-clear share includes off-swath tile corners and therefore upper-bounds cloud loss over land. Scene metadata lives
in [data/scenes_2024-25.jsonl](data/scenes_2024-25.jsonl) and [data/scenes_2018-19.jsonl](data/scenes_2018-19.jsonl).
Forensic overpass auditing (`src/census_diagnostics.py`) confirms **0 duplicate satellite overpasses** across all 36
tiles in `2024-25`, but **3 tiles** in `2018-19` (`45RYK`, `46QCJ`, `46QDJ`) included both the legacy `PB 02.12` and
Collection-1 reprocessed `PB 05.00` items of the same overpass (4 unique passes instead of 5). `src/season.py` now
deduplicates `(mgrs_tile, acquisition_timestamp)` via `dedupe_overpasses()` — preferring the highest processing baseline
— so all future seasonal runs guarantee `K = 5` distinct overpasses.

### National Detection & Cleaning (`src/season.py detect`, `src/postprocess.py`)

Cleaning runs in fixed order: (1) drop boxes with `edge_px < 8`, (2) greedy score-ordered merge within `40 m` in UTM 46N,
(3) filter `score >= 0.328`, (4) clip to Bangladesh `adm0`.

| Season | Windows | Raw boxes (`>= 0.05`) | Clean detections (`>= 0.328`) | Zigzag | FCBK | CFCBK |
|---|---:|---:|---:|---:|---:|---:|
| 2024-25 | 234,440 | 141,149 | 13,306 | 9,115 | 3,904 | 287 |
| 2018-19 | 237,464 | 187,759 | 16,323 | 9,052 | 6,972 | 299 |

### Validation on the National 2024-25 Composite ([data/summary_2024-25.json](data/summary_2024-25.json))

Detections are matched within `60 m` (UTM 46N) to deduplicated SentinelKilnDB kilns inside each geographic split's chip
footprints. Median matched distance is `8.2 m`, confirming sub-pixel georeferencing alignment.

| Footprints of | Labelled kilns | Detections | Recall | Precision | FCBK recall | FCBK type agreement | Zigzag recall | Zigzag type agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Test blocks | 1,238 | 1,394 | 0.910 | 0.809 | 0.819 | 0.611 | 0.931 | 0.909 |
| Validation blocks | 742 | 790 | 0.880 | 0.827 | 0.865 | 0.550 | 0.883 | 0.890 |
| Train blocks (in-sample) | 4,699 | 5,006 | 0.926 | 0.870 | 0.898 | 0.792 | 0.935 | 0.893 |

Nationally (including train blocks), `6,153` detections match `6,150` unique SentinelKilnDB kilns (`91.8%` of `6,701`)
within `60 m`.

**Threshold sensitivity on validation-block footprints** ([data/threshold_val_2024-25.csv](data/threshold_val_2024-25.csv);
the visual audit is never used for threshold tuning):

| Threshold | National detections | Validation recall | Validation precision |
|---:|---:|---:|---:|
| 0.10 | 35,325 | 0.914 | 0.729 |
| 0.20 | 21,425 | 0.908 | 0.778 |
| 0.30 | 14,650 | 0.892 | 0.814 |
| **0.328** | **13,306** | **0.880** | **0.827** |
| 0.40 | 10,405 | 0.844 | 0.841 |
| 0.50 | 7,411 | 0.752 | 0.864 |
| 0.60 | 4,932 | 0.569 | 0.887 |
| 0.70 | 2,411 | 0.283 | 0.938 |

### Precision Audit, 2024-25 ([data/audit_2024-25.csv](data/audit_2024-25.csv))

150 detections sampled uniformly per predicted class (`50` each, seed `20260927`) via `src/audit_sheet.py`, reviewed at
6× zoom (`640 m` window) with centre ticks only. `unsure` counts as `not_kiln` in the headline.

| Predicted type | Detections | Audited | Kiln | Unsure | Not kiln | Precision | Wilson 95% | Precision if `unsure` = kiln |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Zigzag | 9,115 | 50 | 25 | 10 | 15 | 0.500 | 0.366–0.634 | 0.700 |
| FCBK | 3,904 | 50 | 27 | 6 | 17 | 0.540 | 0.404–0.670 | 0.660 |
| CFCBK | 287 | 50 | 8 | 24 | 18 | 0.160 | 0.083–0.285 | 0.640 |
| **All (weighted)** | **13,306** | **150** | **60** | **40** | **50** | **0.504** | **0.403–0.605** | — |

National 95% CI uses Wilson's interval at the Kish effective sample size (`n_eff = 90.1`).

**Audit breakdown by SentinelKilnDB overlap:**

| Predicted type | Location vs SentinelKilnDB | Kiln | Unsure | Not kiln | Total |
|---|---|---:|---:|---:|---:|
| FCBK | inside, matched (`<= 60 m`) | 23 | 1 | 1 | 25 |
| FCBK | inside, unmatched | 1 | 1 | 1 | 3 |
| FCBK | outside | 3 | 4 | 15 | 22 |
| Zigzag | inside, matched (`<= 60 m`) | 16 | 4 | 1 | 21 |
| Zigzag | inside, unmatched | 3 | 0 | 0 | 3 |
| Zigzag | outside | 6 | 6 | 14 | 26 |
| CFCBK | inside, unmatched | 0 | 1 | 0 | 1 |
| CFCBK | outside | 8 | 23 | 18 | 49 |
| **All** | | **60** | **40** | **50** | **150** |

**Comparison of 2024-25 national count estimators (`src/audit_summary.py`, `src/census_diagnostics.py`):**

| Estimator | Kilns | SE (FPC) | 95% Interval | Method |
|---|---:|---:|---|---|
| Raw cleaned detections | 13,306 | — | — | Merged boxes `>= 0.328` inside Bangladesh |
| **Type-stratified (headline)** | **6,712** (`6,711.6`) | **705.7** | **5,362–8,050** (Kish-Wilson 3dp) / `5,303–8,121` (Satterthwaite *t*, `df = 66.2`) | Design-unbiased type-stratified precision (`src/audit_summary.py`) |
| **Post-stratified** (`MIN_CELL = 5`) | **6,950.4** (`6,950.1` exact) | **590.3** (cond. FPC) / **580.6** (Cochran 5A.42) | **5,793–8,107** (cond.) / **5,812–8,088** (Cochran) | Per-cell `(type × SKDB footprint)` weights (`-30.0%` cond. / `-32.3%` Cochran variance vs. type-stratified) |
| SentinelKilnDB benchmark | 6,701 (`6,150` matched) | — | — | Deduplicated v4 labels inside `adm0` |

### Statistical Inference, Spatial Concentration & Calibration Diagnostics (`src/census_diagnostics.py`)

Running `python3 src/census_diagnostics.py --data-dir data` deterministically evaluates Holt–Smith / Särndal §7.6
conditional FPC and Cochran (1977, eq. 5A.42) post-stratified variance estimators, spatial inequality across all 507
upazilas, and Horvitz–Thompson design-weighted score calibration:

- **Post-stratification efficiency gain (2024-25):** Conditioning on `in_skdb_footprint` cuts variance by **30.03%**
  conditionally given the realized cell counts (Holt–Smith / Särndal §7.6 FPC SE **590.3**, down from **705.7**) and by
  **32.31%** under Cochran's (1977, eq. 5A.42) unconditional approximation (SE **580.6**, combining the
  proportional-allocation variance `330,400.2` at expected cell sizes with the `O(1/n_t²)` random-cell-size penalty
  `6,693.3`, plus exact analytic linear-combination covariance for `CFCBK|inside`'s `MIN_CELL = 5` fallback).
- **Score calibration (2024-25):** Audited precision rises strictly monotonically across detector score quartiles in
  both raw sample counts (Brier `0.2008`) and Horvitz–Thompson (`N_h / n_h`) design-weighted national estimates (Brier
  **`0.1823`**; inside-footprint median score `0.635` vs. outside `0.427`): Q1 `(0.329–0.402]` **15.8%** raw / **17.0%**
  HT (`6/38`), Q2 `(0.402–0.487]` **18.9%** raw / **19.1%** HT (`7/37`), Q3 `(0.487–0.628]` **44.7%** raw / **65.2%** HT
  (`17/38`), Q4 `(0.628–0.832]` **81.1%** raw / **85.9%** HT (`30/37`). Downstream users filtering
  `detections_2024-25.parquet` at `score >= 0.63` (`4,216` detections) obtain ~86% design-weighted precision even without
  using the SentinelKilnDB footprint mask.
- **Spatial concentration (2024-25, 507 upazilas, `145,962.1 km²`, national density `4.76 kilns / 100 km²`):**
  Upazila Gini = **0.4961**, Herfindahl-Hirschman Index `HHI = 0.00404` (`247.4` effective equal-sized upazilas),
  top-10 upazilas hold **10.04%** of national kilns, top-50 hold **32.87%**, and **4** upazilas record zero detections.
  The 7-district Greater Dhaka brick belt accounts for **1,028.6** adjusted kilns (**14.80%** of Bangladesh on
  **7.44%** of area; density **9.48 / 100 km²**, location quotient **1.99**).

### Upazila Table ([data/upazila_kilns.csv](data/upazila_kilns.csv))

One row per `adm3` upazila × season (`507 × 2 = 1,014` rows): raw detections by class (`det_cfcbk`, `det_fcbk`,
`det_zigzag`, `detections`), post-stratified `kilns_adjusted` (rounded to 1 decimal place per upazila), and
`kilns_adjusted_per_100km2`. In 2024-25, each inside-footprint FCBK/Zigzag detection carries weight `0.8571` / `0.7917`,
each outside-footprint FCBK/Zigzag detection carries `0.1364` / `0.2308`, and CFCBK carries `0.1633` outside / `0.1600`
inside (fallback since `n = 1 < MIN_CELL = 5`). Applying national cell precisions locally makes small-upazila figures
approximate.

**Top 10 upazilas (2024-25, by audit-adjusted kilns):**

| Division | District | Upazila | Detections | Adjusted kilns | Adjusted per 100 km² |
|---|---|---|---:|---:|---:|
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

By division (2024-25 adjusted totals; sum `6,950.4`): Dhaka `1,429.0`; Chattogram `1,325.0`; Rajshahi `1,034.6`;
Khulna `926.6`; Rangpur `910.1`; Mymensingh `552.5`; Barishal `503.2`; Sylhet `269.4`.

### 2018-19: Counted and Audited, Not Validated for Change

2018-19 ran through the identical pipeline, weights, and `0.328` threshold. Because no 2018-19 ground-truth labels exist
here, comparisons against 2024-25-era SentinelKilnDB labels conflate real temporal turnover with detector error.

| Footprints of | Labelled kilns (2024-25 era) | Detections | Recall | Precision |
|---|---:|---:|---:|---:|
| Test blocks | 1,238 | 1,412 | 0.827 | 0.727 |
| Validation blocks | 742 | 804 | 0.836 | 0.771 |
| Train blocks | 4,699 | 5,157 | 0.868 | 0.791 |

**2018-19 precision audit** (150 chips, 50 per predicted type, seed `20260928`, [data/audit_2018-19.csv](data/audit_2018-19.csv)):

| Predicted type | Detections | Kiln | Unsure | Not kiln | Precision | Wilson 95% |
|---|---:|---:|---:|---:|---:|---|
| Zigzag | 9,052 | 19 | 10 | 21 | 0.380 | 0.259–0.518 |
| FCBK | 6,972 | 14 | 10 | 26 | 0.280 | 0.175–0.417 |
| CFCBK | 299 | 4 | 20 | 26 | 0.080 | 0.032–0.188 |
| **All (weighted)** | **16,323** | **37** | **40** | **73** | **0.332** | **0.248–0.428** (`n_eff = 101.5`) |

Overlap breakdown: inside matched `28 / 6 / 6` (40), inside unmatched `3 / 5 / 0` (8), outside `6 / 29 / 67` (102).
National estimators: `16,323` raw detections; **`5,416`** audit-adjusted (`4,048–6,986` from 3-dp bounds / `4,045–6,987`
unrounded); `5,251.3` post-stratified from 4-dp weights (`5,251.6` exact; `5,251.9` when summing the 507
1-decimal-rounded upazila rows in `data/upazila_kilns.csv`).

**Why no change is claimed between 2018-19 and 2024-25:**

- **Formal hypothesis test fails to reject zero change:** Using the design-unbiased type-stratified FPC estimator,
  `2024-25 minus 2018-19` yields `Δ = +1,295.7` kilns (`SE = 1,043.3`, `z = 1.242`, Welch-Satterthwaite `df = 154.2`,
  two-sided `p = 0.216`, 95% normal CI `[-749, +3,341]`). Post-stratified 2018-19 totals (`5,251.6` exact, conditional
  FPC SE `582.9` / Cochran eq. 5A.42 SE `590.7`) cannot be differenced against 2024-25 because `in_skdb_footprint` is
  defined from 2024-25-era SentinelKilnDB chips.
- Audited precision drops from `0.504` (2024-25) to `0.332` (2018-19), and Q4 score precision falls to `42.1%` raw /
  `57.0%` HT (raw Brier `0.2219` / HT `0.2183` vs. `0.2008` / `0.1823` in 2024-25).
- Zero of `30` audited 2018-19 outside-footprint FCBK detections were real kilns, so the higher 2018-19 raw FCBK count
  (`6,972` vs `3,904`) reflects false alarms rather than FCBK-to-zigzag conversion.
- Three 2018-19 tiles (`45RYK`, `46QCJ`, `46QDJ`) contained duplicate satellite overpasses (`PB 02.12` + `PB 05.00`)
  before `dedupe_overpasses()` was added to `src/season.py`.

---

## Repository Structure & Outputs

| Path | Role |
|---|---|
| `src/geo_split.py`, `src/prepare_dataset.py`, `src/count_labels.py` | Deduplicate SentinelKilnDB boxes, construct `0.5°` block splits, and build YOLO-OBB manifests |
| `src/evaluate.py` | Select validation max-F1 threshold (`0.328`) and evaluate test & Bangladesh-only test splits |
| `src/season.py` | Build Sentinel-2 L2A dry-season median composites (`composite`) and run tiled YOLO11s-OBB inference (`detect`) |
| `src/postprocess.py`, `src/pilot_check.py` | Edge filtering, `40 m` UTM 46N deduplication, adm0 clipping, and SentinelKilnDB spatial validation |
| `src/audit_sheet.py`, `src/audit_summary.py`, `src/audit_crosscheck.py` | Generate blind 6× audit contact sheets, compute Kish-Wilson & FPC precision intervals, and cross-check SKDB overlap |
| `src/release_table.py`, `src/census_diagnostics.py` | Build release Parquets/upazila CSVs and compute Cochran post-stratified SEs, inter-season tests, spatial concentration, and calibration |
| `data/detections_<season>.parquet` | All cleaned detections `>= 0.328` inside Bangladesh (**not a verified kiln list**; filter by `in_skdb_footprint`, `skdb_match_id`, or higher `score`, and exclude `CFCBK`) |
| [data/upazila_kilns.csv](data/upazila_kilns.csv) | 507 upazilas × 2 seasons (`1,014` rows): raw counts by class, `kilns_adjusted`, and density per 100 km² |
| `data/audit_<season>.csv`, `data/audit_cells_<season>.json` | 150-chip visual audit labels and post-stratification cell statistics per season |
| `data/threshold_val_<season>.csv`, `data/summary_<season>.json` | Validation-block threshold sensitivity curves and split-level recall/precision summaries |
| [data/metrics.json](data/metrics.json), [data/train_results.csv](data/train_results.csv) | Detector chip-level metrics and 16-epoch A100 training log |
| `data/scenes_<season>.jsonl` | Exact STAC scene IDs, dates, cloud cover, processing baselines, and clear-view shares across all 36 tiles |
| [release/ASSETS.md](release/ASSETS.md) | SHA-256 checksums and byte sizes for `best.pt`, both detection Parquets, and `upazila_kilns.csv` |
| `notebooks/01..03_*.ipynb` | Executed Colab A100 notebooks reproducing the full pipeline (3.16 GPU-hours total) |
| `tests/`, [scripts/verify.sh](scripts/verify.sh) | Automated unit tests, release-data integrity checks, lint, link check, and leak scanner |

---

## Quickstart & Reproducible CLI

### 1. Local Verification & Audit Reproduction (No GPU Required)

```bash
# Optional: install core analysis & test dependencies
pip install -e ".[dev]"

# Run all local verification gates (py_compile, ruff, pytest unit + data-integrity tests, CLI smoke, link & leak scan)
bash scripts/verify.sh

# Recompute the headline 2024-25 and 2018-19 audit summaries and full statistical/spatial diagnostics
python3 src/audit_summary.py data/audit_2024-25.csv data/detections_2024-25.parquet
python3 src/audit_summary.py data/audit_2018-19.csv data/detections_2018-19.parquet
python3 src/census_diagnostics.py --data-dir data
```

### 2. Full Pipeline CLI (Custom Paths Supported)

Every script in `src/` supports `--help` and configurable local paths (defaulting to `/content/...` for Colab parity):

```bash
# Install full geospatial + Ultralytics pipeline dependencies
pip install -e ".[pipeline]"

# 1. Deduplicate labels & build 0.5-degree geographic split
python3 src/count_labels.py /path/to/skdb /path/to/adm/bgd_admin0.shp
python3 src/prepare_dataset.py --skdb /path/to/skdb --ds /path/to/ds \
  --adm0 /path/to/adm/bgd_admin0.shp --splits-out /path/to/out/chip_splits.csv

# 2. Evaluate trained weights & select validation threshold
python3 src/evaluate.py /path/to/best.pt --ds /path/to/ds --out data/metrics.json

# 3. Composite & run national inference for any dry season (YYYY-YY)
python3 src/season.py composite --season 2024-25 --adm0 /path/to/adm/bgd_admin0.shp --work /path/to/work --workers 3
python3 src/season.py detect --season 2024-25 --adm0 /path/to/adm/bgd_admin0.shp \
  --work /path/to/work --weights /path/to/best.pt

# 4. Clean, validate, generate blind audit sheets, and build release tables
python3 src/postprocess.py --raw /path/to/work/raw_dets_2024-25.parquet --season 2024-25 \
  --thr 0.328 --adm /path/to/adm --skdb /path/to/skdb --out data
python3 src/audit_sheet.py /path/to/work/raw_dets_2024-25.parquet 2024-25 0.328 50 20260927 \
  /path/to/work/audit_2024-25 --work /path/to/work --adm0 /path/to/adm/bgd_admin0.shp
python3 src/release_table.py --raw /path/to/work/raw_dets_2024-25.parquet --season 2024-25 \
  --thr 0.328 --audit data/audit_2024-25.csv --adm /path/to/adm --skdb /path/to/skdb --out data
```

### 3. End-to-End Colab A100 Notebooks

1. [notebooks/01_labels_and_split.ipynb](notebooks/01_labels_and_split.ipynb) — downloads SentinelKilnDB (requires
   `KAGGLE_API_TOKEN` in Colab secrets or `~/.kaggle/access_token`), counts Bangladesh labels, and builds the split.
2. [notebooks/02_train_and_evaluate.ipynb](notebooks/02_train_and_evaluate.ipynb) — trains YOLO11s-OBB (skips training if
   `best.pt` is placed at `/content/runs/kiln/weights/best.pt`) and writes `metrics.json`.
3. [notebooks/03_national_census.ipynb](notebooks/03_national_census.ipynb) — builds composites (~4 min/tile), runs
   detection (~20–30 min/season on A100), validates, builds release tables, and prints audit summaries. Total runtime for
   the v0.1.0 release: **3.16 A100 hours**.

---

## Citation

If you use the census tables, statistical diagnostics, or reproducible pipeline from this repository, please cite both
this release and the underlying SentinelKilnDB benchmark:

```bibtex
@software{hossen2026bangladesh_brick_kilns,
  author       = {Hossen, Md Deluair},
  title        = {Bangladesh Brick Kilns from Space, Season by Season},
  version      = {0.1.0},
  year         = {2026},
  url          = {https://github.com/deluair/bangladesh-brick-kilns}
}

@inproceedings{mondal2025sentinelkilndb,
  author    = {Mondal, Rishabh and Parab, Jeet and Kubadia, Heer and Dubey, Shataxi and Junagade, Suraj and Patel, Zeel B. and Batra, Nipun},
  title     = {SentinelKilnDB: A Large-Scale Dataset and Benchmark for OBB Brick Kiln Detection in South Asia Using Satellite Imagery},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year      = {2025},
  url       = {https://openreview.net/forum?id=efGzsxVSEC}
}
```

---

## Licences & Attribution

- **Code:** AGPL-3.0 ([LICENSE](LICENSE)), required by Ultralytics (`AGPL-3.0`).
- **Data and model weights:** CC BY-NC 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)), covering `data/`, `best.pt`, and
  [release/ASSETS.md](release/ASSETS.md). Because `best.pt` was trained on SentinelKilnDB (`CC BY-NC 4.0` on Kaggle and
  Hugging Face), weights and derived tables are for **non-commercial use only**. No SentinelKilnDB chips or labels are
  redistributed.
- **SentinelKilnDB citation:** R. Mondal, J. Parab, H. Kubadia, S. Dubey, S. Junagade, Z. B. Patel, N. Batra,
  "SentinelKilnDB: A Large-Scale Dataset and Benchmark for OBB Brick Kiln Detection in South Asia Using Satellite Imagery",
  NeurIPS 2025 Datasets and Benchmarks Track, <https://openreview.net/forum?id=efGzsxVSEC>.
- **Imagery:** Contains modified Copernicus Sentinel data (2018–2025), accessed via Microsoft Planetary Computer.
- **Boundaries:** OCHA COD-AB Bangladesh (source: Bangladesh Bureau of Statistics), CC BY-IGO, via HDX.

---

## Open Issues

- **Low outside-footprint precision (~18%):** Hard-negative mining on national composites (ponds, red roofs, bare yards)
  is the primary accuracy bottleneck.
- **Weak type separation:** FCBK recall (`0.516` on BD test chips) and type agreement (`0.611`) remain weak; `CFCBK`
  should be merged into `FCBK` or dropped in future training runs.
- **Small AI-labelled audit:** Human re-labelling of the 150 audited chips per season and a larger footprint-stratified
  sample would tighten confidence intervals.
- **Unexplained 202-kiln gap:** Re-derived Bangladesh labels (`6,701`) remain `202` below the SentinelKilnDB project
  page table (`6,903`).
- **Intermediate seasons not yet run:** 2019-20 through 2023-24 (and pre-2018-19) remain to be composited and audited.

---

## Glossary

- **FCBK:** Fixed-chimney Bull's trench kiln (oval trench, fixed tall chimney; older design).
- **CFCBK:** Circular fixed-chimney Bull's trench kiln (rare in Bangladesh: 2 labelled instances).
- **Zigzag kiln:** Rectangular-trench kiln routing hot air in a zigzag path for higher fuel efficiency.
- **Sentinel-2 L2A:** Copernicus surface-reflectance imagery at 10 m RGB resolution.
- **MGRS tile:** `110 × 110 km` Sentinel-2 delivery grid square.
- **Processing baseline:** ESA L2A processor version; baseline `>= 04.00` adds a `+1000` DN reflectance offset.
- **OBB:** Oriented bounding box (rotated rectangle tight around each kiln).
- **Wilson interval / Kish `n_eff`:** Small-sample binomial confidence interval evaluated at the weighted stratified
  effective sample size.
- **Post-stratification:** Weighting each detection by the audited precision of its `(type, inside/outside footprint)`
  cell (`MIN_CELL = 5` fallback to class precision).
- **Upazila:** Sub-district (`adm3`, 507 polygons in OCHA COD-AB Bangladesh).
