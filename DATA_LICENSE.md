# Data licence

This licence covers everything in `data/`, and the model weights and detection files listed in the release notes
(`release/ASSETS.md`). All of it derives from SentinelKilnDB (its labels, or a model trained on them) and is released under the
[Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
SentinelKilnDB carries the same licence (Kaggle dataset rishabhsnip/sentinelkiln-dataset, version 4, and the Hugging Face
dataset card SustainabilityLabIITGN/SentinelKilnDB).
Non-commercial use only. The detection files are detector outputs, not a verified kiln list (see the README).

The model weights were trained on SentinelKilnDB, which is licensed for non-commercial use. The same
non-commercial restriction applies to them.

This repository does not redistribute any SentinelKilnDB image chips or label files. Notebook 01 downloads them
from their official host.

Attribution:

- SentinelKilnDB: R. Mondal, J. Parab, H. Kubadia, S. Dubey, S. Junagade, Z. B. Patel, N. Batra, "SentinelKilnDB: A
  Large-Scale Dataset and Benchmark for OBB Brick Kiln Detection in South Asia Using Satellite Imagery", NeurIPS 2025
  Datasets and Benchmarks Track. https://openreview.net/forum?id=efGzsxVSEC
- Contains modified Copernicus Sentinel data (2018–2025), accessed through Microsoft Planetary Computer.
- Administrative boundaries: OCHA COD-AB Bangladesh (source: Bangladesh Bureau of Statistics), CC BY-IGO, via HDX.

The code is licensed separately under AGPL-3.0 (see `LICENSE`) because it uses Ultralytics, which is AGPL-3.0.
