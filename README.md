# Brain tumor segmentation under MRI corruption: background and training-run effects

[![DOI](https://zenodo.org/badge/github/1485277034.svg)](https://doi.org/10.5281/zenodo.24894049)
Code, executed notebooks, results, tables and figures for the article
**Evaluating Robustness of Brain Tumor Segmentation Networks Under MRI Corruption: Background and Training-Run Effects** (manuscript under review).

Model weights: **Zenodo https://doi.org/10.5281/zenodo.24633895** · Code archive: **Zenodo https://doi.org/10.5281/zenodo.24894049**

---

## What this study asks

A segmentation network for brain tumors is trained on skull-stripped MRI, where everything outside the brain is a clean, constant background. In practice an acquisition artifact (noise, motion, bias field, contrast change, low resolution) can reach the network in two ways:

* **Scenario A — brain only.** The artifact is present inside the brain, but the background is clean, as when skull stripping is applied after acquisition (the standard pipeline).
* **Scenario B — whole image.** The artifact also changes the background, so the clean-background assumption made during training is broken.

Inside the brain the corrupted images of the two scenarios are **identical voxel by voxel** (check C14), so comparing A with B isolates the effect of the background.

![Study design](figures/fig01_study_design.png)

## Main results (all numbers from `results/derived/number_ledger.csv`)

* **Fragility depends on the scenario.** Runs that lost ≥ 0.10 Dice under at least one single corruption at the highest severity: **18/21 in Scenario A vs 21/21 in Scenario B**. Under Noise: **0/21 vs 4/21**.
* **The background alone changes the result.** With an identical brain, Scenario B was worse than Scenario A (q < 0.05) in **23/25 runs for Bias and Gamma and 25/25 for Combined** corruption.
* **Fragility is a property of the run.** Under Noise in Scenario B, validation Dice did not predict a run's drop (ρ = −0.23, p = 0.311), and architecture explained little of it (ω² = −0.03).
* **Trust signals.** Among voxels predicted as tumor with probability ≥ 0.9, the share that was not tumor reached **0.154 in Scenario A and 0.931 in Scenario B** (highest run, worst single corruption at the highest severity). In-brain calibration error rose in 25/25 (A) and 15/15 (B) architecture × corruption cells. Ensemble disagreement tracked failures (AUROC 0.83–0.96); attribution maps (Layer-CAM) barely changed when Dice dropped.
* **Retrain, do not bypass.** Switching off ASPP or CBAM inside a trained DAR-UNet cost 0.142 / 0.153 Dice even on clean data; retraining without them cost 0.001.
* **External data.** BraTS 2021 (886 new cases): Dice 0.885–0.893; BraTS-Africa (95 cases): 0.832–0.865.

Every table and figure of the article is listed in [`docs/manuscript_map.md`](docs/manuscript_map.md) with its file.

## Repository layout

```
src/                  model, data, corruption, training, evaluation and analysis code
notebooks/            executed notebooks, in run order (see notebooks/README.md)
results/raw/          per-patient result rows of every evaluation and analysis
results/training/     configuration, history and selected epoch of each of the 21 runs
results/derived/      statistical outputs, number ledger, consistency checks C1–C14, manuscript map
results/logs/         run logs (training, evaluation, analyses)
results/gates/        integrity gates of Phase 4 (NB00)
tables/  figures/     every table (CSV + LaTeX) and figure (PNG + PDF + caption) of the article
examples/             test your own model in Scenario A and Scenario B
docs/                 phases of the project, scenario definition, data access, reproduction
MANIFEST.csv          SHA-256 of every file (check with scripts/verify_manifest.py)
```

## Test your own model in both scenarios

```python
from src import corruptions as K
vol_A = K.apply_shift(vol, "Gamma", 3, patient_id, restrict=True)   # Scenario A: brain only
vol_B = K.apply_shift(vol, "Gamma", 3, patient_id, restrict=False)  # Scenario B: whole image
```

`vol` is a `torch.Tensor` of shape (4, H, W, Z) — FLAIR, T1, T1ce, T2 — z-scored per slice and channel. Corruptions: Noise, Motion, Bias, Gamma, Resolution, Combined; severities 1–3. The random seed depends only on (patient, corruption, severity), so results are reproducible. A complete script is in [`examples/test_your_model.py`](examples/test_your_model.py).

## Reproduce

All computation ran in Kaggle notebooks (Python 3.13, PyTorch 2.11, MONAI 1.6.2, TorchIO 1.2.1; NVIDIA T4). The order, inputs and outputs of each notebook are in [`notebooks/README.md`](notebooks/README.md) and [`docs/reproduce_on_kaggle.md`](docs/reproduce_on_kaggle.md). The statistics notebook (NB06) recomputes every number from the raw rows and checks itself (`results/derived/consistency_checks.csv`, C1–C14 all PASS).

## Data

No image data are redistributed. BraTS 2020, BraTS 2021 and BraTS-Africa must be obtained from their providers under their own terms; see [`docs/data_access.md`](docs/data_access.md).

## License

Code: MIT (`LICENSE`). Results, tables, figures and documentation: CC BY 4.0 (`LICENSE-results.md`). Model weights: see the Zenodo record.

## Citation

See `CITATION.cff`. Please also cite the BraTS datasets.
