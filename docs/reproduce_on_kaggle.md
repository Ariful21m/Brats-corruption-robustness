# Reproduce on Kaggle

Each notebook was run on Kaggle (GPU T4 unless stated). Run them in this order; each one takes the output of the earlier ones as Kaggle input.

| Step | Notebook | Needs as input | Produces |
|---|---|---|---|
| 0 | `NB00_setup_and_gates` | BraTS 2020 h5 slices, original checkpoints | gates G0–G2, slice index, environment |
| 1 | `NB01_train_part1/2/3` | BraTS 2020 h5 slices | the 21 trained runs (`best.pth`, history, config) |
| 2 | `NB02_eval_scenarioB` | NB01 runs, original checkpoints, data | Scenario B result rows (`results/raw/eval_v20_whole_image`) |
| 3 | `NB03_analyses_scenarioB` | NB02 output, data | ablation, MC dropout, temperature scaling, CAM, image quality (`results/raw/analyses_v20_whole_image`) |
| 4 | `NB04_eval_scenarioA` | NB02 output (runs), data | Scenario A result rows (`results/raw/eval_v21_brain_restricted`) |
| 5 | `NB05_analyses_scenarioA_external` | NB04 output, data, BraTS 2021, BraTS-Africa | Scenario A analyses and external validation (`results/raw/analyses_v21`, `results/raw/external`) |
| 6 | `NB06_stats_figures` | NB02–NB05 outputs, data | every table, figure and number; checks C1–C14; `repo_package.zip` |

Training of all 21 runs took 60.6 GPU-hours in total (`tables/tabS_training.csv`). The trained weights are on Zenodo, so steps 2–6 can be repeated without retraining: put the weights in `runs/<run>/best.pth` and attach them as input.

To check that your copy of the results is intact: `python scripts/verify_manifest.py`.
