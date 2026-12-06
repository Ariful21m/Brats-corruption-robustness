# Notebooks

Executed Kaggle notebooks, in run order. Each starts with a header cell (purpose, inputs, outputs, Kaggle link).

| Order | Notebook | What it does | Kaggle |
|---|---|---|---|
| NB00 | [`NB00_setup_and_gates.ipynb`](phase4_revision/NB00_setup_and_gates.ipynb) | Phase 4 · setup and integrity gates | https://www.kaggle.com/code/ariful21/revision-plan-v2 |
| NB01 part1 | [`NB01_train_part1.ipynb`](phase4_revision/NB01_train_part1.ipynb) | Phase 4 · training (part1) — runs: attunet_s0, darunet_s0, darunet_s1, resunet_s0, swinunetr_s0, unet_s0, unet_s1 | https://www.kaggle.com/code/ariful21/bts-v2-01-train |
| NB01 part2 | [`NB01_train_part2.ipynb`](phase4_revision/NB01_train_part2.ipynb) | Phase 4 · training (part2) — runs: attunet_s1, attunet_s2, darunet_s2, resunet_s1, resunet_s2, swinunetr_s0, swinunetr_s1, unet_s1, unet_s2 | https://www.kaggle.com/code/nafisamir/bts-v2-01-train |
| NB01 part3 | [`NB01_train_part3.ipynb`](phase4_revision/NB01_train_part3.ipynb) | Phase 4 · training (part3) — runs: darunet_noaspp_s0, darunet_noaspp_s1, darunet_noaspp_s2, darunet_nocbam_s0, darunet_nocbam_s1, darunet_nocbam_s2, swinunetr_s2 | https://www.kaggle.com/code/wafialhasnatlaisa/bts-v2-01-train |
| NB02 | [`NB02_eval_scenarioB.ipynb`](phase4_revision/NB02_eval_scenarioB.ipynb) | Phase 4 · evaluation in Scenario B (whole image corrupted) — 'Run A' | https://www.kaggle.com/code/ariful21islam/bts-v2-02-eval |
| NB03 | [`NB03_analyses_scenarioB.ipynb`](phase4_revision/NB03_analyses_scenarioB.ipynb) | Phase 4 · analyses in Scenario B — 'Run B' | https://www.kaggle.com/code/wafiallaisa/bts-v2-03-analyses |
| NB04 | [`NB04_eval_scenarioA.ipynb`](phase4_revision/NB04_eval_scenarioA.ipynb) | Phase 4 · evaluation in Scenario A (brain only) | https://www.kaggle.com/code/gh1ost21/bts-v2-04-eval-brain |
| NB05 | [`NB05_analyses_scenarioA_external.ipynb`](phase4_revision/NB05_analyses_scenarioA_external.ipynb) | Phase 4 · analyses in Scenario A and external validation | https://www.kaggle.com/code/medicaldatacbct/nb-5-b-v2-and-ex-validation |
| NB06 | [`NB06_stats_figures.ipynb`](phase4_revision/NB06_stats_figures.ipynb) | Phase 4 · statistics, tables and figures (final notebook) | https://www.kaggle.com/code/medicaldatacbct/nb06-stats-figures |

Phase 1 (training of the four original networks) and Phase 3 (whole-image corruption study): `earlier_phases/` holds `P1_four_model_training.ipynb`, `P3a_corruption_study.ipynb`, `P3b_corruption_study_FDR_extensions.ipynb`, `P3c_result_figures_and_reproducibility.ipynb`.
Phase 2 (two stopped attempts) is not used in the article; see `docs/phases.md`.
