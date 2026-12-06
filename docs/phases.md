# Phases of the project

The work was done in four phases. All four phases belong to this project; no network was taken from elsewhere.

**Phase 1 — four networks trained.** U-Net, Attention U-Net, ResUNet and DAR-UNet (developed in this project; see `figures/figS_darunet_architecture.png`) were trained on BraTS 2020 and evaluated on the clean test set (74 patients). Their clean whole-tumor Dice values were 0.8657, 0.8635, 0.8441 and 0.8499 (`tables/tabS_phase3_bridge.csv`). These four checkpoints are the "original" checkpoints used throughout.

**Phase 2 — two stopped attempts.** Two early evaluations of the four networks under corruption were stopped before any result was used, because the rebuilt networks had not been checked against their own clean results (wrongly loaded weights, an extra normalization at test time and an incorrect ground-truth mask; see Supplementary Section S1 of the article). No number from Phase 2 is used. The lesson carried forward: first check that the clean results reproduce, then add corruptions (gate G1 in NB00).

**Phase 3 — whole-image corruption study.** The four original checkpoints were evaluated under six simulated corruptions applied to the whole image. DAR-UNet lost 0.234 Dice under the strongest noise (0.8499 → 0.6156).

**Phase 4 — confirmatory study (this repository).** To test whether the Phase 3 findings belong to an architecture, a training run or the evaluation pipeline:
* 21 runs were trained with one recipe: 5 architectures (the four above + SwinUNETR) and 2 DAR-UNet ablations (−ASPP, −CBAM), each with 3 seeds (NB01);
* every run and the 4 original checkpoints were evaluated in Scenario B (whole image corrupted, as in Phase 3; NB02, NB03) and Scenario A (brain only; NB04, NB05);
* the networks were tested on external data (BraTS 2021 new cases, BraTS-Africa; NB05);
* all statistics, tables and figures were produced by NB06, which also re-checks the whole chain (C1–C14).

Scenario B reproduces the Phase 3 values exactly for clean data, Noise and Resolution (checks C8 and C10: DAR-UNet Noise S3 = 0.6156 in both). Motion, Bias and Gamma were redefined after Phase 3, so their Phase 3 values are not expected to reproduce.
