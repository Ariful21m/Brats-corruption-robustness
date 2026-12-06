# The two deployment scenarios

Images are BraTS 2020 slices (240 × 240), four channels (FLAIR, T1, T1ce, T2), each slice and channel z-scored over all pixels. After this normalization the background of a slice is a constant (its minimum), and every network was trained on such images.

| | Scenario A — brain only | Scenario B — whole image |
|---|---|---|
| Where the artifact acts | inside the skull-stripped brain | everywhere, background included |
| Background | keeps its clean value | changed by the artifact |
| Real-world analog | skull stripping after acquisition (standard pipeline) | an artifact that reaches the network with the background, or a pipeline that does not reset the background |
| Code | `apply_shift(vol, shift, severity, pid, restrict=True)` | `apply_shift(..., restrict=False)` |
| Notebooks | NB04, NB05 | NB02, NB03 |

Inside the brain the two scenarios are identical voxel by voxel (`results/derived/consistency_checks.csv`, C14), so any difference in the results is caused by the background alone. Figure 2 (`figures/fig02_corruption_examples.png`) shows each corruption; its last row shows |B − A|, which is zero inside the brain.

## Corruptions (severities S1 / S2 / S3)

| Corruption | Implementation |
|---|---|
| Noise | Gaussian noise, σ = 0.05 / 0.15 / 0.30 × data SD (0.939) |
| Motion | in-plane rotation of 2 / 5 / 10° at 55% of a Cartesian acquisition (k-space simulation) |
| Bias | TorchIO bias field, coefficients 0.10 / 0.25 / 0.40, order 3 |
| Gamma | gamma transform, \|log γ\| = 0.2 / 0.4 / 0.6, random direction; per-channel 0.5–99.5th percentile clip |
| Resolution | in-plane bilinear down- and up-sampling, factor 1.5 / 2.5 / 4.0 |
| Combined | Noise → Motion → Bias → Gamma → Resolution at the same severity |

Noise and Bias are applied after subtracting the per-volume channel minimum. The random seed of every corruption is derived from (patient, corruption, severity) with SHA-256, so it is identical across machines and sessions (gate G2).
