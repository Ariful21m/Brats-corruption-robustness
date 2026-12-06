# Data access

No image data are included in this repository or in the Zenodo record. Please obtain the data from the providers and follow their terms and citation requirements.

| Dataset | Official source | Copy used in this study |
|---|---|---|
| BraTS 2020 | https://www.med.upenn.edu/cbica/brats2020/data.html | 2D h5 slices: https://www.kaggle.com/datasets/awsaf49/brats2020-training-data; NIfTI volumes (gate N): https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation |
| BraTS 2021 (Task 1) | https://www.med.upenn.edu/cbica/brats2021/ | https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1 |
| BraTS-Africa | The Cancer Imaging Archive, https://doi.org/10.7937/v8h6-8x67 | Kaggle mirror: https://www.kaggle.com/datasets/kaalmurlidhar/brats2024-africa |

| Dataset | Used for | Cases used | Notes |
|---|---|---|---|
| BraTS 2020 (training data) | training, validation and the internal test set | 369 patients → 258 train / 37 validation / 74 test | used as 2D h5 slices `volume_<id>_slice_<z>.h5` (keys `image` (H, W, 4) and `mask` (H, W, 3)); split: `src/data.py::original_split` (scikit-learn, seed 42) — source: https://www.kaggle.com/datasets/awsaf49/brats2020-training-data |
| BraTS 2021 Task 1 (training data) | external test | 1,251 cases → 886 new cases kept | cases matching a BraTS 2020 training case were removed by the overlap audit (`tables/tabS_external_cohorts.csv`) |
| BraTS-Africa (glioma) | external test | 95 cases | from The Cancer Imaging Archive; no case resembled a BraTS 2020 case |

`results/data_index/slice_index.csv` lists the slices used (identifiers only, no images).

The external cohorts were converted to the same orientation and normalization as the training data (`src/external.py`; gate N in NB05).
