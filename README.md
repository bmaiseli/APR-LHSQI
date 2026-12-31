# APR-LHSQI

A full-reference image quality metric. It compares a test image with its reference and returns a score in (0, 1]; higher is better, and identical images score exactly 1.

The metric combines defined image features with features of a pretrained VGG-16 network through a CatBoost ensemble with monotonic constraints. It was trained on KADID-10k only and tested, without retraining, on LIVE, CSIQ, TID2013, PieAPP and PIPAL.

| Version | Features | Needs a deep network |
|---|---|---|
| v1 | 35 handcrafted | No |
| v2 | 68 handcrafted, monotonic constraints | No |
| **v3** (proposed) | 68 handcrafted + 20 from VGG-16, monotonic constraints | Yes |

## Install

Python 3.9 or later:

```
pip install -r requirements.txt
```

To run only v1 or v2, `numpy scipy pandas opencv-python` are enough. The first use of v3 downloads the ImageNet weights of VGG-16 (about 530 MB) through torchvision.

## Score images

```python
from apr_lhsqi import APRLHSQI

metric = APRLHSQI('v3')                    # or 'v2', 'v1'; device='cuda' runs the VGG-16 part on a GPU
q = metric('examples/ref.png', 'examples/dist_blur.png')
```

Images can be file names or RGB arrays of the same size. To score a whole database:

```
python -m apr_lhsqi.evaluate_dataset csiq /data/CSIQ --version v3 --device cuda --out csiq_scores.csv
```

Supported databases: `live`, `csiq`, `tid2013`, `kadid10k`, `pipal`, `pieapp`. For your own images, use `pairs` and a CSV file with the columns `ref`, `dist` and, optionally, `mos`.

## Reproduce the paper

These commands use the saved scores and features, so no images are needed:

| Result | Command | Time |
|---|---|---|
| Table 2 (performance) and Table 4 (model versions) | `python scripts/make_tables.py` | 2-3 min |
| Table 3 (ranking) | `python scripts/make_ranking_table.py` | 1-2 min |
| Table 5 (altered components) and Figure 3 (importance) | `python scripts/make_components_table.py` | about 1 min |
| Table 6 (monotonicity) | `python scripts/make_monotonicity_table.py` | seconds |
| Table 7 (reliability) and Table 8 (running time) | `python scripts/make_reliability_table.py` | seconds |
| Table 9 (misalignment) | `python scripts/make_misalignment_table.py` | seconds |
| Figures 1 and 2 | `python scripts/make_figures.py` | under 1 min |
| Training of all models, five seeds | `python scripts/train.py v1 v2 v3 ablation` | about 1 h on 2 CPU cores |
| Training check, first seed only | `python scripts/train.py v1 v2 v3 ablation --seeds 1` | about 15 min on 2 CPU cores |
| Training of the altered models of Table 5 | `python scripts/train_components.py` | about 2.5 h on 2 CPU cores |

Table 1 of the paper describes the databases and needs no script. Results are written to `results`, and trained models to `output`. To build the tables from your own training run, use `python scripts/make_tables.py --scores output` and `python scripts/make_components_table.py --data output/ablation`.

These commands start from the images:

| Step | Command |
|---|---|
| Features | `python scripts/extract_features.py CSIQ /data/CSIQ --deep --device cuda --check` |
| Compared metrics (PyIQA) | `python scripts/score_other_metrics.py CSIQ /data/CSIQ --device cuda` |
| Reliability and running time | `python scripts/run_reliability_speed.py /data/KADID-10k --device cuda` |

### Main results

SROCC on all image pairs; mean of five training seeds for APR-LHSQI. All methods and criteria are in `results/table2_performance.csv`.

| Method | LIVE | CSIQ | TID2013 | PieAPP | PIPAL |
|---|---|---|---|---|---|
| APR-LHSQI v1 | 0.958 | 0.940 | 0.854 | 0.286 | 0.623 |
| APR-LHSQI v2 | 0.958 | 0.930 | 0.882 | 0.323 | 0.668 |
| **APR-LHSQI v3** | 0.961 | 0.943 | 0.881 | 0.452 | 0.709 |
| TOPIQ (released KADID-10k weights) | 0.976 | 0.967 | 0.917 | 0.572 | 0.709 |

### What to expect

- **Seeds.** The tables report the mean of five training seeds. The model files hold the first seed, so their results differ slightly from the tables: v3 gives 0.706 on PIPAL, against a mean of 0.709. The files in `data/scores` contain all five seeds.
- **Retraining.** With the saved features, retraining the first seed (CatBoost 1.2.10) gave the same scores for every image. Other CatBoost versions or processors may give small differences.
- **PLCC** is computed after a five-parameter logistic fit. The fit has several local optima, so `apr_lhsqi/stats.py` starts it from many points and keeps the best. Simpler fitting code can return lower values.
- **Running times** (Table 8) were measured on an Intel Xeon CPU (2.0 GHz, two cores) and an NVIDIA Tesla T4 GPU, and depend on the hardware.

## Files

| Folder | Content |
|---|---|
| `apr_lhsqi` | The metric; trained models in `apr_lhsqi/models` |
| `scripts` | Training, feature extraction, tables and figures |
| `data/features` | Features of all 38,570 images: `handcrafted_*` (raw values of v1 and v2) and `deep_*` (VGG-16) |
| `data/scores` | Scores of every image: APR-LHSQI (five seeds) and the compared metrics |
| `data/subjective_scores` | Subjective scores (MOS or DMOS) as published with the databases |
| `data/ablation` | Scores of the altered models (Table 5) and feature importance of v3 (Figure 3) |
| `data/reliability` | Scores and running times of the reliability tests |
| `results` | Tables and figures made by the scripts; `model_selection.csv` holds the cross-validation results |
| `examples` | Small synthetic images for a first test |
| `tests` | Run with `python -m pytest -q` |

## Databases

The images are not included. Get them from their owners and follow their terms:
[KADID-10k](http://database.mmsp-kn.de/kadid-10k-database.html) (training),
[LIVE](https://live.ece.utexas.edu/research/Quality/subjective.htm),
[CSIQ](https://s2.smu.edu/~eclarson/csiq.html),
[TID2013](https://ponomarenko.info/tid2013.htm),
[PieAPP](https://github.com/prashnani/PerceptualImageError) (test set) and
[PIPAL](https://www.jasongt.com/projectpages/pipal.html) (training set, 23,200 labeled pairs).

LIVE is read through a file `LIVE.txt` with the columns `dis_img_path, dis_type, ref_img_path, score`; the other databases are read in their published layout. `apr_lhsqi/datasets.py` describes each one.

The subjective scores belong to the owners of the databases. If the folder `data/subjective_scores` is missing or incomplete, create it from your own copies:

```
python scripts/prepare_subjective_scores.py CSIQ /data/CSIQ
```

## Licence

The source code and trained models are released under the PolyForm Noncommercial License 1.0.0 (see `LICENSE.md`): use is permitted for non-commercial purposes only. Third-party components and the subjective scores remain under the terms of their owners; the FSIMc feature is adapted from PyIQA. See `THIRD_PARTY_NOTICES.md`.

## Changes

- **1.1**: scores of 11 more compared metrics on PIPAL; Table 3 ranks the methods on all five databases; the scores of AHIQ on all databases were recomputed with the backbone weights and input normalization of its authors' code; new test of the sensitivity to small shifts and rotations (Table 9); Tables 2, 3 and 6 and the figures updated. The APR-LHSQI models and scores are unchanged.
- **1.0**: first release.

## Citation

If you use this software, please cite the archived version:

Maiseli, B. (2026). APR-LHSQI: Source code, trained models, and data for monotonically constrained image quality assessment (Version 1.1) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25761910

The citation of the paper will be added when it is published.
