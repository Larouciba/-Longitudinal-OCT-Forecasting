# Patient-Specific Longitudinal OCT Forecasting for Diabetic Macular Edema

Code for the paper *Patient-Specific Longitudinal OCT Forecasting for Diabetic Macular Edema*
(Jiayan Wang, Haofeng Zhang, Yu Gan, Yannis Paulus, Ziyi Huang).
The manuscript is included in this repository as
[`Generative_AI_Guided_by_Clinical_Context_for_Longitudinal_OCT_Forecasting.pdf`](Generative_AI_Guided_by_Clinical_Context_for_Longitudinal_OCT_Forecasting.pdf).

The model predicts the next-visit OCT B-scan from three prior B-scans at the same scan
position, with auxiliary patient- and visit-level information (visit interval, cohort, BCVA,
CST) injected into every U-Net block through FiLM.

![Framework overview](assets/figure1_overview.png)

## Repository layout

```
src/
  config.py                         data / output paths (overridable by environment variables)
  train_temporal.py                 training script (one fold, one model)
  losses.py                         L1 + SSIM loss
  datasets/olives_seq.py            three-history sequence windows on OLIVES
  datasets/olives_pairs.py          OLIVES label parsing, patient-level fold split
  models/unet_concat.py             U-Net, history stacked as channels, FiLM conditioning
  models/unet_cond.py, film.py      conditional conv blocks and auxiliary-input encoder
  context_switch.py                 matched vs. altered auxiliary input (Sec. 3.4)
  eval_frozen_protocols.py          SSIM / Gaussian-smoothed SSIM implementations
  eval_frozen_units.py              paired matched-vs-altered evaluation (Table 2, Fig. 2)
  eval_table1_fivefold.py           forecasting evaluation (Table 1)
  auto_patient_fivefold_table2.py   trains + evaluates all Table 2 models (5 folds)
  auto_patient_fivefold_table1.py   trains + evaluates all Table 1 models (5 folds)
figures/
  make_figure2_margins.py           Figure 2
  make_figure3_qualitative.py       Figure 3
results/                            archived outputs used in the paper (Tables 1-2, Figures 2-3)
splits/patient_folds_5fold_seed42.csv   patient-to-fold assignment used in the paper
assets/                             figures from the paper
```

## Installation

```bash
conda create -n oct-forecast python=3.11
conda activate oct-forecast
pip install -r requirements.txt   # install the torch build that matches your CUDA version
```

## Data

The code uses the OLIVES dataset (Prabhushankar et al., NeurIPS 2022 Datasets and Benchmarks),
which is not redistributed here. Download `OLIVES.zip` and `OLIVES_Dataset_Labels.zip` from
Zenodo record [7105232](https://zenodo.org/records/7105232) (DOI
[10.5281/zenodo.7105232](https://doi.org/10.5281/zenodo.7105232)), unzip both, and also unzip
`Prime_FULL.zip` and `TREX_DME.zip` inside `OLIVES/`. The expected layout is:

```
data/OLIVES/
  OLIVES/
    Prime_FULL/
    TREX DME/
  OLIVES_Dataset_Labels/
    full_labels/Clinical_Data_Images.xlsx
```

If the data live elsewhere, set the paths instead of moving the files:

```bash
export OLIVES_ROOT=/path/to/OLIVES/OLIVES                 # contains Prime_FULL/ and TREX DME/
export OLIVES_LABELS=/path/to/Clinical_Data_Images.xlsx
export OCT_RUNS=/path/to/runs                             # checkpoints and evaluation outputs
```

## Reproducing the paper

All experiments use patient-level five-fold cross-validation (split seed 42, model seed 0).
The fold assignment is listed in [`splits/patient_folds_5fold_seed42.csv`](splits/patient_folds_5fold_seed42.csv).

**Table 2 first** (Table 1 reuses its matched-input checkpoints):

```bash
python src/auto_patient_fivefold_table2.py
```

This trains, for each fold, the model with matched auxiliary input (`k3_cond`) and the two
negative controls — row-randomized (`k3_shuf`) and other-patient (`k3_shuf_patient`)
auxiliary input — then runs the paired evaluation. Outputs go to
`$OCT_RUNS/patient_5fold_table2/` (`table2_fivefold.json`, `frozen_unit_analysis*.json`,
`frozen_unit_margins*.npz`).

**Table 1:**

```bash
python src/auto_patient_fivefold_table1.py
```

This trains the one-history and three-history image-only ablations (`k1_a0`, `k3_a0`) and
evaluates all methods, including the latest-scan persistence baseline, on the common
three-history held-out windows. Output: `$OCT_RUNS/patient_5fold_table1/`.

Both launchers skip models that have already finished (`training_complete.txt`) and resume
interrupted training. Each model trains for 18 epochs; on one 16 GB laptop GPU (RTX 5080)
a model took 109–132 min, i.e. about two days for all 25 models. The first training run
downloads the torchvision VGG16 weights, because the training script builds the perceptual
loss module even though its weight is 0 in all paper experiments.

**Figures:**

```bash
python figures/make_figure2_margins.py       # reads results/frozen_unit_*
python figures/make_figure3_qualitative.py   # also needs the k3_cond checkpoints
```

Figure 2 is drawn from the archived files in `results/`; to plot your own run, copy
`frozen_unit_analysis*.json` and `frozen_unit_margins*.npz` from
`$OCT_RUNS/patient_5fold_table2/` into `results/`.

## Results (five-fold, fold mean ± SD)

Archived outputs: [`results/table1_fivefold.txt`](results/table1_fivefold.txt),
[`results/table2_fivefold.json`](results/table2_fivefold.json).

**Table 1. Next-visit OCT forecasting** (85 patients, 1,306 windows, 13,055 B-scans)

| Method / input | Raw SSIM | CS-SSIM<sub>20</sub> | Raw gain |
|---|---|---|---|
| Baseline: latest scan (identity) | 0.486 ± 0.024 | 0.895 ± 0.007 | 0.000 |
| Proposed: three scans + auxiliary input | 0.602 ± 0.024 | 0.910 ± 0.007 | +0.116 |
| Ablation: three scans, image only | 0.602 ± 0.025 | 0.913 ± 0.007 | +0.116 |
| Ablation: one scan, image only | 0.591 ± 0.019 | 0.904 ± 0.013 | +0.105 |

CS-SSIM<sub>20</sub> is SSIM computed after Gaussian smoothing (σ = 20 pixels) of both the
prediction and the ground truth.

**Table 2. Auxiliary-input utilization** (visit-level win rate of matched over altered
auxiliary input, %)

| Training input | Win rate |
|---|---|
| Proposed: matched auxiliary input | 73.4 ± 1.3 |
| Baseline: theoretical chance | 50.0 |
| Baseline: row-randomized auxiliary input | 51.5 ± 9.3 |
| Baseline: other-patient auxiliary input | 51.6 ± 5.0 |

For each held-out visit, the OCT history and ground truth are fixed and the forecast is
generated twice: with the recorded auxiliary input and with the other cohort's
cohort–interval value (BCVA and CST unchanged). A visit is a win when its mean B-scan SSIM is
higher under the matched input.

![Visit-level margins](assets/figure2_margins.png)

![Qualitative examples](assets/figure3_qualitative.png)

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{wang_oct_forecasting,
  title  = {Patient-Specific Longitudinal {OCT} Forecasting for Diabetic Macular Edema},
  author = {Wang, Jiayan and Zhang, Haofeng and Gan, Yu and Paulus, Yannis and Huang, Ziyi},
  note   = {Code: https://github.com/Larouciba/-Longitudinal-OCT-Forecasting}
}
```

and the OLIVES dataset:

```bibtex
@inproceedings{Prabhushankar2022,
  author    = {Prabhushankar, Mohit and Kokilepersaud, Kiran and Logan, Yash-yee and {Trejo Corona}, Stephanie and AlRegib, Ghassan and Wykoff, Charles},
  title     = {{OLIVES} Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {35},
  year      = {2022}
}
```
