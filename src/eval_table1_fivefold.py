"""Evaluate Table 1 models on common patient-held-out k=3 windows."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CSV, DATA, RUNS
from datasets.olives_pairs import patient_fold_split
from datasets.olives_seq import OLIVESSequenceDataset, build_sequence_index
from eval_frozen_protocols import gaussian_blur, skimage_ssim_per_sample
from models.unet_concat import UNetConcat


OUT = os.path.join(RUNS, "patient_5fold_table1")
CONDITIONED_OUT = os.path.join(RUNS, "patient_5fold_table2")
N_FOLDS = 5
SPLIT_SEED = 42
MODEL_SEED = 0


def load_model(path, history_len, cond_dim, device):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    model = UNetConcat(
        k=history_len, out_ch=1, base_ch=64, cond_dim=cond_dim
    )
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def checkpoint(fold, model_dir, conditioned=False):
    root = CONDITIONED_OUT if conditioned else OUT
    return os.path.join(root, f"f{fold}_s{MODEL_SEED}", model_dir, "best.pth")


def make_loader(val_df):
    dataset = OLIVESSequenceDataset(val_df, DATA, mode="a3")
    loader = DataLoader(
        dataset, batch_size=12, shuffle=False, num_workers=4,
        pin_memory=True, persistent_workers=True,
    )
    return dataset, loader


@torch.inference_mode()
def evaluate_three_history_fold(fold, seq_df, device):
    _, val_df = patient_fold_split(
        seq_df, n_folds=N_FOLDS, fold=fold, seed=SPLIT_SEED
    )
    dataset, loader = make_loader(val_df)
    models = {
        "three_history": load_model(
            checkpoint(fold, "k3_a0"), 3, 0, device
        ),
        "three_history_clinical": load_model(
            checkpoint(fold, "k3_cond", conditioned=True), 3, 5, device
        ),
    }
    sums = {name: 0.0 for name in ["identity", *models]}
    smooth_sums = {name: 0.0 for name in ["identity", *models]}
    count = 0

    for hist, target, cond in loader:
        hist = hist.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        cond = cond.to(device, non_blocking=True)
        flat3 = hist.reshape(hist.shape[0], 3, hist.shape[-2], hist.shape[-1])
        predictions = {
            "identity": hist[:, -1],
            "three_history": models["three_history"](flat3),
            "three_history_clinical": models["three_history_clinical"](
                flat3, cond
            ),
        }
        target_smooth = gaussian_blur(target, 20)
        for name, prediction in predictions.items():
            sums[name] += skimage_ssim_per_sample(prediction, target).sum().item()
            smooth_sums[name] += skimage_ssim_per_sample(
                gaussian_blur(prediction, 20), target_smooth
            ).sum().item()
        count += len(target)

    del models, loader, dataset
    torch.cuda.empty_cache()
    return {
        "fold": fold,
        "n_samples": count,
        "n_patients": int(val_df["patient_id"].nunique()),
        "raw_ssim": {name: value / count for name, value in sums.items()},
        "gaussian_sigma20_ssim": {
            name: value / count for name, value in smooth_sums.items()
        },
    }


@torch.inference_mode()
def evaluate_one_history_fold(fold, one_history_df, common_df, device):
    """Use the fold assignment on which each k=1 checkpoint was trained."""
    _, one_history_val = patient_fold_split(
        one_history_df, n_folds=N_FOLDS, fold=fold, seed=SPLIT_SEED
    )
    held_out_patients = set(one_history_val["patient_id"].unique())
    val_df = common_df[
        common_df["patient_id"].isin(held_out_patients)
    ].reset_index(drop=True)
    dataset, loader = make_loader(val_df)
    model = load_model(checkpoint(fold, "k1_a0"), 1, 0, device)
    sums = {"identity": 0.0, "one_history": 0.0}
    smooth_sums = {"identity": 0.0, "one_history": 0.0}
    count = 0

    for hist, target, _ in loader:
        hist = hist.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        predictions = {
            "identity": hist[:, -1],
            "one_history": model(hist[:, -1]),
        }
        target_smooth = gaussian_blur(target, 20)
        for name, prediction in predictions.items():
            sums[name] += skimage_ssim_per_sample(prediction, target).sum().item()
            smooth_sums[name] += skimage_ssim_per_sample(
                gaussian_blur(prediction, 20), target_smooth
            ).sum().item()
        count += len(target)

    del model, loader, dataset
    torch.cuda.empty_cache()
    return {
        "fold": fold,
        "n_samples": count,
        "n_patients": int(val_df["patient_id"].nunique()),
        "raw_ssim": {name: value / count for name, value in sums.items()},
        "gaussian_sigma20_ssim": {
            name: value / count for name, value in smooth_sums.items()
        },
    }


def summarize(folds, metric):
    names = folds[0][metric].keys()
    total = sum(fold["n_samples"] for fold in folds)
    rows = {}
    for name in names:
        values = [fold[metric][name] for fold in folds]
        pooled = sum(
            fold[metric][name] * fold["n_samples"] for fold in folds
        ) / total
        rows[name] = {
            "fold_values": values,
            "fold_mean": float(np.mean(values)),
            "fold_sd": float(np.std(values, ddof=1)),
            "pooled_oof": float(pooled),
        }
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    common_df = build_sequence_index(CSV, history_len=3)
    one_history_df = build_sequence_index(CSV, history_len=1)
    three_history_folds = []
    one_history_folds = []
    for fold in range(N_FOLDS):
        print(f"evaluate k=3 fold {fold + 1}/{N_FOLDS}", flush=True)
        three_history_folds.append(
            evaluate_three_history_fold(fold, common_df, device)
        )
        print(f"evaluate k=1 fold {fold + 1}/{N_FOLDS}", flush=True)
        one_history_folds.append(
            evaluate_one_history_fold(
                fold, one_history_df, common_df, device
            )
        )

    if sum(row["n_samples"] for row in one_history_folds) != len(common_df):
        raise RuntimeError("k=1 OOF mapping did not cover each common target once")

    raw = summarize(three_history_folds, "raw_ssim")
    raw["one_history"] = summarize(
        one_history_folds, "raw_ssim"
    )["one_history"]
    smooth = summarize(three_history_folds, "gaussian_sigma20_ssim")
    smooth["one_history"] = summarize(
        one_history_folds, "gaussian_sigma20_ssim"
    )["one_history"]
    row_order = [
        "identity", "one_history", "three_history",
        "three_history_clinical",
    ]
    raw = {name: raw[name] for name in row_order}
    smooth = {name: smooth[name] for name in row_order}

    payload = {
        "protocol": "five-fold cross-validation by patient subject",
        "evaluation_windows": "common three-history held-out windows",
        "n_folds": N_FOLDS,
        "split_seed": SPLIT_SEED,
        "model_seed": MODEL_SEED,
        "fold_mapping_note": (
            "Each model uses its own leakage-free patient folds; k=1 OOF "
            "predictions are restricted to the common k=3 target set."
        ),
        "three_history_folds": three_history_folds,
        "one_history_folds": one_history_folds,
        "raw_ssim": raw,
        "gaussian_sigma20_ssim": smooth,
    }
    with open(os.path.join(OUT, "table1_fivefold.json"), "w") as handle:
        json.dump(payload, handle, indent=2)

    labels = {
        "identity": "Identity (latest scan)",
        "one_history": "One history, image only",
        "three_history": "Three histories, image only",
        "three_history_clinical": "Three histories + clinical context",
    }
    lines = [
        "Table 1: five-fold cross-validation by patient subject",
        "Evaluation uses common three-history held-out windows.",
        "",
    ]
    for metric, title in [
        ("raw_ssim", "Raw full-field SSIM"),
        ("gaussian_sigma20_ssim", "Gaussian sigma=20 SSIM"),
    ]:
        lines.append(title)
        lines.append("-" * len(title))
        for name, row in payload[metric].items():
            folds_text = ", ".join(f"{value:.4f}" for value in row["fold_values"])
            lines.append(
                f"{labels[name]:<38} folds [{folds_text}]  "
                f"mean {row['fold_mean']:.4f} +/- {row['fold_sd']:.4f}  "
                f"pooled {row['pooled_oof']:.4f}"
            )
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(OUT, "table1_fivefold.txt"), "w") as handle:
        handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
