"""Run patient-subject five-fold cross-validation for manuscript Table 2.

The model seed is fixed at zero. The five held-out patient folds, rather than
different initialization seeds, are the primary replication units. All eyes,
visits, and B-scans from one patient remain in the same fold.

Outputs are isolated under ``runs/patient_5fold_table2`` so the existing
three-fold/three-seed experiment cannot be mistaken for this protocol.
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from config import CSV, DATA, RUNS


PYTHON = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(RUNS, "patient_5fold_table2")
N_FOLDS = 5
SPLIT_SEED = 42
MODEL_SEED = 0
FOLDS = range(N_FOLDS)

MODELS = [
    ("cond", "k3_cond", None, "Matched"),
    ("shuf", "k3_shuf", "--shuffle_cond_fixed", "Row permutation"),
    (
        "patient_shuf",
        "k3_shuf_patient",
        "--shuffle_cond_patient_fixed",
        "Patient-block",
    ),
]

COMMON = [
    "--arch", "concat",
    "--data_root", DATA,
    "--csv", CSV,
    "--history_len", "3",
    "--mode", "a3",
    "--epochs", "18",
    "--batch", "12",
    "--lambda_gan", "0",
    "--lambda_perc", "0",
    "--alpha", "0.5",
    "--blur_sigma", "0",
    "--select_by", "raw",
    "--augment",
    "--resume",
    "--split", "patient",
    "--n_folds", str(N_FOLDS),
    "--split_seed", str(SPLIT_SEED),
]


def log(message):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "run.log"), "a") as handle:
        handle.write(line + "\n")


def train_one(fold, model_dir, shuffle_flag):
    out = os.path.join(OUT, f"f{fold}_s{MODEL_SEED}", model_dir)
    checkpoint = os.path.join(out, "best.pth")
    done = os.path.join(out, "training_complete.txt")
    if os.path.exists(checkpoint) and os.path.exists(done):
        log(f"skip fold={fold} model={model_dir}: complete")
        return True

    os.makedirs(out, exist_ok=True)
    command = [
        PYTHON,
        "train_temporal.py",
        "--out", out,
        "--fold", str(fold),
        "--seed", str(MODEL_SEED),
    ]
    if shuffle_flag:
        command.append(shuffle_flag)
    command += COMMON

    log(f"start fold={fold} model={model_dir}")
    started = time.time()
    with open(os.path.join(out, "train.log"), "a") as handle:
        result = subprocess.run(
            command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT
        )
    elapsed = (time.time() - started) / 60
    if result.returncode != 0 or not os.path.exists(checkpoint):
        log(
            f"FAILED fold={fold} model={model_dir} "
            f"return={result.returncode} elapsed={elapsed:.1f}m"
        )
        return False
    with open(done, "w") as handle:
        handle.write(
            f"fold={fold}\nmodel_seed={MODEL_SEED}\nn_folds={N_FOLDS}\n"
            f"split_seed={SPLIT_SEED}\nelapsed_minutes={elapsed:.2f}\n"
        )
    log(f"done fold={fold} model={model_dir} elapsed={elapsed:.1f}m")
    return True


def analysis_path(model_name):
    suffix = "" if model_name == "cond" else f"_{model_name}"
    return os.path.join(OUT, f"frozen_unit_analysis{suffix}.json")


def evaluate(model_name):
    if os.path.exists(analysis_path(model_name)):
        log(f"skip evaluation model={model_name}: output exists")
        return True
    command = [
        PYTHON,
        "eval_frozen_units.py",
        "--model", model_name,
        "--seed", str(MODEL_SEED),
        "--out-dir", OUT,
        "--n-folds", str(N_FOLDS),
        "--split-seed", str(SPLIT_SEED),
    ]
    log(f"evaluate model={model_name} across five held-out folds")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        log(f"FAILED evaluation model={model_name}")
        return False
    return True


def aggregate():
    rows = []
    labels = {name: label for name, _, _, label in MODELS}
    for model_name, _, _, _ in MODELS:
        path = analysis_path(model_name)
        if not os.path.exists(path):
            continue
        payload = json.load(open(path))
        visit = payload["results"]["canonical"]["visit_mean"]
        fold_rates = [visit["fold_win_rates"][str(fold)] for fold in FOLDS]
        rows.append(
            {
                "model": model_name,
                "training_labels": labels[model_name],
                "fold_visit_rates": fold_rates,
                "fold_mean": float(np.mean(fold_rates)),
                "fold_sd": float(np.std(fold_rates, ddof=1)),
                "pooled_oof_visit_rate": visit["win_rate"],
                "patient_macro_rate": visit["patient_macro_win_rate"],
                "patient_cluster_ci": visit["sample_weighted_cluster_ci"],
            }
        )

    payload = {
        "protocol": "five-fold cross-validation by patient subject",
        "n_folds": N_FOLDS,
        "split_seed": SPLIT_SEED,
        "model_seed": MODEL_SEED,
        "rows": rows,
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "table2_fivefold.json"), "w") as handle:
        json.dump(payload, handle, indent=2)

    header = (
        f"{'Training labels':<18}"
        + "".join(f"{'Fold '+str(i+1):>10}" for i in FOLDS)
        + f"{'Mean +/- SD':>18}{'Pooled OOF':>13}{'Patient macro':>16}"
    )
    lines = [
        "Table 2: five-fold cross-validation by patient subject",
        "=" * len(header),
        header,
        "-" * len(header),
    ]
    for row in rows:
        line = f"{row['training_labels']:<18}"
        line += "".join(f"{value:>9.1f}%" for value in row["fold_visit_rates"])
        line += f"{row['fold_mean']:>8.1f}% +/- {row['fold_sd']:<5.1f}"
        line += f"{row['pooled_oof_visit_rate']:>12.1f}%"
        line += f"{row['patient_macro_rate']:>15.1f}%"
        lines.append(line)
    with open(os.path.join(OUT, "table2_fivefold.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    for line in lines:
        print(line)


def main():
    os.makedirs(OUT, exist_ok=True)
    log(
        "start Table 2 protocol: five patient-level folds, model seed fixed at zero"
    )
    for fold in FOLDS:
        for _, model_dir, shuffle_flag, _ in MODELS:
            if not train_one(fold, model_dir, shuffle_flag):
                aggregate()
                return 1
    for model_name, _, _, _ in MODELS:
        if not evaluate(model_name):
            aggregate()
            return 1
        aggregate()
    log("five-fold Table 2 experiment complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
