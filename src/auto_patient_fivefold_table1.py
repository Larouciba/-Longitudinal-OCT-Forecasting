"""Train the missing Table 1 models with patient-level five-fold CV.

The conditioned k=3 checkpoints already exist from the Table 2 experiment.
This runner trains only the unconditioned k=1 and k=3 models, then evaluates
all Table 1 rows on common k=3 held-out windows.
"""

import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from config import CSV, DATA, RUNS


PYTHON = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(RUNS, "patient_5fold_table1")
N_FOLDS = 5
SPLIT_SEED = 42
MODEL_SEED = 0

JOBS = [
    ("k1_a0", 1),
    ("k3_a0", 3),
]


def log(message):
    os.makedirs(OUT, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(os.path.join(OUT, "run.log"), "a") as handle:
        handle.write(line + "\n")


def train_one(fold, model_dir, history_len):
    out = os.path.join(OUT, f"f{fold}_s{MODEL_SEED}", model_dir)
    best = os.path.join(out, "best.pth")
    done = os.path.join(out, "training_complete.txt")
    if os.path.exists(best) and os.path.exists(done):
        log(f"skip fold={fold} model={model_dir}: complete")
        return True

    os.makedirs(out, exist_ok=True)
    command = [
        PYTHON,
        "train_temporal.py",
        "--out", out,
        "--fold", str(fold),
        "--seed", str(MODEL_SEED),
        "--arch", "concat",
        "--data_root", DATA,
        "--csv", CSV,
        "--history_len", str(history_len),
        "--mode", "a0",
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

    log(f"start fold={fold} model={model_dir} history_len={history_len}")
    started = time.time()
    with open(os.path.join(out, "train.log"), "a") as handle:
        result = subprocess.run(
            command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT
        )
    elapsed = (time.time() - started) / 60
    if result.returncode != 0 or not os.path.exists(best):
        log(
            f"FAILED fold={fold} model={model_dir} "
            f"return={result.returncode} elapsed={elapsed:.1f}m"
        )
        return False

    with open(done, "w") as handle:
        handle.write(
            f"fold={fold}\nmodel_seed={MODEL_SEED}\nn_folds={N_FOLDS}\n"
            f"split_seed={SPLIT_SEED}\nhistory_len={history_len}\n"
            f"elapsed_minutes={elapsed:.2f}\n"
        )
    log(f"done fold={fold} model={model_dir} elapsed={elapsed:.1f}m")
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    log("start Table 1: five patient folds, model seed fixed at zero")
    for fold in range(N_FOLDS):
        for model_dir, history_len in JOBS:
            if not train_one(fold, model_dir, history_len):
                return 1

    log("all models complete; evaluating Table 1 on common held-out windows")
    result = subprocess.run(
        [PYTHON, "eval_table1_fivefold.py"], cwd=ROOT
    )
    if result.returncode != 0:
        log("FAILED Table 1 evaluation")
        return 1
    log("five-fold Table 1 experiment complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
