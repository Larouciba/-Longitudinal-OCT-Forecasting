"""
Evaluate the frozen condition model at slice, visit, eye, and patient units.

The primary data contain ten central B-scans per visit window. Since the
clinical-context condition belongs to the visit rather than an individual
B-scan, this script also averages paired SSIM margins within each visit before
declaring a win. No samples are removed and all aggregation levels are reported.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CSV, DATA, RUNS, K
from context_switch import cond_vec, facts
from datasets.olives_pairs import patient_fold_split
from datasets.olives_seq import OLIVESSequenceDataset, build_sequence_index
from eval_frozen_protocols import (
    IndexedDataset,
    bootstrap_patient_rates,
    canonical_ssim_per_sample,
    skimage_ssim_per_sample,
)
from models.unet_concat import UNetConcat
from train_temporal import TEN_SLICES


OUT_DIR = os.path.join(RUNS, "patient_level")
MODEL_DIRS = {
    "cond": "k3_cond",
    "shuf": "k3_shuf",
    "patient_shuf": "k3_shuf_patient",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_DIRS), default="cond")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--split-seed", type=int, default=42)
    return parser.parse_args()


def load_model(out_dir, fold, seed, device, model_dir):
    path = os.path.join(
        out_dir, f"f{fold}_s{seed}", model_dir, "best.pth"
    )
    model = UNetConcat(k=K, out_ch=1, base_ch=64, cond_dim=5)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def bootstrap_cluster_units(win, patient_id, draws=10000, seed=0):
    return bootstrap_patient_rates(win, patient_id, draws, seed)


def aggregate_margin(margin, metadata, keys, reducer):
    groups = {}
    for index in range(len(margin)):
        group = tuple(metadata[name][index] for name in keys)
        groups.setdefault(group, []).append(index)
    rows = []
    for group, indices in groups.items():
        values = margin[np.asarray(indices)]
        reduced = float(np.mean(values) if reducer == "mean" else np.median(values))
        rows.append(
            {
                "group": group,
                "patient_id": metadata["patient_id"][indices[0]],
                "cohort": metadata["cohort"][indices[0]],
                "fold": metadata["fold"][indices[0]],
                "margin": reduced,
                "win": reduced > 0,
                "n_slices": len(indices),
            }
        )
    return rows


def summarize_rows(rows, bootstrap_seed):
    win = np.asarray([row["win"] for row in rows])
    patient_id = np.asarray([row["patient_id"] for row in rows])
    clustered = bootstrap_cluster_units(
        win, patient_id, seed=bootstrap_seed
    )
    return {
        "n_units": int(len(rows)),
        "n_patients": int(len(np.unique(patient_id))),
        "win_rate": float(100 * win.mean()),
        "patient_macro_win_rate": clustered["patient_macro"],
        "patient_macro_ci": clustered["patient_macro_ci"],
        "sample_weighted_cluster_ci": clustered["sample_weighted_ci"],
        "fold_win_rates": {
            str(fold): float(
                100
                * np.mean(
                    [
                        row["win"]
                        for row in rows
                        if row["fold"] == fold
                    ]
                )
            )
            for fold in sorted({row["fold"] for row in rows})
        },
        "cohort_win_rates": {
            cohort: float(
                100
                * np.mean(
                    [
                        row["win"]
                        for row in rows
                        if row["cohort"] == cohort
                    ]
                )
            )
            for cohort in sorted({row["cohort"] for row in rows})
        },
    }


def metric_summary(real_score, cf_score, metadata, seed):
    margin = real_score - cf_score
    slice_rows = [
        {
            "patient_id": metadata["patient_id"][index],
            "cohort": metadata["cohort"][index],
            "fold": metadata["fold"][index],
            "win": margin[index] > 0,
        }
        for index in range(len(margin))
    ]
    results = {"slice": summarize_rows(slice_rows, seed)}
    groupings = {
        "visit_mean": (["patient_id", "eye_id", "week_target"], "mean"),
        "visit_median": (["patient_id", "eye_id", "week_target"], "median"),
        "eye_mean": (["patient_id", "eye_id"], "mean"),
        "patient_mean": (["patient_id"], "mean"),
    }
    for offset, (name, (keys, reducer)) in enumerate(groupings.items(), 1):
        rows = aggregate_margin(margin, metadata, keys, reducer)
        results[name] = summarize_rows(rows, seed + offset)
    return results


def write_outputs(results, metadata, json_out, text_out):
    with open(json_out, "w") as handle:
        json.dump({"metadata": metadata, "results": results}, handle, indent=2)

    lines = [
        "Frozen matched-context consistency by evaluation unit",
        "=" * 94,
        "All held-out samples are retained. Ten central B-scans are grouped per visit window.",
        "",
        (
            f"{'metric':<12}{'unit':<16}{'N':>7}{'win':>9}"
            f"{'cluster 95% CI':>20}{'patient':>11}"
            f"{'macro 95% CI':>20}{'Prime':>9}{'TREX':>9}"
        ),
        "-" * 113,
    ]
    for metric_name, metric_results in results.items():
        for unit, result in metric_results.items():
            lo, hi = result["patient_macro_ci"]
            cluster_lo, cluster_hi = result["sample_weighted_cluster_ci"]
            lines.append(
                f"{metric_name:<12}{unit:<16}{result['n_units']:>7}"
                f"{result['win_rate']:>8.2f}%"
                f"{f'[{cluster_lo:.2f}, {cluster_hi:.2f}]':>20}"
                f"{result['patient_macro_win_rate']:>10.2f}%"
                f"{f'[{lo:.2f}, {hi:.2f}]':>20}"
                f"{result['cohort_win_rates']['prime']:>8.2f}%"
                f"{result['cohort_win_rates']['trex']:>8.2f}%"
            )
    lines += [
        "",
        "Definitions",
        "-" * 94,
        "slice: one B-scan is one comparison.",
        "visit_mean: average the ten paired SSIM margins in a visit window, then declare one win.",
        "visit_median: median of the ten paired margins, then declare one win.",
        "eye_mean: average all slice margins for an eye, then declare one win.",
        "patient_mean: average all slice margins for a patient, then declare one win.",
        "canonical uses the existing Gaussian-window SSIM implementation.",
        "skimage uses skimage default SSIM with data_range=1.0.",
    ]
    with open(text_out, "w") as handle:
        handle.write("\n".join(lines))
    return lines


@torch.no_grad()
def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    suffix_parts = []
    if args.model != "cond":
        suffix_parts.append(args.model)
    if args.seed != 0:
        suffix_parts.append(f"s{args.seed}")
    suffix = f"_{'_'.join(suffix_parts)}" if suffix_parts else ""
    json_out = os.path.join(
        out_dir, f"frozen_unit_analysis{suffix}.json"
    )
    text_out = os.path.join(
        out_dir, f"frozen_unit_analysis{suffix}.txt"
    )
    margin_out = os.path.join(
        out_dir, f"frozen_unit_margins{suffix}.npz"
    )
    model_dir = MODEL_DIRS[args.model]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    seq = build_sequence_index(CSV, scan_indices=TEN_SLICES, history_len=K)
    collected = {
        "canonical_real": [],
        "canonical_cf": [],
        "skimage_real": [],
        "skimage_cf": [],
        "patient_id": [],
        "eye_id": [],
        "week_target": [],
        "fold": [],
        "cohort": [],
    }
    started = time.time()

    for fold in range(args.n_folds):
        _, val = patient_fold_split(
            seq, n_folds=args.n_folds, fold=fold, seed=args.split_seed
        )
        val = val.reset_index(drop=True)
        dataset = IndexedDataset(
            OLIVESSequenceDataset(val, DATA, mode="a3")
        )
        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        cf_conditions = []
        for _, row in val.iterrows():
            _, bcva, cst, cf_trex, cf_delta = facts(row)
            cf_conditions.append(cond_vec(cf_delta, cf_trex, bcva, cst))
        cf_conditions = torch.stack(cf_conditions)
        model = load_model(out_dir, fold, args.seed, device, model_dir)
        print(
            f"model={args.model} seed={args.seed} fold={fold} samples={len(val)}",
            flush=True,
        )

        seen = 0
        for hist, target, real_cond, indices in loader:
            batch_size = len(indices)
            index_np = indices.numpy()
            x = hist.reshape(
                batch_size, K, hist.shape[-2], hist.shape[-1]
            ).to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            real_cond = real_cond.to(device, non_blocking=True)
            cf_cond = cf_conditions[indices].to(device, non_blocking=True)
            predictions = model(
                torch.cat([x, x], dim=0),
                torch.cat([real_cond, cf_cond], dim=0),
            )
            real, cf = predictions.split(batch_size)
            collected["canonical_real"].append(
                canonical_ssim_per_sample(real, target).cpu().numpy()
            )
            collected["canonical_cf"].append(
                canonical_ssim_per_sample(cf, target).cpu().numpy()
            )
            collected["skimage_real"].append(
                skimage_ssim_per_sample(real, target).cpu().numpy()
            )
            collected["skimage_cf"].append(
                skimage_ssim_per_sample(cf, target).cpu().numpy()
            )
            collected["patient_id"].append(
                val["patient_id"].to_numpy()[index_np]
            )
            collected["eye_id"].append(val["eye_id"].to_numpy()[index_np])
            collected["week_target"].append(
                val["week_target"].to_numpy()[index_np]
            )
            collected["fold"].append(np.full(batch_size, fold))
            collected["cohort"].append(
                np.where(
                    val["cohort"].to_numpy()[index_np] == "TREX DME",
                    "trex",
                    "prime",
                )
            )
            seen += batch_size
            if seen % 640 < batch_size:
                print(
                    f"  {seen}/{len(val)} elapsed={(time.time() - started) / 60:.1f}m",
                    flush=True,
                )
        del model
        torch.cuda.empty_cache()

    data = {
        name: np.concatenate(parts)
        for name, parts in collected.items()
    }
    np.savez_compressed(
        margin_out,
        canonical_margin=data["canonical_real"] - data["canonical_cf"],
        patient_id=data["patient_id"],
        eye_id=data["eye_id"],
        week_target=data["week_target"],
        fold=data["fold"],
        cohort=data["cohort"],
    )
    unit_metadata = {
        name: data[name]
        for name in ("patient_id", "eye_id", "week_target", "fold", "cohort")
    }
    results = {
        "canonical": metric_summary(
            data["canonical_real"],
            data["canonical_cf"],
            unit_metadata,
            5000,
        ),
        "skimage": metric_summary(
            data["skimage_real"],
            data["skimage_cf"],
            unit_metadata,
            6000,
        ),
    }
    metadata = {
        "model": args.model,
        "seed": args.seed,
        "model_dir": model_dir,
        "out_dir": out_dir,
        "n_folds": args.n_folds,
        "split_seed": args.split_seed,
        "n_samples": int(len(data["patient_id"])),
        "n_patients": int(len(np.unique(data["patient_id"]))),
        "n_eyes": int(
            len(np.unique(np.stack([data["patient_id"], data["eye_id"]], axis=1), axis=0))
        ),
        "elapsed_minutes": (time.time() - started) / 60,
    }
    lines = write_outputs(results, metadata, json_out, text_out)
    for line in lines:
        print(line)
    print(
        f"\nWrote {text_out}\nWrote {json_out}\nWrote {margin_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
