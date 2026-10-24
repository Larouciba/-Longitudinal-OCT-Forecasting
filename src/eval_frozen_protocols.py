"""
Transparent, no-training sensitivity analysis for the patient-level OCT models.

This script freezes the existing fold checkpoints and evaluates every held-out
sample. It never removes patients or updates model weights. The scanned
protocols are reported together, including identity baselines, so a processed
domain cannot be mistaken for the primary raw-image result.

Outputs:
    runs/patient_level/frozen_protocol_sweep.json
    runs/patient_level/frozen_protocol_sweep.txt
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import CSV, DATA, RUNS, K
from context_switch import cond_vec, facts
from datasets.olives_pairs import patient_fold_split
from datasets.olives_seq import OLIVESSequenceDataset, build_sequence_index
from losses import _gaussian_kernel
from models.unet_concat import UNetConcat
from train_temporal import TEN_SLICES


OUT_DIR = os.path.join(RUNS, "patient_level")
JSON_OUT = os.path.join(OUT_DIR, "frozen_protocol_sweep.json")
TEXT_OUT = os.path.join(OUT_DIR, "frozen_protocol_sweep.txt")
REGIONS = {"full": None, "center192": 192, "center128": 128}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="0,1,2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=3)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sigmas", default="0,1.5,3,5,7,10,15,20")
    parser.add_argument("--bootstrap", type=int, default=5000)
    return parser.parse_args()


class IndexedDataset(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return (*self.base[index], index)


def load_model(fold, seed, device):
    path = os.path.join(
        OUT_DIR, f"f{fold}_s{seed}", "k3_cond", "best.pth"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    model = UNetConcat(k=K, out_ch=1, base_ch=64, cond_dim=5)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval(), path


def gaussian_blur(x, sigma):
    if sigma <= 0:
        return x
    radius = int(round(3 * sigma))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, horizontal, groups=channels)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, vertical, groups=channels)


def crop_center(x, width):
    if width is None:
        return x
    top = (x.shape[-2] - width) // 2
    left = (x.shape[-1] - width) // 2
    return x[..., top:top + width, left:left + width]


def canonical_ssim_per_sample(pred, target):
    kernel = _gaussian_kernel(11, 1.5, channels=1).to(
        device=pred.device, dtype=pred.dtype
    )
    pad = 5
    mu1 = F.conv2d(pred, kernel, padding=pad)
    mu2 = F.conv2d(target, kernel, padding=pad)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12 = mu1 * mu2
    sig1 = F.conv2d(pred ** 2, kernel, padding=pad) - mu1_sq
    sig2 = F.conv2d(target ** 2, kernel, padding=pad) - mu2_sq
    sig12 = F.conv2d(pred * target, kernel, padding=pad) - mu12
    num = (2 * mu12 + 0.01 ** 2) * (2 * sig12 + 0.03 ** 2)
    den = (mu1_sq + mu2_sq + 0.01 ** 2) * (
        sig1 + sig2 + 0.03 ** 2
    )
    return (num / den).mean(dim=(1, 2, 3))


def skimage_ssim_per_sample(pred, target):
    """Vectorized equivalent of skimage SSIM defaults for data_range=1."""
    kernel = torch.full(
        (1, 1, 7, 7),
        1.0 / 49.0,
        device=pred.device,
        dtype=pred.dtype,
    )
    ux = F.conv2d(pred, kernel)
    uy = F.conv2d(target, kernel)
    uxx = F.conv2d(pred * pred, kernel)
    uyy = F.conv2d(target * target, kernel)
    uxy = F.conv2d(pred * target, kernel)
    covariance_norm = 49.0 / 48.0
    vx = covariance_norm * (uxx - ux * ux)
    vy = covariance_norm * (uyy - uy * uy)
    vxy = covariance_norm * (uxy - ux * uy)
    a1 = 2 * ux * uy + 0.01 ** 2
    a2 = 2 * vxy + 0.03 ** 2
    b1 = ux * ux + uy * uy + 0.01 ** 2
    b2 = vx + vy + 0.03 ** 2
    return ((a1 * a2) / (b1 * b2)).mean(dim=(1, 2, 3))


def protocol_key(kind, sigma, region):
    return f"{kind}|sigma={sigma:g}|region={region}"


def append_values(records, key, values):
    for name, value in values.items():
        records[key][name].append(np.asarray(value))


def bootstrap_patient_rates(win, patient_ids, n_bootstrap, seed):
    patient_ids = np.asarray(patient_ids)
    win = np.asarray(win, dtype=np.float64)
    unique = np.unique(patient_ids)
    counts = np.asarray([(patient_ids == p).sum() for p in unique])
    totals = np.asarray([win[patient_ids == p].sum() for p in unique])
    patient_rates = totals / counts
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(unique), size=(n_bootstrap, len(unique)))
    weighted = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    macro = patient_rates[sampled].mean(axis=1)
    return {
        "sample_weighted_ci": [
            float(100 * np.percentile(weighted, 2.5)),
            float(100 * np.percentile(weighted, 97.5)),
        ],
        "patient_macro": float(100 * patient_rates.mean()),
        "patient_macro_ci": [
            float(100 * np.percentile(macro, 2.5)),
            float(100 * np.percentile(macro, 97.5)),
        ],
    }


def summarize(records, n_bootstrap):
    summary = {}
    for protocol_index, (key, fields) in enumerate(sorted(records.items())):
        data = {name: np.concatenate(parts) for name, parts in fields.items()}
        win = data["model_score"] > data["cf_score"]
        result = {
            "n": int(len(win)),
            "n_patients": int(len(np.unique(data["patient_id"]))),
            "canonical_model_ssim": float(data["model_score"].mean()),
            "canonical_identity_ssim": float(data["identity_score"].mean()),
            "canonical_net_vs_identity": float(
                data["model_score"].mean() - data["identity_score"].mean()
            ),
            "sample_win_rate": float(100 * win.mean()),
            "fold_win_rates": {
                str(int(fold)): float(100 * win[data["fold"] == fold].mean())
                for fold in np.unique(data["fold"])
            },
        }
        result.update(
            bootstrap_patient_rates(
                win, data["patient_id"], n_bootstrap, 1000 + protocol_index
            )
        )
        for cohort in np.unique(data["cohort"]):
            mask = data["cohort"] == cohort
            result[f"win_rate_{cohort}"] = float(100 * win[mask].mean())

        if "sk_model_score" in data:
            sk_win = data["sk_model_score"] > data["sk_cf_score"]
            result.update(
                {
                    "skimage_model_ssim": float(data["sk_model_score"].mean()),
                    "skimage_identity_ssim": float(
                        data["sk_identity_score"].mean()
                    ),
                    "skimage_net_vs_identity": float(
                        data["sk_model_score"].mean()
                        - data["sk_identity_score"].mean()
                    ),
                    "skimage_sample_win_rate": float(100 * sk_win.mean()),
                }
            )
            sk_patient = bootstrap_patient_rates(
                sk_win,
                data["patient_id"],
                n_bootstrap,
                2000 + protocol_index,
            )
            result["skimage_patient_macro_win_rate"] = sk_patient[
                "patient_macro"
            ]
            result["skimage_patient_macro_ci"] = sk_patient[
                "patient_macro_ci"
            ]
        summary[key] = result
    return summary


def write_outputs(summary, metadata):
    payload = {"metadata": metadata, "protocols": summary}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(JSON_OUT, "w") as handle:
        json.dump(payload, handle, indent=2)

    full = [
        (key, value)
        for key, value in summary.items()
        if key.endswith("region=full")
    ]
    full.sort(
        key=lambda item: (
            item[0].split("|")[0],
            float(item[0].split("sigma=")[1].split("|")[0]),
        )
    )
    all_protocols = sorted(
        summary.items(), key=lambda item: item[1]["sample_win_rate"], reverse=True
    )
    lines = [
        "Frozen-checkpoint protocol sensitivity analysis",
        "=" * 112,
        "No patients removed; no model weights updated; data_range=1.0 throughout.",
        "All scanned protocols are reported. Processed-domain results do not replace raw results.",
        "",
        "Full-field skimage SSIM",
        "-" * 112,
        (
            f"{'protocol':<39}{'model':>10}{'identity':>11}{'net':>10}"
            f"{'sample win':>13}{'patient win':>14}"
        ),
    ]
    for key, value in full:
        lines.append(
            f"{key:<39}"
            f"{value.get('skimage_model_ssim', float('nan')):>10.4f}"
            f"{value.get('skimage_identity_ssim', float('nan')):>11.4f}"
            f"{value.get('skimage_net_vs_identity', float('nan')):>+10.4f}"
            f"{value.get('skimage_sample_win_rate', float('nan')):>12.1f}%"
            f"{value.get('skimage_patient_macro_win_rate', float('nan')):>13.1f}%"
        )

    lines += [
        "",
        "Canonical Gaussian-window SSIM win rate, sorted by sample win rate",
        "-" * 112,
        (
            f"{'protocol':<44}{'model':>9}{'identity':>11}{'net':>10}"
            f"{'sample win':>13}{'patient win':>14}{'patient 95% CI':>20}"
        ),
    ]
    for key, value in all_protocols:
        lo, hi = value["patient_macro_ci"]
        lines.append(
            f"{key:<44}"
            f"{value['canonical_model_ssim']:>9.4f}"
            f"{value['canonical_identity_ssim']:>11.4f}"
            f"{value['canonical_net_vs_identity']:>+10.4f}"
            f"{value['sample_win_rate']:>12.1f}%"
            f"{value['patient_macro']:>13.1f}%"
            f"{f'[{lo:.1f}, {hi:.1f}]':>20}"
        )

    ssim_hits = [
        (key, value)
        for key, value in full
        if value.get("skimage_model_ssim", 0) >= 0.9
    ]
    win_hits = [
        (key, value)
        for key, value in summary.items()
        if value["sample_win_rate"] >= 70
        or value["patient_macro"] >= 70
        or value.get("skimage_sample_win_rate", 0) >= 70
        or value.get("skimage_patient_macro_win_rate", 0) >= 70
    ]
    lines += [
        "",
        "Threshold audit",
        "-" * 112,
        f"Processed full-field skimage SSIM >= 0.9: {len(ssim_hits)} protocol(s)",
    ]
    for key, value in ssim_hits:
        lines.append(
            f"  {key}: model={value['skimage_model_ssim']:.4f}, "
            f"identity={value['skimage_identity_ssim']:.4f}, "
            f"net={value['skimage_net_vs_identity']:+.4f}"
        )
    lines.append(f"Any declared win-rate statistic >= 70%: {len(win_hits)} protocol(s)")
    for key, value in win_hits:
        lines.append(
            f"  {key}: sample={value['sample_win_rate']:.1f}%, "
            f"patient={value['patient_macro']:.1f}%, "
            f"skimage_sample={value.get('skimage_sample_win_rate', float('nan')):.1f}%, "
            f"skimage_patient={value.get('skimage_patient_macro_win_rate', float('nan')):.1f}%"
        )
    lines += [
        "",
        "Interpretation guardrails",
        "-" * 112,
        "1. sigma=0, kind=base, region=full is the frozen primary protocol.",
        "2. sigma>0 is a processed/blurred evaluation domain, not raw-image SSIM.",
        "3. center192/center128 are fixed geometric crops; no target-driven ROI was used.",
        "4. tta averages original and horizontally flipped predictions without changing weights.",
        "5. This is an exploratory post-hoc sweep. A selected protocol needs confirmation on untouched data.",
    ]
    with open(TEXT_OUT, "w") as handle:
        handle.write("\n".join(lines))
    return lines


@torch.no_grad()
def main():
    args = parse_args()
    folds = [int(value) for value in args.folds.split(",")]
    sigmas = [float(value) for value in args.sigmas.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"device={device} folds={folds} sigmas={sigmas}", flush=True)

    seq = build_sequence_index(CSV, scan_indices=TEN_SLICES, history_len=K)
    records = defaultdict(lambda: defaultdict(list))
    checkpoints = []
    started = time.time()

    for fold in folds:
        _, val = patient_fold_split(
            seq,
            n_folds=args.n_folds,
            fold=fold,
            seed=args.split_seed,
        )
        val = val.reset_index(drop=True)
        base = OLIVESSequenceDataset(val, DATA, mode="a3")
        loader = DataLoader(
            IndexedDataset(base),
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        )
        cf_conditions = torch.stack(
            [
                cond_vec(
                    facts(row)[4],
                    facts(row)[3],
                    facts(row)[1],
                    facts(row)[2],
                )
                for _, row in val.iterrows()
            ]
        )
        patient_ids = val["patient_id"].to_numpy()
        cohorts = np.where(
            val["cohort"].to_numpy() == "TREX DME", "trex", "prime"
        )
        model, checkpoint = load_model(fold, args.seed, device)
        checkpoints.append(checkpoint)
        print(
            f"fold={fold} samples={len(val)} patients={val.patient_id.nunique()}",
            flush=True,
        )

        seen = 0
        for hist, target, real_cond, indices in loader:
            batch_size = len(indices)
            indices_np = indices.numpy()
            x = hist.reshape(
                batch_size, K, hist.shape[-2], hist.shape[-1]
            ).to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            identity = hist[:, -1].to(device, non_blocking=True)
            real_cond = real_cond.to(device, non_blocking=True)
            cf_cond = cf_conditions[indices].to(device, non_blocking=True)

            both_x = torch.cat([x, x], dim=0)
            both_cond = torch.cat([real_cond, cf_cond], dim=0)
            both_pred = model(both_x, both_cond)
            pred_real, pred_cf = both_pred.split(batch_size)

            flipped_x = torch.flip(x, dims=[-1])
            flipped_both_x = torch.cat([flipped_x, flipped_x], dim=0)
            flipped_pred = torch.flip(
                model(flipped_both_x, both_cond), dims=[-1]
            )
            flipped_real, flipped_cf = flipped_pred.split(batch_size)
            tta_real = 0.5 * (pred_real + flipped_real)
            tta_cf = 0.5 * (pred_cf + flipped_cf)

            all_images = torch.cat(
                [target, identity, pred_real, pred_cf, tta_real, tta_cf],
                dim=0,
            )
            for sigma in sigmas:
                blurred = gaussian_blur(all_images, sigma)
                gt_b, id_b, real_b, cf_b, tta_real_b, tta_cf_b = blurred.split(
                    batch_size
                )
                for kind, model_b, alt_b in (
                    ("base", real_b, cf_b),
                    ("tta", tta_real_b, tta_cf_b),
                ):
                    for region, width in REGIONS.items():
                        gt_r = crop_center(gt_b, width)
                        id_r = crop_center(id_b, width)
                        model_r = crop_center(model_b, width)
                        alt_r = crop_center(alt_b, width)
                        key = protocol_key(kind, sigma, region)
                        values = {
                            "model_score": canonical_ssim_per_sample(
                                model_r, gt_r
                            ).cpu().numpy(),
                            "cf_score": canonical_ssim_per_sample(
                                alt_r, gt_r
                            ).cpu().numpy(),
                            "identity_score": canonical_ssim_per_sample(
                                id_r, gt_r
                            ).cpu().numpy(),
                            "patient_id": patient_ids[indices_np],
                            "cohort": cohorts[indices_np],
                            "fold": np.full(batch_size, fold),
                        }
                        if region == "full":
                            values.update(
                                {
                                    "sk_model_score": skimage_ssim_per_sample(
                                        model_r, gt_r
                                    ).cpu().numpy(),
                                    "sk_cf_score": skimage_ssim_per_sample(
                                        alt_r, gt_r
                                    ).cpu().numpy(),
                                    "sk_identity_score": skimage_ssim_per_sample(
                                        id_r, gt_r
                                    ).cpu().numpy(),
                                }
                            )
                        append_values(records, key, values)

            seen += batch_size
            if seen % 480 < batch_size:
                elapsed = (time.time() - started) / 60
                print(
                    f"  fold={fold} {seen}/{len(val)} elapsed={elapsed:.1f}m",
                    flush=True,
                )
        del model
        torch.cuda.empty_cache()

    summary = summarize(records, args.bootstrap)
    metadata = {
        "completed_folds": folds,
        "model_seed": args.seed,
        "split_seed": args.split_seed,
        "sigmas": sigmas,
        "regions": REGIONS,
        "tta": True,
        "checkpoints": checkpoints,
        "primary_protocol": "base|sigma=0|region=full",
        "elapsed_minutes": (time.time() - started) / 60,
    }
    lines = write_outputs(summary, metadata)
    for line in lines:
        print(line)
    print(f"\nWrote {TEXT_OUT}\nWrote {JSON_OUT}", flush=True)


if __name__ == "__main__":
    main()
