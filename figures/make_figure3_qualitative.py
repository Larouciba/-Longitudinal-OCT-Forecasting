#!/usr/bin/env python3
"""Figure 3: median-margin qualitative examples with ROI zoom-ins.

Requires the five-fold k3_cond checkpoints under $OCT_RUNS/patient_5fold_table2.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))

from config import CSV, DATA, K, RUNS as RUNS_ROOT  # noqa: E402
from context_switch import cond_vec, facts  # noqa: E402
from datasets.olives_pairs import patient_fold_split  # noqa: E402
from datasets.olives_seq import OLIVESSequenceDataset, build_sequence_index  # noqa: E402
from eval_frozen_protocols import IndexedDataset, canonical_ssim_per_sample  # noqa: E402
from models.unet_concat import UNetConcat  # noqa: E402
from train_temporal import TEN_SLICES  # noqa: E402


OUT = PROJECT_ROOT / "figures"
RUNS = Path(RUNS_ROOT) / "patient_5fold_table2"
CACHE = PROJECT_ROOT / "results" / "figure_visit_margins_5fold.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GREEN = "#176B4D"
BLUE = "#2C6E9B"
RED = "#B5433F"
INK = "#1B2631"
LIGHT = "#F3F6F7"


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Matplotlib's default PDF rasterization is only 100 dpi, which noticeably
    # degrades the embedded OCT thumbnails when the figure is enlarged.
    fig.savefig(OUT / f"{stem}.pdf", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def rounded_box(ax, xy, width, height, text, face, edge, fontsize=8.5):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=0.8,
        facecolor=face,
        edgecolor=edge,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        color=INK,
        fontsize=fontsize,
    )
    return box


def arrow(ax, start, end, color=INK):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


def oct_thumbnail(ax, rect, image, label, edge="#66757F"):
    image_ax = ax.inset_axes(rect)
    image_ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="lanczos",
        resample=True,
    )
    image_ax.set_xticks([])
    image_ax.set_yticks([])
    for spine in image_ax.spines.values():
        spine.set_color(edge)
        spine.set_linewidth(0.65)
    ax.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.025,
        label,
        ha="center",
        va="top",
        fontsize=6.3,
        color="#4D5961",
    )


def make_method_results_figure(case) -> None:
    fig = plt.figure(figsize=(7.15, 4.35))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.22, 1.0], hspace=0.40)

    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.0,
        1.03,
        "(a) Conditioned longitudinal forecast",
        fontsize=10,
        fontweight="bold",
        color=INK,
    )

    ax.text(
        0.14,
        0.88,
        "Historical OCT",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
    )
    history_rects = [
        (0.00, 0.53, 0.085, 0.27),
        (0.095, 0.53, 0.085, 0.27),
        (0.190, 0.53, 0.085, 0.27),
    ]
    history_labels = ["$t-2$", "$t-1$", "$t$"]
    for rect, image, label in zip(history_rects, case["history"], history_labels):
        oct_thumbnail(ax, rect, image, label, BLUE)

    rounded_box(
        ax,
        (0.36, 0.53),
        0.20,
        0.27,
        "U-Net\n"
        "4 resolution levels\n"
        "34.1 M parameters",
        "#EAF4EF",
        GREEN,
        6.9,
    )
    ax.text(
        0.705,
        0.88,
        "Predicted",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
    )
    oct_thumbnail(
        ax,
        (0.645, 0.53, 0.12, 0.27),
        case["matched"],
        "$\\widehat{x}_{t+1,s}$",
        "#66757F",
    )
    ax.text(
        0.90,
        0.88,
        "Ground truth",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=INK,
    )
    oct_thumbnail(
        ax,
        (0.84, 0.53, 0.12, 0.27),
        case["target"],
        "$x_{t+1,s}$",
        "#66757F",
    )
    rounded_box(
        ax,
        (0.03, 0.08),
        0.245,
        0.22,
        "Context proxy $c_t$\n"
        "$\\Delta v^*$, cohort, BCVA, CST",
        "#F7EEF0",
        RED,
        7.0,
    )
    rounded_box(
        ax,
        (0.36, 0.08),
        0.20,
        0.22,
        "Condition encoder\n"
        "sinusoidal + MLP\n"
        "$e_t\\in\\mathbb{R}^{256}$",
        LIGHT,
        "#66757F",
        6.9,
    )
    arrow(ax, (0.285, 0.665), (0.350, 0.665), BLUE)
    arrow(ax, (0.570, 0.665), (0.635, 0.665), GREEN)
    arrow(ax, (0.285, 0.19), (0.350, 0.19), RED)
    arrow(ax, (0.46, 0.31), (0.46, 0.52), RED)
    ax.text(
        0.485,
        0.415,
        "FiLM at every\nresolution",
        ha="left",
        va="center",
        fontsize=7.2,
        color=RED,
        fontweight="bold",
    )

    ax = fig.add_subplot(grid[1])
    groups = [
        {
            "label": "Correct labels",
            "color": GREEN,
            "marker": "o",
            "rates": np.array([74.2726, 74.5023, 72.4349]),
            "lows": np.array([70.1133, 70.2602, 67.9844]),
            "highs": np.array([78.2421, 78.5506, 76.7640]),
        },
        {
            "label": "Row permutation",
            "color": "#8B9399",
            "marker": "s",
            "rates": np.array([43.6447, 49.4640, 50.1531]),
            "lows": np.array([39.5688, 45.4692, 45.5337]),
            "highs": np.array([47.9056, 53.4002, 54.6171]),
        },
        {
            "label": "Patient-block",
            "color": BLUE,
            "marker": "D",
            "rates": np.array([55.2833, 53.9051, 53.6753]),
            "lows": np.array([51.2355, 49.0581, 49.2846]),
            "highs": np.array([59.2226, 58.5446, 58.1177]),
        },
    ]
    centers = np.arange(len(groups)) * 1.15
    offsets = np.array([-0.18, 0.0, 0.18])
    for center, group in zip(centers, groups):
        positions = center + offsets
        for xpos, rate, low, high in zip(
            positions, group["rates"], group["lows"], group["highs"]
        ):
            ax.errorbar(
                xpos,
                rate,
                yerr=[[rate - low], [high - rate]],
                fmt=group["marker"],
                markersize=6.2,
                markerfacecolor=group["color"],
                markeredgecolor="white",
                markeredgewidth=0.8,
                ecolor=INK,
                elinewidth=1.0,
                capsize=2.5,
                zorder=3,
            )
        mean = group["rates"].mean()
        seed_sd = group["rates"].std()
        ax.text(
            center,
            group["highs"].max() + 4.5,
            f"{mean:.1f}% $\\pm$ {seed_sd:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=INK,
        )
    ax.axhline(50, color=RED, linestyle="--", linewidth=1.0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Matched auxiliary-input forecast closer (%)", fontsize=8.3, labelpad=5)
    ax.set_xlim(centers[0] - 0.50, centers[-1] + 0.50)
    ax.set_xticks(centers, [group["label"] for group in groups], fontsize=7.8)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color="#D7DEE2", linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "(b) Direct context-use test with negative controls",
        loc="left",
        fontsize=10,
        fontweight="bold",
        color=INK,
        pad=8,
    )
    ax.text(
        0.995,
        0.97,
        "Five held-out patient folds",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        color="#58656E",
    )
    ax.text(
        0.015,
        0.515,
        "chance (50%)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.4,
        color=RED,
    )
    save_figure(fig, "method_and_primary_result")


def load_model(fold: int) -> UNetConcat:
    checkpoint = RUNS / f"f{fold}_s0" / "k3_cond" / "best.pth"
    model = UNetConcat(k=K, out_ch=1, base_ch=64, cond_dim=5)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    return model.to(DEVICE).eval()


def visit_key(row) -> tuple:
    return (str(row["patient_id"]), str(row["eye_id"]), int(row["week_target"]))


@torch.no_grad()
def collect_visit_margins():
    if CACHE.exists():
        with CACHE.open() as handle:
            cached = json.load(handle)
        for row in cached:
            row["key"] = tuple(row["key"])
        return cached

    frozen = PROJECT_ROOT / "results" / "frozen_unit_margins.npz"
    if frozen.exists():
        data = np.load(frozen)
        rows = []
        for index, margin in enumerate(data["canonical_margin"]):
            cohort = str(data["cohort"][index])
            rows.append({
                "fold": int(data["fold"][index]),
                "row_index": index,
                "key": (
                    str(data["patient_id"][index]),
                    str(data["eye_id"][index]),
                    int(data["week_target"][index]),
                ),
                "cohort": "TREX DME" if cohort == "trex" else "Prime_FULL",
                "margin": float(margin),
            })
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("w") as handle:
            json.dump(rows, handle)
        return rows

    seq = build_sequence_index(CSV, scan_indices=TEN_SLICES, history_len=K)
    rows = []
    for fold in range(5):
        _, val = patient_fold_split(seq, n_folds=5, fold=fold, seed=42)
        val = val.reset_index(drop=True)
        dataset = IndexedDataset(OLIVESSequenceDataset(val, DATA, mode="a3"))
        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        switched = []
        for _, row in val.iterrows():
            _, bcva, cst, switched_trex, switched_delta = facts(row)
            switched.append(cond_vec(switched_delta, switched_trex, bcva, cst))
        switched = torch.stack(switched)
        model = load_model(fold)
        for hist, target, matched_cond, indices in loader:
            n = len(indices)
            x = hist.reshape(n, K, hist.shape[-2], hist.shape[-1]).to(
                DEVICE, non_blocking=True
            )
            target = target.to(DEVICE, non_blocking=True)
            both = model(
                torch.cat([x, x], dim=0),
                torch.cat(
                    [
                        matched_cond.to(DEVICE, non_blocking=True),
                        switched[indices].to(DEVICE, non_blocking=True),
                    ],
                    dim=0,
                ),
            )
            matched, alternate = both.split(n)
            margin = (
                canonical_ssim_per_sample(matched, target)
                - canonical_ssim_per_sample(alternate, target)
            ).cpu().numpy()
            for local_i, sample_i in enumerate(indices.numpy()):
                row = val.iloc[int(sample_i)]
                rows.append(
                    {
                        "fold": fold,
                        "row_index": int(sample_i),
                        "key": visit_key(row),
                        "cohort": str(row["cohort"]),
                        "margin": float(margin[local_i]),
                    }
                )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("w") as handle:
        json.dump(rows, handle)
    return rows


def select_visits(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["fold"], row["key"])].append(row)

    visits = []
    for (fold, key), parts in grouped.items():
        visits.append(
            {
                "fold": fold,
                "key": key,
                "cohort": parts[0]["cohort"],
                "margin": float(np.mean([p["margin"] for p in parts])),
                "rows": parts,
            }
        )

    selected = []
    for cohort in ("TREX DME", "Prime_FULL"):
        cohort_visits = [v for v in visits if v["cohort"] == cohort]
        target = float(np.median([v["margin"] for v in cohort_visits]))
        typical = min(cohort_visits, key=lambda v: abs(v["margin"] - target))
        typical["selection"] = "median-margin visit"
        selected.append(typical)
    return selected


def scan_index(path: str) -> int:
    stem = Path(path).stem
    digits = "".join(character for character in stem if character.isdigit())
    return int(digits[-2:]) if digits else 0


@torch.no_grad()
def load_selected_cases(selected):
    seq = build_sequence_index(CSV, scan_indices=TEN_SLICES, history_len=K)
    cases = []
    for item in selected:
        _, val = patient_fold_split(seq, n_folds=5, fold=item["fold"], seed=42)
        val = val.reset_index(drop=True)
        matching = [
            i for i, row in val.iterrows() if visit_key(row) == item["key"]
        ]
        chosen = min(
            matching,
            key=lambda i: abs(scan_index(str(val.iloc[i]["target_path"])) - 25),
        )
        dataset = OLIVESSequenceDataset(val, DATA, mode="a3")
        hist, target, matched_cond = dataset[chosen]
        row = val.iloc[chosen]
        _, bcva, cst, switched_trex, switched_delta = facts(row)
        switched_cond = cond_vec(switched_delta, switched_trex, bcva, cst)
        model = load_model(item["fold"])
        x = hist.reshape(1, K, hist.shape[-2], hist.shape[-1]).to(DEVICE)
        pred = model(
            torch.cat([x, x], dim=0),
            torch.stack([matched_cond, switched_cond]).to(DEVICE),
        ).cpu().numpy()[:, 0]
        cases.append(
            {
                "cohort": item["cohort"],
                "margin": item["margin"],
                "selection": item["selection"],
                "history": hist[:, 0].numpy(),
                "current": hist[-1, 0].numpy(),
                "matched": pred[0],
                "switched": pred[1],
                "difference": np.abs(pred[0] - pred[1]),
                "target": target[0].numpy(),
            }
        )
        del model
    return cases


def render_selected_cases(cases) -> None:
    def display_limits(case):
        anatomy = np.concatenate(
            [
                case["current"].reshape(-1),
                case["matched"].reshape(-1),
                case["switched"].reshape(-1),
                case["target"].reshape(-1),
            ]
        )
        low, high = np.quantile(anatomy, [0.01, 0.995])
        return float(low), max(float(high - low), 1e-6)

    def normalize(image, low, span):
        return np.clip((image - low) / span, 0, 1) ** 0.8

    def select_shared_roi(case):
        """Choose a retinal window with a clear matched/altered separation."""
        difference = np.abs(case["matched"] - case["switched"])
        height, width = difference.shape
        roi_h = max(20, int(round(0.34 * height)))
        roi_w = max(40, int(round(0.26 * width)))

        # Integral-image search keeps the selection rule reproducible. Restrict
        # it to the central retinal band and away from lateral image borders.
        integral = np.pad(difference, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        best_score = -np.inf
        best = (int(0.42 * height), int(0.37 * width), roi_h, roi_w)
        y_min = max(0, int(0.28 * height))
        # Keep the crop on the layered retina; lower regions can contain large
        # low-frequency prediction differences without interpretable anatomy.
        y_max = min(height - roi_h, int(0.48 * height))
        x_min = max(0, int(0.04 * width))
        x_max = min(width - roi_w, int(0.96 * width) - roi_w)
        y_step = max(1, roi_h // 10)
        x_step = max(1, roi_w // 12)
        for y0 in range(y_min, y_max + 1, y_step):
            for x0 in range(x_min, x_max + 1, x_step):
                y1, x1 = y0 + roi_h, x0 + roi_w
                score = (
                    integral[y1, x1]
                    - integral[y0, x1]
                    - integral[y1, x0]
                    + integral[y0, x0]
                ) / (roi_h * roi_w)
                if score > best_score:
                    best_score = score
                    best = (y0, x0, roi_h, roi_w)
        return best

    fig, axes = plt.subplots(2, 4, figsize=(7.15, 2.65))

    titles = [
        "Latest history",
        "Matched auxiliary input\nprediction",
        "Altered auxiliary input\nprediction",
        "Ground truth",
    ]
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=8.0, fontweight="bold", color=INK)
    for row_index, case in enumerate(cases):
        display_low, display_span = display_limits(case)
        roi_y, roi_x, roi_h, roi_w = select_shared_roi(case)
        images = [
            case["current"],
            case["matched"],
            case["switched"],
            case["target"],
        ]
        for column, image in enumerate(images):
            display_image = normalize(image, display_low, display_span)
            axes[row_index, column].imshow(
                display_image,
                cmap="gray",
                vmin=0,
                vmax=1,
                aspect="auto",
                interpolation="lanczos",
            )
            axes[row_index, column].axis("off")
            if column > 0:
                axes[row_index, column].add_patch(
                    Rectangle(
                        (roi_x, roi_y),
                        roi_w,
                        roi_h,
                        fill=False,
                        edgecolor=RED,
                        linewidth=1.25,
                        linestyle=(0, (3, 2)),
                    )
                )
                # The inset sits over non-retinal background and uses the exact
                # same crop coordinates in all three comparison panels.
                inset = axes[row_index, column].inset_axes(
                    [0.035, 0.045, 0.43, 0.40]
                )
                crop = image[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
                inset.imshow(
                    normalize(crop, display_low, display_span),
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    aspect="auto",
                    interpolation="nearest",
                )
                inset.set_xticks([])
                inset.set_yticks([])
                for spine in inset.spines.values():
                    spine.set_color(RED)
                    spine.set_linewidth(1.0)
                inset.text(
                    0.04,
                    0.92,
                    "ROI zoom",
                    transform=inset.transAxes,
                    ha="left",
                    va="top",
                    fontsize=5.4,
                    color="white",
                    fontweight="bold",
                    bbox={"facecolor": RED, "edgecolor": "none", "pad": 1.0},
                )

        outcome = (
            "matched input closer"
            if case["margin"] > 0
            else "altered input closer"
        )
        cohort = "TREX-DME" if case["cohort"] == "TREX DME" else "PRIME"
        axes[row_index, 0].text(
            -0.06,
            0.5,
            f"{cohort}\n{case['selection']}\n{outcome}",
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=7.3,
            color=INK,
        )
    fig.subplots_adjust(
        left=0.135,
        right=0.995,
        top=0.87,
        bottom=0.01,
        wspace=0.03,
        hspace=0.08,
    )
    save_figure(fig, "qualitative_context_switch")


def main() -> None:
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    rows = collect_visit_margins()
    selected = select_visits(rows)
    cases = load_selected_cases(selected)
    render_selected_cases(cases)
    print(f"Wrote manuscript figures to {OUT}")


if __name__ == "__main__":
    main()
