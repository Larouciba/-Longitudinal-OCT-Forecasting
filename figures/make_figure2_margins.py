#!/usr/bin/env python3
"""Figure 2: distribution of visit-level margins (pooled five-fold OOF)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
RUNS = ROOT / "results"   # frozen_unit_analysis*.json and margin .npz files
MARGIN_FILE = RUNS / "frozen_unit_margins.npz"

# Same muted palette as the user-edited method panel.
GREEN = "#6D7D59"
BLUE = "#7F658C"
RED = "#D49380"
GRAY = "#8D8D8D"
INK = "#20262C"
GRID = "#D9DDDA"


def context_panel(ax):
    specs = [
        ("Correct labels", "frozen_unit_analysis.json", GREEN),
        ("Row-randomized", "frozen_unit_analysis_shuf.json", GRAY),
        ("Other-patient", "frozen_unit_analysis_patient_shuf.json", BLUE),
    ]
    groups = []
    for label, filename, color in specs:
        with (RUNS / filename).open() as handle:
            result = json.load(handle)["results"]["canonical"]["visit_mean"]
        groups.append({
            "label": label,
            "color": color,
            "rates": np.array([
                result["fold_win_rates"][str(fold)] for fold in range(5)
            ]),
            "pooled": float(result["win_rate"]),
            "ci": np.array(result["sample_weighted_cluster_ci"]),
        })

    rows = np.arange(len(groups))[::-1]
    for row, group in zip(rows, groups):
        mean = group["rates"].mean()
        sd = group["rates"].std(ddof=1)
        ax.errorbar(
            mean,
            row,
            xerr=sd,
            fmt="none",
            ecolor=group["color"],
            capsize=4.0,
            capthick=1.7,
            elinewidth=1.8,
            zorder=3,
        )
        ax.plot(
            mean,
            row,
            marker="|",
            markersize=5.5,
            markeredgewidth=0.9,
            color=INK,
            zorder=4,
        )
        ax.text(
            mean, row + 0.28,
            f"{mean:.1f}% ± {sd:.1f}",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=INK,
        )

    ax.axvline(50, color=RED, linestyle="--", linewidth=1.0)
    ax.text(52.0, 2.47, "chance", color=RED, fontsize=7.2)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.52, 2.62)
    ax.set_yticks(rows, [group["label"] for group in groups])
    ax.set_xlabel("Visit win rate (%)", fontsize=8.6)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.tick_params(axis="y", labelsize=7.4, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "(b)",
        loc="left",
        fontsize=8.0,
        fontweight="bold",
        color=INK,
        pad=4,
    )


def load_visit_margins(path):
    data = np.load(path)
    groups = {}
    for index, margin in enumerate(data["canonical_margin"]):
        key = (
            str(data["patient_id"][index]),
            str(data["eye_id"][index]),
            int(data["week_target"][index]),
        )
        groups.setdefault(key, []).append(float(margin))
    return np.array([np.mean(groups[key]) for key in sorted(groups)])


def margin_panel(ax):
    margins = load_visit_margins(MARGIN_FILE)
    if len(margins) != 1306:
        raise ValueError("Expected 1,306 pooled out-of-fold visit margins")

    win_rate = 100 * np.mean(margins > 0)
    bins = np.linspace(-0.12, 0.16, 29)
    counts = np.histogram(margins, bins=bins)[0]
    centers = (bins[:-1] + bins[1:]) / 2
    colors = [RED if center < 0 else GREEN for center in centers]

    ax.bar(
        centers,
        counts,
        width=np.diff(bins) * 0.92,
        color=colors,
        edgecolor="white",
        linewidth=0.35,
        zorder=2,
    )
    ax.axvline(0, color=INK, linewidth=1.15, zorder=3)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, 330)
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.text(
        bins[-1] - 0.005,
        320,
        f"{win_rate:.1f}% > 0",
        ha="right",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color=GREEN,
    )
    ax.text(
        bins[-1] - 0.005,
        280,
        "matched auxiliary input closer",
        ha="right",
        va="top",
        fontsize=7.3,
        color=GREEN,
    )
    ax.text(
        0.02,
        0.05,
        "altered auxiliary\ninput closer",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        linespacing=0.95,
        color=RED,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Visit count", fontsize=8.0)
    ax.tick_params(axis="both", labelsize=7.3)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.01,
        1.015,
        r"Visit margin, $\bar{m}_i$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#58656E",
        clip_on=False,
        zorder=5,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(4.4, 1.75))
    margin_panel(ax)
    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.13, top=0.84)
    pdf = OUT / "context_margin_distribution.pdf"
    png = OUT / "context_margin_distribution.png"
    fig.savefig(pdf, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(pdf)


if __name__ == "__main__":
    main()
