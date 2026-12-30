"""Supplementary EDA figures: numeric distributions and category frequencies."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]
COLORS = {
    "ink": "#264653",
    "positive": "#2A9D8F",
    "negative": "#8D99AE",
    "accent": "#E9C46A",
    "warm": "#E76F51",
    "grid": "#D9E2EC",
    "light": "#F7F9FC",
}


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "axes.titlesize": 11.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURE_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    """Histograms of log1p-transformed non-negative numeric features."""
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 7.2))
    for ax, feature in zip(axes.flat, NUMERIC_FEATURES):
        series = df[feature].astype(float)
        display = np.log1p(series.to_numpy())
        ax.hist(display, bins=32, color=COLORS["positive"], edgecolor="white", linewidth=0.4)
        zero_share = float((series == 0).mean())
        median = float(series.median())
        ax.axvline(np.log1p(median), color=COLORS["warm"], linestyle="--", linewidth=1.0)
        ax.set_title(feature, fontsize=10.0)
        ax.set_xlabel("log1p(值)")
        ax.set_ylabel("会话数")
        ax.text(
            0.97,
            0.95,
            f"零值 {zero_share:.1%}\n原始中位数 {median:,.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            color=COLORS["ink"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor=COLORS["light"], edgecolor=COLORS["grid"]),
        )
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("数值特征分布（log1p 变换展示；虚线为原始中位数变换后的位置）", fontsize=14, y=1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "fig7_numeric_distributions_log1p.png")


def plot_categorical_frequencies(df: pd.DataFrame) -> None:
    """Frequency bars for all seven categorical features."""
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 11.0))
    for ax, feature in zip(axes.flat, CATEGORICAL_FEATURES):
        counts = df[feature].value_counts()
        labels = [str(level) for level in counts.index]
        bars = ax.bar(range(len(counts)), counts.to_numpy(), color=COLORS["negative"], width=0.68)
        ax.set_title(f"{feature}（{len(counts)} 个水平）", fontsize=10.5)
        ax.set_ylabel("会话数")
        ax.set_xticks(range(len(counts)), labels, rotation=90 if len(counts) > 5 else 25)
        ax.set_xlabel("")
        max_count = int(counts.max())
        for bar, count in zip(bars, counts.to_numpy()):
            if count >= max_count * 0.02:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_count * 0.012,
                    f"{int(count):,}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=COLORS["ink"],
                )
        ax.set_ylim(0, max_count * 1.16)
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(CATEGORICAL_FEATURES):]:
        ax.axis("off")
    fig.suptitle("类别特征频数分布（原始样本，n=12,330）", fontsize=14, y=1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "fig8_categorical_frequencies.png")


def main() -> None:
    configure_plotting()
    df = pd.read_csv(RAW_PATH)
    plot_numeric_distributions(df)
    plot_categorical_frequencies(df)
    print("Supplementary EDA figures saved to", FIGURE_DIR)


if __name__ == "__main__":
    main()
