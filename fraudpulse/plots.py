"""Rebuild report graphics from the compact experiment exports."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import read


def main():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c3d2cb",
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "font.size": 10,
            "text.color": "#143a39",
            "axes.labelcolor": "#143a39",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.axisbelow": True,
        }
    )
    colors = ["#067769", "#e16f3b", "#8796a2"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for (name, row), c in zip(read("reports/curves.json").items(), colors):
        ax[0].plot(row["recall"], row["precision"], color=c, label=name, lw=2)
        if "obs" in row:
            ax[1].plot(row["pred"], row["obs"], color=c, label=name, marker="o", ms=4)
    ax[1].plot([0, 1], [0, 1], "--", color=colors[2])
    ax[0].set(title="Payment ranking", xlabel="Recall", ylabel="Precision")
    ax[1].set(
        title="Reliability · 12 equal-width bins",
        xlabel="Mean score",
        ylabel="Observed fraud rate",
    )
    for a in ax:
        a.legend(frameon=False)
        a.set(xlim=(0, 1), ylim=(0, 1.02))
    fig.savefig("reports/performance.png", dpi=150)
    plt.close(fig)
    df = pd.read_csv("reports/daily.csv")
    fig, ax = plt.subplots(
        2, 1, figsize=(11, 5), height_ratios=[1, 2], sharex=True, layout="constrained"
    )
    ax[0].plot(df.day, df.events, color=colors[0])
    ax[1].plot(df.day, df.rate * 100, color=colors[0], lw=1.5)
    ax[0].set(
        title="Synthetic payment history · April – September 2018", ylabel="Payments"
    )
    for a in ax:
        for lo, hi, c in [(15, 106, 0), (114, 134, 2), (142, 155, 2), (163, 183, 1)]:
            a.axvspan(lo, hi, color=colors[c], alpha=0.10)
    ax[1].set(xlim=(1, 183), ylabel="Fraud (%)", xlabel="Day from 1 April")
    for n, x in zip(
        ["Train", "Validation", "Calibration", "Test"], [60, 124, 148, 173]
    ):
        ax[1].text(
            x, 0.04, n, ha="center", transform=ax[1].get_xaxis_transform(), size=9
        )
    fig.savefig("reports/timeline.png", dpi=150)
    plt.close(fig)
    imp = read("reports/importance.json")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for i, (name, vals) in enumerate(imp.items()):
        s = pd.Series(vals).nlargest(8).sort_values()
        ax[i].barh(s.index, s.values, color=colors[i], height=0.62)
        ax[i].set_title(
            ["Mean |SHAP| · 6,000 observations", "AP drop after permutation"][i]
        )
        ax[i].set_xticks(np.arange(0, 0.61, 0.1))
    fig.savefig("reports/explanation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
