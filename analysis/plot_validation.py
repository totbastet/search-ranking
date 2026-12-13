"""Reproduce the day-by-day comparison in the README from saved scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"


def main():
    first = pd.read_csv(RESULTS / "metrics.csv").sort_values("days")
    second = pd.read_csv(RESULTS / "comparison.csv").sort_values("day")
    text = pd.read_csv(RESULTS / "colab_v2_metrics.csv").sort_values("day")
    final = pd.read_csv(RESULTS / "colab_v3_metrics.csv").sort_values("day")
    scores = {
        "pCTR": first.loc[first.experiment == "pctr", "ndcg10"],
        "LambdaRank 50/50": first.loc[first.experiment == "selected", "ndcg10"],
        "LightGBM": second.loc[(second.model == "wide") & (second.trees == 80), "ndcg10"],
        "Hybrid": text.loc[(text.model == "hybrid") & (text["view"] == "full"), "ndcg"],
        "Hybrid + DeepSets": final.loc[
            (final.method == "sets") & (final["view"] == "full"), "ndcg"
        ],
    }
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    rows = np.arange(3)
    colors = ["#8898a6", "#5071a0", "#b16a32", "#459c95", "#004e46"]
    for index, (label, values) in enumerate(scores.items()):
        bars = ax.barh(
            rows + (index - 2) * 0.17, values, height=0.14, color=colors[index], label=label
        )
        labels = [f"{value:.4f}".replace(".", ",") for value in values]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
    ax.set_yticks(rows, ["День 2", "День 3", "День 4"])
    ax.set_xlim(0, 0.40)
    ax.set_xlabel("NDCG@10 на полных выдачах")
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e7eb")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=5, fontsize=9, frameon=False)
    fig.savefig(ROOT / "assets" / "validation.png", dpi=150, metadata={"Software": None})


if __name__ == "__main__":
    main()
