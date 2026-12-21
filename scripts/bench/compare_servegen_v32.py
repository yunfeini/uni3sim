"""Paired readout of discrete policies and post-hoc safety controls."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from servegen_v32 import root


def compare():
    records = pd.concat(
        [pd.read_csv(root / f"{name}.csv") for name in ("ablation", "guard")]
    )
    metrics = ["e2e_pct", "p99_pct", "ttft_pct", "tpot_pct", "out_tps_pct"]
    assert len(records) == 90 and not records.duplicated(["name", "method"]).any()
    assert records.groupby(["split", "name"]).size().eq(5).all()
    records["risk"] = (records.p99_pct > 1) | (records.out_tps_pct < -1)
    result = records.groupby(["split", "method"])[metrics].mean()
    result["risk"] = records.groupby(["split", "method"]).risk.sum()
    result.to_csv(root / "comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, key, title in zip(
        axes,
        metrics[:2] + metrics[-1:],
        ["Mean E2E", "P99 E2E", "Output tokens/s"],
        strict=True,
    ):
        result[key].unstack(0).loc[["V30", "P32", "D32", "V32", "Guard"]].plot.bar(
            ax=ax, legend=False, rot=0, color=["#007d80", "#d97b40"]
        )
        ax.set_title(title + " vs UniBoost (%)")
        ax.set_xlabel("")
        ax.axhline(0, color="gray", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.subplots_adjust(bottom=0.17, top=0.81, wspace=0.3)
    fig.suptitle(
        "ServeGen   /   9 paired streams per split   /   Guard is a post-hoc ablation"
    )
    fig.savefig(root / "comparison.png", dpi=150)


if __name__ == "__main__":
    compare()
