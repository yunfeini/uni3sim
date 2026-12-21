"""Audit ServeGen-only replication, report paired effects and reversals."""

import csv
import json
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from servegen_v30 import grid, root, write


def read(file):
    with (root / file).open() as f:
        return list(csv.DictReader(f))


def audit():
    used = set()
    clients = set()
    for split, n, methods in (("teacher", 27, 5), ("ppo", 9, 2), ("validation", 9, 5)):
        inputs = json.loads((root / split / "inputs.json").read_text())
        assert len(inputs) == n
        records = read(split + "_cells.csv")
        assert len(records) == n * methods
        if split == "teacher":
            assert {(w["q"], w["k"], w["rho"]) for w in inputs} == set(
                product(grid.QUEUES, grid.LIMITS, grid.LOADS.values())
            )
        if split == "validation":
            assert not clients.intersection(w["client"] for w in inputs)
        for w in inputs:
            clients.add(w["client"])
            assert w["seed"] not in used and w["seed"] + 500 not in used
            used.update([w["seed"], w["seed"] + 500])
            rows = w["rows"]
            assert len(rows) == 24 * w["q"]
            actual = sum(r["output_tokens"] for r in rows) / rows[-1]["arrival_s"]
            assert np.isclose(actual, 750 * w["rho"] * w["q"] * w["k"] / 4, rtol=0.0001)
            for lane in range(w["q"]):
                ds = w["name"] + f"_l{lane}"
                logs = list(
                    (root / split / f"k{w['k']}" / "pd_disagg" / ds / "logs").glob(
                        "*.log"
                    )
                )
                assert len(logs) == methods
                for file in logs:
                    with file.open() as f:
                        assert f"--max-requests {w['k']} " in f.readline()
    assert all(float(r["delta"]) > 0 for r in read("updates.csv"))
    assert (root / "bc.json").read_bytes() != (root / "final.json").read_bytes()


def report():
    audit()
    rows = read("validation_cells.csv")
    metrics = ["e2e", "p99", "ttft", "tpot", "out_tps"]
    summary = []
    for baseline in ["UB", "V27", "V29", "BC"]:
        refs = {r["name"]: r for r in rows if r["method"] == baseline}
        for m in ["UB", "V27", "V29", "BC", "V30"]:
            data = [r for r in rows if r["method"] == m]
            assert len(data) == len(refs) == 9
            pct = np.array(
                [
                    [
                        100 * (float(r[k]) / float(refs[r["name"]][k]) - 1)
                        for k in metrics
                    ]
                    for r in data
                ]
            )
            summary.append(
                dict(
                    method=m,
                    baseline=baseline,
                    **dict(zip(metrics, pct.mean(0), strict=True)),
                    risk=int(((pct[:, 1] > 1) | (pct[:, -1] < -1)).sum()),
                    changed=int((np.abs(pct).max(1) > 1e-6).sum()),
                )
            )
    write(root / "summary.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, field, title in zip(
        axes, ["e2e_pct", "p99_pct"], ["Mean E2E", "P99 E2E"], strict=True
    ):
        for m in ["V27", "V29", "BC", "V30"]:
            data = [r for r in rows if r["method"] == m]
            ax.plot(
                range(9), [float(r[field]) for r in data], marker="o", label=m, lw=1.6
            )
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xticks(
            range(9), [f"Q{r['q']}K{r['k']}\n{r['rho']}x" for r in data], fontsize=8
        )
        ax.set_title(title + "  /  change vs UniBoost (%)")
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    fig.suptitle(
        "ServeGen  /  6 held-out clients  /  9 paired streams  /  lower is better"
    )
    fig.subplots_adjust(bottom=0.2, top=0.82)
    fig.savefig(root / "validation.png", dpi=150)


if __name__ == "__main__":
    report()
