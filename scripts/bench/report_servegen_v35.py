"""Paired 2x2 experiment. Interaction in percentage points of UniBoost."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import servegen_v35 as v

from src.serving.schedule.policy import neural_rank as rank

root = v.root
keys = list(v.old.keys)
arms = ["V28", "V29", "Paper", "Hybrid"]


def audit():
    models = v.models()
    assert v.with_delay(models["V28"]) == models["V29"]
    assert v.with_delay(models["Paper"]) == models["Hybrid"]
    assert v.load(root / "round2.json") == models["Paper"]
    train = {w["client"] for w in v.streams.inputs("teacher")}
    seen = set()
    actions, checks = [], []
    for split in ("round1", "round2", "fresh", *[f"test{i}" for i in v.windows]):
        training = split.startswith("round")
        external = split.startswith("test")
        folder = root / split
        data = v.load(folder / "inputs.json")
        assert len(data) == (27 if external else 9)
        assert len(list(folder.rglob("*.costs.json"))) == (
            315 if external else 42 if training else 105
        )
        if external:
            ids = {(w["client"], r["request_id"]) for w in data for r in w["rows"]}
            assert len(ids) == 432 and not ids & seen
            seen.update(ids)
        for w in data:
            assert (w["client"] in train) == training
            _, _, ref = v.old.read(w, "UB", root)
            for m in ["Explore"] if training else arms:
                expected = (
                    v.load(
                        root / ("teacher.json" if split == "round1" else "round1.json")
                    )
                    if training
                    else models[m]
                )
                assert expected == v.load(folder / m / (w["name"] + ".json"))
                paths, ev, digest = v.old.read(w, m, root)
                assert ref == digest
                checks.append(
                    {
                        "split": split,
                        "name": w["name"],
                        "method": m,
                        "events": len(ev),
                        "requests": len(paths),
                    }
                )
                if training:
                    # The trainer replays sampled log probabilities before every PPO update.
                    continue
                for e in ev:
                    r = e["role"]
                    cfg = rank.role_config({"model": expected}, r)
                    rank.verify(e, cfg, None)
                    if m != "V28" or r != "prefill":
                        continue
                    selected = {}
                    for arm in arms:
                        policy = dict(models[arm][r], budget=e["available"])
                        selected[arm] = rank.decision(
                            e["x"], e["free"], {"model": policy}, None
                        )["selected"]
                    a, b, c, d = [selected[arm] for arm in arms]
                    assert a == e["selected"]
                    actions.append(
                        dict(
                            split=split,
                            name=w["name"],
                            delay=b != a,
                            paper=c != a,
                            combined=d != c,
                            opposed=b != a and c != a and b != c,
                            undo=c != a and d == a,
                            **{k: json.dumps(x) for k, x in selected.items()},
                        )
                    )
    v.sim.write(root / "actions.csv", actions)
    v.sim.write(root / "audit.csv", checks)


def summarize(df, label):
    paired = {}
    index = ["split", "name", "client", "q", "rho"]
    for m in ["UB"] + arms:
        paired[m] = df[df.method == m].set_index(index)[keys].sort_index()
        assert paired[m].index.is_unique and paired[m].index.equals(paired["UB"].index)
    stats = []
    detail = []
    for a, b in [("UB", m) for m in arms] + [
        ("Paper", "Hybrid"),
        ("V29", "Hybrid"),
        ("V29", "Paper"),
        ("V28", "V29"),
        ("V28", "Paper"),
    ]:
        d = 100 * (paired[b] / paired[a] - 1)
        assert np.isfinite(d.to_numpy()).all()
        detail.append(d.assign(method=b, baseline=a).reset_index())
        for group in ("all", "split", "client", "q", "rho"):
            if label == "validation" and group != "all":
                continue
            for k, g in d.reset_index().assign(all="all").groupby(group):
                stats.append(
                    dict(
                        group=group,
                        key=k,
                        method=b,
                        baseline=a,
                        n=len(g),
                        **g[keys].mean().to_dict(),
                        risk=((g.p99 > 1) | (g.out_tps < -1)).sum(),
                        wins=(g.e2e < -1e-6).sum(),
                        losses=(g.e2e > 1e-6).sum(),
                        worst_p99=g.p99.max(),
                    )
                )
    inter = (
        100
        * ((paired["Hybrid"] - paired["Paper"]) - (paired["V29"] - paired["V28"]))
        / paired["UB"]
    )
    inter.to_csv(root / (label + "_interaction.csv"))
    pd.concat(detail).to_csv(root / (label + "_paired.csv"), index=False)
    result = pd.DataFrame(stats)
    result.to_csv(root / (label + "_summary.csv"), index=False)
    if label == "external":
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
        for ax, key, title in zip(
            axes.flat,
            keys + ["risk"],
            [
                "Mean E2E",
                "P99 E2E",
                "Output throughput",
                "TTFT",
                "TPOT",
                "Risk violations (count)",
            ],
            strict=True,
        ):
            g = result[(result.group == "client") & (result.baseline == "UB")].pivot(
                index="key", columns="method", values=key
            )
            g.index = ["Azure", "BurstGPT2", "BurstGPT3"]
            g[arms].plot.bar(
                ax=ax,
                rot=0,
                legend=False,
                color=["#718397", "#ce7633", "#197467", "#674da0"],
            )
            ax.set_title(title)
            ax.set_xlabel("")
            ax.axhline(0, color="grey", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(ncol=2, fontsize=8)
        fig.suptitle(
            "Frozen policies vs UniBoost (%)   |   2 windows, 3 loads, 3 queue counts per trace"
        )
        fig.savefig(root / "comparison.png", dpi=160)


if __name__ == "__main__":
    audit()

    def read(split):
        return pd.read_csv(root / (split + "_cells.csv")).assign(split=split)

    summarize(read("fresh"), "validation")
    summarize(pd.concat([read(f"test{i}") for i in v.windows]), "external")
    print("AUDITED")
