"""Check on-policy and frozen actions and compute equal-weight paired changes."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import train_servegen_v33 as t

from src.serving.schedule.policy import neural_rank as rank

root = t.root.with_name("servegen_v34")
metrics = ["e2e", "p99", "ttft", "tpot", "out_tps"]
methods = ["UB", "V30", "V33", "BC", "V34", "Gate"]


def audit():
    training = {w["client"] for w in t.run.prior.prev.inputs("teacher")}
    seen = set()
    rows = []
    assert len(list((root / "teacher").rglob("*.costs.json"))) == 672
    assert (root / "round2.json").read_bytes() == (root / "final.json").read_bytes()
    frozen = {m: t.restore(name, root) for m, name in (("V34", "final"), ("BC", "bc"), ("Gate", "final"))}
    for split in ("round1", "round2", "new1", "new2"):
        train = split.startswith("round")
        folder = root / split if train else root / split / "fresh"
        data = json.loads((folder / "inputs.json").read_text())
        assert len(data) == 9 and len({(w["q"], w["k"]) for w in data}) == 9
        assert len(list(folder.rglob("*.costs.json"))) == (42 if train else 126)
        for w in data:
            assert (w["client"] in training) == train
            assert w["seed"] not in seen
            seen.add(w["seed"])
            stream = w["rows"]
            assert np.isclose(
                sum(r["output_tokens"] for r in stream) / stream[-1]["arrival_s"],
                750 * w["q"] * w["k"] * w["rho"] / 4,
                rtol=0.0001,
            )
            for m in ("Explore",) if train else frozen:
                model = json.loads((folder / m / (w["name"] + ".json")).read_text())
                if not train:
                    expected = t.export(frozen[m], w)
                    if m == "Gate":
                        expected["prefill"]["admission34"] = True
                    assert model == expected
                for lane in range(w["q"]):
                    ds = w["name"] + f"_l{lane}"
                    file = (
                        folder
                        / f"k{w['k']}"
                        / "pd_disagg"
                        / ds
                        / "results"
                        / f"{ds}_s1_{m}.json"
                    )
                    pools = t.sim.rr.grid.policy_stats_by_pool(
                        json.loads(file.read_bytes())
                    )
                    for r in t.sim.roles:
                        cfg = {"model": model}
                        if train:
                            cfg["sample_seed"] = w["seed"] * 10 + lane
                        cfg = rank.role_config(cfg, r)
                        rng = rank.generator(cfg)
                        for e in pools[r + "-0"]["phase_gate"]["trajectory"]:
                            rank.verify(e, cfg, rng)
                            menu = t.run.menu(e, r)
                            skipped = set(menu["native"]) - set(e["selected"])
                            assert all(
                                e["x"][i][27] < 1
                                and e["x"][i][3] < t.run.guard(r)["age_limit"]
                                for i in skipped
                            )
                            rows.append(
                                {
                                    "split": split,
                                    "role": r,
                                    "ds": ds,
                                    "method": m,
                                    "options": len(menu),
                                    "throttled": bool(e.get("admission34")),
                                    "choice": list(menu)[e["set_index"]],
                                }
                            )
    t.sim.write(root / "choices.csv", rows)


def report():
    audit()
    frames = []
    for split in ("new1", "new2"):
        df = pd.read_csv(root / split / "fresh_cells.csv")
        assert len(df) == 54 and set(df.method) == set(methods)
        frames.append(df.assign(split=split))
    df = pd.concat(frames)
    table = []
    for split in ("new1", "new2", "all"):
        d = df if split == "all" else df[df.split == split]
        for b in methods[:-1]:
            base = d[d.method == b].set_index(["split", "name"])[metrics]
            for m in methods:
                delta = 100 * (
                    d[d.method == m].set_index(["split", "name"])[metrics] / base - 1
                )
                assert np.isfinite(delta).all().all()
                table.append(
                    dict(
                        split=split,
                        baseline=b,
                        method=m,
                        **delta.mean().to_dict(),
                        risk=int(((delta.p99 > 1) | (delta.out_tps < -1)).sum()),
                        max_p99=delta.p99.max(),
                        changed=int((delta.abs().max(axis=1) > 1e-6).sum()),
                    )
                )
    result = pd.DataFrame(table)
    result.to_csv(root / "summary.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, key, title in zip(
        axes,
        ["e2e", "p99", "out_tps"],
        ["Mean E2E", "P99 E2E", "Output rate"],
        strict=True,
    ):
        subset = result[(result.baseline == "UB") & (result.split != "all")]
        subset.pivot(index="method", columns="split", values=key).loc[
            methods[1:]
        ].plot.bar(ax=ax, rot=0, color=["#126563", "#d47b49"], legend=False)
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_title(title + " vs UniBoost (%)")
        ax.set_xlabel("")
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.suptitle(
        "V34   /   ServeGen   /   9 paired streams per seed   /   Gate = V34 with admission control"
    )
    fig.subplots_adjust(bottom=0.18, top=0.8, wspace=0.3)
    fig.savefig(root / "validation.png", dpi=145)


if __name__ == "__main__":
    report()
