"""Paired validation and checkpoint integrity checks."""

import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import servegen_v31 as run

root = run.root
methods = ("UB", "V30", "BC", "V31")
keys = run.old.keys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(root=root, methods=methods, branches=61):
    assert len(read(root / "branches.csv")) == branches
    changes = read(root / "updates.csv")
    assert len(changes) == 4 and all(float(r["delta"]) > 0 for r in changes)
    assert (root / "round2.json").read_bytes() == (root / "final.json").read_bytes()
    train = {w["client"] for w in run.inputs("teacher")}
    seen = set()
    for split in ("round1", "round2", "fresh", "validation"):
        records = json.loads((root / split / "inputs.json").read_text())
        assert len(records) == 9
        assert {(w["q"], w["k"]) for w in records} == {
            (q, k) for q in (1, 2, 4) for k in (2, 4, 8)
        }
        training = split.startswith("round")
        for w in records:
            assert (w["client"] in train) == training
            assert w["seed"] not in seen
            seen.add(w["seed"])
            rows = w["rows"]
            assert len(rows) == 24 * w["q"]
            assert np.isclose(
                sum(r["output_tokens"] for r in rows) / rows[-1]["arrival_s"],
                750 * w["q"] * w["k"] * w["rho"] / 4,
                rtol=0.0001,
            )
            for m in ("Explore",) if training else methods[1:]:
                path = root / split / m / (w["name"] + ".json")
                if split == "validation" and m == "V30":
                    assert (
                        path.read_bytes()
                        == (run.sim.root / split / m / path.name).read_bytes()
                    )
        assert len(list((root / split).rglob("*.costs.json"))) == (
            42 if training else 84
        )
    base = read(run.sim.root / "validation_cells.csv")
    for r in read(root / "validation_cells.csv"):
        if r["method"] in ("UB", "V30"):
            match = next(
                x for x in base if (x["method"], x["name"]) == (r["method"], r["name"])
            )
            for k in keys:
                assert abs(float(match[k]) - float(r[k])) < 1e-9


def report(root=root, methods=methods, branches=61):
    verify(root, methods, branches)
    records = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for j, split in enumerate(("validation", "fresh")):
        rows = read(root / (split + "_cells.csv"))
        assert len(rows) == 36
        for b in ("UB", "V30", "BC"):
            ref = {r["name"]: r for r in rows if r["method"] == b}
            for m in methods:
                local = [r for r in rows if r["method"] == m]
                assert len(local) == len(ref) == 9
                gains = np.array(
                    [
                        [
                            100 * (float(r[k]) / float(ref[r["name"]][k]) - 1)
                            for k in keys
                        ]
                        for r in local
                    ]
                )
                records.append(
                    dict(
                        split=split,
                        method=m,
                        baseline=b,
                        **dict(zip(keys, gains.mean(0), strict=True)),
                        risk=int(((gains[:, 1] > 1) | (gains[:, 2] < -1)).sum()),
                        changed=int((np.abs(gains).max(axis=1) > 1e-6).sum()),
                    )
                )
                if b == "UB" and m != b:
                    for i, k in enumerate(("Mean", "P99")):
                        ax = axes[j, i]
                        ax.plot(range(9), gains[:, i], marker="o", label=m, lw=1.6)
                        ax.set_xticks(
                            range(9),
                            [f"Q{r['q']}K{r['k']}\n{r['rho']}x" for r in local],
                            fontsize=8,
                        )
                        ax.set_title(f"{split}   /   {k} E2E vs UniBoost (%)")
                        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat:
        ax.axhline(0, color="#999999", lw=0.8)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.13, hspace=0.45)
    fig.savefig(root / "validation.png", dpi=140)
    run.sim.write(root / "summary.csv", records)


if __name__ == "__main__":
    report()


def dispatch(root=root, version="V31"):
    rows = []
    for split in ("validation", "fresh"):
        for baseline in ("V30", "BC"):
            for role in ("prefill", "decode"):
                count = changed = 0
                files = list(
                    (root / split).glob(f"k*/pd_disagg/*/results/*_{version}.json")
                )
                assert len(files) == 21
                for file in files:

                    def events(path, role=role):
                        data = json.loads(path.read_bytes())
                        traj = data["scheduler_runtime"][role + "-0"][
                            "scheduling_policy"
                        ]["phase_gate"]["trajectory"]
                        return [
                            [e["candidates"][i] for i in e["selected"]] for e in traj
                        ]

                    current = events(file)
                    count += len(current)
                    changed += current != events(
                        file.with_name(
                            file.name.replace(f"_{version}.json", f"_{baseline}.json")
                        )
                    )
                rows.append(
                    {
                        "split": split,
                        "baseline": baseline,
                        "role": role,
                        "events": count,
                        "lanes_changed": changed,
                    }
                )
    run.sim.write(root / "dispatch.csv", rows)


if __name__ == "__main__":
    dispatch()
