"""Evaluate the four native scheduling baselines against the frozen ServeGen V10."""

import json
from pathlib import Path

import eval_servegen_v9 as ev
import external_servegen_v10 as ext
import train_servegen_v10 as train

BASELINES = ("fcfs", "sjf", "srpt", "uniboost")
ABLATIONS = {"split_ppo": "base", "phase": "phase"}


def base_config(a, scenario, method):
    if method == "phase":
        cfg = train.prev.heads.gate(a.source, scenario, True)
        cfg["phase_gate"]["mode"] = "phase"
        return cfg
    if method == "split_ppo":
        return train.prev.config(a.v8, a.source, a.v6, scenario, method)
    raise ValueError("unknown ablation")


def changed(a, start, method):
    """Verify V10 and check the ablated actor at every visited conflict."""
    groups = ev.ev.lanes(a.root / f"external_{start}", ["joint"])
    models = {
        s: ev.gates(train.config(a, s, "joint"), s)
        for s in ext.phase.rr.grid.DEFAULT_SCENARIOS
    }
    contexts = ext.contexts(start)
    reference = {s: ev.gates(base_config(a, s, method), s) for s in models}
    if set(groups) != {(*key[:4], "joint") for key in contexts}:
        raise ValueError("missing V10 trajectory")
    need = []
    for key in contexts:
        records = groups[(*key[:4], "joint")]
        ev.replay(models[key[1]], records, own=True)
        switches = []
        for _, rec in records.values():
            raw = json.loads(Path(rec["result_json"]).read_text())
            for pool in ext.phase.rr.grid.policy_stats_by_pool(raw).values():
                gate = pool["phase_gate"]
                policy = reference[key[1]][gate["role"]]
                for step in gate["trajectory"]:
                    pick = policy.policy(step["x"])[0]
                    if pick != (1 if method == "phase" else step["base_action"]):
                        raise ValueError("unexpected reference decision")
                    switches.append(pick != step["action"])
        if any(switches):
            need.append(key)
    return need


def run(a, start, *, ablation=None):
    blocks = ext.external(a, start)
    grid = ext.phase.rr.grid
    folder = a.root / "baselines"
    specs = {m: grid._policy_spec(m, {}) for m in BASELINES}
    ext.cal.pin(
        folder / f"protocol_{start}.json",
        {
            "external": ext.sg.sha(a.root / f"external_{start}.json"),
            "policies": {m: grid.ARCHETYPES[m] for m in BASELINES},
        },
    )

    def provider(ds, level, offset):
        return blocks[ds], 1.0, None, grid.LOAD_SCALES[ds][level]

    contexts = changed(a, start, ablation) if ablation else ext.contexts(start)
    ext.phase.run_stage(
        folder,
        f"{ABLATIONS[ablation]}_{start}" if ablation else f"external_{start}",
        dict.fromkeys((ablation,) if ablation else BASELINES),
        a.workers,
        contexts=contexts,
        configure=lambda name, param, prior, ds, rows, offset, scenario: (
            base_config(a, scenario, name) if name in ABLATIONS else specs[name]
        ),
        data_provider=provider,
    )
    train.lock(a)


if __name__ == "__main__":
    args = train.options()
    for window in train.STARTS:
        run(args, window)
        for model in ABLATIONS:
            run(args, window, ablation=model)
