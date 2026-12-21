"""Frozen V20 on warmed, identical BurstGPT/Azure streams, without external fitting."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from statistics import mean
from types import SimpleNamespace

import report_compare_servegen_v16 as ref
import train_servegen_v20 as learn

exp, root = learn.exp, learn.root


def measure(entry, profile, model, folder=root, name="V20", handoff=None, *, offset=ref.warm.OFFSET):
    (ds, level, _), prefix, block, job = entry
    args, cell, trace = job
    _, raw, original = ref.checked(*job)
    args = deepcopy(args)
    args.timeout_s = 3600
    args.out_dir = str(folder / "external")
    _, _, spec = learn.table.run.old.study.stream(
        SimpleNamespace(source=exp.cal.ROOT), 0, {"rows": []}, "US"
    )
    spec.pop("audit_pd_paths")
    spec["phase_gate"].update(
        audit_forecasts=False,
        decode_event={"model": model, "profile": profile, "limit": 3},
    )
    if handoff is not None:
        spec["phase_gate"]["decode_event"]["handoff"] = handoff
    native = args, dict(cell, spec=spec, policy=name), trace
    ref.rr.run_lane(*native)
    _, trial, pools = ref.checked(*native)
    if (
        trial["arrival_process"]["request_stream_sha256"]
        != raw["arrival_process"]["request_stream_sha256"]
    ):
        raise ValueError("external trace drift")
    if any(p["preemptions"] for p in (*original.values(), *pools.values())):
        raise ValueError("unexpected preemption")
    for key, p in pools.items():
        ub = original[key]
        if p["windows_finalized"] < len(prefix) or any(
            a[k] != b[k]
            for a, b in zip(
                p["window_records"][: len(prefix)],
                ub["window_records"][: len(prefix)],
                strict=True,
            )
            for k in ("window", "gamma", "gamma_samples", "samples")
        ):
            raise ValueError("warm gamma mismatch")
    gate = pools["decode-0"]["phase_gate"]
    cfg = spec["phase_gate"]["decode_event"]
    dual = model.get("kind") == "dual_rank"
    if dual or model.get("kind") == "neural_rank":
        from src.serving.schedule.policy import neural_rank

        events = []
        for role in (("prefill", "decode") if dual else ("decode",)):
            local = neural_rank.role_config(cfg, role)
            current = pools[role + "-0"]["phase_gate"]
            trajectory = current["trajectory"]
            if current["events"] != len(trajectory) or sum(
                neural_rank.verify(e, local, None) for e in trajectory
            ) != current["reorders"]:
                raise ValueError("neural external replay mismatch")
            events.extend(trajectory)
        hist = {e["window"] for e in events}
    else:
        hist = learn.table.events(gate, cfg)
    if any(j < len(prefix) for j in hist):
        raise ValueError("overlapping warm requests")

    def metrics(res):
        s = res["scheduler_runtime"]["prefill-0"]["period_summary"]["test"]
        if s["n"] != len(block):
            raise ValueError("invalid sample count")
        scale = mean(r["input_tokens"] + r["output_tokens"] for r in block) / 250
        return dict(
            s,
            reward=-(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000,
        )

    ub, s = metrics(raw), metrics(trial)
    reordered = gate["reorders"] or (
        (dual or model.get("kind") == "neural_rank")
        and any(e["selected"] != list(range(e["free"])) for e in events)
    )
    if not reordered and any(
        abs(s[k] - ub[k]) > 1e-8 for k in learn.table.audit.METRICS
    ):
        raise ValueError("no-op external mismatch")
    row = ref.observation(
        "Warm",
        ref.PD,
        ds,
        offset,
        1,
        level,
        ref.rr.grid.LOAD_SCALES[ds][level],
        name,
        s["n"],
        s,
        0,
    )
    print(ds, level, gate["events"], gate["reorders"], flush=True)
    return dict(
        row,
        events=gate["events"],
        swaps=gate["reorders"],
        **(dict(p_events=pools["prefill-0"]["phase_gate"]["events"],
                p_swaps=pools["prefill-0"]["phase_gate"]["reorders"]) if dual else {}),
        gain=s["reward"] - ub["reward"],
        safe=s["p99"] <= 1.01 * ub["p99"] and s["out_tps"] >= 0.99 * ub["out_tps"],
        **{k + "_pct": 100 * (s[k] / ub[k] - 1) for k in learn.table.audit.METRICS},
    )


def run(a, study=learn, name="V20", handoff=None):
    model = study.load()
    folder = study.root
    profile = ref.study.external_spec(a)["phase_gate"]["subset_actor"]["wait"][
        "profile"
    ]
    exp.cal.pin(
        folder / "external_lock.json",
        {
            "model": exp.sg.sha(folder / "actor.json"),
            "profile": exp.sg.sha(ref.root / "external_profile.json"),
            "prior": exp.sg.sha(a.source / "prior.json"),
        },
    )
    jobs = [e for e in ref.warm.jobs(a) if e[0][2] == "uniboost"]
    if len(jobs) != 6:
        raise ValueError("incomplete test grid")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks = [
            pool.submit(measure, e, profile, model, folder, name, handoff) for e in jobs
        ]
        results = [f.result() for f in tasks]
    exp.cal.write(folder / "external.csv", results)


if __name__ == "__main__":
    run(ref.train.options())
