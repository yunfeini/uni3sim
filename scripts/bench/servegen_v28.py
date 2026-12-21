"""Single-decision interventions on conflicting factorial ServeGen teachers."""

import numpy as np
import servegen_v27 as prev
import train_servegen_v26 as old

root = prev.ROOT.with_name("servegen_v28")
keys = ("e2e_pct", "p99_pct", "out_tps_pct")
roles = prev.ROLES


def gain(row):
    return np.array([-row[keys[0]], -row[keys[1]], row[keys[2]]])


def teachers():
    a, data = prev.grid()
    cells = {}
    for m in prev.MENU:
        for group in prev.sim.episodes(a, data, m, False):
            row = group[0]
            cells.setdefault((row["client"], row["window"]), {})[m] = group
    return cells


def contrasts(cells):
    for (c, w), cell in cells.items():
        for k, r in enumerate(roles):
            for peer in "AS":
                a, s = [m for m in prev.MENU if m[1 - k] == peer]
                diff = gain(cell[s][0]) - gain(cell[a][0])
                if abs(diff).max() > 1e-6:
                    yield c, w, r, s, diff, cell[s]


def probes():
    a, data = prev.grid(10)
    cells = teachers()
    jobs = []
    meta = {}
    labels = []
    for c, w, r, s, diff, main in contrasts(cells):
        conflict = diff.min() < -1e-5 and diff.max() > 1e-5
        labels.append(
            dict(
                client=c,
                window=w,
                role=r,
                arm=s,
                conflict=conflict,
                **dict(zip(keys, diff, strict=True)),
            )
        )
        if w != 2 or not conflict:
            continue
        events = [e for e in main[-1] if e["role"] == r]
        ids = [i for i, e in enumerate(events) if e["selected"] != old.reference(e)]
        for i in sorted(set(ids[:1] + ids[-1:])):
            m = f"probe28_{c}_{s}_{r}_{i}"
            model = prev.teacher(s)
            model[r].update(control_window=2, control_ordinal=i, teacher_probe=True)
            prev.pin(a.root / m / "actor.json", model)
            jobs.append((c, data[c], m))
            meta[m] = (c, r, i, s, main)
    prev.write(root / "labels.csv", labels)
    print("branches", len(jobs), flush=True)
    prev.sim.old.launch(a, jobs, prev.sim.stream, min_updates=2)
    rows = []
    for m, (c, r, i, s, main) in meta.items():
        trial = list(prev.sim.episodes(a, {c: data[c]}, m, False))
        for j in (0, 1):
            if trial[j][1:] != cells[c, j][s][1:]:
                raise ValueError("history mismatch")
        idx, _, _ = old.intervention(main, trial[2], r, i)
        delta = gain(main[0]) - gain(trial[2][0])
        rows.append(
            dict(
                client=c,
                role=r,
                arm=s,
                event=idx,
                **dict(zip(keys, delta, strict=True)),
            )
        )
    prev.pin(root / "branches.json", rows)


if __name__ == "__main__":
    probes()
