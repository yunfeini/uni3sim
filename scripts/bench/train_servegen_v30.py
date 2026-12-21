"""Distill factorial teachers into resource-conditioned V27 residuals, then on-policy PPO."""

import json

import numpy as np
import servegen_v30 as sim
import torch
import train_servegen_v27 as base
from torch import nn

root = sim.root
DT = base.prev.DT
actors = sim.roles
keys = ("e2e", "p99", "out_tps", "ttft", "tpot")


def context(w):
    prof = w["profile"]
    return np.r_[
        np.log2(w["q"]) - 1,
        np.log2(w["k"]) - 2,
        np.log2(w["rho"] / 1.6),
        np.asarray(prof["prefill"]["log_q"]) / 4 - 1,
        np.asarray(prof["decode"]["log_q"]) / 4 - 1,
    ]


class Adapter(nn.Module):
    def __init__(self, r, initial):
        super().__init__()
        self.role = r
        self.budget = initial.get("budget")
        self.residual = torch.tensor(initial["residual"], dtype=DT)
        self.register_buffer("prior", torch.tensor(initial["context_rank"], dtype=DT))
        self.net = nn.Sequential(
            nn.Linear(15, 12), nn.Tanh(), nn.Linear(12, 48, bias=False)
        ).double()
        nn.init.zeros_(self.net[-1].weight)

    def weights(self, z):
        return self.prior + 0.35 * torch.tanh(self.net(torch.as_tensor(z, dtype=DT)))

    def score(self, x):
        f = sim.study.rank.features(x.numpy(), self.role)
        return torch.from_numpy(f) @ self.weights(self.z), x.new_zeros(())

    def export(self, z):
        return dict(
            sim.study.head(self.role, False),
            context_rank=self.weights(z).detach().tolist(),
            residual=self.residual.tolist(),
        )


def load(version):
    return json.loads(
        (root.with_name("servegen_v" + str(version)) / "final.json").read_text()
    )


def export(model, w):
    return dict(kind="dual_rank", **{r: model[r].export(context(w)) for r in actors})


def checkpoint(model, name, root=root):
    sim.pin(
        root / (name + ".json"),
        {
            r: {k: v.tolist() for k, v in actor.state_dict().items()}
            for r, actor in model.items()
        },
    )


def read(w, m, root=root):
    paths = []
    events = []
    streams = []
    for lane in range(w["q"]):
        rows = w["rows"][lane :: w["q"]]
        ds = w["name"] + f"_l{lane}"
        file = (
            root
            / w["split"]
            / f"k{w['k']}"
            / "pd_disagg"
            / ds
            / "results"
            / f"{ds}_s1_{m}.json"
        )
        raw = json.loads(file.read_bytes())
        pools = sim.rr.grid.policy_stats_by_pool(raw)
        streams.append(raw["arrival_process"]["request_stream_sha256"])
        local = pools["prefill-0"]["pd_paths"]
        assert len(local) == len(rows)
        offset = rows[0]["arrival_s"]
        lookup = {p["request_id"]: p for p in local}
        for row in rows:
            p = lookup[row["request_id"]]
            p["arrival"] += offset
            p["finish"] += offset
            p["y"] = row["output_tokens"]
            assert abs(p["arrival"] - row["arrival_s"]) < 1e-6
            paths.append(p)
        if m != "UB":
            for r in actors:
                for e in pools[r + "-0"]["phase_gate"]["trajectory"]:
                    events.append(dict(e, role=r, t=e["t"] + offset))
    paths.sort(key=lambda p: p["arrival"])
    events.sort(key=lambda e: e["t"])
    assert len(paths) == len(w["rows"])
    return paths, events, streams


def score(p):
    lat = [v["e2e"] for v in p]
    return {
        "e2e": np.mean(lat),
        "p99": np.percentile(lat, 99),
        "out_tps": sum(v["y"] for v in p)
        / (max(v["finish"] for v in p) - p[0]["arrival"]),
        "ttft": np.mean([v["ttft"] for v in p]),
        "tpot": np.mean([v["tpot"] for v in p if v["y"] > 1]),
    }


def collect(split, methods, root=root):
    results = []
    cases = []
    for w in json.loads((root / split / "inputs.json").read_text()):
        ref, _, digest = read(w, "UB", root)
        initial = score(ref)
        cell = {}
        for m in methods:
            g, events, sha = read(w, m, root)
            assert digest == sha
            stats = score(g)
            row = {k: w[k] for k in ("name", "client", "q", "k", "rho", "target")}
            row.update(
                method=m,
                events=len(events),
                **stats,
                **{k + "_pct": 100 * (stats[k] / initial[k] - 1) for k in keys},
            )
            row["utility"] = base.utility(row)
            assert np.isfinite(row["utility"])
            results.append(row)
            cell[m] = (row, g, events)
        cases.append((w, ref, cell))
    sim.write(root / (split + "_cells.csv"), results)
    return cases


def distill(model):
    dataset = {r: [] for r in actors}
    table = []
    for w, _, cell in collect("teacher", ("UB", *sim.menu)):
        u = {m: cell[m][0]["utility"] for m in sim.menu}
        table.append(
            dict(
                name=w["name"],
                client=w["client"],
                q=w["q"],
                k=w["k"],
                rho=w["rho"],
                **u,
                **base.contrasts(u),
            )
        )
        for i, r in enumerate(actors):
            for peer in "AS":
                win, lose = sorted(
                    [m for m in sim.menu if m[1 - i] == peer], key=u.get, reverse=True
                )
                if u[win] - u[lose] < 1e-6:
                    continue
                pairs = [
                    d
                    for e in cell[win][2]
                    if e["role"] == r
                    for d in base.pairs(e, win[i] == "S")
                ]
                for d in pairs:
                    dataset[r].append(
                        (context(w), d, min(5, u[win] - u[lose]) / len(pairs))
                    )
    sim.write(root / "map.csv", table)
    report = []
    for r, net in model.items():
        if not dataset[r]:
            report.append({"role": r, "pairs": 0, "initial": 0.0, "final": 0.0})
            continue
        z, d, weight = [
            torch.as_tensor(np.asarray(a), dtype=DT)
            for a in zip(*dataset[r], strict=True)
        ]
        opt = torch.optim.Adam(net.parameters(), lr=0.02)
        for step in range(61):
            weights = net.weights(z)
            loss = (
                nn.functional.softplus(-(d * weights).sum(1)) @ weight / weight.sum()
                + 0.02 * ((weights - net.prior) ** 2).sum(1).mean()
            )
            if not step:
                initial = loss.item()
            if step == 60:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        report.append(
            {"role": r, "pairs": len(d), "initial": initial, "final": loss.item()}
        )
    sim.write(root / "distill.csv", report)
    checkpoint(model, "bc")


def policy(actor, event):
    actor.z = event["context"]
    return base.prev.policy(actor, event)


def learn():
    torch.manual_seed(300)
    torch.set_num_threads(1)
    prior = load(27)
    model = {r: Adapter(r, prior[r]) for r in actors}
    distill(model)
    sim.rollout("ppo", {"UB": None, "Explore": lambda w: export(model, w)})
    samples = []
    for w, ref, cell in collect("ppo", ("UB", "Explore")):
        row, g, events = cell["Explore"]
        if events:
            rewards, _ = base.old.credit(g, ref, events)
            advantages = rewards[::-1].cumsum(0)[
                ::-1
            ] @ base.prev.old.WEIGHTS - np.array([0.47, 0.28]) @ base.prev.violation(
                row
            )
            samples.extend(
                (dict(e, context=context(w)), v)
                for e, v in zip(events, advantages, strict=True)
            )
    updates = []
    for r, actor in model.items():
        ev, adv = zip(*[(e, v) for e, v in samples if e["role"] == r], strict=True)
        updates.append(
            dict(
                role=r,
                **base.prev.old.update_actor(
                    actor,
                    torch.optim.Adam(actor.parameters(), lr=0.004),
                    ev,
                    adv,
                    policy,
                ),
            )
        )
    sim.write(root / "updates.csv", updates)
    checkpoint(model, "final")
    bc = restore("bc")
    final = restore("final")
    valid = {
        "UB": None,
        "V27": lambda w: prior,
        "V29": lambda w: load(29),
        "BC": lambda w: export(bc, w),
        "V30": lambda w: export(final, w),
    }
    sim.rollout("validation", valid)
    collect("validation", valid)


def restore(name, root=root):
    state = json.loads((root / (name + ".json")).read_text())
    prior = load(27)
    model = {}
    for r in actors:
        net = Adapter(r, prior[r])
        net.load_state_dict({k: torch.tensor(v, dtype=DT) for k, v in state[r].items()})
        model[r] = net.eval()
    return model


if __name__ == "__main__":
    learn()
