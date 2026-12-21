"""Residual imitation, multi-objective critics, and one paired policy update."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_data as sg
import servegen_heads as heads
import torch
from batch_actor import ITEM_FEATURES
from phase_gate import ACTOR_FEATURES, ROLES, PhaseGate
from residual_actor import HEADS, MARGIN, ResidualPolicy, accept
from torch import nn
from torch.nn import functional as F
from train_servegen_actor import kl

METHODS = ("residual", "multi", "sets", "updated")
MANIFEST = Path(__file__).with_name("servegen_windows_v8.json")


def windows(root, split):
    specs = json.loads(MANIFEST.read_text())
    if set(specs) != {"online", "fresh"} or split not in specs:
        raise ValueError("invalid split")
    clients = {c for group in sg.WINDOWS.values() for _, c, _ in group}
    seeds = set()
    for entries in (*cal.manifest().values(), *specs.values()):
        for m, c, t, s in entries:
            if c in clients or s in seeds:
                raise ValueError("split overlap")
            clients.add(c)
            seeds.add(s)
    data = cal.generate_windows(
        "online" if split == "online" else "validation", specs[split]
    )
    for w in data["windows"].values():
        w["simulate"] = True
    cal.pin(root / (split + "_data.json"), data)
    return data["windows"]


def lock(root, previous, v7_dir, final=False, create=False):
    files = ["teacher_map.json"]
    if final:
        files += ["teacher_frozen.json", "online_data.json", "online_map.json"]
    files += [
        f"{m}/{r}.npz" for m in (METHODS if final else METHODS[:-1]) for r in ROLES
    ]
    f = root / ("final_frozen.json" if final else "teacher_frozen.json")
    if not create and not f.exists():
        raise ValueError("missing frozen weights")
    cal.pin(
        f,
        {
            "v6": sg.sha(previous / "heads_frozen.json"),
            "v7": sg.sha(v7_dir / "teacher_frozen.json"),
            "windows": sg.sha(MANIFEST),
            "margin": MARGIN,
            "files": {k: sg.sha(root / k) for k in files},
        },
    )


def config(root, source, previous, scenario, method, seed=None, flip=None):
    cfg = heads.gate(
        source, scenario, True, heads.path(previous, "split_ppo", scenario)
    )
    if method == "split_ppo":
        return cfg
    if method not in METHODS:
        raise ValueError("invalid model")
    files = {}
    for role in ROLES[:2] if scenario == sim.PD else ROLES[2:]:
        path = root / method / (role + ".npz")
        files[role] = {"path": str(path.resolve()), "sha256": sg.sha(path)}
    batch = {"items": True, "residual": files}
    if flip is not None:
        batch["flip"] = list(flip)
    if seed is not None:
        batch["seed"] = seed
    cfg["phase_gate"]["batch_actor"] = batch
    return cfg


def tensors(rows, role, source, previous):
    scenario = sim.CO if role == "colocated" else sim.PD
    ref = heads.gate(
        source, scenario, True, heads.path(previous, "split_ppo", scenario)
    )
    gate = PhaseGate(ref["phase_gate"], role)
    x, items, targets = [], [], []
    for e in rows:
        state = e["state"]
        action = gate.policy(state["x"])[0]
        if state.get("base_action", action) != action or len(state["items"]) != len(
            state["candidates"]
        ):
            raise ValueError("reference mismatch")
        x.append([*state["features"], action])
        items.append(torch.tensor(state["items"], dtype=torch.float64))
        parts = e["components"]
        y = np.array([parts[k] for k in ("e2e_mean_n", "e2e_p99_n", "throughput")])
        if (
            abs(y.sum() - e["delta_shortest"]) > 1e-9
            or parts["unfinished"]
            or parts["preemptions"]
        ):
            raise ValueError("unaccounted reward")
        # Convert short minus arrival to override minus baseline.
        targets.append((1 - 2 * action) * y)
    valid = (
        torch.arange(max(map(len, items)))[None, :]
        < torch.tensor(list(map(len, items)))[:, None]
    )
    return (
        (
            torch.tensor(x, dtype=torch.float64),
            nn.utils.rnn.pad_sequence(items, batch_first=True),
            valid,
        ),
        torch.tensor(np.array(targets), dtype=torch.float64),
    )


class ActorCritic(nn.Module):
    def __init__(self, x, method):
        super().__init__()
        self.multi = method != "residual"
        self.sets = method in ("sets", "updated")
        std = x.std(0, unbiased=False)
        self.register_buffer("scale", std.clamp_min(0.1))
        self.register_buffer("mask", (std > 1e-6).to(x))
        self.register_buffer("center", x.mean(0))
        self.phi = nn.Linear(len(ITEM_FEATURES), 8)
        self.hidden = nn.Linear(x.shape[1] + 8, 8)
        self.out = nn.Linear(8, 4)
        self.double()

    def forward(self, x, items, valid):
        state = ((x - self.center) / self.scale).clamp(-3, 3) * self.mask
        pool = x.new_zeros(len(x), 8)
        if self.sets:
            h = self.phi(items).tanh()
            pool = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        return self.out(self.hidden(torch.cat([state, pool], 1)).tanh())


def critic_loss(pred, y):
    target = y / y.abs().amax(1, keepdim=True).clamp_min(0.01)
    return F.smooth_l1_loss(pred[:, 1:], target, beta=0.3)


def teacher_loss(net, batch):
    inputs, y = batch
    pred = net(*inputs)
    gain = y.sum(1)
    w = gain.abs().clamp_max(0.05).sqrt()
    w[gain.abs() <= 1e-8] = 0.0
    loss = F.binary_cross_entropy_with_logits(
        pred[:, 0], 0.5 + 0.4 * gain.sign(), reduction="none"
    )
    return w @ loss / w.sum().clamp_min(1e-10) + (
        critic_loss(pred, y) if net.multi else 0.0
    )


def fit(batch, method):
    torch.manual_seed(27)
    model = ActorCritic(batch[0][0], method)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(120):
        loss = teacher_loss(model, batch) + 0.008 * sum(
            p.square().sum() for p in model.parameters()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def update(model, train, fresh, events):
    net = deepcopy(model)
    x, y = fresh
    with torch.no_grad():
        ref = model(*x)
        old = ref[:, 0] - MARGIN
        anchor = model(*train[0])[:, 0] - MARGIN
        sign = torch.tensor(
            [
                1 if e["state"]["action"] != e["state"]["base_action"] else -1
                for e in events
            ]
        )
        logp = torch.tensor([e["state"]["logp"] for e in events], dtype=torch.float64)
        torch.testing.assert_close(F.logsigmoid(old * sign), logp, rtol=1e-8, atol=1e-9)
        # Shrink the paired advantage towards the pre-update critic.
        advantage = (
            0.75 * y / y.abs().amax(1, keepdim=True).clamp_min(0.01) + 0.25 * ref[:, 1:]
        )
        gain = advantage.sum(1) + advantage[:, 0].clamp_max(0.0)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    steps = 0
    for _ in range(20):
        prev = deepcopy(net.state_dict())
        pred = net(*x)
        loss = (
            -((pred[:, 0] - MARGIN).sigmoid() * gain).mean()
            + critic_loss(pred, y)
            + 0.25 * teacher_loss(net, train)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            if (
                max(
                    kl(old, net(*x)[:, 0] - MARGIN),
                    kl(anchor, net(*train[0])[:, 0] - MARGIN),
                )
                > 0.02
            ):
                net.load_state_dict(prev)
                break
        steps += 1
    with torch.no_grad():
        return net, {
            "steps": steps,
            "online_kl": float(kl(old, net(*x)[:, 0] - MARGIN)),
            "teacher_kl": float(kl(anchor, net(*train[0])[:, 0] - MARGIN)),
        }


def save(root, method, role, net, batch):
    path = root / method / (role + ".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    arrays = {k: v.numpy() for k, v in net.state_dict().items()}
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            for k, v in arrays.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(
            path,
            role=role,
            variant=method,
            heads=HEADS,
            features=ACTOR_FEATURES,
            items=ITEM_FEATURES,
            **arrays,
        )
    runtime = ResidualPolicy(path.read_bytes(), ACTOR_FEATURES, role)
    (x, items, valid), y = batch
    preds = net(x, items, valid).detach().numpy()
    for a, b, c, p in zip(x, items, valid, preds, strict=True):
        np.testing.assert_allclose(
            runtime.predict(a[:-1].tolist(), b[c].numpy(), int(a[-1])), p, atol=1e-10
        )
    mask = np.array([accept(p, net.multi) for p in preds])
    return {
        "n": len(x),
        "overrides": int(mask.sum()),
        "paired_gain": float(y[mask].sum()),
    }


def rows(root, source, split):
    if split not in ("teacher", "online"):
        raise ValueError("no validation gradients")
    allowed = cal.blocks(
        cal.prepare(source, "teacher") if split == "teacher" else windows(root, split)
    )
    data = json.loads((root / (split + "_map.json")).read_text())
    keys = {(r["dataset"], r["role"], r["index"]) for r in data}
    if len(keys) != len(data) or any(
        ds not in allowed or role not in ROLES for ds, role, i in keys
    ):
        raise ValueError("foreign or duplicate row")
    return data


def train(root, source, previous, v7_dir, online=False):
    torch.set_num_threads(1)
    heads.freeze(previous, source)
    if online:
        lock(root, previous, v7_dir)
        new = rows(root, source, "online")
    data = rows(root, source, "teacher")
    stats = {}
    for role in ROLES:
        batch = tensors([e for e in data if e["role"] == role], role, source, previous)
        stats[role] = {}
        if not online:
            for name in METHODS[:-1]:
                stats[role][name] = save(root, name, role, fit(batch, name), batch)
        else:
            events = [r for r in new if r["role"] == role]
            fresh = tensors(events, role, source, previous)
            model = fit(batch, "sets")
            stats[role]["before"] = save(root, "sets", role, model, fresh)
            net, info = update(model, batch, fresh, events)
            stats[role]["after"] = {**info, **save(root, "updated", role, net, fresh)}
    cal.pin(root / ("online_stats.json" if online else "teacher_stats.json"), stats)
    lock(root, previous, v7_dir, final=online, create=True)
    print(stats)
