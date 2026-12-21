"""Numpy inference for the compact DBS RLActor (weights exported to npz).

The exporter (``scripts/bench/export_actor_npz.py``, run in the DBS
environment) dumps the torch state_dict tensor names unchanged plus the
``hist_idx``/``mix_idx``/``pool_idx``/``glob_idx`` buffers.  This module
reimplements ``RLActor.encode``/``mean_action`` for ``arch="compact"`` and
``control_mode in ("weighted", "knobs")`` only, in float32, and is verified
against the torch reference by ``tests/serving/schedule/policy``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_WINDOW_FEATURES = 9


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight.T + bias


class CompactActorNumpy:
    """Deterministic (mean-action) front half of the compact actor."""

    def __init__(self, weights: dict[str, np.ndarray], *, lookback: int,
                 use_hint: bool):
        self.lookback = int(lookback)
        self.use_hint = bool(use_hint)
        self.hist_idx = np.asarray(weights["hist_idx"], dtype=np.int64)
        self.mix_idx = np.asarray(weights["mix_idx"], dtype=np.int64)
        self.pool_idx = np.asarray(weights["pool_idx"], dtype=np.int64)
        self.glob_idx = np.asarray(weights["glob_idx"], dtype=np.int64)
        if self.hist_idx.size != self.lookback * _WINDOW_FEATURES:
            raise ValueError("hist_idx size disagrees with lookback")
        if self.mix_idx.size % 3:
            raise ValueError("mix_idx must hold 3 slots per component")
        self.n_components = int(self.mix_idx.size // 3)
        self._w = {key: np.asarray(value, dtype=np.float32)
                   for key, value in weights.items()
                   if not key.endswith("_idx")}

    @classmethod
    def load(cls, npz_path: str | Path, meta: dict | None = None) -> "CompactActorNumpy":
        with np.load(Path(npz_path), allow_pickle=False) as data:
            weights = {key: data[key] for key in data.files}
        if meta is None:
            meta = {}
        lookback = int(meta.get("lookback", 8))
        use_hint = bool(meta.get("use_hint", True))
        return cls(weights, lookback=lookback, use_hint=use_hint)

    def _gru(self, hist: np.ndarray) -> np.ndarray:
        w_ih = self._w["hist_gru.weight_ih_l0"]
        w_hh = self._w["hist_gru.weight_hh_l0"]
        b_ih = self._w["hist_gru.bias_ih_l0"]
        b_hh = self._w["hist_gru.bias_hh_l0"]
        batch, steps, _ = hist.shape
        hidden = w_hh.shape[1]
        h = np.zeros((batch, hidden), dtype=np.float32)
        gi = _linear(hist, w_ih, b_ih)
        for t in range(steps):
            gh = _linear(h, w_hh, b_hh)
            i_r, i_z, i_n = np.split(gi[:, t, :], 3, axis=1)
            h_r, h_z, h_n = np.split(gh, 3, axis=1)
            reset = _sigmoid(i_r + h_r)
            update = _sigmoid(i_z + h_z)
            candidate = np.tanh(i_n + reset * h_n)
            h = (1.0 - update) * candidate + update * h
        return h

    def encode(self, features: np.ndarray, hint=None) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        batch = x.shape[0]
        hist = x[:, self.hist_idx].reshape(batch, self.lookback, _WINDOW_FEATURES)
        h_hist = self._gru(hist)
        comps = x[:, self.mix_idx].reshape(batch, self.n_components, 3)
        mix_hidden = _silu(_linear(comps, self._w["mix_net.0.weight"],
                                   self._w["mix_net.0.bias"]))
        mix_hidden = _silu(_linear(mix_hidden, self._w["mix_net.2.weight"],
                                   self._w["mix_net.2.bias"]))
        h_mix = mix_hidden.sum(axis=1)
        h_pool = _silu(_linear(x[:, self.pool_idx], self._w["pool_net.0.weight"],
                               self._w["pool_net.0.bias"]))
        scalars = x[:, self.glob_idx]
        if self.use_hint:
            if hint is None:
                hint_col = np.zeros((batch, 1), dtype=np.float32)
            else:
                hint_col = np.asarray(hint, dtype=np.float32).reshape(batch, 1)
            scalars = np.concatenate([scalars, hint_col], axis=1)
        h_glob = _silu(_linear(scalars, self._w["glob_net.0.weight"],
                               self._w["glob_net.0.bias"]))
        fused = np.concatenate([h_hist, h_mix, h_pool, h_glob], axis=1)
        h = _silu(_linear(fused, self._w["trunk.0.weight"], self._w["trunk.0.bias"]))
        h = _silu(_linear(h, self._w["trunk.2.weight"], self._w["trunk.2.bias"]))
        return h

    def mean_action(self, features: np.ndarray, hint=None) -> np.ndarray:
        h = self.encode(features, hint)
        return _linear(h, self._w["weight_head.weight"], self._w["weight_head.bias"])


def load_actor_bundle(npz_path: str | Path, sidecar_path: str | Path):
    """Load actor weights + sidecar metadata (feature stats, config)."""
    sidecar = json.loads(Path(sidecar_path).read_text())
    arch = str(sidecar.get("config", {}).get("arch", "compact"))
    if arch != "compact":
        raise ValueError(f"only the compact actor is vendored, got arch={arch!r}")
    control_mode = str(sidecar.get("config", {}).get("control_mode", "knobs"))
    if control_mode not in ("knobs", "weighted"):
        raise ValueError(
            f"only knobs/weighted control modes are vendored, got {control_mode!r}")
    meta = {
        "lookback": int(sidecar["feature_config"]["lookback"]),
        "use_hint": bool(sidecar["config"].get("use_hint", False)),
    }
    actor = CompactActorNumpy.load(npz_path, meta=meta)
    feature_mean = np.asarray(sidecar["feature_mean"], dtype=np.float64)
    feature_std = np.asarray(sidecar["feature_std"], dtype=np.float64)
    if feature_mean.size != sidecar["input_dim"] or feature_std.size != sidecar["input_dim"]:
        raise ValueError("sidecar feature statistics disagree with input_dim")
    return actor, sidecar, feature_mean, feature_std
