"""Export the DBS compact actor to npz plus golden parity fixtures.

Run once with a torch-capable Python from the DBS checkout (the DBS package
is only needed here, never by uni3sim itself):

    python scripts/bench/export_actor_npz.py \
        --checkpoint /path/to/runs_rl/gauss8_v19/model_bc.pt \
        --output-dir /path/to/runs_rl/gauss8_v19/np

Outputs (inside --output-dir):
  actor.npz           state_dict tensors + *_idx buffers, float32/int64
  actor_sidecar.json  copy of the DBS JSON sidecar (feature stats/config)
  actor_fixtures.npz  golden features / mixture / action / knob rows
  manifest.json       sha256 provenance for the three files above
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

_WINDOW_SIZES = (0, 12, 0, 5, 30, 8, 50, 21)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export_weights(actor, output_path: Path) -> dict[str, tuple]:
    tensors = {}
    shapes = {}
    for name, value in actor.state_dict().items():
        array = value.detach().cpu().numpy()
        if array.dtype == np.float64:
            array = array.astype(np.float32)
        tensors[name] = array
        shapes[name] = (list(array.shape), str(array.dtype))
    np.savez_compressed(output_path, **tensors)
    return shapes


def _features_fixture(builder, feature_config) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20240521)
    windows = []
    for count in _WINDOW_SIZES:
        if count:
            windows.append(np.exp(rng.normal(np.log(300.0), 0.8, count)))
        else:
            windows.append(np.empty(0))
    arrivals = [7, 22, 0, 9, 41, 13, 60, 18]
    now, k, rate, window_sec = 1234.5, 4.0, 250.0, 10.0
    feats, mixture = builder.build_with_gauss8(
        windows, arrivals, now=now, k=k, rate=rate, window_sec=window_sec,
        gauss8=None)
    lengths = np.asarray([w.size for w in windows], dtype=np.int64)
    concat = (np.concatenate(windows) if any(w.size for w in windows)
              else np.empty(0))
    out = {
        "windows": np.asarray(concat, dtype=np.float64),
        "window_lengths": lengths,
        "arrivals": np.asarray(arrivals, dtype=np.float64),
        "now": np.asarray(now),
        "k": np.asarray(k),
        "rate": np.asarray(rate),
        "window_sec": np.asarray(window_sec),
        "features": np.asarray(feats, dtype=np.float64),
        "service_scale_s": np.asarray(
            builder.service_scale_seconds(feats, rate), dtype=np.float64),
    }
    if mixture is not None:
        sorted_mix = mixture.sorted_by_mean()
        out["mixture_means"] = np.asarray(sorted_mix.means, dtype=np.float64)
        out["mixture_variances"] = np.asarray(
            sorted_mix.variances, dtype=np.float64)
        out["mixture_weights"] = np.asarray(
            sorted_mix.weights, dtype=np.float64)
    return out


def _action_fixture(actor) -> dict[str, np.ndarray]:
    import torch

    rng = np.random.default_rng(99173)
    features = rng.normal(0.0, 1.5, size=(24, actor.input_dim))
    features = np.clip(features, -6.0, 6.0)
    hints = rng.uniform(0.5, 1.5, size=24)
    with torch.no_grad():
        tensor = torch.as_tensor(features, dtype=torch.float32)
        hint = torch.as_tensor(hints, dtype=torch.float32)
        action = actor.action_mean(tensor, hint=hint).cpu().numpy()
    return {
        "action_features": features.astype(np.float32),
        "action_hints": hints.astype(np.float32),
        "expected_actions": action.astype(np.float64),
    }


def _knob_fixture(env_module) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(4242)
    weights = rng.uniform(-1.0, 1.0, size=(12, 3))
    t_estimates = np.geomspace(0.2, 20.0, 12)
    expected = np.asarray([
        env_module.v10_knobs_from_weights(weights[i], t_estimates[i], geo=True)
        for i in range(weights.shape[0])
    ], dtype=np.float64)
    return {
        "knob_weights": weights.astype(np.float64),
        "knob_t_estimates": t_estimates.astype(np.float64),
        "expected_knobs": expected,
    }


def _verify_with_vendored_policy(fixtures: dict[str, np.ndarray],
                                 uni3sim_root: Path) -> str:
    import types

    policy_dir = uni3sim_root / "src" / "serving" / "schedule" / "policy"
    if not policy_dir.is_dir():
        return "skipped: vendored policy package not found"
    package = types.ModuleType("_actor_export_policy")
    package.__path__ = [str(policy_dir)]
    sys.modules["_actor_export_policy"] = package
    try:
        from _actor_export_policy.actor_np import CompactActorNumpy
        from _actor_export_policy.features_np import (
            FeatureBuilder as VendoredBuilder,
            FeatureConfig as VendoredConfig,
        )
        from _actor_export_policy.actor_runtime import v10_knobs_from_weights
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"skipped: vendored policy import failed ({exc})"

    weights = dict(np.load(_EXPORT_DIR[0] / "actor.npz"))
    vendored = CompactActorNumpy(
        weights, lookback=int(_LOOKBACK[0]), use_hint=True)
    action = vendored.mean_action(
        fixtures["action_features"], hint=fixtures["action_hints"])
    action_delta = float(np.max(np.abs(
        action - fixtures["expected_actions"]) / np.maximum(
            1.0, np.abs(fixtures["expected_actions"]))))
    builder = VendoredBuilder(VendoredConfig(**_FEATURE_CONFIG[0]))
    lengths = fixtures["window_lengths"]
    windows, offset = [], 0
    for length in lengths:
        windows.append(fixtures["windows"][offset:offset + int(length)])
        offset += int(length)
    feats, mixture = builder.build_with_gauss8(
        windows, list(fixtures["arrivals"]), now=float(fixtures["now"]),
        k=float(fixtures["k"]), rate=float(fixtures["rate"]),
        window_sec=float(fixtures["window_sec"]), gauss8=None)
    features_delta = float(np.max(np.abs(feats - fixtures["features"])))
    knobs = np.asarray([
        v10_knobs_from_weights(fixtures["knob_weights"][i],
                               float(fixtures["knob_t_estimates"][i]))
        for i in range(fixtures["knob_weights"].shape[0])
    ])
    knobs_delta = float(np.max(np.abs(knobs - fixtures["expected_knobs"])))
    mixture_delta = float(np.max(np.abs(
        mixture.sorted_by_mean().means - fixtures["mixture_means"])))
    if action_delta > 1e-5 or features_delta > 1e-6 or knobs_delta > 1e-9:
        raise SystemExit(
            "vendored policy parity failed: "
            f"action={action_delta:.3e} features={features_delta:.3e} "
            f"knobs={knobs_delta:.3e} mixture={mixture_delta:.3e}")
    return (f"ok: action<={action_delta:.2e} features<={features_delta:.2e} "
            f"knobs<={knobs_delta:.2e} mixture<={mixture_delta:.2e}")


_EXPORT_DIR: list[Path] = []
_LOOKBACK: list[int] = []
_FEATURE_CONFIG: list[dict] = []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True,
                        help="DBS model checkpoint (*.pt)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dbs-root", default="/data4/nyf/workspace/DBS")
    parser.add_argument("--uni3sim-root",
                        default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    dbs_root = Path(args.dbs_root).resolve()
    if not (dbs_root / "src" / "dbs").is_dir():
        raise SystemExit(f"--dbs-root does not look like DBS: {dbs_root}")
    sys.path.insert(0, str(dbs_root / "src"))

    from dbs.nn.features import FeatureBuilder, FeatureConfig
    from dbs.rl.checkpoint import load_rl_actor
    import dbs.rl.env as env_module

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_rl_actor(checkpoint)
    actor = loaded.actor
    if loaded.config.get("arch", "compact") != "compact":
        raise SystemExit("only the compact actor is supported")
    if loaded.config.get("control_mode") not in ("knobs", "weighted"):
        raise SystemExit("only knobs/weighted control modes are supported")

    weights_path = output_dir / "actor.npz"
    shapes = _export_weights(actor, weights_path)
    sidecar_path = output_dir / "actor_sidecar.json"
    shutil.copyfile(checkpoint.with_suffix(".json"), sidecar_path)

    builder = FeatureBuilder(FeatureConfig(**loaded.feature_config))
    fixtures = {}
    fixtures.update(_features_fixture(builder, loaded.feature_config))
    fixtures.update(_action_fixture(actor))
    fixtures.update(_knob_fixture(env_module))
    fixtures_path = output_dir / "actor_fixtures.npz"
    np.savez_compressed(fixtures_path, **fixtures)

    _EXPORT_DIR[:] = [output_dir]
    _LOOKBACK[:] = [int(loaded.feature_config["lookback"])]
    _FEATURE_CONFIG[:] = [dict(loaded.feature_config)]
    verification = "skipped"
    if not args.skip_verify:
        verification = _verify_with_vendored_policy(
            fixtures, Path(args.uni3sim_root).resolve())

    manifest = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "sidecar_source_sha256": _sha256(checkpoint.with_suffix(".json")),
        "feature_config": loaded.feature_config,
        "config": loaded.config,
        "tensor_shapes": shapes,
        "files": {
            weights_path.name: _sha256(weights_path),
            sidecar_path.name: _sha256(sidecar_path),
            fixtures_path.name: _sha256(fixtures_path),
        },
        "parity_verification": verification,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output_dir": str(output_dir),
                      "verification": verification}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
