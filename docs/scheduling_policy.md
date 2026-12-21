# Scheduling policies for the vLLM 0.11 simulator

> [V7 actor experiments](servegen_v7.md) compare separate P, D and colocated policies with V6 PPO across two replica counts.

> [V6 ServeGen experiments](servegen_v6.md) trace KV handoffs, compare deployment-specific actor heads and evaluate reward-weighted ranking.

> [V5 ServeGen validation](servegen_v5.md) uses separate clients for calibration, policy learning and validation. BurstGPT and Azure are test-only under the [external evaluation protocol](servegen_study.md). Sections 14–16 describe historical runs with overlapping sources.

This guide covers the optional scheduling policies added on top of the
native vLLM 0.11 Scheduler path: a vendored numpy actor plus FCFS/SJF/SRPT/
v10 priority queues. Nothing changes for `--scheduling-policy fcfs`, which
keeps the byte-identical native path.

## 1. What is provided

Package: `src/serving/schedule/policy/`

| File | Contents |
| --- | --- |
| `actor_np.py` | `CompactActorNumpy`: float32 GRU + MLP inference for the DBS compact actor; `load_actor_bundle` |
| `features_np.py` | `FeatureBuilder`/`FeatureConfig`: 147-dim observation port (windows, shape, CV, gauss8, confidence, quantiles) |
| `gauss8_np.py` | 8-component lognormal mixture (`Gauss8Mixture`), EM fit, survival/first-moment/remaining-token queries |
| `actor_runtime.py` | `WindowActorProvider` (re-decide once per window), `SizePredictor` (32-bin `E[response | input]` table), `v10_knobs_from_weights` |
| `keys.py` | FCFS / SJF / SRPT keys, memguard helpers, v10 boost key |
| `queue.py` | `DynamicRequestQueue`: key-ordered waiting queue implementing the pinned `RequestQueue` contract |
| `controller.py` | `PolicyController`: virtual clock, window observations, attained map, proactive preemption, stats |
| `scheduler.py` | `PolicyScheduler` + `attach_scheduling_policy` |

The preemption path mirrors vLLM 0.11's inline preemption (status
`PREEMPTED`, `num_computed_tokens=0`, KV/encoder release, event record) but
holds victims out of `waiting` until after `schedule()` returns. This keeps
uni3sim's plan-time invariant (`computed_after < computed_before` implies a
PREEMPTED request with no blocks) true and lets the decision-scope snapshot
see the victim as RUNNING so the KV-RELEASE events are accounted.

## 2. CLI

```
--scheduling-policy {fcfs,sjf,srpt,v10}      default fcfs
--scheduling-policy-config '<json object>'   policy settings
```

Validation (in `VLLMSchedulerConfig`): non-fcfs requires scheduler version
0.11.0, synchronous scheduling, prefix caching off, a JSON object config,
and a size predictor for sjf/srpt/v10. fcfs forbids a config object.

Policy config keys:

| Key | Meaning |
| --- | --- |
| `predictor_json` | path to `{"bin_edges": [33], "bin_means": [32]}` (or inline dict) |
| `window_sec` | actor window length in simulated seconds (default 10) |
| `rate_tokens_s` | service token rate used by the v10 boost key (default 250) |
| `boost_scale` | v10 boost scale (default 1.0) |
| `hysteresis` | v10 preemption margin (default 0.1) |
| `use_memguard`, `memguard_bin` | victim must cross a geometric bin boundary (default on, 256) |
| `preempt`, `preempt_quota` | enables preemption; per-window quota cap |
| `actor_npz`, `actor_sidecar` | exported DBS actor artifacts (v10) |
| `hint` | actor hint input (default 1.0) |
| `gamma_fix`, `cap`, `tau` | fixed knobs instead of an actor (v10 control runs) |

Keys are response-token space: SJF orders by predicted `E[response|input]`,
SRPT by `max(pred - attained_response, 0)` where `attained` is tracked by the
controller (vLLM resets `num_computed_tokens` on preemption; the controller
keeps the DBS charge). v10 uses
`arrival - boost_scale * min(-ln(1-survival(attained)) / gamma, cap_eff)`.

## 3. Export the actor from DBS

```
python scripts/bench/export_actor_npz.py \
    --checkpoint /path/to/DBS/runs_rl/gauss8_v19/model_bc.pt \
    --output-dir /path/to/DBS/runs_rl/gauss8_v19/np
```

Writes `actor.npz`, `actor_sidecar.json`, `actor_fixtures.npz` (golden
features / mixture / action / knob rows) and `manifest.json` with sha256
provenance. Unless `--skip-verify` is passed, the script re-runs the vendored
package against the torch actor and fails on any mismatch (action relative
<= 1e-5, features <= 1e-6, knobs <= 1e-9).

## 4. Prepare traces and run the grid

```
# 1) slice DBS trace CSVs into 600 s blocks + predictor JSONs + manifest
python scripts/bench/prepare_policy_trace.py \
    --sources burstgpt2,burstgpt3,azure \
    --output-dir experiment_logs/serving/policy_bench/traces

# 2) run the policy grid (utils rho = lambda * E[total_tokens] / rate)
python scripts/bench/bench_scheduling_policy.py \
    --loads 0.5,0.9,1.5,2.0 --policies fcfs,sjf,srpt,v10 \
    --actor-npz /path/to/np/actor.npz \
    --actor-sidecar /path/to/np/actor_sidecar.json

# smoke subset, or inspect one cell's command without running it
python scripts/bench/bench_scheduling_policy.py --smoke --loads 0.5,1.5
python scripts/bench/bench_scheduling_policy.py --smoke --dry-run --limit 1
```

Each cell is a subprocess run of `scripts/run_serving_simulation.py` with
`--production-trace`, the trace reader options from the preparer manifest,
`--trace-replay-mode arrival_rate_scale` and the rho-derived
`--trace-arrival-rate-scale`. Outputs under `--out-dir`:

* `results/<source>_b<idx>_rho<r>_<policy>.json` - raw payload;
* `logs/<cell>.log` - subprocess stdout/stderr;
* `summary.csv` - one row per cell: e2e/ttft/tpot mean/P50/P99 (seconds,
  mean from the empirical CDF), throughputs, `preemptions`, decoded knobs,
  scheduler-progress conservation fields, elapsed time;
* `summary_by_policy.csv` - per source x rho x policy means.

`scheduler_runtime.main.scheduling_policy` in the payload carries the
controller `stats()` (windows finalized, decisions, preemptions, quota,
gamma/cap/tau, mixture mean/CV, last preemption, errors). The example manifests under `configs/evaluation/experiments/` reference the
prepared trace blocks: `cpu_qwen3_policy_smoke.json` is the first block of
each source at rho 0.5/1.5 (3 x 2 x 4 = 24 cells) and
`cpu_qwen3_policy_bench.json` is all six blocks at rho 0.5/0.9/1.5/2.0
(6 x 4 x 4 = 96 cells). Run one through the manifest runner (`--run-dir`
must be below `experiment_logs`; v9 supports `--dry-run`/`--cpu-run` only):

```
python scripts/experiments/run_serving_experiments.py \
    --manifest configs/evaluation/experiments/cpu_qwen3_policy_smoke.json \
    --run-dir experiment_logs/serving/policy_manifest_smoke --cpu-run
```

## 5. Requirements and limits

* Run with a Python that imports vLLM 0.11.0 (the pinned wheel is verified
  by version + source manifest at Scheduler startup). `--execution-mode
  fast` keeps the Scheduler in-process; the default `accelerated` path uses
  the isolated scheduler worker. This checkout carries a local re-pin: the
  PyPI 0.11.0 wheel in `.venv-vllm011` has 945 Python files and matches
  tag `v0.11.0` (`b8b302c`) byte-for-byte for all 938 upstream sources
  (the 27 per-file pins below the manifest in
  `src/serving/backend/vllm_scheduler_process.py` still verify); only the
  six vendored `vllm_flash_attn` copies and the generated `_version.py`
  differ, so `_PINNED_PACKAGE_PYTHON_MANIFEST_SHA256` was updated to the
  wheel's `bbdb4441…` on 2026-12-13.
* The ProtoBridge submodule must be initialized once
  (`git submodule update --init --recursive`); every `src.serving` import
  fails closed without `third_party/protobridge/LICENSE`. The offline
  policy unit tests avoid it by loading `src/serving/schedule/policy` as a
  standalone package shim (the bench-script tests load the two scripts by
  path; both are stdlib-only):

  ```
  python -m unittest tests.serving.schedule.policy.test_policy_stack \
      tests.serving.schedule.policy.test_bench_scripts
  ```
* Production traces require `--runtime-memory-policy` (no debug KV block
  overrides).
* The actor sees only observable history: per-window completion samples and
  arrival counts bucketed by trace arrival time. No oracle sizes are used by
  the v10 policy; SJF/SRPT use the predictor table trained from the same
  trace family.
* Preemption re-admits the victim at the next step with recomputed prefill;
  `scheduler_progress` accounts the replay as real extra work, so token
  conservation holds with preemption recompute.
* ProtoBridge collectives are not used (TP=1 analytical roofline); the
  collective backend for these runs is `analytical_roofline_v1`.

## 6. Benchmark results (development roofline, b10610, K=8)

The runner emits `UNSUPPORTED / DEVELOPMENT ONLY: Serving timing inputs
status=unsupported_a800_analytical_launch`; the numbers below compare
policies under one roofline configuration and are not publication
performance claims.

Setup: `burstgpt3` block `b10610` (109 requests, 569 s span, 3 074 mean
total tokens), Qwen3-4B on `nvidia_a800.yaml` with the production memory
policy, `--execution-mode accelerated`, rho grid `{8, 16, 64}`. Three
runtime adjustments were required to make policy ordering observable:

* `num_kv_blocks=25 421` x 16 tokens = 406 736 KV tokens and
  `max_num_seqs=256`, so the whole block fits and the waiting queue is
  always empty. `--max-requests 8` (K=8, matching the DBS bench grid
  `K in {1,2,8}`; the actor sidecar has `include_k=false`) caps
  concurrency instead.
* The runtime-memory-policy binding records `max_requests`, so the bench
  uses `experiment_logs/serving/policy_bench/configs/qwen3-4b-k8.json` -
  the production `qwen3-4b.json` with only `binding.max_requests` changed
  from 256 to 8.
* `rho` here is engine-level utilization (`lambda * E[total_tokens] /
  250`). With 8 slots the per-slot load is about `rho/8`; rho 8 and 16
  still left the scheduler queue nearly always at length <= 1 (fcfs, sjf
  and v10 produce identical schedules), so rho 64 is the saturated cell.

All 12 cells completed (`experiment_logs/serving/policy_bench/summary.csv`,
raw payloads under `shards/`):

| rho | policy | e2e mean | e2e p99 | TTFT mean | TTFT p99 | req/s | preemptions | prefill tokens |
|----:|:-------|---------:|--------:|----------:|---------:|------:|------------:|---------------:|
| 8   | fcfs   | 3.2318 | 9.7251 | 0.1009 | 0.3016 | 0.5455 | 0 | 274 731 |
| 8   | sjf    | 3.2318 | 9.7251 | 0.1009 | 0.3016 | 0.5455 | 0 | 274 731 |
| 8   | srpt   | 3.5458 | 10.5545 | 0.1011 | 0.3043 | 0.5449 | 41 | 477 533 |
| 8   | v10    | 3.2318 | 9.7251 | 0.1009 | 0.3016 | 0.5455 | 0 | 274 731 |
| 16  | fcfs   | 4.2889 | 13.1484 | 0.1436 | 1.0777 | 0.9310 | 0 | 274 731 |
| 16  | sjf    | 4.2879 | 13.1460 | 0.1427 | 1.1742 | 0.9310 | 0 | 274 731 |
| 16  | srpt   | 5.9337 | 18.9347 | 0.3967 | 4.3368 | 0.9250 | 63 | 588 093 |
| 16  | v10    | 4.2879 | 13.1460 | 0.1427 | 1.1742 | 0.9310 | 0 | 274 731 |
| 64  | fcfs   | 25.0675 | 49.8222 | 20.3176 | 42.5285 | 1.1158 | 0 | 274 731 |
| 64  | sjf    | 18.8343 | 60.5431 | 14.1137 | 47.6749 | 1.1128 | 0 | 274 731 |
| 64  | srpt   | 23.9967 | 71.8885 | 18.2460 | 58.4273 | 1.0058 | 58 | 534 049 |
| 64  | v10    | 20.9375 | 50.1556 | 16.1904 | 41.9681 | 1.1196 | 0 | 274 731 |

At rho 64 (all 109 requests arrive within ~21 s, sustained backlog):

* `sjf` cuts e2e mean by 24.9 % and TTFT mean by 30.5 % but worsens e2e p99
  by 21.5 %, the classic shortest-first tail trade-off.
* `srpt` only cuts mean by 4.3 % while worsening p99 by 44.3 %: its 58
  proactive preemptions replay 259 318 prefill tokens (+94.4 % over the
  trace's 274 731) and drop throughput to 1.006 req/s. The doc's
  preemption model charges the recompute, so preemption churn is directly
  visible.
* `v10` took 16.5 % off e2e mean and 20.3 % off TTFT mean, held e2e p99
  at +0.7 % over fcfs (50.1556 s vs 49.8222 s) and TTFT p99 at -1.3 %,
  and had the highest throughput (1.1196 req/s) with zero preemptions:
  the actor reordered the waiting queue without churning KV.
* `v10` and `sjf` agree to the last digit at rho 8/16 because the queue
  never holds two requests there; both are inert relative to fcfs in that
  regime. `srpt` still preempts there and is strictly worse.

Known limits: this is one trace block on CPU roofline timings; the policy
window clock advances on `plan_step(virtual_time_s)` and freezes at
`plan_step(0.0)` during the drain tail (4 finalized windows at rho 64 vs
19/11 at rho 8/16), so late-run observations do not reach the actor. The
96-cell/BurstGPT2/Azure grid is not run here (each cell costs 20-80
minutes of wall time on the shared CPU host).

## 7. Policy-map + offline-RL iteration (2026-12)

The v19 actor artifact was produced by behavior cloning only (its DBS
checkpoint has `steps == bc_steps`), so this section reruns the intended
"teacher policy map + reinforcement learning" loop natively on uni3sim.
On-policy RL is infeasible here (the DBS loop costs
`contexts x (1 + rollouts)` simulations per step; one uni3sim run is a
full subprocess), so the iteration is offline: a teacher map of fixed-knob
archetypes -> BC on the per-context winner -> advantage-weighted
regression (AWR) over all archetype rows.

Tooling (all under `scripts/bench/`):

| Script | Purpose |
| --- | --- |
| `collect_policy_episodes.py` | slice prepared blocks into short episodes, run archetypes (`--mode collect`) or actors (`--mode eval`), parse rewards, cache cells |
| `train_actor_from_episodes.py` | teacher map, BC (BCE + tanh-position MSE), AWR with `exp((R-V)/beta)` weights, warm start from v19 |
| `export_actor_npz.py` | torch -> numpy export with numpy/torch parity check |
| `bench_scheduling_policy.py` | the section-6 grid (now also accepts `--actor-npz/--actor-sidecar`) |

`record_windows: true` in the policy config makes the controller snapshot
per-window observations (147-dim features, effective knobs, `t_est`); it
is off by default and the collect mode enables it.

Regime calibration (why K=4 with full outputs):

* With capped outputs (cap 128) the roofline service of a request is
  sub-second, concurrency stays below K and every archetype schedules
  identically. `--output-cap 4096` (the block's max is 1544) restores
  ~3.6 s per request.
* `_materialize_waiting_prefix` caps `scheduler.waiting` at
  `max_requests`; with K=1 the queue never holds a second request, so
  FCFS/SJF are provably indistinguishable (a0 and a1 were bit-identical).
  K=4 gives the queue up to four candidates and reordering becomes
  observable.
* Final collect grid: `burstgpt3` block `b10610` (109 requests,
  3 074 mean total tokens), 5 contexts x 22-request episodes x arrival
  scales {8, 16} (rho ~1.5/3.1 vs capacity ~1.1 req/s), K=4, window 10 s
  (the DBS training window). 30 runs, all `ok`, 2-3 finalized windows
  each; `experiment_logs/serving/policy_bench/univ1_k4/`,
  merged episodes in `univ1_k4/merged/episodes.jsonl`.
* Archetypes (fixed knobs, preemption off for a0/a1):

| Name | gamma | cap | tau | preempt | analogue |
| --- | ---: | ---: | ---: | --- | --- |
| a0 | 0.05 | 1 | 1 | off | FCFS (boost <= 0.1 s) |
| a1 | 0.05 | 200 | 10 | off | SJF via size boost |
| a2 | 5 | 10 000 | 1 | on | SRPT via attained boost |

Episode reward (parsed from `latency_distributions` and the policy
stats, normalised by `mean_total_tokens / rate`):

```
r = -(3*e2e_mean + 0.5*e2e_p99 + 5*unfinished
      + 0.2*preempt_rate - 0.5*utilization) / service_scale
```

Teacher map: a1 won all ten (context, scale) cells; per-cell winner
rewards lie in [-2.06, -1.17] and the a1 margin over a0 is 0.03-0.44.
a2 (preemption) is last everywhere - the recompute charge in the cost
model makes proactive preemption a net loss at these loads, matching
section 6's rho-64 srpt result.

Training (warm start `runs_rl/gauss8_v19/model_bc.pt`, 8 train / 2 val
keys):

* BC, 300 steps: val position MSE 0.0024, preempt BCE 5.7e-6,
  preempt accuracy 1.0 - an almost exact clone of the a1 winner.
* AWR, 200 steps, beta = 0.5*std(R) = 0.224, weights clipped to
  [0.05, 20] (max 4.70): val position MSE 0.371. Because every winner
  is the same archetype, the weighted regression averages *positions*
  across a0/a1/a2 rows and dilutes the teacher: at rho 64 the BC-only
  actor decodes to (0.0501, 184.8, 6.93) ~ the a1 winner (0.05, 200, 10),
  while the AWR actor decodes to (0.0508, 8.64, 2.86).

Artifacts: `runs_rl/gauss8_univ1/` (BC+AWR, `model.pt` + `np/`) and
`runs_rl/gauss8_univ1_bc/` (BC only); numpy/torch parity <= 1e-6 for
both.

Evaluation (K=4, window 10 s, same collector; rewards as above):

1. Held-out block `burstgpt3/b5280`, 4 contexts x scales {8, 16}: the
   block's requests are small (1 249 mean tokens), utilization stays at
   0.13-0.28 and the waiting queue at length <= 1, so all three actors
   schedule identically (mean reward v19 -0.4591, univ1 -0.4580,
   univ1_bc -0.4591). Underloaded cells carry no signal; kept as a
   sanity check only.
2. In-regime comparison `burstgpt3/b10610` rho 64, K=8, full block
   (same protocol as section 6):

| policy | e2e mean | e2e p99 | TTFT mean | req/s | preemptions | windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fcfs | 25.0675 | 49.8222 | 20.3176 | 1.1158 | 0 | 4 |
| sjf | 18.8343 | 60.5431 | 14.1137 | 1.1128 | 0 | 4 |
| srpt | 23.9967 | 71.8885 | 18.2460 | 1.0058 | 58 | 4 |
| v19 (BC-only, DBS) | 20.9375 | 50.1556 | 16.1904 | 1.1196 | 0 | 4 |
| univ1 (BC+AWR) | 21.4769 | 50.4787 | 16.7128 | 1.1240 | 0 | 9 |
| univ1_bc (BC-only) | 19.1522 | 52.7414 | 14.4090 | 1.1076 | 0 | 9 |

   `univ1_bc` cuts e2e mean by 8.5 % vs v19 and 23.6 % vs fcfs, lands
   within 1.7 % of sjf while keeping p99 12.9 % below sjf, and decodes
   to knobs (0.050, 185, 6.9) - the a1 winner. The AWR blend is 12.1 %
   worse than its BC-only sibling: with 30 episodes / 10 keys the
   weighted regression dilutes the unanimous teacher.
3. Cross-source held-out `azure/b336` (prefill-heavy: 1 841 mean total,
   112 mean output), 2 contexts x 128-request episodes x scales
   {0.1, 1.0}, 2 finalized windows per cell:

| actor | mean reward | mean e2e | mean p99 |
| --- | ---: | ---: | ---: |
| v19 | -3.2089 | 5.442 | 14.893 |
| univ1 (BC+AWR) | -3.5014 | 5.921 | 15.766 |
| univ1_bc (BC-only) | -3.2268 | 5.503 | 14.792 |

   The a1-style size boost buys nothing on prefill-dominated traffic
   (input length is a weak cost signal there), so the BC-only actor ties
   v19 cell-by-cell (3 of 4 cells marginally better, mean p99 slightly
   lower) and the AWR blend loses ~2-4 %. The learned map is
   workload-specific, as expected from a b10610-trained teacher.

Recommendations and limits:

* Deploy `univ1_bc` for output-heavy BurstGPT3-like workloads; keep v19
  as the cross-source default. The AWR artifact needs far more episodes
  (or on-policy rollouts) before it can pay for its variance. Section 8
  qualifies the first clause: the `univ1_bc` edge is specific to the
  K=8 full-block regime; in the K=4 episode protocol it loses to v19 at
  every discriminating scale and falls below fcfs at the heaviest load.
* The teacher map contains only 10 (context, scale) keys and 30
  episodes; this bounds the BC/AWR statistics and is the main blocker
  for AWR.
* Collect uses K=4 to make the waiting queue deep enough to reorder,
  while the section-6 grid runs K=8 with `include_k=false`; per-window
  knobs transfer, absolute feature scales do not change the winner.
* The window clock freezes during drain tails (windows 4-9 above), so
  tail behavior is scheduled with the last decided knobs.
* b5280 is too light to discriminate actors at this K; a dense held-out
  BurstGPT2/Azure block with output-heavy requests would be a better
  generalization probe.

## 8. Load-intensity sweep of the actor artifacts (2026-12-14)

Section 7 ranks the actors on one saturated cell per protocol (rho 64,
K=8). This sweep measures the ranking across loads with the K=4
collector protocol on `burstgpt3/b10610`: 3 contexts (trace offsets
0 / 44 / 87, 22 requests each), arrival scales {2, 4, 8, 32} (episode
lambda ~0.4 / 0.8 / 1.5 / 6.1 req/s vs capacity ~1.1 req/s at 3.6 s
service, K=4, full outputs, window 10 s). Candidates: `a0` (fixed-knob
FCFS anchor, collect mode), `v19`, `univ1` (BC+AWR) and `univ1bc` (BC
only), eval mode. 48 cells, all `ok`, zero preemptions anywhere.

Protocol check: eval-mode `univ1bc` reproduces collect-mode `a1`
bit-for-bit on the shared `c02_s8` episode (reward
-1.6016415123710586, e2e 6.140421396912739), so actor and archetype
runs are directly comparable.

Per-scale means over the 3 contexts
(`experiment_logs/serving/policy_bench/univ1_load/summary_by_scale.csv`):

| scale | actor | reward | e2e mean | e2e p99 | TTFT mean | TTFT p99 | util |
| ----: | :---- | -----: | -------: | ------: | --------: | -------: | ---: |
| 2  | all four | -0.9436 | 2.992 | 8.212 | 0.103 | 0.283 | 0.211 |
| 4  | a0       | -0.9993 | 3.405 | 9.188 | 0.148 | 0.575 | 0.369 |
| 4  | v19      | -0.9993 | 3.405 | 9.188 | 0.148 | 0.575 | 0.369 |
| 4  | univ1    | -0.9992 | 3.404 | 9.186 | 0.147 | 0.575 | 0.369 |
| 4  | univ1bc  | -0.9992 | 3.404 | 9.186 | 0.147 | 0.575 | 0.369 |
| 8  | a0       | -1.4869 | 5.149 | 12.958 | 1.632 | 5.114 | 0.496 |
| 8  | v19      | **-1.3781** | 4.673 | 13.020 | 1.158 | 4.634 | 0.503 |
| 8  | univ1    | -1.3939 | 4.701 | 13.233 | 1.182 | 4.911 | 0.504 |
| 8  | univ1bc  | -1.4025 | 4.727 | 13.330 | 1.198 | 5.272 | 0.509 |
| 32 | a0       | -2.3834 | 7.676 | 20.268 | 4.125 | 12.506 | 0.523 |
| 32 | v19      | **-2.2350** | 7.044 | 20.274 | 3.486 | 12.414 | 0.518 |
| 32 | univ1    | -2.4808 | 8.143 | 19.940 | 4.579 | 11.883 | 0.534 |
| 32 | univ1bc  | -2.4864 | 8.171 | 19.871 | 4.605 | 11.831 | 0.532 |

Readings:

* At s2 and s4 (underload / near capacity) all four are identical
  (bit-exact at s2, within 1e-4 at s4): the waiting queue never holds
  more than one request, so there is nothing to reorder.
* At s8 (lambda ~1.5, saturated) every learned policy beats fcfs:
  v19 -1.3781 > univ1 -1.3939 > univ1bc -1.4025 > a0 -1.4869.
  `univ1bc` improves on fcfs by 0.084, the direction the section-7
  teacher map trained for, and `v19` is 0.024 ahead of it (e2e mean
  4.673 vs 4.727, TTFT 1.158 vs 1.198).
* At s32 (lambda ~6.1; all 22 requests arrive within ~3.5 s, backlog
  ~18) v19 wins (-2.2350, e2e 7.044) while both section-7 actors fall
  below fcfs on e2e mean (8.14 / 8.17 vs 7.68) though slightly ahead on
  p99 (19.9 vs 20.3). The a1-style boosts were trained only at scales
  {8, 16}; s32 is extrapolation, and the graded boost degrades there.
* 12-cell overall reward: v19 -1.3890, a0 -1.4533, univ1 -1.4544,
  univ1bc -1.4579 - i.e. averaged over the load grid the new actors
  are fcfs-level and v19 is the only consistent improvement.

Mechanism (sorted per-request e2e, `c00_s32`): `v19` decodes to cap
~9.6e3 s with tau ~0.2 s, so its boost collapses to ~0 for predicted
sizes above ~150 tokens - the ten shortest predicted requests jump the
queue (first ten latencies 0.15-1.9 s) and long jobs keep arrival
order (band 4.5-7.2 s, top 21.1 s). `univ1bc` (cap ~185 s, tau ~7)
keeps a positive boost for every size, so the whole queue re-sorts on
the noisy 32-bin predictor; long-vs-long inversions inflate the middle
band (6.4-10.1 s) while shaving the very top (19.4 s vs 21.1 s). The
reward weights the body 3:0.5, so confident-short-first front-loading
wins. This suggests the boost should widen the short/long contrast
rather than reorder long jobs among themselves.

Regime caveat: the ranking reverses the section-7 rho-64/K=8 result
(`univ1bc` 19.15 vs v19 20.94 e2e) at every discriminating scale of
the K=4 episode grid. Absolute rankings are protocol-dependent; the
K=8 full-block cell is closer to production, but nothing here shows
the `univ1_bc` edge surviving above its training load range. Keep v19
as the all-load default; retrain on a scale grid that includes rho > 3
before generalizing the learned map, and treat `univ1_bc` as validated
only for the K=8 output-heavy cell it was measured on.

## 9. The UniBoost paper baseline on uni3sim (2026-12-14)

> Historical note: this section records the first port, which keyed
> both prefill and decode boosts on attained work tokens. The port was
> later corrected to the DistBoost paper semantics (prefill boost uses
> the known prompt length, decode is FCFS by decode-queue entry time);
> see section 13. The numbers below are kept for provenance and should
> not be compared against the corrected policy.

The DBS `BoostPolicy` was ported as a fifth policy (`uniboost`) so the
learned actors can be compared against the published baseline on the
same simulator. Additions only (no behavior change to existing
policies): `src/serving/schedule/policy/keys.py`
(`uniboost_boost`/`uniboost_key`: key = arrival -
boost_scale * b_gamma(quantize(attained_work, 256) / rate),
b_gamma(w) = ln(1/(1-e^{-gamma w})) / gamma); `controller.py`
(`_attained_work_tokens` = retained total num_computed_tokens across
preemption, gamma tracked by the DBS eq9 window estimator with
obs=service = total_tokens/rate, beta=0.2, lookback 12 windows,
q99/q95, init 0.1, clip [1e-5, 10], smoothed; preemptive mode with
hysteresis 0.1 and MemGuard bin-eligibility using the same attained
work); allowlists in `backend/vllm.py`,
`evaluation/serving/simulation/simulation_runner.py`,
`scripts/bench/bench_scheduling_policy.py` and
`scripts/bench/collect_policy_episodes.py`. Four unit tests added
(44 total, all green).

rho-64 / K=8 full-block cell (same protocol as section 7), UniBoost
row added to the five-way table:

| policy | e2e mean | e2e p99 | TTFT mean | TTFT p99 | req/s | preempt | prefill tokens |
| :----- | -------: | ------: | --------: | -------: | ----: | ------: | -------------: |
| fcfs     | 25.0675 | 49.8222 | 20.3176 | 42.5285 | 1.1158 | 0  | 274,731 |
| sjf      | 18.8343 | 60.5431 | 14.1137 | 47.6749 | 1.1128 | 0  | 274,731 |
| srpt     | 23.9967 | 71.8885 | 18.2460 | 58.4273 | 1.0058 | 58 | 534,049 |
| uniboost | 27.1552 | 54.4338 | 21.7010 | 45.4103 | 1.0655 | 56 | 420,644 |
| v19      | 20.9375 | 50.1556 | 16.1904 | 41.9681 | 1.1196 | 0  | 274,731 |
| univ1bc  | 19.1522 | 52.7414 | 14.4090 | 40.9096 | 1.1076 | 0  | 274,731 |

Reading: on this trace UniBoost is the worst policy on e2e mean
(27.16, +8.3% over fcfs) and TTFT (21.70, +6.8%), while throughput
drops 4.5% and TPOT rises 66% (0.0136 vs 0.0082) because 56
preemptions re-prefill 420,644 tokens, +53% over the 274,731 the
trace needs. Its gamma converged to ~1.0 (boost at arrival ~0.45 s,
collapsing to ~0 above ~1k attained tokens), so waiting requests are
ordered near-FCFS and the 0.1 s preemption margin keeps firing between
near-tied keys - FCFS ordering plus SRPT-style recompute churn. It
still beats srpt on p99 (54.4 vs 71.9) and throughput, i.e. the
preemption cost is why srpt-style policies lose here; UniBoost shares
the preemption mechanism but not srpt's accuracy. Causality caveat:
the replay is driven by the roofline cost model (status
`unsupported_a800_analytical_launch`), and the gamma estimator sees
tokens/rate service samples rather than wall-clock service - the
published ordering is not claimed; the cell is a fair same-simulator
baseline with the baseline's own equations.

K=4 episode grid (section-8 protocol, 3 contexts x 4 scales; 12 cells):

| scale | reward | e2e mean | e2e p99 | TTFT mean | TTFT p99 | util | preempt |
| ----: | -----: | -------: | ------: | --------: | -------: | ---: | ------: |
| 2  | -0.9749 | 3.020 | 8.212  | 0.103 | 0.283 | 0.211 | 2.7 |
| 4  | -1.1838 | 3.609 | 9.536  | 0.154 | 0.625 | 0.368 | 13.0 |
| 8  | -1.9203 | 5.848 | 14.828 | 1.029 | 4.022 | 0.464 | 19.3 |
| 32 | -2.8651 | 8.551 | 22.237 | 2.457 | 8.759 | 0.482 | 21.0 |
| all | -1.7360 | 5.257 | 13.703 | 0.936 | 3.422 | 0.381 | 14.0 |

Readings: UniBoost ranks last on reward at every scale (12-cell mean
-1.7360 vs v19 -1.3890, a0 -1.4533, univ1bc -1.4579). Even at s2 -
underload, where all other policies are bit-identical because waiting
never exceeds one - it loses 0.031 reward and preempts 2.7 times per
episode: the 0.1 s margin fires between near-tied keys although
reordering cannot help, and every preemption pays replay. Its one
genuine win is TTFT (all-cell mean 0.936 vs 1.224 for v19; at s32 2.46
/8.76 vs 3.49/12.41): preempt-restart lets fresh requests begin
immediately. The recompute then shows up as lower utilization (0.381
vs 0.401 overall; 0.464 vs 0.503 at s8) and a heavier body (e2e mean
+25% vs v19 at s8, p99 +14%), consistent with the rho-64 mechanism:
gamma -> ~1 flattens the boost so ordering degenerates to near-FCFS,
and the preemption margin converts near-ties into churn.



## 10. Three datasets, one protocol (2026-12-14)

The baselines were re-run per data source on a common K=4 episode
protocol (k4 memory policy, window 10 s, rate 250 tok/s, output cap
4096, policy set fcfs/sjf/srpt/uniboost/v19/univ1bc). Collector
additions: archetypes `fcfs`, `sjf`, `srpt` (sjf/srpt reuse the bench
predictor config; fcfs passes no policy config because the backend
rejects one). 44 unit tests stay green.

### burstgpt3 / b10610 (3 contexts x 22 req, scales 8/32; 6 cells/policy)

| policy | reward | e2e mean | e2e p99 | TTFT mean | TTFT p99 | TPOT mean ms | TPOT p99 ms | util | preempt |
| :----- | -----: | -------: | ------: | --------: | -------: | -----------: | ----------: | ---: | ------: |
| fcfs | -2.0532 | 7.001 | 16.182 | 3.447 | 9.974 | 6.58 | 14.03 | 0.520 | 0 |
| sjf | -1.8306 | 5.811 | 17.310 | 2.283 | 9.291 | 6.45 | 13.60 | 0.500 | 0 |
| srpt | -2.0651 | 6.168 | 18.795 | 2.211 | 10.459 | 7.17 | 13.83 | 0.473 | 8.2 |
| uniboost | -2.3927 | 7.199 | 18.533 | 1.743 | 6.391 | 27.14 | 233.49 | 0.473 | 20.2 |
| v19 | **-1.8065** | 5.859 | 16.647 | 2.322 | 8.524 | 6.45 | 13.75 | 0.511 | 0 |
| univ1bc | -1.9444 | 6.449 | 16.600 | 2.901 | 8.552 | 6.54 | 13.92 | 0.520 | 0 |

v19 leads on reward; sjf is 0.024 behind (better mean e2e by 0.8%,
worse p99 by 4.0%); srpt and uniboost lose through preemption churn
(8.2 / 20.2 preemptions per episode); uniboost has the worst e2e mean
(7.199) but the best TTFT (1.743), the preempt-restart signature.
univ1bc is mid-pack (mean e2e 6.449) - consistent with section 8's
regime caveat.

### burstgpt2 / b2880 (3 contexts x 128 req, scales 16/64; 6 cells/policy)

| policy | reward | e2e mean | e2e p99 | TTFT mean | TTFT p99 | TPOT mean ms | TPOT p99 ms | util | preempt |
| :----- | -----: | -------: | ------: | --------: | -------: | -----------: | ----------: | ---: | ------: |
| fcfs | -1.6139 | 0.486 | 0.924 | 0.445 | 0.849 | 6.46 | 9.08 | 0.526 | 0 |
| sjf | -1.6734 | 0.467 | 1.141 | 0.427 | 1.032 | 6.52 | 9.01 | 0.510 | 0 |
| srpt | -1.6734 | 0.467 | 1.141 | 0.427 | 1.032 | 6.52 | 9.01 | 0.510 | 0 |
| uniboost | -1.6139 | 0.486 | 0.924 | 0.445 | 0.849 | 6.46 | 9.08 | 0.526 | 0 |
| v19 | -1.6139 | 0.486 | 0.924 | 0.445 | 0.849 | 6.46 | 9.08 | 0.526 | 0 |
| univ1bc | -1.6139 | 0.486 | 0.924 | 0.445 | 0.849 | 6.46 | 9.08 | 0.526 | 0 |

fcfs, uniboost, v19 and univ1bc are bit-identical in every cell; sjf
and srpt are bit-identical to each other and 0.06 reward worse.
Mechanism: this trace predicts outputs of ~4-8 tokens (predictor bin
means), so every boost term is effectively constant across requests -
v19/univ1bc collapse to key = arrival - const (exact FCFS), UniBoost
quantizes every attained work to the same 256-token bin (constant
~23 s boost, no preemption), and srpt never preempts because victims
need attained response tokens > 0 while the traffic is 97% prefill.
The boost has no size signal here, and the learned map degrades to
FCFS with zero cost - SJF's reordering, by contrast, buys 3.8% mean
but costs 23.6% p99.

Provenance of the short lengths (checked against the raw source): the
released `data/BurstGPT_2.csv` is bimodal - 57.6 % of its 3.86 M
requests have exactly 7 response tokens (2.22 M of 3.78 M `API log`
rows; `Conversation log` rows are not affected), overall mean 35, p99
478, max 12 472.  Block 2880 (the 1/3-slot block of the 600 s grid)
falls on a 2902-request flood window whose output mean is 7.04 and
whose 7-token share is 66 %; its mean sits at the 4.5th percentile of
the 4352 windows with >= 20 requests (median window mean 38.5, p90
314.4; 15 % of windows have mean <= 10).  The conversion is faithful
(`Request tokens` -> input, `Response tokens` -> output, verbatim) -
the block simply samples an extreme tail of the workload mix, so this
dataset's numbers characterize the 7-token flood regime, not average
BurstGPT_2.  Block 4460 (286 req, output mean 46.3, p90 87, max 794)
is a mixed window from the same source if a less extreme sample is
wanted.

### azure / b336 (2 contexts x 128 req, scales 0.1/1.0; 4 cells/policy)

| policy | reward | e2e mean | e2e p99 | TTFT mean | TTFT p99 | TPOT mean ms | TPOT p99 ms | util | preempt |
| :----- | -----: | -------: | ------: | --------: | -------: | -----------: | ----------: | ---: | ------: |
| fcfs | -3.3117 | 5.838 | 13.987 | 5.161 | 12.040 | 7.16 | 20.05 | 0.481 | 0 |
| sjf | -3.2681 | 5.463 | 15.572 | 4.787 | 12.746 | 7.31 | 25.57 | 0.479 | 0 |
| srpt | -3.2681 | 5.463 | 15.572 | 4.787 | 12.746 | 7.31 | 25.57 | 0.479 | 0 |
| uniboost | -5.0999 | 8.451 | 20.261 | 6.833 | 16.485 | 95.31 | 1486.48 | 0.383 | 95.8 |
| v19 | **-3.2089** | 5.442 | 14.893 | 4.769 | 12.345 | 7.07 | 19.87 | 0.479 | 0 |
| univ1bc | -3.2268 | 5.503 | 14.792 | 4.827 | 12.303 | 7.39 | 22.20 | 0.479 | 0 |

v19 is best on reward and on mean e2e/TTFT; univ1bc second and slightly
better on p99. sjf/srpt tie (srpt: prefill-dominant traffic keeps
attained response at 0, so it never preempts). uniboost collapses:
95.8 preemptions per 128-request episode, e2e +55% vs v19, the worst
cell everywhere except nothing. This is the prefill-heavy regime where
attained-work boosts and preemption replay are maximally harmful.

Cross-dataset reading: the current actors are never worse than fcfs
(b10610 -12.0% mean e2e, azure -6.8%, b2880 identical), keep SJF-level
means with better tails on b10610/azure, and degrade exactly to FCFS
when the size signal vanishes. UniBoost is last or tied-last on every
dataset; srpt-style preemption loses wherever outputs are short.

### 10.1 TPOT and the two-level control in v19

TPOT is reported per episode as `(e2e - ttft) / output_tokens` over
requests with output > 0 (the simulator's `tpot_s` distribution); the
tables show the mean of per-cell means and of per-cell p99s. TPOT is an
evaluation metric only - it is not in the training reward.

Decode share of e2e tells you where TPOT can matter: b10610 67-82 %
(scale 8) / 41-54 % (scale 32); azure 37-44 % (0.1) / ~7 % (1.0, prefill
dominated); b2880 ~8 % (outputs of ~7 tokens, TPOT pinned at step cost).

v19's key is `k = arrival - min(b0(a), cap * exp(-p_hat / (rate*tau)))`
with `b0(a) = -ln(1 - F_mix(a_resp)) / gamma` (cdf clipped at 1e-12, so
`b0(0) = 27.63/gamma ~ 543 s` for gamma ~ 0.0509). Two distinct control
levels feed it:

* per-request decode prediction: `p_hat = predictor(input_len)` (32-bin
  table; b10610 bin means 57-1501 tokens, azure 20-272, b2880 1.4-20)
  enters the exponential damping. With the actor's learned `(cap, tau)`
  this makes a two-tier key: predictions below
  `p* = rate*tau*ln(cap/b0)` all receive the same floor boost `b0`
  (arrival order preserved among them), predictions above it get a
  smoothly decaying boost (ordered behind and among themselves by
  predicted decode length). Learned values: v19 gamma ~ 0.0509,
  cap ~ 9590-9690, tau 0.155-0.456 s (b10610) / 0.072-0.182 s (azure)
  / 0.219 s (b2880) -> p* 111-329 tokens (b10610), 52-131 (azure),
  158 (b2880).
* distribution-level parameter optimization: the per-window actor
  observes the whole workload's arrival/service statistics and emits
  (gamma, cap, tau, preempt, t_est) plus the Gauss8 mix. It is trained
  offline over the archetype reward landscape (BC, plus AWR for univ1),
  i.e. the knobs are optimized for the aggregate metric distribution,
  not per request. In these non-preemptive episodes all queued requests
  have `a_resp = 0`, so the survival term reduces to the shared floor
  `b0`; the mixture's dynamic part only bites on partially-served
  requests (preempt/re-queue paths). The live distribution adaptation is
  therefore carried by the window-level knobs: b2880 episodes finalize
  no window and run on the initial decide (t_est = 1.0, constant
  knobs), b10610/azure episodes re-decide each 10 s (tau tracks the
  observed service scale, t_est 0.4-2.4 s).

TPOT results: b10610 v19 6.45 / 13.75 ms vs fcfs 6.58 / 14.03, sjf
6.45 / 13.60, srpt 7.17 / 13.83, uniboost 27.14 / 233.49; azure v19
7.07 / 19.87 vs fcfs 7.16 / 20.05, sjf 7.31 / 25.57, univ1bc
7.39 / 22.20, uniboost 95.31 / 1486.48; b2880 all 6.46-6.52 / 9.0-9.1.
Reading:

* v19 matches or beats fcfs on TPOT mean and p99 on every dataset, and
  is the aggregate TPOT winner on azure. The gain comes from decode
  cohort composition: short predicted decodes are started early and
  finish before the next cohort forms, and predicted-long decodes are
  demoted so they do not co-reside with fresh prefill bursts; there are
  no preemptions, so no replay spikes (uniboost's 1.5 s TPOT p99 on
  azure is pure replay).
* SJF keeps a good TPOT mean (it also serves shorts first) but its full
  reordering costs decode-tail latency: azure TPOT p99 25.6 vs 19.9 ms
  (35.9 vs 20.7 at scale 0.1); at scale 1.0 SJF's p99 is lower
  (15.2 vs 19.0) yet its e2e mean and p99 are worse - a mean-tail trade
  v19 avoids.
* b2880 is the fixed point: every prediction (<= 20 tokens) lies below
  p* for both actors, boost is a constant, the key degenerates to
  arrival (bitwise FCFS), and TPOT is invariant at 6.5 ms. Demoting
  predicted-long requests would be harmful there (SJF's p99 e2e +23.6 %,
  TPOT p99 9.01 vs 9.08 only marginal), so the learned knobs' target
  and FCFS coincide.
* univ1bc sits between: on b10610 cap (190) < b0 (552), so the cap term
  always binds and boost sweeps 92-190 s with predicted size - a mild
  SJF tilt; on b2880 its cap (1177) > b0 with tau ~ 9.85 s puts every
  prediction below p* ~ 1860 tokens, so it also degenerates to exact
  FCFS. This is why its azure TPOT p99 (22.2) lands between v19 and
  SJF.

## 11. MemGuard audit and ablation (2026-12-14)

> Historical note: this audit and ablation were performed before the
> uniboost key was corrected to prompt-length prefill boost / decode
> FCFS (section 13). The MemGuard quantization helper and the
> `uniboost_nomg` switch remain valid, but the attained-work key
> description below is superseded for prefill requests and for decode
> requests, which are now FCFS.

Audit request: check whether the `uniboost` port implements the DBS
BoostPolicy's MemGuard, add it if missing, and re-run the comparison.

Finding: MemGuard was already implemented and matches the DBS reference
(`src/dbs/policies/boost.py`, `memguard.py`, `sim/engine.py`):

* key = `arrival - b_gamma(quantize(attained_work, 256) / rate)` with
  `quantize(w,k) = k * 2**floor(log2(max(w,k)/k))`
  (`keys.py` `uniboost_boost`); gamma from the DBS eq9 window estimator;
* victim eligibility: a running request is preemptible only after its
  work-token attained crosses `mem_next = next_threshold(attained, 256)`
  (`controller.py` `_sync_running`/`_maybe_preempt`). Fresh requests
  start at `next_threshold(0) = 256` (DBS `on_dispatch` at attained 0);
  after a preemption the retained work-token charge is kept in the
  attained map (`_preempt`, lines 435-440) so the re-dispatch threshold
  is `next_threshold(retained work)`, matching DBS `on_dispatch` on the
  same attained-work clock as the key;
* 0.1 s key hysteresis, `preempt` switch, no quota (DBS two-part rule).

The only divergence was for the non-MemGuard arm: DBS
`BoostPolicy(use_memguard=False)` uses the vanilla gamma-boost key
`max(attained, bin)` (continuous decay, no bin freeze) and treats all
running requests as eligible, while the port always quantized. A
`memguard` switch was added to `uniboost_boost`/`uniboost_key`
(`keys.py`) and passed from the controller, plus a new collector
archetype `uniboost_nomg` (`{"policy": "uniboost", "preempt": true,
"use_memguard": false}`). Default path is unchanged: 44 unit tests
pass, and the parity smoke (b10610 c00 s8, k4) is bit-identical in
reward/metrics/knobs to the previous run. Every `uniboost` row in
sections 9-10 already used MemGuard ON (the b10610 table mean
-2.3927 / 20.2 preemptions is exactly this ablation's ON arm).

Ablation protocol: same K=4 collector (k4 memory policy, 10 s window,
rate 250, cap 4096), cells `uniboost` vs `uniboost_nomg`; the nomg
logs confirm `"use_memguard": false`. Aggregate over cells:

| dataset | arm | cells | mean reward | e2e mean | preempt/cell | util | TPOT mean ms |
| :------ | :-- | ----: | ----------: | -------: | -----------: | ---: | -----------: |
| b10610 (3x22, s8/s32) | uniboost | 6 | -2.3927 | 7.199 | 18-22 | 0.450-0.496 | 12.7-51.2 |
| b10610 | uniboost_nomg | 6 | -2.7312 | 8.080 | 22-32 | 0.428-0.471 | 9.6-44.6 |
| b2880 (3x128, s16/s64) | uniboost | 6 | -1.6139 | 0.486 | 0 | 0.443-0.557 | 6.2-6.9 |
| b2880 | uniboost_nomg | 6 | -4.1809 | 1.058 | 109-121 | 0.278-0.344 | 25.6-27.0 |
| azure (2x128, s0.1/s1) | uniboost | 4 | -5.0999 | 8.451 | 94-98 | 0.361-0.413 | 76.7-110.0 |
| azure | uniboost_nomg | 4 | -8.4158 | 13.898 | 161-173 | 0.274-0.304 | 115.6-155.2 |
| b4460 (2x128, s64/s256) | uniboost | 4 | -7.3210 | 2.815 | 3 | 0.634-0.688 | 5.6-5.9 |
| b4460 | uniboost_nomg | 4 | -10.3109 | 3.836 | 167-214 | 0.532-0.547 | 8.7-10.6 |

MG ON beats MG OFF in 20/20 cells on reward, e2e and preemption count.
b2880 detail (0 preemptions ON, 109-121 OFF): c00 s16 -0.5111 (e2e
0.197, util 0.443) vs -2.8955 (e2e 0.732, 115 pre, util 0.278); c02 s64
-2.5097 (e2e 0.703) vs -5.1036 (e2e 1.283, 112 pre).

Mechanism: with MemGuard the quantized boost is frozen inside each
geometric bin (256, 512, 1024, ...) - a running request in bin 256 has
the same boost as a fresh waiter, so arrival order holds until the
request crosses the next boundary, where its boost drops by ln(2)/gamma
seconds at once (13.9 s at gamma 0.05, 1.4 s at gamma 0.5) and only
then can a waiter displace it (hysteresis 0.1 s). Without MemGuard the
boost decays continuously past `max(attained, 256)`: on b4460/azure/
b10610 91-99% of prompts already put attained work above 256 right
after prefill, so every running request's key falls below fresh
waiters by more than 0.1 s and all are eligible - repeated evict +
re-prefill churn. b2880 is the extreme: 7-token responses never cross
bin 256 with MemGuard (0 preemptions, exact FCFS), whereas the
continuous key still fires on every arrival (109-121 preemptions per
128-request episode, util 0.44-0.56 -> 0.28-0.34, TPOT 6.5 -> 26 ms).
The b10610 gain is smaller (work-mean reward -2.39 vs -2.73) because
its 1.2-2.3k-token prompts make the 256-token gate pierce-through for
most requests; the eq9 gamma estimator also partly compensates by
drifting higher (nomg gamma 0.85-3.79 vs 0.44-2.87).

## 12. Representative b4460 block: full seven-policy comparison (2026-12-14)

b2880 is a 7-token flood window (section 10 provenance), so its
policies collapse to FCFS. The prepared alternative block b4460 (286
requests, output mean 46.3, median 7, p90 87, max 794; two 128-request
contexts, mean input ~343, spans 105 s and 379 s) was run with the
same K=4 protocol at scales 64 and 256 (2 contexts x 2 scales = 4
cells per policy; output cap 4096, k4, archetypes fcfs/sjf/srpt/
uniboost/uniboost_nomg and eval actors v19/univ1bc).

| policy | mean reward | e2e mean | TTFT mean | TPOT mean ms | TPOT p99 ms | preempt | util |
| :----- | ----------: | -------: | --------: | -----------: | ----------: | ------: | ---: |
| sjf | **-7.1160** | 2.801 | 2.578 | 5.26 | 7.30 | 0-0 | 0.569-0.695 |
| srpt | -7.1633 | 2.809 | 2.581 | 5.33 | 8.31 | 0-1 | 0.567-0.695 |
| v19 | -7.1841 | 2.888 | 2.665 | 5.20 | 7.48 | 0 | 0.570-0.694 |
| uniboost (MG) | -7.3210 | 2.815 | 2.508 | 5.73 | 21.43 | 3-3 | 0.634-0.688 |
| fcfs | -7.4098 | 2.963 | 2.740 | 5.14 | 7.31 | 0 | 0.693-0.711 |
| univ1bc | -7.4098 | 2.963 | 2.740 | 5.14 | 7.31 | 0 | 0.693-0.711 |
| uniboost_nomg | -10.3109 | 3.836 | 3.314 | 9.59 | 57.88 | 167-214 | 0.532-0.547 |

Per-cell rewards (c00 s64, c00 s256, c01 s64, c01 s256): fcfs
-7.4570/-8.9972/-5.7042/-7.4811; sjf -6.9651/-8.2499/-5.8380/-7.4110;
srpt -7.0413/-8.3631/-5.8380/-7.4110; uniboost
-7.1991/-8.3910/-6.1069/-7.5869; v19 -7.0172/-8.5506/-5.7048/-7.4639;
univ1bc identical to fcfs in every cell; uniboost_nomg
-10.1351/-11.0172/-9.3457/-10.7455.

Readings:

* On a non-flood block the ranking is informative: sjf (-7.116) <
  srpt (-7.163) < v19 (-7.184) < uniboost with MemGuard (-7.321) <
  fcfs = univ1bc (-7.410) << uniboost without MemGuard (-10.311).
* univ1bc is bit-identical to fcfs here: its cap (1177) exceeds
  b0 = 27.63/gamma and its tau (9.85 s) puts p* ~ 1860 tokens, above
  every prediction (max ~794), so its key degenerates to arrival
  exactly as on b2880.
* v19 gains on c00 (e2e 2.846 vs 2.997 at s64; 3.450 vs 3.602 at s256,
  p99 5.505 vs 6.171) and ties fcfs on c01 (-5.7048 vs -5.7042; its
  knobs on c01 give p* ~ 29 tokens but the schedule is arrival-like at
  this load). sjf leads because the bimodal output (median 7, mean 45)
  rewards size ordering at low preempt cost; v19 keeps its no-preempt
  guarantee and better TPOT mean/p99 than uniboost (5.20/7.48 vs
  5.73/21.43 ms; uniboost's TPOT p99 is replay from its 3 preemptions).
* MemGuard keeps uniboost at 3 preemptions (reward -7.321, close to
  fcfs); disabling it produces 167-214 preemptions, e2e mean 3.836 vs
  2.815, util 0.54 vs 0.63-0.69, TPOT p99 57.9 vs 21.4 ms.
  b4460 confirms the b2880 ablation on a block where tokens are not
  degenerate.
* Caveats: c00 spans 105 s and c01 379 s (non-stationary arrival
  density), and the s64/s256 rescaling only shifts absolute latency;
  treat this block as one representative point, not a replacement for
  the three-dataset protocol.

## 13. Corrected UniBoost semantics and PD phase comparison (2026-12-15)

### 13.1 Paper alignment

The earlier uniboost port in sections 9-12 keyed both phases on attained
work. The DistBoost paper (`DBS/2606.18431v1.pdf`) uses:

* Eq. 2: `b_gamma(w) = (1/gamma) * ln(1 / (1 - exp(-gamma*w)))`, `gamma > 0`.
* Eq. 3 prefill key: `phi_pre_i = a_i - b_gamma(s_i^pre)`, where
  `s_i^pre` is the known prompt/prefill service length.
* Eq. 4 decode key: `phi_dec_i = a_i^dec`, i.e. FCFS by decode-queue
  entry time (no length boost in decode).
* MemGuard (Algorithm 1): quantize `w` into geometric bins
  `k * 2^floor(log2(max(w, k) / k))` with `k = 256`; the `uniboost_nomg`
  ablation replaces this with `max(w, 256)`.
* Gamma estimator (Eq. 9): `ln(5) / (q99 - q95)` over recent service
  windows (`obs = service = total_tokens / rate`, `beta = 0.2`,
  `lookback = 12`, initial 0.1, clip `[1e-5, 10]`).

`src/serving/schedule/policy/keys.py` now implements
`uniboost_boost(prefill_tokens)` (quantize prompt tokens, convert to
seconds via `rate`, then evaluate `b_gamma`) and
`uniboost_key(arrival, prefill_tokens) = arrival - boost`.
`uniboost_decode_key(decode_entry)` returns the raw decode-queue entry
time. In `controller.py`, `_decode_entry` is recorded when a request
finishes its prompt (colocated) or is admitted with
`num_computed_tokens == input_tokens` (PD decode-only), survives
preemption, and drives the decode key; uniboost preemption skips decode
requests and may preempt prefills.

### 13.2 Native deployment support and compact two-scenario grid

uni3sim already implements both required deployment topologies:

* `pd_disagg` (`src/serving/deployment/pd_disagg.py`): worker pools carry
  only `prefill` or `decode` roles, and every prefill-engine to
  decode-engine pair has exactly one `kv` transfer route.
* `colocated` (`src/serving/deployment/colocated.py`): the native
  PD-colocated mode, where a single `main` pool with
  `backend_role = "colocated"` schedules prompt prefill and decode
  steps on the same engines; transfer routes are rejected. There is no
  separate `pd_colocated` CLI mode.

The synthetic prefill-only (`output_tokens = 1`) and decode-only
(`input_tokens = 1`) scenarios are not used for the final comparison.
Both `colocated` and `pd_disagg` use the real trace workloads with one
prefill and one decode instance for PD, `send_recv` over `nvlink`, and
the derived runtime memory policy
(`pd_phase_compare/pd_disagg/configs/runtime_memory_policy_pd.json`).

Each scenario runs the three full datasets (`burstgpt3_full`,
`burstgpt2_full`, `azure_full`) at their high protocol scale
(`32 / 64 / 1.0`) with four policies (`fcfs`, `sjf`, `srpt`,
`uniboost`) = 12 cells per scenario (24 cells total), `max_requests=4`,
`max_batched_tokens=8192`, `max_model_len=8192`. To make the full
grid feasible on the shared host, each 2000-request dataset is evenly
sampled to 200 rows covering the first and last trace rows
(`--sample-rows 200`); the arrival rate is multiplied by the sampling
factor (`x10`) so the offered load, inter-arrival ratios, and dataset
order match the full trace at the high protocol scale. Both scenarios
and all policies use the identical sampled trace. The older
`scenario_prefill/`, `scenario_decode/`, and archived
`scenario_pd_disagg_pregate_20261215/` artifacts are preserved untouched.

Phase-separated metrics are extracted post hoc by
`scripts/bench/collect_phase_metrics.py` from the persisted aggregate
payloads without modifying the simulator: `scheduler_progress.series`
provides per-step `prefill_tokens` / `decode_tokens` and step active
time; `scheduler_progress.summary` gives total phase token accounting
(input prefill tokens vs scheduled decode tokens, excluding the final
completion event per request); `metrics.latency_distributions` gives
request-level TTFT, TPOT, and E2E mean/p50/p99; and
`scheduler_runtime[pool].scheduling_policy` gives per-pool policy stats
and preemptions split by `backend_role`. In `pd_disagg`, `prefill-0`
and `decode-0` are pure phase pools (`mixed_steps = 0` in normal
operation; a decode-side preemption replay can re-enter a prefill
recomputation step on `decode-0`, which the mixed-step counter surfaces).
In `colocated`, the single `main` pool mixes both phases in the same
scheduler step, so `mixed_steps` and `mixed_step_time_s` are reported
explicitly rather than double-hiding overlapping prefill/decode active
time.

### 13.3 PD destination reservation deadlock fix

Full-dataset PD runs on azure s1 deadlocked at ~5100 steps. The
temporary deadlock dump showed the decode pool had 242 transfers
completed into `_deferred_requests` while still in
`_pd_reserved_requests`, their reserved prompt KV pinned near the
406,736-token pool capacity, and the prefill pool retained the matching
242 source KV blocks; waiting/running were blocked and no events
remained. `try_reserve_pd_destination` now rejects a reservation when
`len(scheduler.waiting) + len(_deferred_requests) + len(_pd_reserved_requests)
>= max_requests`, keeping deferred reservations from exceeding decode
waiting capacity. The temporary diagnostic patch in
`multi_pool_engine.py` was reverted. Old pre-fix PD artifacts were
preserved by renaming `scenario_pd_disagg` to
`scenario_pd_disagg_pregate_20261215`.

### 13.4 Results

Both compact scenario grids completed 24/24 `ok` (12 cells per scenario,
`elapsed_s` 150-589 s per cell). Outputs are under
`experiment_logs/serving/policy_bench/pd_phase_compare/`:
`colocated/{summary.csv,phase_metrics.csv,phase_pool_metrics.csv}`,
`pd_disagg/{summary.csv,phase_metrics.csv,phase_pool_metrics.csv}`, and
the combined `phase_metrics.csv` / `phase_pool_metrics.csv`.

`prefill_tokens` / `decode_tokens` count scheduled phase work
(`decode_tokens` excludes the final completion event per request, so
total output tokens = `decode_tokens + requests`; prefill/decode totals
can exceed the dataset sums under preemption replay).
`prefill_token_share = prefill_tokens / (prefill_tokens +
decode_tokens)`. Active throughput divides phase tokens by the summed
duration of steps that carry that phase. TTFT/TPOT/E2E are request-level
latency distributions (`ms` shown for TPOT). `reward` is the runner's
negative weighted latency/robustness score (higher/less negative is
better).

Phase work and throughput:

| scenario | dataset | policy | P_tok | P_share | P_steps | P_active_s | P_tok/s | D_tok | D_steps | D_active_s | D_tok/s | mixed_steps | mixed_s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| colocated | burstgpt3 | fcfs | 94347 | 0.877 | 193 | 3.31 | 28468 | 13266 | 6503 | 32.80 | 404.4 | 173 | 2.94 |
| colocated | burstgpt3 | sjf | 94347 | 0.877 | 194 | 3.31 | 28461 | 13266 | 6403 | 32.35 | 410.1 | 174 | 2.94 |
| colocated | burstgpt3 | srpt | 94347 | 0.877 | 194 | 3.31 | 28461 | 13266 | 6403 | 32.35 | 410.1 | 174 | 2.94 |
| colocated | burstgpt3 | uniboost | 94347 | 0.877 | 194 | 3.31 | 28462 | 13266 | 6399 | 32.33 | 410.3 | 174 | 2.94 |
| colocated | burstgpt2 | fcfs | 50279 | 0.880 | 184 | 1.77 | 28347 | 6841 | 1983 | 10.18 | 672.1 | 183 | 1.75 |
| colocated | burstgpt2 | sjf | 50279 | 0.880 | 171 | 1.76 | 28535 | 6841 | 1977 | 10.20 | 670.5 | 170 | 1.74 |
| colocated | burstgpt2 | srpt | 50279 | 0.880 | 171 | 1.76 | 28535 | 6841 | 1977 | 10.20 | 670.5 | 170 | 1.74 |
| colocated | burstgpt2 | uniboost | 50279 | 0.880 | 168 | 1.76 | 28571 | 6841 | 1984 | 10.25 | 667.7 | 167 | 1.74 |
| colocated | azure | fcfs | 340354 | 0.943 | 195 | 12.41 | 27433 | 20636 | 5377 | 40.15 | 514.0 | 194 | 12.36 |
| colocated | azure | sjf | 340354 | 0.943 | 198 | 12.41 | 27422 | 20636 | 5355 | 40.04 | 515.4 | 197 | 12.36 |
| colocated | azure | srpt | 344932 | 0.943 | 199 | 12.60 | 27384 | 20899 | 5354 | 40.21 | 519.7 | 198 | 12.55 |
| colocated | azure | uniboost | 340354 | 0.943 | 198 | 12.41 | 27427 | 20636 | 5428 | 40.37 | 511.2 | 197 | 12.36 |
| pd_disagg | burstgpt3 | fcfs | 94347 | 0.877 | 193 | 3.29 | 28718 | 13266 | 6662 | 31.38 | 422.7 | 0 | 0.00 |
| pd_disagg | burstgpt3 | sjf | 94347 | 0.877 | 193 | 3.29 | 28718 | 13266 | 6626 | 31.22 | 424.9 | 0 | 0.00 |
| pd_disagg | burstgpt3 | srpt | 94347 | 0.877 | 193 | 3.29 | 28718 | 13266 | 6626 | 31.22 | 424.9 | 0 | 0.00 |
| pd_disagg | burstgpt3 | uniboost | 94347 | 0.877 | 193 | 3.29 | 28718 | 13266 | 6662 | 31.38 | 422.7 | 0 | 0.00 |
| pd_disagg | burstgpt2 | fcfs | 50279 | 0.880 | 51 | 1.67 | 30167 | 6841 | 1942 | 9.09 | 752.7 | 0 | 0.00 |
| pd_disagg | burstgpt2 | sjf | 50279 | 0.880 | 51 | 1.67 | 30167 | 6841 | 1930 | 9.03 | 757.2 | 0 | 0.00 |
| pd_disagg | burstgpt2 | srpt | 50279 | 0.880 | 51 | 1.67 | 30167 | 6841 | 1930 | 9.03 | 757.2 | 0 | 0.00 |
| pd_disagg | burstgpt2 | uniboost | 50279 | 0.880 | 51 | 1.67 | 30167 | 6841 | 1935 | 9.06 | 755.3 | 0 | 0.00 |
| pd_disagg | azure | fcfs | 340354 | 0.943 | 57 | 12.27 | 27736 | 20636 | 5378 | 28.80 | 716.6 | 0 | 0.00 |
| pd_disagg | azure | sjf | 340354 | 0.943 | 57 | 12.27 | 27736 | 20636 | 5356 | 28.70 | 719.0 | 0 | 0.00 |
| pd_disagg | azure | srpt | 344932 | 0.943 | 58 | 12.46 | 27694 | 20892 | 5355 | 28.87 | 723.6 | 1 | 0.18 |
| pd_disagg | azure | uniboost | 340354 | 0.943 | 56 | 12.27 | 27737 | 20636 | 5382 | 28.82 | 716.1 | 0 | 0.00 |

Latency, reward, and preemptions:

| scenario | dataset | policy | reward | TTFT mean_s | TTFT p99_s | TPOT mean_ms | TPOT p99_ms | E2E mean_s | E2E p99_s | preempt_total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| colocated | burstgpt3 | fcfs | -1.2741 | 0.1329 | 1.570 | 6.64 | 67.63 | 0.476 | 3.302 | 0 |
| colocated | burstgpt3 | sjf | -1.3779 | 0.1338 | 1.813 | 6.45 | 67.54 | 0.477 | 3.753 | 0 |
| colocated | burstgpt3 | srpt | -1.3779 | 0.1338 | 1.813 | 6.45 | 67.54 | 0.477 | 3.753 | 0 |
| colocated | burstgpt3 | uniboost | -1.3697 | 0.1311 | 1.877 | 6.43 | 58.03 | 0.474 | 3.734 | 0 |
| colocated | burstgpt2 | fcfs | -10.2715 | 2.5507 | 7.219 | 5.11 | 7.55 | 2.723 | 8.003 | 0 |
| colocated | burstgpt2 | sjf | -10.0656 | 2.3416 | 7.187 | 5.13 | 7.87 | 2.514 | 8.783 | 0 |
| colocated | burstgpt2 | srpt | -10.0656 | 2.3416 | 7.187 | 5.13 | 7.87 | 2.514 | 8.783 | 0 |
| colocated | burstgpt2 | uniboost | -9.8216 | 2.3262 | 7.005 | 5.06 | 8.04 | 2.498 | 8.315 | 0 |
| colocated | azure | fcfs | -9.5686 | 16.9664 | 34.807 | 8.13 | 46.65 | 17.689 | 35.855 | 0 |
| colocated | azure | sjf | -9.4089 | 16.5706 | 34.665 | 7.21 | 25.68 | 17.293 | 35.935 | 0 |
| colocated | azure | srpt | -9.4521 | 16.6335 | 34.837 | 7.43 | 26.06 | 17.360 | 36.123 | 1 |
| colocated | azure | uniboost | -9.2875 | 16.2843 | 34.149 | 7.38 | 25.63 | 17.006 | 35.872 | 0 |
| pd_disagg | burstgpt3 | fcfs | -1.1143 | 0.0783 | 1.147 | 4.41 | 5.33 | 0.392 | 3.127 | 0 |
| pd_disagg | burstgpt3 | sjf | -1.1143 | 0.0787 | 1.068 | 4.40 | 5.33 | 0.392 | 3.127 | 0 |
| pd_disagg | burstgpt3 | srpt | -1.1143 | 0.0787 | 1.068 | 4.40 | 5.33 | 0.392 | 3.127 | 0 |
| pd_disagg | burstgpt3 | uniboost | -1.1143 | 0.0783 | 1.147 | 4.41 | 5.33 | 0.392 | 3.127 | 0 |
| pd_disagg | burstgpt2 | fcfs | -8.3268 | 2.0217 | 6.163 | 4.55 | 4.75 | 2.177 | 6.914 | 0 |
| pd_disagg | burstgpt2 | sjf | -8.0796 | 1.8125 | 6.022 | 4.53 | 4.75 | 1.968 | 7.607 | 0 |
| pd_disagg | burstgpt2 | srpt | -8.0796 | 1.8125 | 6.022 | 4.53 | 4.75 | 1.968 | 7.607 | 0 |
| pd_disagg | burstgpt2 | uniboost | -8.2779 | 2.0081 | 6.048 | 4.55 | 4.74 | 2.164 | 6.887 | 0 |
| pd_disagg | azure | fcfs | -6.3396 | 11.4810 | 23.671 | 5.29 | 5.89 | 12.030 | 24.613 | 0 |
| pd_disagg | azure | sjf | -6.2639 | 11.2760 | 23.538 | 5.30 | 5.91 | 11.825 | 24.764 | 0 |
| pd_disagg | azure | srpt | -6.3300 | 11.3983 | 23.712 | 5.33 | 6.09 | 11.951 | 24.917 | 1 |
| pd_disagg | azure | uniboost | -6.3113 | 11.3996 | 23.549 | 5.27 | 5.95 | 11.949 | 24.689 | 0 |

Key readings:

* Phase totals are stable across scenarios/policies: prefill input work
  is 94347 / 50279 / 340354 tokens and decode work 13266 / 6841 / 20636
  tokens for burstgpt3 / burstgpt2 / azure (the input-heavy mix gives
  prefill token share 0.877 / 0.880 / 0.943). Step counts show the
  structural difference: colocated has 167-198 mixed steps per cell
  (mixed time 1.74-12.55 s, overlapping most of the prefill active
  time), while PD normally has zero mixed steps. PD batches prefills
  tightly for burstgpt2/azure (51-57 prefill steps vs 168-199 colocated),
  raising prefill active throughput by 0.9-5.7%; burstgpt3 arrivals are
  sparse at this scale (mostly one request per prefill step in both).
* PD separation removes prefill/decode interference: decode active time
  falls 3-30% and decode active throughput rises 4-40% (burstgpt3
  423-425 vs 404-410 tok/s; burstgpt2 753-757 vs 668-672; azure 716-724
  vs 511-520). Across all cells PD reduces E2E mean by 13-32%, E2E p99
  by 5-31%, TTFT mean by 14-41%, and TPOT mean by 10-35%; TPOT p99 drops
  from 7.6-67.6 ms (colocated) to 4.7-6.1 ms (PD).
* Policy ranking by reward is scenario- and dataset-dependent. In
  colocated: burstgpt3 `fcfs -1.274 > uniboost -1.370 > sjf=srpt
  -1.378` (uniboost has the best mean E2E/TTFT/TPOT and TPOT p99 but
  fcfs wins on E2E/TTFT p99); burstgpt2 `uniboost -9.822 > sjf=srpt
  -10.066 > fcfs -10.271`; azure `uniboost -9.288 > sjf -9.409 > srpt
  -9.452 > fcfs -9.569` (uniboost improves TPOT p99 to 25.6 ms vs
  46.7 ms fcfs). In PD: burstgpt3 all policies tie at displayed
  precision (`-1.1143`); burstgpt2 `sjf=srpt -8.080 > uniboost -8.278 >
  fcfs -8.327`; azure `sjf -6.264 > uniboost -6.311 > srpt -6.330 >
  fcfs -6.340`. Decoupling leaves the prefill policy to affect mostly
  TTFT (e.g. burstgpt2 sjf 1.813 s vs fcfs 2.022 s), and the corrected
  uniboost (prompt-length boost, decode FCFS) sits between FCFS and
  SJF/SRPT except in colocated high-interference runs where its decode
  tail protection pays off.
* Preemption replay accounting is visible in azure `srpt` (both
  scenarios): one preemption re-runs prompt tokens, adding 4578 prefill
  tokens (344,932 total) and 256 decode tokens (20,892 total) in PD;
  colocated adds 4578 prefill (344,932 total) and 263 decode (20,899
  total). In PD the replay also creates one mixed step on `decode-0`
  (0.18 s), so this is decode-engine recomputation rather than normal
  PD prefill flow.
* Caveat: these are 200/2000 evenly sampled traces (first/last covered,
  offered load preserved by x10 arrival-rate compensation) at high
  scale; use them as the compact phase-split comparison, not as a
  replacement for full-trace validation.

### 13.5 V19 transfer on the compact two-scenario grid (2026-12-15)

V19 (`--policies v19`, actor at
`/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np`) was run on the same
compact grid in both native scenarios: 3 datasets x 200/2000 evenly
sampled rows, high arrival-rate scale (32 / 64 / 1.0), K=4. All 6/6
cells completed `ok`; artifacts are under
`experiment_logs/serving/policy_bench/pd_phase_compare/v19_colocated`
and `.../v19_pd_disagg`, with combined five-policy phase tables at
`.../pd_phase_compare/phase_metrics_with_v19.csv` (30 rows) and
`.../phase_pool_metrics_with_v19.csv` (45 rows).

Reward and latency comparison (V19 bold row in each scenario/dataset):

| scenario | dataset | policy | reward | E2E mean_s | E2E p99_s | TTFT mean_s | TTFT p99_s | TPOT mean_ms | TPOT p99_ms | preempt_total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| colocated | burstgpt3 | fcfs | -1.2741 | 0.4760 | 3.3023 | 0.1329 | 1.5698 | 6.64 | 67.63 | 0 |
| colocated | burstgpt3 | uniboost | -1.3697 | 0.4739 | 3.7342 | 0.1311 | 1.8772 | 6.43 | 58.03 | 0 |
| colocated | burstgpt3 | sjf=srpt | -1.3779 | 0.4767 | 3.7529 | 0.1338 | 1.8130 | 6.45 | 67.54 | 0 |
| colocated | burstgpt3 | **v19** | **-1.3523** | 0.4610 | 3.7365 | 0.1184 | 0.8817 | 6.51 | 67.54 | 0 |
| colocated | burstgpt2 | uniboost | -9.8216 | 2.4984 | 8.3148 | 2.3262 | 7.0053 | 5.06 | 8.04 | 0 |
| colocated | burstgpt2 | sjf=srpt | -10.0656 | 2.5142 | 8.7825 | 2.3416 | 7.1869 | 5.13 | 7.87 | 0 |
| colocated | burstgpt2 | fcfs | -10.2715 | 2.7231 | 8.0031 | 2.5507 | 7.2193 | 5.11 | 7.55 | 0 |
| colocated | burstgpt2 | **v19** | **-10.2715** | 2.7231 | 8.0031 | 2.5507 | 7.2193 | 5.11 | 7.55 | 0 |
| colocated | azure | uniboost | -9.2875 | 17.0055 | 35.8723 | 16.2843 | 34.1495 | 7.38 | 25.63 | 0 |
| colocated | azure | sjf | -9.4089 | 17.2926 | 35.9353 | 16.5706 | 34.6652 | 7.21 | 25.68 | 0 |
| colocated | azure | srpt | -9.4521 | 17.3602 | 36.1233 | 16.6335 | 34.8373 | 7.43 | 26.06 | 1 |
| colocated | azure | **v19** | **-9.4552** | 17.3497 | 36.2962 | 16.6265 | 33.9674 | 7.33 | 23.00 | 0 |
| colocated | azure | fcfs | -9.5686 | 17.6887 | 35.8552 | 16.9664 | 34.8073 | 8.13 | 46.65 | 0 |
| pd_disagg | burstgpt3 | sjf=srpt | -1.1143 | 0.3920 | 3.1265 | 0.0787 | 1.0676 | 4.40 | 5.33 | 0 |
| pd_disagg | burstgpt3 | uniboost | -1.1143 | 0.3915 | 3.1269 | 0.0783 | 1.1468 | 4.41 | 5.33 | 0 |
| pd_disagg | burstgpt3 | fcfs | -1.1143 | 0.3916 | 3.1269 | 0.0783 | 1.1468 | 4.41 | 5.33 | 0 |
| pd_disagg | burstgpt3 | **v19** | **-1.1138** | 0.3916 | 3.1265 | 0.0783 | 1.0781 | 4.40 | 5.33 | 0 |
| pd_disagg | burstgpt2 | sjf=srpt | -8.0796 | 1.9682 | 7.6067 | 1.8125 | 6.0218 | 4.53 | 4.75 | 0 |
| pd_disagg | burstgpt2 | uniboost | -8.2779 | 2.1636 | 6.8865 | 2.0081 | 6.0479 | 4.55 | 4.74 | 0 |
| pd_disagg | burstgpt2 | fcfs | -8.3268 | 2.1772 | 6.9144 | 2.0217 | 6.1629 | 4.55 | 4.75 | 0 |
| pd_disagg | burstgpt2 | **v19** | **-8.3268** | 2.1772 | 6.9144 | 2.0217 | 6.1629 | 4.55 | 4.75 | 0 |
| pd_disagg | azure | sjf | -6.2639 | 11.8253 | 24.7641 | 11.2760 | 23.5380 | 5.30 | 5.91 | 0 |
| pd_disagg | azure | uniboost | -6.3113 | 11.9485 | 24.6894 | 11.3996 | 23.5495 | 5.27 | 5.95 | 0 |
| pd_disagg | azure | srpt | -6.3300 | 11.9514 | 24.9174 | 11.3983 | 23.7120 | 5.33 | 6.09 | 1 |
| pd_disagg | azure | fcfs | -6.3396 | 12.0300 | 24.6130 | 11.4810 | 23.6711 | 5.29 | 5.89 | 0 |
| pd_disagg | azure | **v19** | **-6.2500** | 11.8085 | 24.6853 | 11.2591 | 23.3212 | 5.29 | 5.81 | 0 |

Phase metrics for V19 stay consistent with the four baselines:
prefill tokens are 94347 / 50279 / 340354 and decode tokens
13266 / 6841 / 20636 in both scenarios; prefill active throughput is
28.4-30.2k tok/s and decode active throughput is 410/672/520 tok/s in
colocated versus 425/753/722 tok/s in PD. Colocated still mixes phases
in 172/183/197 steps; PD V19 has zero mixed steps and zero preemptions
in all three datasets.

Key readings:

* V19 is not uniformly superior on this high-load compact grid. In
  reward ranking it is 2nd on colocated burstgpt3 (behind fcfs; it wins
  E2E mean and TTFT p99 but loses E2E p99), tied last with fcfs on
  colocated burstgpt2, and 4th on colocated azure (ahead of fcfs,
  behind uniboost/sjf/srpt) despite posting the best TPOT p99
  (23.0 ms) and TTFT p99 (33.97 s).
* In PD, V19 is 1st on burstgpt3 by 0.0005 reward (effectively a tie
  with all baselines at 4-decimal precision), tied last with fcfs on
  burstgpt2, and 1st on azure (-6.2500 vs sjf -6.2639 and fcfs
  -6.3396) with the best E2E mean, TTFT mean, and TPOT p99 and no
  srpt-style preemption replay.
* Why the near-FCFS behavior: across all 6 cells the V19 actor emits
  near-boundary knobs (gamma ~0.0502-0.0509, cap ~9583-9889,
  tau ~0.001-0.219 s, preempt=False) and finalizes only 0-4 windows
  per pool with `last_error=None`. This preserves the actor path but
  makes the effective ordering mostly FCFS; matching FCFS reward
  exactly on both burstgpt2 cells is consistent with that. Earlier
  actor iterations or a different knob range would be needed for a
  stronger non-FCFS effect under this high-load protocol.

### 13.6 Load-intensity comparison across two scenarios (2026-12-15)

Grid: 2 scenarios x 3 datasets x 4 load levels x 5 policies = 120 cells, all `ok` (120/120). Artifacts are under `experiment_logs/serving/policy_bench/two_scenario_four_load/`: `<scenario>/summary.csv`, `phase_metrics.csv` (120 rows) and `phase_pool_metrics.csv` (180 rows). Load scales are burstgpt3 8/16/32/64, burstgpt2 16/32/64/128, azure 0.1/0.5/1.0/2.0, with 200/2000 evenly sampled rows and x10 rate compensation.

Standard latency comparison tables (the same format printed by `run_full_dataset_compare.py` and emitted as `two_scenario_four_load/comparison_metrics.csv` and `comparison_tables.md`; units: E2E/TTFT in seconds, TPOT in milliseconds); unavailable cells are shown as `-` (see `comparison_metrics.csv` for status).

#### colocated / burstgpt3_full

| load | scale | policy | E2E mean (s) | E2E p99 (s) | TTFT mean (s) | TTFT p99 (s) | TPOT mean (ms) | TPOT p99 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 8 | fcfs | 0.3310 | 3.0061 | 0.0173 | 0.1099 | 4.87 | 5.89 |
| low | 8 | sjf | 0.3310 | 3.0061 | 0.0173 | 0.1099 | 4.87 | 5.89 |
| low | 8 | srpt | 0.3310 | 3.0061 | 0.0173 | 0.1099 | 4.87 | 5.89 |
| low | 8 | uniboost | 0.3310 | 3.0061 | 0.0173 | 0.1099 | 4.87 | 5.89 |
| low | 8 | v19 | 0.3310 | 3.0061 | 0.0173 | 0.1099 | 4.87 | 5.89 |
| medium | 16 | fcfs | 0.3534 | 3.1651 | 0.0251 | 0.1258 | 5.78 | 34.06 |
| medium | 16 | sjf | 0.3534 | 3.1651 | 0.0251 | 0.1258 | 5.78 | 34.06 |
| medium | 16 | srpt | 0.3534 | 3.1651 | 0.0251 | 0.1258 | 5.78 | 34.06 |
| medium | 16 | uniboost | 0.3534 | 3.1651 | 0.0251 | 0.1258 | 5.78 | 34.06 |
| medium | 16 | v19 | 0.3534 | 3.1651 | 0.0251 | 0.1258 | 5.78 | 34.06 |
| high | 32 | fcfs | 0.4760 | 3.3023 | 0.1329 | 1.5698 | 6.64 | 67.63 |
| high | 32 | sjf | 0.4767 | 3.7529 | 0.1338 | 1.8130 | 6.45 | 67.54 |
| high | 32 | srpt | 0.4767 | 3.7529 | 0.1338 | 1.8130 | 6.45 | 67.54 |
| high | 32 | uniboost | 0.4739 | 3.7342 | 0.1311 | 1.8772 | 6.43 | 58.03 |
| high | 32 | v19 | 0.4610 | 3.7365 | 0.1184 | 0.8817 | 6.51 | 67.54 |
| overload | 64 | fcfs | 0.8751 | 4.0996 | 0.5238 | 3.1373 | 6.56 | 34.06 |
| overload | 64 | sjf | 0.8576 | 5.7187 | 0.5070 | 2.7240 | 6.26 | 24.59 |
| overload | 64 | srpt | 0.8576 | 5.7187 | 0.5070 | 2.7240 | 6.26 | 24.59 |
| overload | 64 | uniboost | 0.7627 | 5.1602 | 0.4111 | 3.7984 | 6.03 | 14.92 |
| overload | 64 | v19 | 0.8566 | 5.7547 | 0.5060 | 2.6051 | 6.17 | 24.59 |

#### colocated / burstgpt2_full

| load | scale | policy | E2E mean (s) | E2E p99 (s) | TTFT mean (s) | TTFT p99 (s) | TPOT mean (ms) | TPOT p99 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 16 | fcfs | 2.1457 | 6.5521 | 1.9732 | 5.5785 | 5.14 | 7.70 |
| low | 16 | sjf | 1.9184 | 6.7937 | 1.7457 | 5.6771 | 5.15 | 7.48 |
| low | 16 | srpt | 1.9184 | 6.7937 | 1.7457 | 5.6771 | 5.15 | 7.48 |
| low | 16 | uniboost | 1.9001 | 7.3078 | 1.7274 | 5.6846 | 5.19 | 7.74 |
| low | 16 | v19 | 2.1457 | 6.5521 | 1.9732 | 5.5785 | 5.14 | 7.70 |
| medium | 32 | fcfs | 2.5366 | 7.4360 | 2.3642 | 6.5875 | 5.11 | 7.55 |
| medium | 32 | sjf | 2.3277 | 8.1408 | 2.1551 | 6.7825 | 5.13 | 7.87 |
| medium | 32 | srpt | 2.3277 | 8.1408 | 2.1551 | 6.7825 | 5.13 | 7.87 |
| medium | 32 | uniboost | 2.3119 | 7.9958 | 2.1397 | 6.4486 | 5.06 | 8.04 |
| medium | 32 | v19 | 2.5366 | 7.4360 | 2.3642 | 6.5875 | 5.11 | 7.55 |
| high | 64 | fcfs | 2.7231 | 8.0031 | 2.5507 | 7.2193 | 5.11 | 7.55 |
| high | 64 | sjf | 2.5142 | 8.7825 | 2.3416 | 7.1869 | 5.13 | 7.87 |
| high | 64 | srpt | 2.5142 | 8.7825 | 2.3416 | 7.1869 | 5.13 | 7.87 |
| high | 64 | uniboost | 2.4984 | 8.3148 | 2.3262 | 7.0053 | 5.06 | 8.04 |
| high | 64 | v19 | 2.7231 | 8.0031 | 2.5507 | 7.2193 | 5.11 | 7.55 |
| overload | 128 | fcfs | 2.8163 | 8.2866 | 2.6439 | 7.5352 | 5.11 | 7.55 |
| overload | 128 | sjf | 2.6075 | 9.0012 | 2.4349 | 7.3433 | 5.13 | 7.87 |
| overload | 128 | srpt | 2.6075 | 9.0012 | 2.4349 | 7.3433 | 5.13 | 7.87 |
| overload | 128 | uniboost | 2.5916 | 8.4743 | 2.4194 | 7.2684 | 5.06 | 8.04 |
| overload | 128 | v19 | 2.8163 | 8.2866 | 2.6439 | 7.5352 | 5.11 | 7.55 |

#### colocated / azure_full

| load | scale | policy | E2E mean (s) | E2E p99 (s) | TTFT mean (s) | TTFT p99 (s) | TPOT mean (ms) | TPOT p99 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 0.1 | fcfs | 4.3499 | 9.7338 | 3.6385 | 6.5857 | 6.85 | 14.98 |
| low | 0.1 | sjf | 4.0066 | 14.0886 | 3.2938 | 13.8112 | 6.71 | 15.47 |
| low | 0.1 | srpt | 4.0735 | 14.2062 | 3.3576 | 13.9291 | 6.93 | 19.12 |
| low | 0.1 | uniboost | 3.8694 | 9.8035 | 3.1573 | 7.4151 | 7.19 | 26.96 |
| low | 0.1 | v19 | 4.0934 | 11.1267 | 3.3832 | 10.8621 | 6.73 | 15.98 |
| medium | 0.5 | fcfs | 16.0214 | 32.8703 | 15.3023 | 31.4621 | 7.46 | 18.30 |
| medium | 0.5 | sjf | 15.6681 | 33.0025 | 14.9473 | 31.3330 | 6.72 | 15.51 |
| medium | 0.5 | srpt | 15.6681 | 33.0025 | 14.9473 | 31.3330 | 6.72 | 15.51 |
| medium | 0.5 | uniboost | 15.4057 | 32.6147 | 14.6857 | 30.3853 | 7.31 | 19.77 |
| medium | 0.5 | v19 | 15.7479 | 32.9371 | 15.0266 | 30.8458 | 6.75 | 14.73 |
| high | 1 | fcfs | 17.6887 | 35.8552 | 16.9664 | 34.8073 | 8.13 | 46.65 |
| high | 1 | sjf | 17.2926 | 35.9353 | 16.5706 | 34.6652 | 7.21 | 25.68 |
| high | 1 | srpt | 17.3602 | 36.1233 | 16.6335 | 34.8373 | 7.43 | 26.06 |
| high | 1 | uniboost | 17.0055 | 35.8723 | 16.2843 | 34.1495 | 7.38 | 25.63 |
| high | 1 | v19 | 17.3497 | 36.2962 | 16.6265 | 33.9674 | 7.33 | 23.00 |
| overload | 2 | fcfs | 18.5349 | 37.3569 | 17.8134 | 36.4841 | 7.90 | 33.37 |
| overload | 2 | sjf | 18.1064 | 37.5308 | 17.3854 | 36.2427 | 7.44 | 28.45 |
| overload | 2 | srpt | 18.1834 | 37.7943 | 17.4577 | 36.4561 | 7.62 | 28.65 |
| overload | 2 | uniboost | 17.8930 | 37.5934 | 17.1746 | 35.4702 | 7.59 | 26.41 |
| overload | 2 | v19 | 18.1355 | 37.6858 | 17.4149 | 35.7103 | 7.21 | 17.00 |

#### pd_disagg / burstgpt3_full

| load | scale | policy | E2E mean (s) | E2E p99 (s) | TTFT mean (s) | TTFT p99 (s) | TPOT mean (ms) | TPOT p99 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 8 | fcfs | 0.3268 | 2.9236 | 0.0227 | 0.1238 | 4.31 | 4.84 |
| low | 8 | sjf | 0.3268 | 2.9236 | 0.0227 | 0.1238 | 4.31 | 4.84 |
| low | 8 | srpt | 0.3268 | 2.9236 | 0.0227 | 0.1238 | 4.31 | 4.84 |
| low | 8 | uniboost | 0.3268 | 2.9236 | 0.0227 | 0.1238 | 4.31 | 4.84 |
| low | 8 | v19 | 0.3268 | 2.9236 | 0.0227 | 0.1238 | 4.31 | 4.84 |
| medium | 16 | fcfs | 0.3378 | 3.0563 | 0.0287 | 0.1365 | 4.35 | 5.24 |
| medium | 16 | sjf | 0.3378 | 3.0563 | 0.0287 | 0.1365 | 4.35 | 5.24 |
| medium | 16 | srpt | 0.3378 | 3.0563 | 0.0287 | 0.1365 | 4.35 | 5.24 |
| medium | 16 | uniboost | 0.3378 | 3.0563 | 0.0287 | 0.1365 | 4.35 | 5.24 |
| medium | 16 | v19 | 0.3378 | 3.0563 | 0.0287 | 0.1365 | 4.35 | 5.24 |
| high | 32 | fcfs | 0.3916 | 3.1269 | 0.0783 | 1.1468 | 4.41 | 5.33 |
| high | 32 | sjf | 0.3920 | 3.1265 | 0.0787 | 1.0676 | 4.40 | 5.33 |
| high | 32 | srpt | 0.3920 | 3.1265 | 0.0787 | 1.0676 | 4.40 | 5.33 |
| high | 32 | uniboost | 0.3915 | 3.1269 | 0.0783 | 1.1468 | 4.41 | 5.33 |
| high | 32 | v19 | 0.3916 | 3.1265 | 0.0783 | 1.0781 | 4.40 | 5.33 |
| overload | 64 | fcfs | 0.5887 | 3.6115 | 0.2738 | 2.6778 | 4.44 | 5.31 |
| overload | 64 | sjf | 0.5893 | 4.0831 | 0.2749 | 1.9939 | 4.44 | 5.15 |
| overload | 64 | srpt | 0.5893 | 4.0831 | 0.2749 | 1.9939 | 4.44 | 5.15 |
| overload | 64 | uniboost | 0.5886 | 3.6115 | 0.2737 | 2.6778 | 4.44 | 5.31 |
| overload | 64 | v19 | 0.5685 | 4.2080 | 0.2540 | 1.3585 | 4.44 | 5.13 |

#### pd_disagg / burstgpt2_full

| load | scale | policy | E2E mean (s) | E2E p99 (s) | TTFT mean (s) | TTFT p99 (s) | TPOT mean (ms) | TPOT p99 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 16 | fcfs | 1.6177 | 5.5180 | 1.4622 | 4.5936 | 4.55 | 4.75 |
| low | 16 | sjf | 1.4184 | 5.7539 | 1.2627 | 4.4136 | 4.54 | 4.76 |
| low | 16 | srpt | 1.4184 | 5.7539 | 1.2627 | 4.4136 | 4.54 | 4.76 |
| low | 16 | uniboost | 1.6073 | 5.6020 | 1.4518 | 4.4684 | 4.55 | 4.74 |
| low | 16 | v19 | 1.6177 | 5.5180 | 1.4622 | 4.5936 | 4.55 | 4.75 |
| medium | 32 | fcfs | 1.9907 | 6.3473 | 1.8352 | 5.5377 | 4.55 | 4.75 |
| medium | 32 | sjf | 1.7817 | 6.9650 | 1.6260 | 5.6199 | 4.53 | 4.75 |
| medium | 32 | srpt | 1.7817 | 6.9650 | 1.6260 | 5.6199 | 4.53 | 4.75 |
| medium | 32 | uniboost | 1.9771 | 6.3194 | 1.8216 | 5.4300 | 4.55 | 4.74 |
| medium | 32 | v19 | 1.9907 | 6.3473 | 1.8352 | 5.5377 | 4.55 | 4.75 |
| high | 64 | fcfs | 2.1772 | 6.9144 | 2.0217 | 6.1629 | 4.55 | 4.75 |
| high | 64 | sjf | 1.9682 | 7.6067 | 1.8125 | 6.0218 | 4.53 | 4.75 |
| high | 64 | srpt | 1.9682 | 7.6067 | 1.8125 | 6.0218 | 4.53 | 4.75 |
| high | 64 | uniboost | 2.1636 | 6.8865 | 2.0081 | 6.0479 | 4.55 | 4.74 |
| high | 64 | v19 | 2.1772 | 6.9144 | 2.0217 | 6.1629 | 4.55 | 4.75 |
| overload | 128 | fcfs | 2.2704 | 7.1979 | 2.1149 | 6.4756 | 4.55 | 4.75 |
| overload | 128 | sjf | 2.0615 | 7.8393 | 1.9057 | 6.1781 | 4.53 | 4.75 |
| overload | 128 | srpt | 2.0615 | 7.8393 | 1.9057 | 6.1781 | 4.53 | 4.75 |
| overload | 128 | uniboost | 2.2569 | 7.1701 | 2.1014 | 6.3569 | 4.55 | 4.74 |
| overload | 128 | v19 | 2.2704 | 7.1979 | 2.1149 | 6.4756 | 4.55 | 4.75 |

#### pd_disagg / azure_full

| load | scale | policy | E2E mean (s) | E2E p99 (s) | TTFT mean (s) | TTFT p99 (s) | TPOT mean (ms) | TPOT p99 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 0.1 | fcfs | 0.8924 | 3.6968 | 0.3538 | 1.5108 | 5.19 | 5.69 |
| low | 0.1 | sjf | 0.8292 | 3.9645 | 0.2913 | 1.9110 | 5.20 | 5.72 |
| low | 0.1 | srpt | 0.9115 | 3.9645 | 0.3585 | 2.6654 | 5.25 | 6.52 |
| low | 0.1 | uniboost | 0.8924 | 3.6968 | 0.3538 | 1.5108 | 5.19 | 5.69 |
| low | 0.1 | v19 | 0.8691 | 4.0070 | 0.3306 | 1.9691 | 5.18 | 5.69 |
| medium | 0.5 | fcfs | 10.3668 | 21.6274 | 9.8181 | 20.2953 | 5.28 | 5.89 |
| medium | 0.5 | sjf | 10.1937 | 21.8019 | 9.6447 | 20.2178 | 5.29 | 5.82 |
| medium | 0.5 | srpt | 10.4173 | 22.0426 | 9.8610 | 20.4950 | 5.33 | 6.48 |
| medium | 0.5 | uniboost | 10.2832 | 21.6983 | 9.7345 | 20.1929 | 5.27 | 5.95 |
| medium | 0.5 | v19 | 10.1230 | 21.8622 | 9.5741 | 20.0649 | 5.29 | 5.82 |
| high | 1 | fcfs | 12.0300 | 24.6130 | 11.4810 | 23.6711 | 5.29 | 5.89 |
| high | 1 | sjf | 11.8253 | 24.7641 | 11.2760 | 23.5380 | 5.30 | 5.91 |
| high | 1 | srpt | 11.9514 | 24.9174 | 11.3983 | 23.7120 | 5.33 | 6.09 |
| high | 1 | uniboost | 11.9485 | 24.6894 | 11.3996 | 23.5495 | 5.27 | 5.95 |
| high | 1 | v19 | 11.8085 | 24.6853 | 11.2591 | 23.3212 | 5.29 | 5.81 |
| overload | 2 | fcfs | 12.9050 | 26.1602 | 12.3562 | 25.3831 | 5.29 | 5.89 |
| overload | 2 | sjf | 12.7951 | 26.3536 | 12.2461 | 25.2960 | 5.29 | 5.81 |
| overload | 2 | srpt | 12.9020 | 26.7027 | 12.3431 | 25.6137 | 5.36 | 6.42 |
| overload | 2 | uniboost | 12.7942 | 26.1967 | 12.2454 | 25.2299 | 5.29 | 5.82 |
| overload | 2 | v19 | 12.6596 | 26.3856 | 12.1106 | 25.0649 | 5.29 | 5.81 |

Reward by load (higher/less negative is better; best per cell in bold):

| scenario | dataset | load | scale | fcfs | sjf | srpt | uniboost | v19 | best |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| colocated | burstgpt3_full | low | 8 | **-1.1096** | **-1.1096** | **-1.1096** | **-1.1096** | **-1.1096** | fcfs,sjf,srpt,uniboost,v19 |
| colocated | burstgpt3_full | medium | 16 | **-1.1358** | **-1.1358** | **-1.1358** | **-1.1358** | **-1.1358** | fcfs,sjf,srpt,uniboost,v19 |
| colocated | burstgpt3_full | high | 32 | **-1.2741** | -1.3779 | -1.3779 | -1.3697 | -1.3523 | fcfs |
| colocated | burstgpt3_full | overload | 64 | **-1.9375** | -2.2777 | -2.2777 | -2.0077 | -2.2840 | fcfs |
| colocated | burstgpt2_full | low | 16 | -8.1277 | **-7.6366** | **-7.6366** | -7.8154 | -8.1277 | sjf,srpt |
| colocated | burstgpt2_full | medium | 32 | -9.5361 | -9.2977 | -9.2977 | **-9.1944** | -9.5361 | uniboost |
| colocated | burstgpt2_full | high | 64 | -10.2715 | -10.0656 | -10.0656 | **-9.8216** | -10.2715 | uniboost |
| colocated | burstgpt2_full | overload | 128 | -10.6392 | -10.4051 | -10.4051 | **-10.1352** | -10.6392 | uniboost |
| colocated | azure_full | low | 0.1 | -2.2330 | -2.3913 | -2.4293 | **-2.0369** | -2.2207 | uniboost |
| colocated | azure_full | medium | 0.5 | -8.6697 | -8.5312 | -8.5312 | **-8.3963** | -8.5583 | uniboost |
| colocated | azure_full | high | 1 | -9.5686 | -9.4089 | -9.4521 | **-9.2875** | -9.4552 | uniboost |
| colocated | azure_full | overload | 2 | -10.0239 | -9.8571 | -9.9096 | **-9.7752** | -9.8782 | uniboost |
| pd_disagg | burstgpt3_full | low | 8 | **-1.0846** | **-1.0846** | **-1.0846** | **-1.0846** | **-1.0846** | fcfs,sjf,srpt,uniboost,v19 |
| pd_disagg | burstgpt3_full | medium | 16 | **-1.0889** | **-1.0889** | **-1.0889** | **-1.0889** | **-1.0889** | fcfs,sjf,srpt,uniboost,v19 |
| pd_disagg | burstgpt3_full | high | 32 | -1.1143 | -1.1143 | -1.1143 | -1.1143 | **-1.1138** | v19 |
| pd_disagg | burstgpt3_full | overload | 64 | -1.4215 | -1.5225 | -1.5225 | **-1.4214** | -1.5210 | uniboost |
| pd_disagg | burstgpt2_full | low | 16 | -6.2534 | **-5.8336** | **-5.8336** | -6.2646 | -6.2534 | sjf,srpt |
| pd_disagg | burstgpt2_full | medium | 32 | -7.5914 | **-7.3117** | **-7.3117** | -7.5425 | -7.5914 | sjf,srpt |
| pd_disagg | burstgpt2_full | high | 64 | -8.3268 | **-8.0796** | **-8.0796** | -8.2779 | -8.3268 | sjf,srpt |
| pd_disagg | burstgpt2_full | overload | 128 | -8.6945 | **-8.4251** | **-8.4251** | -8.6456 | -8.6945 | sjf,srpt |
| pd_disagg | azure_full | low | 0.1 | -0.3382 | **-0.3305** | -0.3677 | -0.3382 | -0.3500 | sjf |
| pd_disagg | azure_full | medium | 0.5 | -5.4427 | -5.3819 | -5.4968 | -5.4131 | **-5.3558** | v19 |
| pd_disagg | azure_full | high | 1 | -6.3396 | -6.2639 | -6.3300 | -6.3113 | **-6.2500** | v19 |
| pd_disagg | azure_full | overload | 2 | -6.8105 | -6.7775 | -6.8532 | -6.7668 | **-6.7227** | v19 |

Phase metrics across loads (ranges over the five policies; V19 in parentheses):

| scenario | dataset | load | prefill aptok/s range (v19) | prefill steps | decode aptok/s range (v19) | decode active s range (v19) | mixed steps range (v19) |
|---|---|---|---|---|---|---|---|
| colocated | burstgpt3_full | low | 28643-28643 (28643) | 200-200 | 266-266 (266) | 49.88-49.88 (49.88) | 69-69 (69) |
| colocated | burstgpt3_full | medium | 28537-28537 (28537) | 200-200 | 333-333 (333) | 39.90-39.90 (39.90) | 143-143 (143) |
| colocated | burstgpt3_full | high | 28461-28474 (28474) | 192-194 | 404-410 (410) | 32.33-32.80 (32.35) | 172-174 (172) |
| colocated | burstgpt3_full | overload | 28434-28468 (28468) | 190-193 | 483-510 (508) | 26.03-27.48 (26.11) | 185-190 (185) |
| colocated | burstgpt2_full | low | 28329-28355 (28355) | 183-188 | 671-675 (672) | 10.13-10.20 (10.18) | 182-187 (185) |
| colocated | burstgpt2_full | medium | 28347-28571 (28347) | 168-184 | 668-672 (672) | 10.18-10.25 (10.18) | 167-183 (183) |
| colocated | burstgpt2_full | high | 28347-28571 (28347) | 168-184 | 668-672 (672) | 10.18-10.25 (10.18) | 167-183 (183) |
| colocated | burstgpt2_full | overload | 28347-28571 (28347) | 168-184 | 668-672 (672) | 10.18-10.25 (10.18) | 167-183 (183) |
| colocated | azure_full | low | 27390-27436 (27436) | 196-200 | 494-499 (499) | 41.37-41.84 (41.37) | 194-198 (194) |
| colocated | azure_full | medium | 27425-27435 (27435) | 194-199 | 515-520 (520) | 39.68-40.08 (39.68) | 192-197 (195) |
| colocated | azure_full | high | 27384-27433 (27431) | 195-199 | 511-520 (520) | 39.67-40.37 (39.67) | 194-198 (197) |
| colocated | azure_full | overload | 27390-27440 (27440) | 194-196 | 511-520 (519) | 39.75-40.38 (39.75) | 193-195 (194) |
| pd_disagg | burstgpt3_full | low | 28691-28691 (28691) | 200-200 | 267-267 (267) | 49.71-49.71 (49.71) | 0-0 (0) |
| pd_disagg | burstgpt3_full | medium | 28691-28691 (28691) | 200-200 | 337-337 (337) | 39.33-39.33 (39.33) | 0-0 (0) |
| pd_disagg | burstgpt3_full | high | 28718-28718 (28718) | 193-193 | 423-425 (425) | 31.22-31.38 (31.25) | 0-0 (0) |
| pd_disagg | burstgpt3_full | overload | 28818-28818 (28818) | 167-167 | 502-528 (528) | 25.14-26.40 (25.14) | 0-0 (0) |
| pd_disagg | burstgpt2_full | low | 29975-29975 (29975) | 67-67 | 750-755 (753) | 9.06-9.12 (9.08) | 0-0 (0) |
| pd_disagg | burstgpt2_full | medium | 30167-30167 (30167) | 51-51 | 753-757 (753) | 9.03-9.09 (9.09) | 0-0 (0) |
| pd_disagg | burstgpt2_full | high | 30167-30167 (30167) | 51-51 | 753-757 (753) | 9.03-9.09 (9.09) | 0-0 (0) |
| pd_disagg | burstgpt2_full | overload | 30167-30167 (30167) | 51-51 | 753-757 (753) | 9.03-9.09 (9.09) | 0-0 (0) |
| pd_disagg | azure_full | low | 27513-27589 (27589) | 196-199 | 584-606 (588) | 35.05-35.34 (35.08) | 0-3 (0) |
| pd_disagg | azure_full | medium | 27668-27733 (27732) | 60-63 | 715-729 (720) | 28.67-29.02 (28.67) | 0-2 (0) |
| pd_disagg | azure_full | high | 27694-27737 (27736) | 56-58 | 716-724 (722) | 28.59-28.87 (28.59) | 0-1 (0) |
| pd_disagg | azure_full | overload | 27653-27737 (27737) | 56-59 | 717-737 (720) | 28.67-29.06 (28.67) | 0-3 (0) |

Key load-intensity readings:

* Latency and reward degrade monotonically with load in every scenario/dataset. At low/medium load most burstgpt3 policies tie exactly; policy separation appears at high/overload, especially on azure and on colocated burstgpt2.
* Colocated winners: burstgpt3 low/medium tie, high/overload fcfs (overload -1.9375 vs uniboost -2.0077 and v19 -2.2840); burstgpt2 sjf=srpt at low, uniboost at medium/high/overload; azure uniboost at all four loads. V19 matches fcfs on both burstgpt2 loads and colocated burstgpt3 low/medium, beats fcfs on azure all loads, and ranks 2nd on azure low.
* PD winners: burstgpt3 ties at low/medium, v19 by 0.0005 at high, uniboost/fcfs at overload (-1.4214/-1.4215 vs v19 -1.5210 and sjf/srpt -1.5225); burstgpt2 sjf=srpt at all loads; azure sjf at low (-0.3305), v19 at medium/high/overload (-5.3558/-6.2500/-6.7227).
* V19 is largely near-FCFS on this grid: knobs stay at gamma~0.050-0.051, cap~9583-9735, tau~0.02-0.22 s, preempt=False, with 0-27 finalized windows. It differs from fcfs in 12/24 cells and exactly matches fcfs in 12/24. Its mean/TTFT/TPOT often improve over fcfs, but tail E2E p99 can regress, which explains losses at colocated burstgpt3 high/overload and PD burstgpt3 overload.
* Phase behavior: prefill token totals stay 94347/50279/340354 and decode 13266/6841/20636 (except srpt replay); prefill active throughput is nearly flat across load (colocated 27.4-28.6k tok/s, PD 27.5-30.2k tok/s). Decode active throughput rises with load as batching increases: burstgpt3 colocated 266->333->404-410->483-510 tok/s and PD 267->337->423-425->502-528; azure PD 584-606 at low -> 715-737 at medium/high/overload. Burstgpt2 decode is already saturated at low (colocated 671-675, PD 750-757 tok/s).
* Colocated has 69-198 mixed prefill/decode steps per cell; PD has 0 mixed steps for all policies except srpt azure preemption replay (1-3 mixed steps, matching 1-3 preemptions; low/overload PD adds about 10k prefill + 770 decode replay tokens). V19 has zero preemptions and zero mixed steps in PD at every load.
* Latency-table structure: E2E mean and TTFT mean have identical winners (uniboost 14/24 cells counting ties, sjf 9, v19 9, srpt 8, fcfs 4) because queueing delay enters both metrics; E2E p99 favors fcfs in 19/24 cells, while v19 is best on TPOT p99 in 15/24 cells (uniboost 10, fcfs 8). Ties are common at low/medium burstgpt3 loads and all burstgpt2 loads where v19 reduces to fcfs.
* V19 vs fcfs per metric: on burstgpt2 all six latency fields tie exactly at every load; on azure and burstgpt3, v19 lowers E2E/TTFT mean by up to 5.9%/10.9% (colocated) and 3.4%/7.2% (PD), cuts TTFT p99 up to 43.8% (colocated burstgpt3 high: 0.8817 vs 1.5698 s) and TPOT p99 up to 50.7% (colocated azure high: 23.00 vs 46.65 ms), but can worsen E2E p99 tails (colocated burstgpt3 overload 5.7547 vs 4.0996 s, +40.4%; PD burstgpt3 overload 4.2080 vs 3.6115 s, +16.5%).

## 14. V19 teacher map, multi-queue evaluation and on-policy PPO

See [V19 从 DBS 迁移到 uni3sim 的调度实验](v19_gate_experiments.md) for the verified checkpoint provenance, paired replica protocol, training and held-out results.

## 15. Stage-aware ordering and event-triggered learning

See [阶段感知调度、竞争事件与教师联合训练](phase_gate_study.md) for the conditional residual estimator, paired teacher map, online policy optimization and held-out comparisons.

## 16. Cross-pool feedback and event credit assignment

See [PD 跨池反馈、逐事件干预与剩余长度校准](cross_pool_study.md) for downstream pressure, matched action interventions, calibration and the replication study.

## 17. ServeGen training and independent validation

[V4](servegen_study.md) separates ServeGen policy learning from external evaluation. [V5](servegen_v5.md) adds client-disjoint calibration, feedback from completed requests and matched interventions under two downstream rules. Run `bash scripts/bench/reproduce_servegen_v5.sh` for the ServeGen-only experiment.

## 18. Handoff attribution and ranking losses

[V6](servegen_v6.md) replays the seven known reversals with request-level timing. It also trains separate output layers for disaggregated and colocated deployments and compares three residual distribution objectives on matched single-slot admissions. Run `bash scripts/bench/reproduce_servegen_v6.sh` to reproduce all three stages.

## 19. Counterfactual batch actors

[V7](servegen_v7.md) uses the V5 estimator and learns an independent binary decision for each scheduler role. The opt-in `phase_gate.batch_actor` configuration enables batch features and loads role-specific NumPy weights. Run `bash scripts/bench/reproduce_servegen_v7.sh` for the teacher, paired policy update, and matched evaluations with one or two replicas.

## 20. Residual actors and paired validation

[V8](servegen_v8.md) learns when to override the frozen V6 action. The optional `phase_gate.batch_actor.residual` configuration loads separate weights for prefill, decode and colocated scheduling. Set `phase_gate.batch_actor.items` to `true` for candidate features. Run `bash scripts/bench/reproduce_servegen_v8.sh` for teacher replay, a paired online update, evaluation on two sets of ServeGen clients, and a replay of individual overrides.

## 21. Stratified event selection and admission risk

[V9](servegen_v9.md) keeps the V8 prefill actor and updates decode and colocated actors with early, middle and late interventions. The optional `guard` on each residual model can require a change in the admitted set and score the risk of increasing mean latency. Run `bash scripts/bench/reproduce_servegen_v9.sh` to reproduce training, client-disjoint evaluation and matched risk probes.

## 22. Joint latency and throughput risk

[V10](servegen_v10.md) estimates the eight combinations of mean latency, P99 latency and output throughput losses. Prefill, decode and colocated actors learn separate constraints on ServeGen action pairs. The optional `guard.mode=joint` applies the learned multipliers at inference. Run `bash scripts/bench/reproduce_servegen_v10.sh` to reproduce training, held-out ServeGen checks and the frozen BurstGPT and Azure comparisons.
