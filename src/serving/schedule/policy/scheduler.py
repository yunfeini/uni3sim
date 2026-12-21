"""``Scheduler`` subclass that runs the policy controller before each step.

``attach_scheduling_policy`` upgrades an already-constructed native vLLM
``Scheduler`` (uni3sim builds it via ``_construct_native_scheduler``):
it swaps in the key-ordered waiting queue and installs the controller.
The fcfs path is left untouched so the native scheduler stays byte-identical.
"""

from __future__ import annotations

try:  # the pinned wheel is only present inside the scheduler worker
    from vllm.v1.core.sched.scheduler import Scheduler as _SchedulerBase
except Exception:  # pragma: no cover - exercised by the offline tests
    class _SchedulerBase:  # type: ignore[no-redef]
        """Duck-typed stand-in so the module imports without vLLM."""


from .controller import POLICIES, PolicyController


class PolicyScheduler(_SchedulerBase):
    """Native scheduler plus pre-step preemption and post-step victim return."""

    controller: PolicyController | None = None

    def schedule(self):
        controller = getattr(self, "controller", None)
        if controller is None:
            return super().schedule()
        controller.before_schedule(self)
        # Opt-in PD experiment. Keep the target waiting for exactly one
        # native plan, never suppress the only request able to make progress.
        held = []
        subsets = getattr(self, "_pd_batch_probes", None)
        gate = controller.phase_gate
        if gate is not None and getattr(gate, "admission", None) is not None:
            targets = gate.defer_subset(controller, self)
            held = [r for r in self.waiting if r.request_id in targets]
        elif subsets:
            key = frozenset(r.request_id for r in self.waiting)
            targets = subsets.pop(key, ())
            held = [r for r in self.waiting if r.request_id in targets]
        elif getattr(self, "_pd_admission_probe", None) and len(self.waiting) > 1:
            for request in self.waiting:
                if request.request_id in self._pd_admission_probe:
                    self._pd_admission_probe.remove(request.request_id)
                    held.append(request)
                    break
        for request in held:
            self.waiting.remove_request(request)
        try:
            output = super().schedule()
        finally:
            for request in held:
                self.waiting.add_request(request)
        if controller.phase_gate is not None:
            controller.phase_gate.record_dispatch(output)
        controller.release_held(self)
        return output


def _default_k(scheduler) -> float:
    config = getattr(scheduler, "scheduler_config", None)
    value = getattr(config, "max_num_seqs", None)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def attach_scheduling_policy(scheduler, policy: str,
                             config: dict | None = None, *,
                             k: float | None = None, rate: float | None = None,
                             hint: float | None = None,
                             window_sec: float | None = None):
    """Install ``policy`` on ``scheduler``; returns the same instance.

    fcfs keeps the native path untouched; others re-class the scheduler to
    :class:`PolicyScheduler` and replace ``waiting`` with a
    :class:`DynamicRequestQueue` driven by the new controller.
    """
    name = str(policy).strip().lower()
    if name not in POLICIES:
        raise ValueError(f"unknown scheduling policy {policy!r}; "
                         f"expected one of {POLICIES}")
    if name == "fcfs" and not config:
        return scheduler
    cfg = dict(config or {})
    resolved_rate = float(rate if rate is not None else cfg.get(
        "rate_tokens_s", cfg.get("rate", 250.0)))
    controller = PolicyController(
        name, cfg, k=k if k is not None else _default_k(scheduler),
        rate=resolved_rate,
        hint=float(hint if hint is not None else cfg.get("hint", 1.0)),
        window_sec=window_sec)
    if type(scheduler) is not PolicyScheduler:
        scheduler.__class__ = PolicyScheduler
    scheduler.controller = controller
    scheduler._pd_admission_probe = set()
    scheduler._pd_batch_probes = {}
    if cfg.get("pool_role") == "prefill":
        gate = cfg.get("phase_gate", {})
        scheduler._pd_admission_probe.update(gate.get("hold_prefill_once", ()))
        for group, targets in gate.get("hold_prefill_subset_once", ()):
            key, subset = frozenset(group), frozenset(targets)
            if (not subset or not subset < key or key in scheduler._pd_batch_probes
                    or scheduler._pd_admission_probe):
                raise ValueError("ambiguous or invalid prefill deferral")
            scheduler._pd_batch_probes[key] = subset
    existing = getattr(scheduler, "waiting", None)
    queue = controller.make_queue()
    if existing is not None:
        for request in existing:
            queue.add_request(request)
    scheduler.waiting = queue
    return scheduler
