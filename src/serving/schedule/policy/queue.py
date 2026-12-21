"""Priority queue over live vLLM Requests driven by the policy controller.

Implements the pinned vLLM ``RequestQueue`` contract (add/pop/peek/prepend/
remove/bool/len/iter).  Ordering is recomputed lazily from the controller's
key function, so window-boundary knob updates take effect on the next call.
``prepend_request`` inserts by priority rather than at the front: a request
that was just preempted returns to its key position instead of bouncing
back to the head.
"""

from __future__ import annotations

import math

try:  # the pinned wheel is only present inside the scheduler worker
    from vllm.v1.core.sched.request_queue import RequestQueue as _RequestQueueBase
except Exception:  # pragma: no cover - exercised by the offline tests
    class _RequestQueueBase:  # type: ignore[no-redef]
        """Duck-typed stand-in so the module imports without vLLM."""


def _request_id(request) -> str:
    return str(getattr(request, "request_id", id(request)))


class DynamicRequestQueue(_RequestQueueBase):
    """Key-ordered waiting queue; deterministically re-sorts on access."""

    def __init__(self, controller):
        self._controller = controller
        self._requests: dict[str, object] = {}

    def _sort_key(self, request):
        key = self._controller.key(request)
        if key is None or not math.isfinite(float(key)):
            key = 0.0
        arrival = float(getattr(request, "arrival_time", 0.0))
        return (float(key), arrival, _request_id(request))

    def _ordered(self):
        return sorted(self._requests.values(), key=self._sort_key)

    # -- RequestQueue API ---------------------------------------------------
    def add_request(self, request) -> None:
        self._requests[_request_id(request)] = request

    def pop_request(self):
        ordered = self._ordered()
        if not ordered:
            raise IndexError("pop from an empty DynamicRequestQueue")
        request = ordered[0]
        del self._requests[_request_id(request)]
        return request

    def peek_request(self):
        ordered = self._ordered()
        if not ordered:
            raise IndexError("peek from an empty DynamicRequestQueue")
        return ordered[0]

    def prepend_request(self, request) -> None:
        # Priority insertion, not FIFO insertion (see module docstring).
        self._requests[_request_id(request)] = request

    def prepend_requests(self, requests) -> None:
        for request in requests:
            self._requests[_request_id(request)] = request

    def remove_request(self, request) -> None:
        self._requests.pop(_request_id(request), None)

    def remove_requests(self, requests) -> None:
        for request in requests:
            self._requests.pop(_request_id(request), None)

    def __bool__(self) -> bool:
        return bool(self._requests)

    def __len__(self) -> int:
        return len(self._requests)

    def __iter__(self):
        return iter(self._ordered())

    def __reversed__(self):
        return iter(reversed(self._ordered()))

    def __contains__(self, request) -> bool:
        return _request_id(request) in self._requests

    def all_request_ids(self) -> tuple[str, ...]:
        return tuple(self._requests)
