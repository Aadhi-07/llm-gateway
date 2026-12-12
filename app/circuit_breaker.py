from collections.abc import Callable
from enum import StrEnum
import logging
import time

logger = logging.getLogger("llm_gateway")


class CircuitState(StrEnum):
    """States for a per-provider circuit breaker."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Per-provider circuit breaker to fail fast when an upstream is unhealthy.

    WHY a circuit breaker:
    If a provider is down or timing out, retrying it on every request wastes
    latency and keeps hitting a struggling service. Opening the circuit skips
    it immediately and gives it a cooldown window before sending one probe.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failure_count

    def _transition(self, new_state: CircuitState) -> None:
        if self._state != new_state:
            logger.warning(
                "provider=%s circuit=%s->%s",
                self.name,
                self._state.value,
                new_state.value,
                extra={
                    "event": "circuit_state_changed",
                    "provider": self.name,
                    "old_state": self._state.value,
                    "new_state": new_state.value,
                },
            )
            self._state = new_state

    def allow_request(self) -> bool:
        """Return True if the request may call this provider, else False."""
        if self._state == CircuitState.CLOSED:
            return True

        if self._state == CircuitState.OPEN:
            assert self._opened_at is not None
            if (self._clock() - self._opened_at) >= self._cooldown_seconds:
                self._transition(CircuitState.HALF_OPEN)
                self._probe_in_flight = True
                return True
            return False

        # HALF_OPEN: allow only one concurrent probe request through.
        if not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        """Reset failure count and close the circuit after a successful call."""
        self._failure_count = 0
        self._opened_at = None
        self._probe_in_flight = False
        if self._state != CircuitState.CLOSED:
            self._transition(CircuitState.CLOSED)

    def record_failure(self, retryable: bool) -> None:
        """Record a failure; only retryable failures count toward tripping."""
        if not retryable:
            # Release probe slot if a non-retryable client error occurred mid-probe.
            if self._state == CircuitState.HALF_OPEN:
                self._probe_in_flight = False
            return

        if self._state == CircuitState.HALF_OPEN:
            self._probe_in_flight = False
            self._failure_count = self._failure_threshold
            self._opened_at = self._clock()
            self._transition(CircuitState.OPEN)
            return

        if self._state == CircuitState.CLOSED:
            self._failure_count += 1
            if self._failure_count >= self._failure_threshold:
                self._opened_at = self._clock()
                self._probe_in_flight = False
                self._transition(CircuitState.OPEN)
