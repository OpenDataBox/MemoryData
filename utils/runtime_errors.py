"""Classify run-level failures without depending on individual methods."""

from __future__ import annotations

from collections.abc import Iterator


_FATAL_HTTP_STATUS_CODES = frozenset({401, 403, 408, 429})
_FATAL_EXCEPTION_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "AuthenticationError",
        "ConnectError",
        "ConnectTimeout",
        "ConnectionError",
        "NotFoundError",
        "OutOfMemoryError",
        "PermissionDeniedError",
        "PoolTimeout",
        "RateLimitError",
        "ReadTimeout",
        "ServiceUnavailableError",
    }
)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its explicit/implicit causes once each."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _status_code(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        return None


def is_fatal_runtime_error(exc: BaseException) -> bool:
    """Return whether continuing the current run would predictably waste work.

    Ordinary method errors are deliberately non-fatal. Only explicit abort
    markers, missing runtime dependencies, resource exhaustion, and exhausted
    provider/transport failures stop the run.
    """
    for current in _exception_chain(exc):
        if getattr(current, "abort_experiment", False):
            return True
        if isinstance(
            current,
            (ImportError, MemoryError, ConnectionError, TimeoutError),
        ):
            return True
        if type(current).__name__ in _FATAL_EXCEPTION_NAMES:
            return True
        status_code = _status_code(current)
        if status_code in _FATAL_HTTP_STATUS_CODES:
            return True
        if status_code is not None and status_code >= 500:
            return True
    return False
