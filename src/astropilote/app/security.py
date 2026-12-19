"""Local loopback guards and lightweight in-memory sliding-window rate limiting."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from astropilote.config import settings

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

_rate_lock = threading.Lock()
_request_timestamps: dict[str, deque[float]] = defaultdict(deque)


def require_local_client(request: Request) -> None:
    """Restrict sensitive configuration writes to direct local loopback clients (blocking reverse proxies)."""
    if request.headers.get("x-forwarded-for") or request.headers.get("forwarded"):
        raise HTTPException(
            status_code=403,
            detail="Configuration changes are disabled behind a reverse proxy.",
        )
    client_host = request.client.host if request.client else None
    allowed = set(_LOOPBACK_HOSTS)
    if "PYTEST_CURRENT_TEST" in os.environ:
        allowed.add("testclient")
    if client_host not in allowed:
        raise HTTPException(
            status_code=403,
            detail="Configuration endpoints are restricted to local loopback connections.",
        )


def enforce_rate_limit(request: Request, bucket: str = "default") -> None:
    """Enforce a per-client sliding-window RPM limit (disabled when `RATE_LIMIT_RPM=0` or in pytest)."""
    rpm = int(settings.rate_limit_rpm or 0)
    if rpm <= 0 or "PYTEST_CURRENT_TEST" in os.environ:
        return

    client_host = (request.client.host if request.client else "unknown") or "unknown"
    key = f"{bucket}:{client_host}"
    now = time.monotonic()
    cutoff = now - 60.0

    with _rate_lock:
        dq = _request_timestamps[key]
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= rpm:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({rpm} requests/minute). Please slow down.",
            )
        dq.append(now)
