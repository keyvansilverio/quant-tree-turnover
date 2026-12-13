"""OWASP API Security Top 10 middleware, token auth, and production guards."""

from __future__ import annotations

import math
import re
import secrets
import threading
import time
import uuid
from collections import deque
from typing import TYPE_CHECKING

from fastapi import HTTPException, Request, status
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING:
    from quant_tree_turnover.config import AppConfig

DEFAULT_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self' ws: wss:; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

_CONTROL_CHARS_RE = re.compile(r"[\r\n\x00-\x1f\x7f]+")


class _PayloadTooLargeError(Exception):
    """Internal signal raised when streamed request body exceeds max_bytes."""


def sanitize_correlation_id(raw_value: str | None) -> str:
    """Strip CR/LF and control characters from X-Request-ID or generate a fresh UUID."""
    if not raw_value:
        return uuid.uuid4().hex
    cleaned = _CONTROL_CHARS_RE.sub("", raw_value).strip()[:128]
    return cleaned if cleaned else uuid.uuid4().hex


def resolve_docs_urls(config: AppConfig) -> dict[str, str | None]:
    """Disable OpenAPI/Swagger/ReDoc in production or when enable_api_docs is false."""
    is_prod = config.dashboard.app_env.strip().lower() == "production"
    if is_prod or not config.dashboard.enable_api_docs:
        return {"docs_url": None, "redoc_url": None, "openapi_url": None}
    return {"docs_url": "/docs", "redoc_url": "/redoc", "openapi_url": "/openapi.json"}


def safe_cors_origins(config: AppConfig) -> list[str]:
    """Return CORS origins, stripping wildcard '*' in production."""
    origins = [origin.strip() for origin in config.dashboard.cors_allowed_origins if origin.strip()]
    if config.dashboard.app_env.strip().lower() == "production":
        return [origin for origin in origins if origin != "*"]
    return origins


class BodySizeLimitMiddleware:
    """Reject HTTP request bodies exceeding max_bytes with HTTP 413 JSON."""

    def __init__(self, app: ASGIApp, max_bytes: int = 1_048_576) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_length_raw = headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                response = JSONResponse(
                    {"detail": "Invalid Content-Length header"},
                    status_code=status.HTTP_400_BAD_REQUEST,
                )
                await response(scope, receive, send)
                return
            if content_length < 0:
                response = JSONResponse(
                    {"detail": "Invalid Content-Length header"},
                    status_code=status.HTTP_400_BAD_REQUEST,
                )
                await response(scope, receive, send)
                return
            if content_length > self.max_bytes:
                response = JSONResponse(
                    {
                        "detail": "Request body too large",
                        "max_bytes": self.max_bytes,
                    },
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                )
                await response(scope, receive, send)
                return

        bytes_received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal bytes_received
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                bytes_received += len(chunk)
                if bytes_received > self.max_bytes:
                    raise _PayloadTooLargeError()
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _PayloadTooLargeError:
            if not response_started:
                response = JSONResponse(
                    {
                        "detail": "Request body too large",
                        "max_bytes": self.max_bytes,
                    },
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                )
                await response(scope, receive, send)


class RateLimitMiddleware:
    """Sliding-window per-IP rate limiter returning HTTP 429 + Retry-After."""

    def __init__(
        self,
        app: ASGIApp,
        requests_per_minute: int = 180,
        exempt_paths: tuple[str, ...] = ("/health/live", "/health/ready", "/favicon.ico"),
        exempt_prefixes: tuple[str, ...] = ("/static/",),
    ) -> None:
        self.app = app
        self.requests_per_minute = max(1, requests_per_minute)
        self.exempt_paths = set(exempt_paths)
        self.exempt_prefixes = exempt_prefixes
        self._window_sec = 60.0
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _is_exempt(self, path: str) -> bool:
        if path in self.exempt_paths:
            return True
        return any(path.startswith(prefix) for prefix in self.exempt_prefixes)

    def _prune_stale_buckets_locked(self, cutoff: float) -> None:
        stale_keys = [
            key for key, dq in self._buckets.items() if not dq or dq[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._buckets[key]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if self._is_exempt(path):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_ip = client[0] if client and len(client) > 0 and client[0] else "unknown"

        now = time.monotonic()
        cutoff = now - self._window_sec

        with self._lock:
            dq = self._buckets.get(client_ip)
            if dq is None:
                dq = deque()
                self._buckets[client_ip] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.requests_per_minute:
                oldest = dq[0]
                retry_after = max(1, math.ceil(self._window_sec - (now - oldest)))
                allowed = False
                remaining = 0
            else:
                dq.append(now)
                allowed = True
                remaining = max(0, self.requests_per_minute - len(dq))
                retry_after = 0

            if len(self._buckets) > 10_000:
                self._prune_stale_buckets_locked(cutoff)

        if not allowed:
            response = JSONResponse(
                {"detail": "Rate limit exceeded"},
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(self.requests_per_minute),
                    "X-RateLimit-Remaining": "0",
                },
            )
            await response(scope, receive, send)
            return

        async def send_with_ratelimit(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-RateLimit-Limit"] = str(self.requests_per_minute)
                headers["X-RateLimit-Remaining"] = str(remaining)
            await send(message)

        await self.app(scope, receive, send_with_ratelimit)


class SecurityHeadersMiddleware:
    """Attach OWASP security headers and strict no-store caching on /api/*."""

    def __init__(self, app: ASGIApp, csp_policy: str = DEFAULT_CSP_POLICY) -> None:
        self.app = app
        self.csp_policy = csp_policy

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
                headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
                headers["Content-Security-Policy"] = self.csp_policy
                headers["X-Permitted-Cross-Domain-Policies"] = "none"
                if path.startswith("/api/") or path == "/api":
                    headers["Cache-Control"] = "no-store"
                    headers["Pragma"] = "no-cache"
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


class CorrelationIdMiddleware:
    """Validate/sanitize X-Request-ID to prevent CRLF header injection."""

    def __init__(self, app: ASGIApp, header_name: str = "X-Request-ID") -> None:
        self.app = app
        self.header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = sanitize_correlation_id(headers.get(self.header_name.lower()))
        scope.setdefault("state", {})["request_id"] = request_id

        if scope["type"] == "websocket":
            await self.app(scope, receive, send)
            return

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                resp_headers = MutableHeaders(scope=message)
                resp_headers[self.header_name] = request_id
            await send(message)

        await self.app(scope, receive, send_with_request_id)


def _extract_provided_token(request: Request) -> str | None:
    x_token = request.headers.get("x-api-token")
    if x_token:
        return x_token.strip()
    auth = request.headers.get("authorization")
    if auth:
        scheme, _, credentials = auth.partition(" ")
        if scheme.lower() == "bearer" and credentials.strip():
            return credentials.strip()
    return None


def require_api_token(request: Request) -> None:
    """FastAPI dependency enforcing constant-time Bearer/X-API-Token check when configured."""
    config: AppConfig | None = getattr(request.app.state, "config", None)
    expected_token: str | None = config.dashboard.api_token if config is not None else None

    if not expected_token:
        return

    provided = _extract_provided_token(request)
    if not provided or not secrets.compare_digest(
        provided.encode("utf-8"),
        expected_token.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API token",
            headers={"WWW-Authenticate": "Bearer"},
        )
