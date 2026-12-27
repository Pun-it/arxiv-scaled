"""ASGI checks that run before any route: request ID, origin, rate, key, and body size."""

import hmac
import json
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from arxiv_scaled.core.ports import Telemetry
from arxiv_scaled.core.settings import ApiSettings
from arxiv_scaled.observability.logs import request_id

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
_OPEN_PATHS = ("/health", "/ready")
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_MAX_CLIENTS = 10_000


def error_body(code: str, message: str, action: str) -> dict[str, dict[str, str]]:
    return {
        "error": {
            "code": code,
            "message": message,
            "action": action,
            "request_id": request_id.get(),
        }
    }


class RateLimiter:
    """At most `limit` requests for each client in any 60 seconds."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit = limit
        self._clock = clock
        self._seen: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    # Returns the seconds to wait, or 0 when the request can run.
    def wait(self, client: str) -> int:
        with self._lock:
            now = self._clock()
            if client not in self._seen and len(self._seen) >= _MAX_CLIENTS:
                self._seen.pop(next(iter(self._seen)))
            times = self._seen.setdefault(client, deque())
            while times and now - times[0] >= 60:
                times.popleft()
            if len(times) >= self._limit:
                return int(60 - (now - times[0])) + 1
            times.append(now)
            return 0


class _TooLarge(Exception):
    pass


def _host_name(value: str) -> str:
    return urlsplit(f"//{value}").hostname or ""


class Guard:
    def __init__(self, app: ASGIApp, settings: ApiSettings, telemetry: Telemetry) -> None:
        self.app = app
        self.telemetry = telemetry
        self.settings = settings
        self.limiter = RateLimiter(settings.rate_limit_per_minute)

    def _refusal(
        self, scope: Scope, headers: dict[str, str]
    ) -> tuple[int, str, str, str, dict[str, str]] | None:
        path = scope["path"]
        token = self.settings.token.get_secret_value() if self.settings.token else ""
        host = headers.get("host", "")
        # Without a key, a web page could reach a local server through DNS rebinding.
        if not token and _host_name(host) not in LOCAL_HOSTS:
            return 403, "forbidden_host", "The Host header is not local.", "Use 127.0.0.1.", {}
        origin = headers.get("origin")
        # A page of another site must not start work with a simple request.
        if origin and urlsplit(origin).netloc != host and origin not in self.settings.cors_origins:
            return (
                403,
                "forbidden_origin",
                "Requests from this web origin are not allowed.",
                "Add it to ARXIV_SCALED_API__CORS_ORIGINS.",
                {},
            )
        if path in _OPEN_PATHS:
            return None
        client = (scope.get("client") or ("unknown",))[0]
        if seconds := self.limiter.wait(client):
            return (
                429,
                "rate_limited",
                "Too many requests.",
                f"Wait {seconds} seconds.",
                {"retry-after": str(seconds)},
            )
        if token and scope["method"] != "OPTIONS":
            scheme, _, value = headers.get("authorization", "").partition(" ")
            given = value if scheme.lower() == "bearer" else headers.get("x-api-key", "")
            if not hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8")):
                return (
                    401,
                    "unauthorized",
                    "The API key is missing or wrong.",
                    "Send it as: Authorization: Bearer <key>.",
                    {"www-authenticate": "Bearer"},
                )
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > self.settings.max_body_bytes:
            return 413, "too_large", "The request body is too large.", "Send less data.", {}
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        given = headers.get("x-request-id", "")
        identity = given if _REQUEST_ID.fullmatch(given) else uuid.uuid4().hex
        reset = request_id.set(identity)
        started = False
        received = 0

        async def tagged(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                # The route template, not the path, so that IDs do not become labels.
                self.telemetry.count(
                    "http_requests_total",
                    route=getattr(scope.get("route"), "path", "none"),
                    status=str(message["status"]),
                )
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", identity.encode()),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        async def refuse(
            status: int, body: dict[str, dict[str, str]], extra: dict[str, str]
        ) -> None:
            data = json.dumps(body).encode()
            raw = [(b"content-type", b"application/json")]
            raw += [(k.encode(), v.encode()) for k, v in extra.items()]
            await tagged({"type": "http.response.start", "status": status, "headers": raw})
            await tagged({"type": "http.response.body", "body": data})

        # A chunked body has no length header, so the bytes are counted too.
        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.settings.max_body_bytes:
                raise _TooLarge
            return message

        try:
            if refusal := self._refusal(scope, headers):
                status, code, message, action, extra = refusal
                return await refuse(status, error_body(code, message, action), extra)
            # Read the body here, so that the size fault does not reach the route as a parse error.
            chunks: list[Message] = []
            try:
                while True:
                    chunk = await limited()
                    chunks.append(chunk)
                    if chunk["type"] != "http.request" or not chunk.get("more_body"):
                        break
            except _TooLarge:
                body = error_body("too_large", "The request body is too large.", "Send less data.")
                return await refuse(413, body, {})

            async def replay() -> Message:
                return chunks.pop(0) if chunks else await receive()

            try:
                await self.app(scope, replay, tagged)
            except Exception:
                if not started:
                    body = error_body(
                        "internal",
                        "The server failed.",
                        "Read the server log with this request ID.",
                    )
                    await refuse(500, body, {})
                raise
        finally:
            request_id.reset(reset)
