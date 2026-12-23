"""Request size and rate limits."""
import json
import time
from collections import deque
from threading import Lock

from rag.config import env

MULTIPART_OVERHEAD = 64 * 1024


def max_upload() -> int:
    return int(env("MAX_UPLOAD_MB", "25")) * 1024 * 1024


class BodyLimit:
    """Refuse large bodies before they are written to disk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS", "DELETE"):
            return await self.app(scope, receive, send)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if not length.isdigit():
            return await refuse(send, 411, "Content-Length required")
        if int(length) > max_upload() + MULTIPART_OVERHEAD:
            return await refuse(send, 413, f"Files can be up to {env('MAX_UPLOAD_MB', '25')} MB")
        await self.app(scope, receive, send)


async def refuse(send, status, detail):
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class Rate:
    """Sliding one-minute window per caller, in this process."""

    def __init__(self):
        self.seen: dict[str, deque] = {}
        self.lock = Lock()

    def allow(self, caller: str, limit: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            if len(self.seen) > 10_000:
                self.seen = {k: v for k, v in self.seen.items() if v and v[-1] > now - 60}
            times = self.seen.setdefault(caller, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= limit:
                return False
            times.append(now)
            return True
