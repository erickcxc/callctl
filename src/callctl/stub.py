"""A local webhook receiver for testing agent tools without a real app."""

from __future__ import annotations

import hmac
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from callctl.tools import sign

MAX_SKEW_SECS = 300


def verify(secret: str, body: bytes, timestamp: str | None, signature: str | None) -> bool:
    """Check an X-Callctl-Signature header. Rejects old timestamps (replays)."""
    if not timestamp or not signature or not timestamp.isdigit():
        return False
    if abs(time.time() - int(timestamp)) > MAX_SKEW_SECS:
        return False
    return hmac.compare_digest(sign(secret, body, timestamp), signature)


def create_stub_app(out: Path, secret: str | None = None) -> FastAPI:
    app = FastAPI(title="callctl tool stub")
    out.parent.mkdir(parents=True, exist_ok=True)

    @app.post("/{path:path}")
    async def receive(path: str, request: Request):
        body = await request.body()
        if secret is not None and not verify(
            secret,
            body,
            request.headers.get("x-callctl-timestamp"),
            request.headers.get("x-callctl-signature"),
        ):
            return JSONResponse({"ok": False, "error": "bad signature"}, status_code=401)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return JSONResponse({"ok": False, "error": "body is not JSON"}, status_code=400)
        record = {"at": datetime.now(UTC).isoformat(), "path": "/" + path, **payload}
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{record['at']}  {payload.get('tool')}  {json.dumps(payload.get('arguments'))}")
        return {"ok": True, "message": "Saved. Tell the caller it is taken care of."}

    return app


def serve_stub(port: int, out: Path, secret_env: str | None) -> None:
    import uvicorn

    secret = None
    if secret_env:
        secret = os.environ.get(secret_env)
        if not secret:
            raise SystemExit(f"{secret_env} is not set")
    print(f"tool stub on http://127.0.0.1:{port}  recording to {out}")
    uvicorn.run(create_stub_app(out, secret), host="127.0.0.1", port=port, log_level="warning")
