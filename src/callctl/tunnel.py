"""A public HTTPS address for the local server, so Twilio can reach it."""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request


class TunnelError(Exception):
    pass


class NgrokTunnel:
    """Runs `ngrok http <port>` and reads its public URL from ngrok's local API."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.url: str | None = None

    def __enter__(self) -> NgrokTunnel:
        if not shutil.which("ngrok"):
            raise TunnelError("ngrok is not installed (or pass --public-url)")
        self.proc = subprocess.Popen(
            ["ngrok", "http", str(self.port), "--log", "stdout"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise TunnelError("ngrok exited; run `ngrok http 7860` to see why")
            try:
                with urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels", timeout=2) as r:
                    for t in json.load(r).get("tunnels", []):
                        if t.get("public_url", "").startswith("https://"):
                            self.url = t["public_url"]
                            return self
            except OSError:
                pass
            time.sleep(0.5)
        self.__exit__()
        raise TunnelError("ngrok did not report a public URL in 20s")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class CloudflaredTunnel:
    """A free Cloudflare quick tunnel (no account): `cloudflared tunnel --url ...`."""

    URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

    def __init__(self, port: int) -> None:
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.url: str | None = None

    def __enter__(self) -> CloudflaredTunnel:
        self.proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        found = threading.Event()
        failure: list[str] = []

        def read() -> None:
            assert self.proc and self.proc.stderr
            for line in self.proc.stderr:
                m = self.URL_RE.search(line)
                if m and not self.url:
                    self.url = m.group(0)
                    found.set()
                elif "provisioning failed" in line and not self.url:
                    failure.append(line.strip())
                    found.set()
            # keep draining so cloudflared never blocks on a full pipe

        threading.Thread(target=read, daemon=True).start()
        if not found.wait(60) or failure:
            self.__exit__()
            if failure and "429" in failure[0]:
                raise TunnelError(
                    "Cloudflare quick tunnels are rate limited right now (429). Wait a few"
                    " minutes, or keep one tunnel open with `agents serve --tunnel` and pass"
                    " its URL to `agents call --public-url`."
                )
            raise TunnelError(failure[0] if failure else "cloudflared gave no public URL in 60s")
        time.sleep(3)  # let the edge route the new hostname before Twilio calls it
        return self

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def open_tunnel(port: int):
    """cloudflared if installed (free, no account), else ngrok."""
    if _in_use(port):
        # Something else, say a local `agents talk` with open browser calls, already
        # answers on this port: a public tunnel would expose it.
        raise TunnelError(f"port {port} is already in use; stop that server or pass --port")
    if shutil.which("cloudflared"):
        return CloudflaredTunnel(port)
    if shutil.which("ngrok"):
        return NgrokTunnel(port)
    raise TunnelError(
        "no tunnel tool found: install cloudflared (free, no account) or pass --public-url"
    )
