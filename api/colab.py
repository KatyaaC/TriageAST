"""
api/colab.py — run the API inside the notebook kernel.

Why not `!uvicorn api.main:app`? A subprocess would try to open the Drive
Qdrant folder that the notebook already holds and crash on the lock. Serving
from a background thread in the SAME process means the app and the notebook
share one client from get_qdrant_client().

    from api.colab import serve
    server = serve(port=8000)          # also prints a browser URL via Colab's port proxy
    import httpx; httpx.post(server.url + "/triage", json={"repo": "tests/fixtures/vuln_app"}).json()
    server.stop()
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import uvicorn


@dataclass
class ServerHandle:
    server: uvicorn.Server
    thread: threading.Thread
    url: str
    public_url: str | None

    def stop(self, timeout: float = 10.0) -> None:
        self.server.should_exit = True
        self.thread.join(timeout)


def colab_proxy_url(port: int) -> str | None:
    try:
        from google.colab.output import eval_js
        return eval_js(f"google.colab.kernel.proxyPort({port})")
    except Exception:
        return None


def serve(app=None, port: int = 8000, host: str = "127.0.0.1", timeout: float = 30.0) -> ServerHandle:
    if app is None:
        from api.main import create_app
        app = create_app()
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True, name="cvepatchrag-api")
    thread.start()
    deadline = time.monotonic() + timeout
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError(f"API failed to start on port {port}")
        time.sleep(0.05)
    public = colab_proxy_url(port)
    if public:
        print(f"CVE-PatchRAG API: {public}docs")
    return ServerHandle(server, thread, f"http://{host}:{port}", public)
