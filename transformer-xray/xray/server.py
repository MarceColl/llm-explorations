from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from xray.engine import DEFAULT_MODEL_ID, AblationSpec, QwenXRayEngine

STATIC_DIR = Path(__file__).parent / "static"


def make_handler(engine: QwenXRayEngine) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class XRayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "model": engine.model_id,
                        "n_layers": engine.n_layers,
                        "d_model": engine.d_model,
                    }
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                with lock:
                    if self.path == "/api/trace":
                        prompt = str(body.get("prompt", ""))
                        pos = body.get("pos")
                        track_id = body.get("track_token_id")
                        ab = AblationSpec.from_dict(body.get("ablation"))
                        engine.trace_prompt(prompt, ablation=ab)
                        data = engine.inspect_position(
                            pos=int(pos) if pos is not None else None,
                            track_token_id=int(track_id) if track_id is not None else None,
                        )
                        self._send_json(data)
                        return
                    if self.path == "/api/inspect":
                        pos = body.get("pos")
                        track_id = body.get("track_token_id")
                        data = engine.inspect_position(
                            pos=int(pos) if pos is not None else None,
                            track_token_id=int(track_id) if track_id is not None else None,
                        )
                        self._send_json(data)
                        return
                    if self.path == "/api/layer_internals":
                        layer_idx = int(body.get("layer", 0))
                        pos = body.get("pos")
                        track_id = body.get("track_token_id")
                        data = engine.inspect_layer_internals(
                            layer_idx,
                            pos=int(pos) if pos is not None else None,
                            track_token_id=int(track_id) if track_id is not None else None,
                        )
                        self._send_json(data)
                        return
                    if self.path == "/api/geometry":
                        layer_idx = int(body.get("layer", 0))
                        pos = body.get("pos")
                        track_id = body.get("track_token_id")
                        data = engine.inspect_layer_geometry(
                            layer_idx,
                            pos=int(pos) if pos is not None else None,
                            track_token_id=int(track_id) if track_id is not None else None,
                        )
                        self._send_json(data)
                        return
                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return XRayHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Qwen2.5 Transformer X-Ray web inspector")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="MLX Qwen2 model repo")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    print(f"Loading {args.model} ...", file=sys.stderr)
    engine = QwenXRayEngine(args.model)
    print(
        f"Loaded {engine.model_id} ({engine.n_layers} layers × {engine.d_model}d, "
        f"{engine.n_heads} heads, {engine.intermediate_size} MLP neurons) in {engine.load_ms:.0f}ms",
        file=sys.stderr,
    )
    engine.trace_prompt("The capital of Spain is")
    url = f"http://{args.host}:{args.port}"
    print(f"Transformer X-Ray running at {url}  (Ctrl-C to stop)", file=sys.stderr)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
