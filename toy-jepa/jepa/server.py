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

from jepa.model import LATENT_DIM, ToyJEPAEngine
from jepa.sim import BARRIER, BallState, is_valid_pos, render_frame, step_physics

STATIC_DIR = Path(__file__).parent / "static"


def _parse_state(d: dict[str, Any]) -> BallState:
    return BallState(
        x=float(d["x"]),
        y=float(d["y"]),
        vx=float(d.get("vx", 0.0)),
        vy=float(d.get("vy", 0.0)),
    )


def make_handler(engine: ToyJEPAEngine) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class JEPAHandler(BaseHTTPRequestHandler):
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
            if self.path == "/api/info":
                assert engine.probe is not None
                self._send_json(
                    {
                        "latent_dim": LATENT_DIM,
                        "barrier": list(BARRIER),
                        "train_ms": round(engine.train_ms, 1),
                        "history": engine.train_history,
                        "probe": {
                            "r2_pos": engine.probe.r2_pos,
                            "r2_vel": engine.probe.r2_vel,
                            "mae_pos": engine.probe.mae_pos,
                        },
                        "manifold_pca": engine.manifold_pca,
                    }
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                with lock:
                    if self.path == "/api/plan_step":
                        prev = _parse_state(body["prev"])
                        curr = _parse_state(body["curr"])
                        goal = (float(body["goal"]["x"]), float(body["goal"]["y"]))
                        horizon = int(body.get("horizon", 16))
                        plan = engine.plan_mpc(prev, curr, goal, horizon=horizon)
                        nxt = step_physics(curr, (plan["action"][0], plan["action"][1]))
                        f_prev = render_frame(curr.x, curr.y)
                        f_curr = render_frame(nxt.x, nxt.y)
                        self._send_json(
                            {
                                "prev": {"x": round(curr.x, 4), "y": round(curr.y, 4), "vx": round(curr.vx, 4), "vy": round(curr.vy, 4)},
                                "curr": {"x": round(nxt.x, 4), "y": round(nxt.y, 4), "vx": round(nxt.vx, 4), "vy": round(nxt.vy, 4)},
                                "plan": plan,
                                "pixels_prev": [[round(float(v), 2) for v in row] for row in f_prev.tolist()],
                                "pixels_curr": [[round(float(v), 2) for v in row] for row in f_curr.tolist()],
                            }
                        )
                        return
                    if self.path == "/api/rollout":
                        prev = _parse_state(body["prev"])
                        curr = _parse_state(body["curr"])
                        horizon = int(body.get("horizon", 12))
                        rc = engine.rollout_comparison(prev, curr, [(0.0, 0.0)] * horizon)
                        f_prev = render_frame(prev.x, prev.y)
                        f_curr = render_frame(curr.x, curr.y)
                        self._send_json(
                            {
                                "rollout": rc,
                                "pixels_prev": [[round(float(v), 2) for v in row] for row in f_prev.tolist()],
                                "pixels_curr": [[round(float(v), 2) for v in row] for row in f_curr.tolist()],
                            }
                        )
                        return
                    if self.path == "/api/energy_map":
                        prev = _parse_state(body["prev"])
                        curr = _parse_state(body["curr"])
                        act = body.get("action", [0.0, 0.0])
                        emap = engine.energy_landscape(prev, curr, (float(act[0]), float(act[1])), grid_n=16)
                        self._send_json(emap)
                        return
                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return JEPAHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Toy JEPA Bouncing-Ball World Model (MLX)")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print(
        f"Training ToyJEPA (R^{LATENT_DIM}, {args.episodes} episodes, {args.steps} steps, 8-step unroll, barrier arena, ZERO coordinates)...",
        file=sys.stderr,
    )
    engine = ToyJEPAEngine(steps=args.steps, n_episodes=args.episodes, unroll_k=8)
    assert engine.probe is not None
    print(
        f"Trained in {engine.train_ms / 1000:.2f}s | pred_loss={engine.train_history[-1]['pred']} | "
        f"Frozen Linear Probe: R²_pos={engine.probe.r2_pos}, R²_vel={engine.probe.r2_vel}, MAE={engine.probe.mae_pos}",
        file=sys.stderr,
    )

    url = f"http://{args.host}:{args.port}"
    print(f"Toy JEPA Playground running at {url}  (Ctrl-C to stop)", file=sys.stderr)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
