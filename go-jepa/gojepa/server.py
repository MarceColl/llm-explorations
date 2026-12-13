from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gojepa.go_rules import (
    BLACK,
    BOARD_SIZE,
    KOMI,
    N_CELLS,
    PASS_ACTION,
    GoState,
    apply_move,
    legal_actions,
    score_chinese,
)
from gojepa.mcts import run_latent_mcts
from gojepa.model import LATENT_C, GoJEPAEngine

STATIC_DIR = Path(__file__).parent / "static"


def _state_from_dict(d: dict[str, Any] | None) -> GoState:
    if not d:
        return GoState.empty()
    board = tuple(int(v) for v in d.get("board", [0] * N_CELLS))
    if len(board) != N_CELLS:
        raise ValueError(f"Expected board length {N_CELLS}, got {len(board)}")
    return GoState(
        board=board,
        to_play=int(d.get("to_play", BLACK)),
        passes=int(d.get("passes", 0)),
        ko_point=int(d.get("ko_point", -1)),
        move_count=int(d.get("move_count", 0)),
        captures_b=int(d.get("captures_b", 0)),
        captures_w=int(d.get("captures_w", 0)),
    )


def _state_to_dict(st: GoState) -> dict[str, Any]:
    bs, ws, diff = score_chinese(st)
    return {
        "board": list(st.board),
        "to_play": st.to_play,
        "passes": st.passes,
        "ko_point": st.ko_point,
        "move_count": st.move_count,
        "captures_b": st.captures_b,
        "captures_w": st.captures_w,
        "legal_actions": legal_actions(st),
        "game_over": st.is_over(),
        "score": {"black": bs, "white": ws, "diff": diff},
    }


def make_handler(engine: GoJEPAEngine, lock: threading.Lock) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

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
                        "board_size": BOARD_SIZE,
                        "komi": KOMI,
                        "param_count": engine.param_count,
                        "latent_shape": [BOARD_SIZE, BOARD_SIZE, LATENT_C],
                        "train_ms": round(engine.train_ms, 1),
                        "n_windows": engine.n_windows,
                        "probe_val_acc": engine.probe.val_acc,
                        "probe_imagined_acc": engine.probe.imagined_acc,
                        "train_history": engine.train_history,
                        "initial_state": _state_to_dict(GoState.empty()),
                    }
                )
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                st = _state_from_dict(body.get("state"))

                if self.path == "/api/move":
                    if st.is_over():
                        self._send_json({"ok": False, "error": "Game is already over", "state": _state_to_dict(st)})
                        return
                    action = int(body.get("action", PASS_ACTION))
                    res = apply_move(st, action)
                    if res is None:
                        self._send_json({"ok": False, "error": "Illegal move (occupied, suicide, or ko)", "state": _state_to_dict(st)})
                        return
                    nxt, captured = res
                    self._send_json({"ok": True, "action": action, "captured": captured, "state": _state_to_dict(nxt)})
                    return

                if self.path in ("/api/ai_move", "/api/analyze"):
                    do_apply = self.path == "/api/ai_move" and bool(body.get("apply", True))
                    n_sims = max(20, min(400, int(body.get("n_sims", 120))))
                    temperature = float(body.get("temperature", 0.0))

                    if st.is_over():
                        self._send_json({"ok": True, "state": _state_to_dict(st), "mcts": None})
                        return

                    with lock:
                        mcts_out = run_latent_mcts(engine, st, n_sims=n_sims, temperature=temperature)

                    if not do_apply:
                        self._send_json({"ok": True, "state": _state_to_dict(st), "mcts": mcts_out})
                        return

                    chosen = int(mcts_out["action"])
                    res = apply_move(st, chosen)
                    if res is None:
                        chosen = PASS_ACTION
                        res = apply_move(st, chosen)
                        assert res is not None
                    nxt, captured = res
                    self._send_json(
                        {
                            "ok": True,
                            "action": chosen,
                            "captured": captured,
                            "state": _state_to_dict(nxt),
                            "mcts": mcts_out,
                        }
                    )
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Go-JEPA: 5x5 Go Spatial JEPA World Model + Latent MCTS")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--games", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()

    print(f"Training Go-JEPA on {args.games} tactical 5x5 Go games ({args.steps} steps on MLX)...")
    engine = GoJEPAEngine(n_games=args.games, steps=args.steps)
    assert engine.probe is not None
    print(
        f"Ready in {engine.train_ms / 1000:.1f}s | {engine.param_count:,} params | "
        f"probe val={engine.probe.val_acc:.3f}, 1-step imagined={engine.probe.imagined_acc:.3f}"
    )

    lock = threading.Lock()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, lock))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Go-JEPA listening at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
