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
    GoState,
    apply_move,
    default_komi,
    legal_actions,
    score_chinese,
)
from gojepa.mcts import run_latent_mcts
from gojepa.model import GoJEPAEngine
from gojepa.train import default_checkpoint_for_size

STATIC_DIR = Path(__file__).parent / "static"


def _state_from_dict(d: dict[str, Any] | None, board_size: int) -> GoState:
    if not d:
        return GoState.empty(board_size)
    n_cells = board_size * board_size
    board = tuple(int(v) for v in d.get("board", [0] * n_cells))
    if len(board) != n_cells:
        raise ValueError(f"Expected board length {n_cells}, got {len(board)}")
    return GoState(
        board=board,
        board_size=board_size,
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
        "board_size": st.board_size,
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


def _info_payload(engine: GoJEPAEngine) -> dict[str, Any]:
    assert engine.probe is not None
    sz = engine.board_size
    return {
        "board_size": sz,
        "komi": default_komi(sz),
        "param_count": engine.param_count,
        "latent_shape": [sz, sz, engine.model.latent_c],
        "generation": engine.generation,
        "champion_gen": engine.champion_gen,
        "train_ms": round(engine.train_ms, 1),
        "n_windows": engine.n_windows,
        "probe_val_acc": engine.probe.val_acc,
        "probe_imagined_acc": engine.probe.imagined_acc,
        "train_history": engine.train_history,
        "selfplay_history": engine.selfplay_history,
        "initial_state": _state_to_dict(GoState.empty(sz)),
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
                with lock:
                    engine.maybe_reload_checkpoint()
                    payload = _info_payload(engine)
                self._send_json(payload)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                sz = engine.board_size
                pass_act = sz * sz
                st = _state_from_dict(body.get("state"), sz)

                if self.path == "/api/move":
                    if st.is_over():
                        self._send_json({"ok": False, "error": "Game is already over", "state": _state_to_dict(st)})
                        return
                    action = int(body.get("action", pass_act))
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
                        engine.maybe_reload_checkpoint()
                        mcts_out = run_latent_mcts(engine, st, n_sims=n_sims, temperature=temperature)

                    if not do_apply:
                        self._send_json({"ok": True, "state": _state_to_dict(st), "mcts": mcts_out})
                        return

                    chosen = int(mcts_out["action"])
                    res = apply_move(st, chosen)
                    if res is None:
                        chosen = pass_act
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

                if self.path == "/api/selfplay":
                    default_g = 256 if sz <= 5 else 128
                    n_games = max(32, min(320, int(body.get("n_games", default_g))))
                    n_sims = max(32, min(128, int(body.get("n_sims", 64))))
                    steps = max(100, min(600, int(body.get("steps", 250))))
                    with lock:
                        engine.maybe_reload_checkpoint()
                        record = engine.run_selfplay_generation(
                            n_games=n_games,
                            batch_size_games=min(128, n_games),
                            n_sims=n_sims,
                            steps=steps,
                            batch_size=128,
                        )
                        info = _info_payload(engine)
                    self._send_json({"ok": True, "record": record, "info": info})
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Go-JEPA: Spatial JEPA World Model + Latent MCTS")
    parser.add_argument("--board-size", type=int, default=9, choices=[5, 7, 9])
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--selfplay-gens", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--retrain", action="store_true", help="Ignore cached checkpoint and retrain from Gen 0")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else default_checkpoint_for_size(args.board_size)
    if args.retrain and ckpt.exists():
        for p in (ckpt, ckpt.with_suffix(".json"), ckpt.with_name(ckpt.stem + "_gen0.safetensors")):
            if p.exists():
                p.unlink()

    if ckpt.exists():
        print(f"Loading {args.board_size}x{args.board_size} Go-JEPA checkpoint from {ckpt}...", flush=True)
    else:
        print(
            f"Training {args.board_size}x{args.board_size} Go-JEPA on {args.games} tactical games ({args.steps} steps)...",
            flush=True,
        )

    engine = GoJEPAEngine(
        board_size=args.board_size,
        n_games=args.games,
        steps=args.steps,
        checkpoint_path=ckpt,
        selfplay_gens=args.selfplay_gens,
    )
    assert engine.probe is not None
    print(
        f"Ready ({args.board_size}x{args.board_size}, Gen {engine.generation}) | {engine.param_count:,} params | "
        f"probe s0={engine.probe.val_acc:.3f}, 1-step imagined={engine.probe.imagined_acc:.3f}",
        flush=True,
    )

    lock = threading.Lock()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, lock))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Go-JEPA listening at {url}", flush=True)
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
