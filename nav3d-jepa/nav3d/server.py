from __future__ import annotations

import argparse
import base64
import json
import math
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from nav3d.model import IMG_SIZE, LATENT_DIM, Nav3DJEPAEngine
from nav3d.sim3d import (
    CEIL_Z,
    LANDMARKS,
    PILLAR_MAX,
    PILLAR_MIN,
    ROOM_HALF,
    Z_MAX,
    Z_MIN,
    Pose3D,
    random_valid_pose,
    step_pose,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

PRESETS: list[dict[str, Any]] = [
    {
        "id": "cross_climb",
        "name": "Cross-Monolith + 180° Turn + Climb",
        "desc": "Starts low facing the West wall; must turn 180°, climb, and fly around/over the central monolith to match the high East camera view.",
        "start": {"x": -0.65, "y": 0.0, "z": 0.36, "yaw": 3.0},
        "goal": {"x": 0.62, "y": 0.15, "z": 0.80, "yaw": 0.30},
        "horizon": 14,
    },
    {
        "id": "low_detour",
        "name": "Low Cross-Monolith Detour",
        "desc": "Direct line-of-sight is blocked by the central monolith; JEPA plans a detour around or over it purely from RGB pixels.",
        "start": {"x": -0.62, "y": 0.0, "z": 0.40, "yaw": 0.0},
        "goal": {"x": 0.62, "y": 0.0, "z": 0.40, "yaw": 0.0},
        "horizon": 14,
    },
    {
        "id": "climb_turn",
        "name": "3D Climb & Heading Match",
        "desc": "Combines lateral room traversal, vertical ascent (+0.45 z), and a 90° camera turn.",
        "start": {"x": -0.62, "y": -0.55, "z": 0.35, "yaw": 1.20},
        "goal": {"x": -0.45, "y": 0.55, "z": 0.80, "yaw": -0.40},
        "horizon": 12,
    },
    {
        "id": "diagonal_dive",
        "name": "High-to-Low Diagonal Dive",
        "desc": "Starts near the ceiling in the NE corner and descends diagonally past the monolith toward the SW cyan sphere.",
        "start": {"x": 0.62, "y": 0.42, "z": 0.96, "yaw": -2.40},
        "goal": {"x": -0.52, "y": -0.42, "z": 0.30, "yaw": -2.20},
        "horizon": 14,
    },
]


def _rgb_to_payload(rgb: np.ndarray) -> dict[str, Any]:
    u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = u8.shape
    return {"w": w, "h": h, "rgb_b64": base64.b64encode(u8.tobytes()).decode("ascii")}


def _pose_from_dict(d: dict[str, Any]) -> Pose3D:
    return Pose3D(
        x=float(d["x"]),
        y=float(d["y"]),
        z=float(d["z"]),
        yaw=float(d["yaw"]),
    )


def _render_state(
    engine: Nav3DJEPAEngine,
    pose: Pose3D,
    goal: Pose3D | None = None,
) -> dict[str, Any]:
    engine.model.eval()
    hd_rgb = engine.renderer_hd.render_one(pose)
    lo_rgb = engine.renderer_model.render_one(pose)
    _, z_cur = engine.model.encode_z(mx.array(lo_rgb[None, ...]))
    dec = engine.decode_latents_probe(z_cur)[0]
    out: dict[str, Any] = {
        "pose": pose.as_dict(),
        "probe_pose": {
            "x": round(float(dec[0]), 3),
            "y": round(float(dec[1]), 3),
            "z": round(float(dec[2]), 3),
            "yaw": round(float(dec[3]), 3),
        },
        "hd": _rgb_to_payload(hd_rgb),
        "model_in": _rgb_to_payload(lo_rgb),
    }
    if goal is not None:
        g_lo = engine.renderer_model.render_one(goal)
        _, z_goal = engine.model.encode_z(mx.array(g_lo[None, ...]))
        mx.eval(z_cur, z_goal)
        dist = float(mx.sum((z_cur - z_goal) ** 2).item())
        d_xyz = math.sqrt((pose.x - goal.x) ** 2 + (pose.y - goal.y) ** 2 + (pose.z - goal.z) ** 2)
        ang_err = math.degrees(abs((pose.yaw - goal.yaw + math.pi) % (2.0 * math.pi) - math.pi))
        out["latent_dist"] = round(dist, 4)
        out["xyz_err"] = round(d_xyz, 4)
        out["yaw_err_deg"] = round(ang_err, 1)
    return out


def make_handler(engine: Nav3DJEPAEngine) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()
    rng = np.random.default_rng(2026)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/info":
                assert engine.probe_metrics is not None
                self._send_json(
                    {
                        "params": engine.param_count,
                        "latent_dim": LATENT_DIM,
                        "img_size": IMG_SIZE,
                        "hd_size": engine.renderer_hd.width,
                        "train_ms": round(engine.train_ms, 1),
                        "loaded_from_cache": engine.loaded_from_cache,
                        "train_history": engine.train_history,
                        "probe_metrics": engine.probe_metrics.as_dict(),
                        "sadl_geometry": engine.sadl_geometry,
                        "manifold_pca": engine.manifold_pca,
                        "scene": {
                            "room_half": ROOM_HALF,
                            "ceil_z": CEIL_Z,
                            "z_min": Z_MIN,
                            "z_max": Z_MAX,
                            "pillar_min": list(PILLAR_MIN),
                            "pillar_max": list(PILLAR_MAX),
                            "landmarks": [
                                {"x": cx, "y": cy, "z": cz, "r": sr, "rgb": list(rgb)}
                                for cx, cy, cz, sr, rgb in LANDMARKS
                            ],
                        },
                        "presets": PRESETS,
                    }
                )
                return

            self._send_json({"error": f"Not found: {path}"}, status=404)

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                return

            with lock:
                if path == "/api/render":
                    pose = _pose_from_dict(body["pose"])
                    goal = _pose_from_dict(body["goal"]) if body.get("goal") else None
                    self._send_json(_render_state(engine, pose, goal))
                    return

                if path == "/api/step":
                    pose = _pose_from_dict(body["pose"])
                    act = body["action"]
                    goal = _pose_from_dict(body["goal"]) if body.get("goal") else None
                    nxt = step_pose(pose, (float(act[0]), float(act[1]), float(act[2])))
                    self._send_json(_render_state(engine, nxt, goal))
                    return

                if path == "/api/plan_step":
                    pose = _pose_from_dict(body["pose"])
                    goal = _pose_from_dict(body["goal"])
                    horizon = int(body.get("horizon", 12))
                    mode = str(body.get("mode", "direct"))
                    if mode not in ("direct", "actor_cem", "pure_cem"):
                        mode = "direct"
                    apply_step = bool(body.get("apply", True))
                    warm_raw = body.get("warm_start")
                    warm = np.array(warm_raw, dtype=np.float32) if warm_raw else None
                    prev_act = body.get("prev_action")
                    plan = engine.plan_step(
                        pose,
                        goal,
                        mode=mode,
                        horizon=horizon,
                        warm_start=warm,
                        prev_action=prev_act,
                    )
                    nxt = step_pose(pose, plan["action"]) if apply_step else pose
                    state = _render_state(engine, nxt, goal)
                    state["plan"] = plan
                    self._send_json(state)
                    return

                if path == "/api/random_pose":
                    p = random_valid_pose(rng)
                    goal = _pose_from_dict(body["goal"]) if body.get("goal") else None
                    self._send_json(_render_state(engine, p, goal))
                    return

            self._send_json({"error": f"Not found: {path}"}, status=404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Visual JEPA Navigation Simulator & Latent MPC Server")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--retrain", action="store_true", help="Ignore cached weights and retrain from scratch")
    parser.add_argument("--steps", type=int, default=5000)
    args = parser.parse_args()

    print(f"Initializing Nav3D Visual JEPA (retrain={args.retrain})...")
    engine = Nav3DJEPAEngine(steps=args.steps, use_cache=True, retrain=args.retrain)
    assert engine.probe_metrics is not None
    m = engine.probe_metrics
    src = "cached weights" if engine.loaded_from_cache else f"trained in {engine.train_ms/1000:.1f}s"
    g = engine.sadl_geometry
    print(
        f"Ready ({src}, {engine.param_count:,} params) | "
        f"SADL f_H={g.get('f_H', 0):.3f} erank={g.get('erank_H', 0):.1f} | "
        f"MLP probe R2_xyz={m.mlp_r2_xyz:.3f} R2_yaw={m.mlp_r2_yaw:.3f} | "
        f"8-step open-loop rollout R2_xyz={m.rollout8_r2_xyz:.3f} yaw MAE={m.rollout8_mae_deg:.1f} deg"
    )

    server = HTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Serving Nav3D Visual JEPA at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Nav3D Visual JEPA server.")
        server.server_close()


if __name__ == "__main__":
    main()
