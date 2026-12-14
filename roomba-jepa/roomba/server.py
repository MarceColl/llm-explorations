from __future__ import annotations

import argparse
import base64
import json
import math
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from roomba.model import DEFAULT_IMG_SIZE, LATENT_DIM, RoombaJEPAEngine
from roomba.sim import (
    CoverageGrid,
    LiDARBaselineController,
    RoombaPose,
    scan_lidar_2d,
    scene_metadata,
    step_roomba,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

START_PRESETS: list[dict[str, Any]] = [
    {
        "id": "nw_full",
        "name": "Full Apartment Clean (NW Start)",
        "desc": "Starts in the NW corner facing into the room with all 3 LiDAR-blind traps ahead.",
        "start": {"x": -0.95, "y": 0.92, "yaw": -0.40},
    },
    {
        "id": "sofa_trap",
        "name": "Face Low Sofa Overhang",
        "desc": "Starts directly facing the z=0.092 sofa overhang — LiDAR shoots under it; watch JEPA steer clear.",
        "start": {"x": -0.05, "y": 0.48, "yaw": 0.0},
    },
    {
        "id": "rug_cables",
        "name": "Rug + Cable Gauntlet",
        "desc": "Starts between the loose fringed shag rug and the floor charging cables.",
        "start": {"x": -0.18, "y": -0.88, "yaw": 2.25},
    },
    {
        "id": "sled_rail",
        "name": "Face Sled-Leg Floor Rail",
        "desc": "Starts directly facing the 2.2cm brushed-steel floor rail — below LiDAR & bumper; high-centers the chassis.",
        "start": {"x": -0.22, "y": 0.34, "yaw": -1.57},
    },
]


def _rgb_to_payload(rgb: np.ndarray) -> dict[str, Any]:
    u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = u8.shape
    return {"w": w, "h": h, "rgb_b64": base64.b64encode(u8.tobytes()).decode("ascii")}


class SimSession:
    def __init__(self, engine: RoombaJEPAEngine) -> None:
        self.engine = engine
        self.reset(RoombaPose(-0.95, 0.92, -0.40))

    def reset(self, pose: RoombaPose) -> dict[str, Any]:
        self.pose = pose
        self.grid = CoverageGrid()
        self.grid.mark_visited(pose)
        self.last_proprio = step_roomba(pose, (0.0, 0.0)).proprio
        self.last_hazards = np.zeros(5, dtype=np.float32)
        self.lidar_ctrl = LiDARBaselineController()
        self.warm_start: np.ndarray | None = None
        self.prev_target: tuple[int, int] | None = None
        self.best_target_dist = 1e9
        self.target_no_prog = 0
        self.escape_dir = 1.0
        self.escape_steps = 0
        self.step_count = 0
        self.counts = {"slips": 0, "tangles": 0, "wedges": 0, "bumps": 0, "high_centers": 0}
        self.path = [pose.as_dict()]
        return self.snapshot(plan=None)

    def _cur_pred_hazards(self, lo_rgb: np.ndarray) -> dict[str, float]:
        s0 = self.engine.model.encoder(mx.array(lo_rgb[None, ...]))
        h0 = mx.sigmoid(self.engine.model.hazard_head(s0)[0, :5])
        mx.eval(h0)
        vals = [round(float(v), 3) for v in np.asarray(h0).tolist()]
        return {"slip": vals[0], "tangle": vals[1], "wedge": vals[2], "bump": vals[3], "high_center": vals[4]}

    def snapshot(self, plan: dict[str, Any] | None) -> dict[str, Any]:
        hd = self.engine.renderer_hd.render_one(self.pose)
        lo = self.engine.renderer_model.render_one(self.pose)
        wp = self.grid.next_waypoint(self.pose)
        pr = [round(float(v), 3) for v in self.last_proprio.tolist()]
        cov = self.grid.coverage_pct()
        done = bool(cov >= 99.5 or self.grid.remaining_safe_cells() == 0 or self.grid.active_target is None)
        return {
            "step": self.step_count,
            "done": done,
            "remaining_safe": self.grid.remaining_safe_cells(),
            "pose": self.pose.as_dict(),
            "waypoint": {"x": round(wp[0], 3), "y": round(wp[1], 3)},
            "coverage_pct": cov,
            "counts": dict(self.counts),
            "total_traps": self.counts["slips"] + self.counts["tangles"] + self.counts["wedges"] + self.counts["high_centers"],
            "proprio": {
                "v_actual": pr[0],
                "slip": pr[1],
                "i_wheel": pr[2],
                "i_brush": pr[3],
                "imu_pitch": pr[4],
                "bump": pr[5],
                "wheel_drop": pr[6],
            },
            "cur_hazards": {
                "slip": bool(self.last_hazards[0] > 0.5),
                "tangle": bool(self.last_hazards[1] > 0.5),
                "wedge": bool(self.last_hazards[2] > 0.5),
                "bump": bool(self.last_hazards[3] > 0.5),
                "high_center": bool(self.last_hazards[4] > 0.5),
            },
            "cur_pred_hazards": plan["cur_pred_hazards"] if plan else self._cur_pred_hazards(lo),
            "grid": self.grid.to_list(),
            "lidar_rays": scan_lidar_2d(self.pose, n_rays=36),
            "path": self.path[-1200:],
            "hd": _rgb_to_payload(hd),
            "model_in": _rgb_to_payload(lo),
            "plan": plan,
        }

    def step_manual(self, action: tuple[float, float]) -> dict[str, Any]:
        self.grid.tick()
        out = step_roomba(self.pose, action)
        self._record(out)
        self.warm_start = None
        return self.snapshot(plan=None)

    def step_auto(self, mode: str = "jepa") -> dict[str, Any]:
        self.grid.tick()
        wp = self.grid.next_waypoint(self.pose)
        plan: dict[str, Any] | None = None
        if mode == "lidar":
            act = self.lidar_ctrl.act(self.pose, self.grid, self.last_proprio)
        elif max(float(self.last_hazards[0]), float(self.last_hazards[1]), float(self.last_hazards[2]), float(self.last_hazards[4])) > 0.5:
            # Start/extend 3-step escape: back straight off trap, then pivot cleanly away!
            if self.escape_steps == 0:
                self.escape_dir = -self.escape_dir
            self.escape_steps = 3
            act = (-1.0, 0.0)
            self.warm_start = None
        elif self.escape_steps > 0:
            self.escape_steps -= 1
            act = (-0.65, 0.0) if self.escape_steps == 2 else (0.15, 1.0 * self.escape_dir)
            self.warm_start = None
        else:
            plan = self.engine.plan_hybrid_step(
                self.pose,
                self.last_proprio,
                wp,
                horizon=6,
                warm_start=self.warm_start,
            )
            for tx, ty in plan["discovered_traps"]:
                self.grid.mark_jepa_hazard(tx, ty)
            act = (plan["action"][0], plan["action"][1])
            pa = np.array(plan["planned_actions"], dtype=np.float32)
            self.warm_start = np.vstack([pa[1:], np.array([[0.5, 0.0]], dtype=np.float32)])

            # Progress-based target timeout: ONLY blacklist a target if we fail to make forward progress toward it!
            tgt = self.grid.active_target
            if tgt is not None:
                tx, ty = self.grid.cell_center(tgt[0], tgt[1])
                d_tgt = math.hypot(self.pose.x - tx, self.pose.y - ty)
                if tgt != self.prev_target:
                    self.prev_target = tgt
                    self.best_target_dist = d_tgt
                    self.target_no_prog = 0
                elif d_tgt < self.best_target_dist - 0.06:
                    self.best_target_dist = d_tgt
                    self.target_no_prog = 0
                else:
                    self.target_no_prog += 1
                if self.target_no_prog >= 10:
                    self.grid.blacklist_active_target(steps=10000)
                    self.prev_target = None
                    self.best_target_dist = 1e9
                    self.target_no_prog = 0
                    self.warm_start = None

        out = step_roomba(self.pose, act)
        self._record(out)
        trap_hit = max(float(out.hazards[0]), float(out.hazards[1]), float(out.hazards[2]), float(out.hazards[4])) > 0.5
        if mode == "jepa" and trap_hit:
            ax = self.pose.x + 0.18 * math.cos(self.pose.yaw)
            ay = self.pose.y + 0.18 * math.sin(self.pose.yaw)
            self.grid.mark_jepa_hazard(self.pose.x, self.pose.y, votes=2)
            self.grid.mark_jepa_hazard(ax, ay, votes=2)
            self.grid.blacklist_active_target(steps=10000)
            self.warm_start = None
        return self.snapshot(plan=plan)

    def _record(self, out: Any) -> None:
        self.pose = out.pose
        self.last_proprio = out.proprio
        self.last_hazards = out.hazards
        self.grid.mark_visited(self.pose)
        self.step_count += 1
        self.path.append(self.pose.as_dict())
        if out.hazards[0] > 0.5:
            self.counts["slips"] += 1
        if out.hazards[1] > 0.5:
            self.counts["tangles"] += 1
        if out.hazards[2] > 0.5:
            self.counts["wedges"] += 1
        if out.hazards[3] > 0.5:
            self.counts["bumps"] += 1
        if out.hazards[4] > 0.5:
            self.counts["high_centers"] += 1


def make_handler(engine: RoombaJEPAEngine) -> type[BaseHTTPRequestHandler]:
    session = SimSession(engine)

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
                assert engine.metrics is not None
                self._send_json(
                    {
                        "params": engine.param_count,
                        "latent_dim": LATENT_DIM,
                        "img_size": engine.img_size,
                        "train_ms": round(engine.train_ms, 1),
                        "loaded_from_cache": engine.loaded_from_cache,
                        "metrics": engine.metrics.as_dict(),
                        "scene": scene_metadata(),
                        "presets": START_PRESETS,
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

            if path == "/api/reset":
                s = body.get("start") or {"x": -0.95, "y": 0.92, "yaw": -0.40}
                pose = RoombaPose(float(s["x"]), float(s["y"]), float(s["yaw"]))
                self._send_json(session.reset(pose))
                return

            if path == "/api/step_auto":
                mode = str(body.get("mode", "jepa"))
                self._send_json(session.step_auto(mode=mode))
                return

            if path == "/api/step_manual":
                act = body["action"]
                self._send_json(session.step_manual((float(act[0]), float(act[1]))))
                return

            self._send_json({"error": f"Not found: {path}"}, status=404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Roomba-JEPA: Hybrid SLAM + Multimodal Visual JEPA Local MPC Server")
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, choices=[32, 64])
    args = parser.parse_args()

    print(f"Initializing Roomba-JEPA ({args.img_size}x{args.img_size}, retrain={args.retrain})...")
    engine = RoombaJEPAEngine(img_size=args.img_size, use_cache=True, retrain=args.retrain)
    assert engine.metrics is not None
    m = engine.metrics
    src = "cached weights" if engine.loaded_from_cache else f"trained in {engine.train_ms/1000:.1f}s"
    print(
        f"Ready ({src}, {engine.param_count:,} params) | "
        f"180-step Clean: LiDAR={m.lidar_coverage}% ({m.lidar_traps} traps) vs "
        f"JEPA={m.jepa_coverage}% ({m.jepa_traps} traps)"
    )

    server = HTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Serving Roomba-JEPA at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Roomba-JEPA server.")
        server.server_close()


if __name__ == "__main__":
    main()
