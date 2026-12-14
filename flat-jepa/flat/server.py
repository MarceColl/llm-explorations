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

from flat.model import IMG_SIZE, LATENT_C, LATENT_H, LATENT_W, FlatJEPAEngine
from flat.sim import (
    HAZARD_DIM,
    FlatCoverageMap,
    FlatLiDARBaseline,
    FlatPose,
    sample_random_flat,
    scan_lidar_flat,
    step_flat_robot,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

UNSEEN_FLAT_SEEDS: list[dict[str, Any]] = [
    {"seed": 9901, "name": "Unseen Flat #9901", "desc": "Never seen in training: 1 closed door, 1–2 ajar doors, 2 roaming pets, randomized traps."},
    {"seed": 9902, "name": "Unseen Flat #9902", "desc": "Different room trap permutation + vertical/horizontal flush rail + moving pets."},
    {"seed": 9903, "name": "Unseen Flat #9903", "desc": "Third held-out procedural flat with different doorway topology & wall lighting."},
]


def _rgb_to_payload(rgb: np.ndarray) -> dict[str, Any]:
    u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = u8.shape
    return {"w": w, "h": h, "rgb_b64": base64.b64encode(u8.tobytes()).decode("ascii")}


class FlatSimSession:
    def __init__(self, engine: FlatJEPAEngine) -> None:
        self.engine = engine
        self.reset(9901)

    def reset(self, seed: int) -> dict[str, Any]:
        self.seed = int(seed)
        self.layout = sample_random_flat(self.seed)
        self.cmap = FlatCoverageMap(self.layout)
        self.rng = np.random.default_rng(self.seed + 77)
        self.pose = FlatPose(-1.65, 1.65, -0.40)
        self.cmap.mark_visited(self.pose)
        self.last_proprio = step_flat_robot(self.layout, self.pose, (0.0, 0.0), self.rng, advance_pets=False).proprio
        self.last_hazards = np.zeros(HAZARD_DIM, dtype=np.float32)
        self.lidar_ctrl = FlatLiDARBaseline()
        self.belief: mx.array | None = None
        self.prev_act: tuple[float, float] | None = None
        self.warm_start: np.ndarray | None = None
        self.escape_steps = 0
        self.escape_dir = 1.0
        self.prev_target: tuple[int, int] | None = None
        self.best_target_dist = 1e9
        self.target_no_prog = 0
        self.step_count = 0
        self.counts = {"slips": 0, "tangles": 0, "wedges": 0, "bumps": 0, "rails": 0, "pets": 0}
        self.path = [self.pose.as_dict()]
        # Initialize belief from first frame
        rgb0 = self.engine.renderer_model.render_one(self.layout, self.pose)
        self.belief = self.engine.update_belief(None, None, rgb0)
        return self.snapshot(plan=None)

    def toggle_door(self, door_id: int) -> dict[str, Any]:
        if 0 <= door_id < 4:
            ang = self.layout.door_angles_deg[door_id]
            # Cycle: open (88) -> ajar (42) -> closed (0) -> open (88)
            if ang >= 65.0:
                self.layout.door_angles_deg[door_id] = 42.0
            elif ang >= 10.0:
                self.layout.door_angles_deg[door_id] = 0.0
            else:
                self.layout.door_angles_deg[door_id] = 88.0
            self.cmap.refresh_solid_mask()
            self.cmap.active_target = None
            self.warm_start = None
        return self.snapshot(plan=None)

    def _cur_pred_hazards(self) -> dict[str, float]:
        assert self.belief is not None
        h0 = mx.sigmoid(self.engine.model.hazard_head(self.belief)[0, :HAZARD_DIM])
        mx.eval(h0)
        v = [round(float(z), 3) for z in np.asarray(h0).tolist()]
        return {"slip": v[0], "tangle": v[1], "wedge": v[2], "bump": v[3], "high_center": v[4], "pet": v[5]}

    def snapshot(self, plan: dict[str, Any] | None) -> dict[str, Any]:
        hd = self.engine.renderer_hd.render_one(self.layout, self.pose)
        lo = self.engine.renderer_model.render_one(self.layout, self.pose)
        wp = self.cmap.next_waypoint(self.pose)
        pr = [round(float(v), 3) for v in self.last_proprio.tolist()]
        cov = self.cmap.coverage_pct()
        rem = self.cmap.remaining_safe_cells()
        done = bool(cov >= 99.5 or rem == 0 or self.cmap.active_target is None)
        assert self.belief is not None
        sp_energy = plan["spatial_energy"] if plan else self.engine.spatial_energy_grid(self.belief)
        return {
            "step": self.step_count,
            "seed": self.seed,
            "done": done,
            "remaining_safe": rem,
            "pose": self.pose.as_dict(),
            "waypoint": {"x": round(wp[0], 3), "y": round(wp[1], 3)},
            "coverage_pct": cov,
            "counts": dict(self.counts),
            "total_traps": (
                self.counts["slips"]
                + self.counts["tangles"]
                + self.counts["wedges"]
                + self.counts["rails"]
                + self.counts["pets"]
            ),
            "proprio": {
                "v_actual": pr[0],
                "slip": pr[1],
                "i_wheel": pr[2],
                "i_brush": pr[3],
                "imu_pitch": pr[4],
                "bump": pr[5],
                "wheel_drop": pr[6],
                "pet_prox": pr[7],
            },
            "cur_hazards": {
                "slip": bool(self.last_hazards[0] > 0.5),
                "tangle": bool(self.last_hazards[1] > 0.5),
                "wedge": bool(self.last_hazards[2] > 0.5),
                "bump": bool(self.last_hazards[3] > 0.5),
                "high_center": bool(self.last_hazards[4] > 0.5),
                "pet": bool(self.last_hazards[5] > 0.5),
            },
            "cur_pred_hazards": plan["cur_pred_hazards"] if plan else self._cur_pred_hazards(),
            "spatial_energy": sp_energy,
            "grid": self.cmap.to_compact_grid(),
            "scene": self.layout.to_scene_dict(),
            "lidar_rays": scan_lidar_flat(self.layout, self.pose, n_rays=36),
            "path": self.path[-1400:],
            "hd": _rgb_to_payload(hd),
            "model_in": _rgb_to_payload(lo),
            "plan": plan,
        }

    def step_manual(self, action: tuple[float, float]) -> dict[str, Any]:
        self.cmap.tick()
        out = step_flat_robot(self.layout, self.pose, action, self.rng, advance_pets=True)
        self._record(out, action)
        rgb = self.engine.renderer_model.render_one(self.layout, self.pose)
        self.belief = self.engine.update_belief(self.belief, action, rgb)
        self.warm_start = None
        return self.snapshot(plan=None)

    def step_auto(self, mode: str = "jepa") -> dict[str, Any]:
        self.cmap.tick()
        wp = self.cmap.next_waypoint(self.pose)
        plan: dict[str, Any] | None = None

        if mode == "lidar":
            act = self.lidar_ctrl.act(self.layout, self.pose, self.cmap, self.last_proprio)
        else:
            rgb = self.engine.renderer_model.render_one(self.layout, self.pose)
            self.belief = self.engine.update_belief(self.belief, self.prev_act, rgb)
            trap_now = max(
                float(self.last_hazards[0]),
                float(self.last_hazards[1]),
                float(self.last_hazards[2]),
                float(self.last_hazards[4]),
                float(self.last_hazards[5]),
            ) > 0.5
            if trap_now:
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
                assert self.belief is not None
                plan = self.engine.plan_hybrid_step(
                    self.belief,
                    self.pose,
                    wp,
                    horizon=5,
                    warm_start=self.warm_start,
                )
                for sx, sy, sp in plan["static_obs"]:
                    self.cmap.update_static_hazard(sx, sy, sp, strength=0.45 if sp > 0.62 else 0.15)
                for dx, dy, dp in plan["dynamic_obs"]:
                    self.cmap.update_dynamic_hazard(dx, dy, dp, strength=1.1)
                act = (plan["action"][0], plan["action"][1])
                pa = np.array(plan["planned_actions"], dtype=np.float32)
                self.warm_start = np.vstack([pa[1:], np.array([[0.5, 0.0]], dtype=np.float32)])

                tgt = self.cmap.active_target
                if tgt is not None:
                    tx, ty = self.cmap.cell_center(tgt[0], tgt[1])
                    d_tgt = math.hypot(self.pose.x - tx, self.pose.y - ty)
                    if tgt != self.prev_target:
                        self.prev_target, self.best_target_dist, self.target_no_prog = tgt, d_tgt, 0
                    elif d_tgt < self.best_target_dist - 0.06:
                        self.best_target_dist, self.target_no_prog = d_tgt, 0
                    else:
                        self.target_no_prog += 1
                    if self.target_no_prog >= 10:
                        self.cmap.blacklist_active_target(steps=10000)
                        self.prev_target, self.best_target_dist, self.target_no_prog = None, 1e9, 0
                        self.warm_start = None

        out = step_flat_robot(self.layout, self.pose, act, self.rng, advance_pets=True)
        self._record(out, act)
        if mode == "jepa":
            st_hit = max(float(out.hazards[0]), float(out.hazards[1]), float(out.hazards[2]), float(out.hazards[4])) > 0.5
            if st_hit:
                ax, ay = self.pose.x + 0.18 * math.cos(self.pose.yaw), self.pose.y + 0.18 * math.sin(self.pose.yaw)
                self.cmap.update_static_hazard(self.pose.x, self.pose.y, 0.96, strength=1.8)
                self.cmap.update_static_hazard(ax, ay, 0.96, strength=1.8)
                self.cmap.blacklist_active_target(steps=10000)
                self.warm_start = None
            if float(out.hazards[5]) > 0.5:
                self.cmap.update_dynamic_hazard(
                    self.pose.x + 0.18 * math.cos(self.pose.yaw),
                    self.pose.y + 0.18 * math.sin(self.pose.yaw),
                    0.95,
                    strength=2.0,
                )
        return self.snapshot(plan=plan)

    def _record(self, out: Any, act: tuple[float, float]) -> None:
        self.pose = out.pose
        self.last_proprio = out.proprio
        self.last_hazards = out.hazards
        self.prev_act = act
        self.cmap.mark_visited(self.pose)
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
            self.counts["rails"] += 1
        if out.hazards[5] > 0.5:
            self.counts["pets"] += 1


def make_handler(engine: FlatJEPAEngine) -> type[BaseHTTPRequestHandler]:
    session = FlatSimSession(engine)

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
                        "latent_shape": [LATENT_H, LATENT_W, LATENT_C],
                        "img_size": IMG_SIZE,
                        "train_ms": round(engine.train_ms, 1),
                        "loaded_from_cache": engine.loaded_from_cache,
                        "metrics": engine.metrics.as_dict(),
                        "presets": UNSEEN_FLAT_SEEDS,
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
                sd = int(body.get("seed", 9901))
                self._send_json(session.reset(sd))
                return

            if path == "/api/toggle_door":
                did = int(body["door_id"])
                self._send_json(session.toggle_door(did))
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
    parser = argparse.ArgumentParser(description="Flat-JEPA: Multi-Room Procedural Flat + Recurrent Spatial JEPA (8x8x16)")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    print(f"Initializing Flat-JEPA (8x8x16 recurrent spatial latent, retrain={args.retrain})...")
    engine = FlatJEPAEngine(use_cache=True, retrain=args.retrain)
    assert engine.metrics is not None
    m = engine.metrics
    src = "cached weights" if engine.loaded_from_cache else f"trained in {engine.train_ms/1000:.1f}s"
    print(
        f"Ready ({src}, {engine.param_count:,} params) | "
        f"Zero-Shot 3-Flat Avg (250 steps): LiDAR={m.lidar_cov}% ({m.lidar_traps} traps) vs "
        f"JEPA={m.jepa_cov}% ({m.jepa_traps} traps)"
    )

    server = HTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Serving Flat-JEPA at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Flat-JEPA server.")
        server.server_close()


if __name__ == "__main__":
    main()
