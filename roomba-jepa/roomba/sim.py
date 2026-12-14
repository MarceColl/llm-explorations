from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

# Apartment room geometry: 2.4m x 2.4m hardwood room, ceiling 1.2m
ROOM_HALF = 1.2
CEIL_Z = 1.2
ROBOT_R = 0.11
CAM_Z = 0.078
CAM_PITCH_DEG = -11.0  # Tilted slightly down so front camera sees floor clutter + low overhangs

# Differential-drive step scales: action = (v_cmd, omega_cmd) in [-1, 1]^2
STEP_V = 0.13
STEP_OMEGA = 0.44  # ~25 deg max turn per step

# 1. Solid full-height furniture (VISIBLE to 2D LiDAR at z=0.082 AND camera)
SOLID_MIN = (-0.70, 0.36, 0.0)
SOLID_MAX = (-0.32, 0.74, 0.48)

# 2. HAZARD A — Low Sofa Overhang: bottom at z=0.092 (ABOVE z=0.082 LiDAR beam & z=0.055 bumper,
#    BELOW z=0.105 turret cap -> LiDAR shoots right under it and robot WEDGES tight!)
OVERHANG_MIN = (0.22, 0.18, 0.092)
OVERHANG_MAX = (0.96, 0.78, 0.30)

# 3. HAZARD B — Loose Fringed Shag Rug on floor (z=0.012 -> completely invisible to 2D LiDAR)
#    Driving onto the loose fringed rug causes bunching + severe wheel slip!
RUG_MIN = (-0.92, -0.82)
RUG_MAX = (-0.22, -0.22)

# 4. HAZARD C — Floor Clutter (cables, socks, toys at z=0.018 -> invisible to 2D LiDAR)
#    Driving over them spikes main-brush current (I_brush -> 1.0) & entangles the vacuum!
#    Format: (cx, cy, radius, (r, g, b), label)
CLUTTER_ITEMS: tuple[tuple[float, float, float, tuple[float, float, float], str], ...] = (
    (0.06, -0.58, 0.13, (0.96, 0.80, 0.14), "charging_cable"),
    (0.66, -0.48, 0.13, (0.95, 0.24, 0.48), "sock_pile"),
    (0.78, -0.10, 0.12, (0.18, 0.90, 0.94), "ribbon_toy"),
    (0.42, -0.06, 0.12, (0.94, 0.46, 0.16), "power_cord"),
)

# 5. HAZARD D — Long Thin Flush Floor Rail / Cantilevered Sled Leg (z=0.022m, width=4.5cm, length=64cm)
#    Completely below 8.2cm LiDAR AND 5.5cm bumper! Front caster rolls over, belly chassis HIGH-CENTERS
#    on top: drive wheels drop & spin freely in mid-air (low I_wheel, slip=0.96, wheel_drop=0.95, zero motion)!
RAIL_MIN = (-0.54, 0.02, 0.0)
RAIL_MAX = (0.10, 0.065, 0.022)

# Proprioception vector (7D): [v_actual, slip, i_wheel, i_brush, imu_pitch, bump, wheel_drop]
PROPRIO_DIM = 7
# Hazard vector (5D): [slip_hazard, tangle_hazard, wedge_hazard, bump_hazard, high_center_hazard]
HAZARD_DIM = 5


@dataclass(frozen=True, slots=True)
class RoombaPose:
    x: float
    y: float
    yaw: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw], dtype=np.float32)

    def as_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw, 4)}


@dataclass(frozen=True, slots=True)
class StepOutcome:
    pose: RoombaPose
    proprio: np.ndarray   # [6] float32: v_actual, slip, i_wheel, i_brush, imu_pitch, bump
    hazards: np.ndarray   # [4] float32: slip_flag, tangle_flag, wedge_flag, bump_flag


def _hits_solid(x: float, y: float, r: float = ROBOT_R) -> bool:
    """Walls + solid full-height furniture (LiDAR-visible, bumper-visible)."""
    if abs(x) > ROOM_HALF - r or abs(y) > ROOM_HALF - r:
        return True
    if SOLID_MIN[0] - r < x < SOLID_MAX[0] + r and SOLID_MIN[1] - r < y < SOLID_MAX[1] + r:
        return True
    return False


def in_overhang_wedge(x: float, y: float, pad: float = ROBOT_R * 0.85) -> bool:
    return (
        OVERHANG_MIN[0] - pad < x < OVERHANG_MAX[0] + pad
        and OVERHANG_MIN[1] - pad < y < OVERHANG_MAX[1] + pad
    )


def in_rug_trap(x: float, y: float, pad: float = ROBOT_R * 0.55) -> bool:
    return (
        RUG_MIN[0] - pad < x < RUG_MAX[0] + pad
        and RUG_MIN[1] - pad < y < RUG_MAX[1] + pad
    )


def in_clutter_trap(x: float, y: float, pad: float = ROBOT_R * 0.65) -> bool:
    for cx, cy, cr, _, _ in CLUTTER_ITEMS:
        if (x - cx) ** 2 + (y - cy) ** 2 < (cr + pad) ** 2:
            return True
    return False


def in_rail_high_center(x: float, y: float, pad: float = ROBOT_R * 0.65) -> bool:
    """Belly of robot chassis straddles the thin flush floor rail -> high-centered / beached!"""
    return (
        RAIL_MIN[0] - pad * 0.5 < x < RAIL_MAX[0] + pad * 0.5
        and RAIL_MIN[1] - pad < y < RAIL_MAX[1] + pad
    )


def _sweeps_rail(x0: float, y0: float, x1: float, y1: float) -> bool:
    for alpha in (0.33, 0.67, 1.0):
        if in_rail_high_center(x0 + alpha * (x1 - x0), y0 + alpha * (y1 - y0)):
            return True
    return False


def any_hazard_at(x: float, y: float) -> bool:
    return in_overhang_wedge(x, y) or in_rug_trap(x, y) or in_clutter_trap(x, y) or in_rail_high_center(x, y)


def step_roomba(pose: RoombaPose, action: tuple[float, float] | np.ndarray) -> StepOutcome:
    """Simulate 1 differential-drive step with realistic Roomba physical failure dynamics:
    - Walls / solid furniture -> bumper hit (bump=1)
    - Low sofa overhang -> turret wedges tight with ZERO bumper hit (i_wheel->1, imu_pitch->0.9, wedge=1)
    - Loose fringed rug -> rug bunches & wheels slip (slip->0.85, i_wheel->0.7, speed drops 80%)
    - Floor cables/socks -> main brush entangles (i_brush->0.95, speed drops 85%)
    """
    v_cmd = float(np.clip(action[0], -1.0, 1.0))
    w_cmd = float(np.clip(action[1], -1.0, 1.0))

    new_yaw = (pose.yaw + w_cmd * STEP_OMEGA + math.pi) % (2.0 * math.pi) - math.pi
    dx = math.cos(new_yaw) * v_cmd * STEP_V
    dy = math.sin(new_yaw) * v_cmd * STEP_V

    tx, ty = pose.x + dx, pose.y + dy
    bump = 0.0
    slip = 0.0
    wedge = 0.0
    tangle = 0.0
    high_center = 0.0
    wheel_drop = 0.0
    i_wheel = 0.15 + 0.15 * abs(v_cmd)
    i_brush = 0.18
    imu_pitch = 0.0

    # Check if trying to drive into low overhang (turret wedges tight!)
    if in_overhang_wedge(tx, ty):
        wedge = 1.0
        i_wheel = 0.96
        imu_pitch = 0.88
        ocx = 0.5 * (OVERHANG_MIN[0] + OVERHANG_MAX[0])
        ocy = 0.5 * (OVERHANG_MIN[1] + OVERHANG_MAX[1])
        d_now = (pose.x - ocx) ** 2 + (pose.y - ocy) ** 2
        d_new = (tx - ocx) ** 2 + (ty - ocy) ** 2
        if d_new < d_now:
            tx = pose.x + dx * 0.15
            ty = pose.y + dy * 0.15
            slip = 0.70

    # Check long thin flush floor rail (swept check so discrete step cannot tunnel over thin 4.5cm bar!)
    if _sweeps_rail(pose.x, pose.y, tx, ty):
        high_center = 1.0
        wheel_drop = 0.95
        slip = 0.96
        imu_pitch = max(imu_pitch, 0.78)
        i_wheel = 0.12  # Free-spinning unloaded drive wheels -> low current!
        rcy = 0.5 * (RAIL_MIN[1] + RAIL_MAX[1])
        already_on = in_rail_high_center(pose.x, pose.y)
        moving_away = already_on and (abs(ty - rcy) > abs(pose.y - rcy)) and v_cmd < -0.35
        if moving_away:
            tx = pose.x + (tx - pose.x) * 0.55
            ty = pose.y + (ty - pose.y) * 0.55
        elif not already_on:
            # Rolls front caster over and beaches chassis center right onto the rail!
            tx = 0.5 * (pose.x + tx)
            ty = rcy + (0.015 if pose.y >= rcy else -0.015)
        else:
            tx = pose.x + (tx - pose.x) * 0.05
            ty = pose.y + (ty - pose.y) * 0.05

    # Check loose fringed rug (bunching + severe wheel slip)
    if in_rug_trap(tx, ty):
        slip = max(slip, 0.85)
        i_wheel = max(i_wheel, 0.72)
        imu_pitch = max(imu_pitch, 0.22)
        tx = pose.x + (tx - pose.x) * 0.22
        ty = pose.y + (ty - pose.y) * 0.22

    # Check floor cables / socks (brush motor current spike + drag)
    if in_clutter_trap(tx, ty):
        tangle = 1.0
        i_brush = 0.96
        i_wheel = max(i_wheel, 0.65)
        slip = max(slip, 0.55)
        tx = pose.x + (tx - pose.x) * 0.16
        ty = pose.y + (ty - pose.y) * 0.16

    # Check solid wall / full-height furniture collision (bumper triggers)
    nx, ny = pose.x, pose.y
    if not _hits_solid(tx, ty):
        nx, ny = tx, ty
    else:
        bump = 1.0
        i_wheel = max(i_wheel, 0.82)
        if not _hits_solid(tx, ny):
            nx = tx
        if not _hits_solid(nx, ty):
            ny = ty

    actual_dist = math.hypot(nx - pose.x, ny - pose.y)
    signed_prog = ((nx - pose.x) * math.cos(new_yaw) + (ny - pose.y) * math.sin(new_yaw)) / STEP_V
    if abs(v_cmd) > 0.25 and actual_dist < 0.35 * abs(v_cmd) * STEP_V:
        slip = max(slip, 0.65)

    proprio = np.array([signed_prog, slip, i_wheel, i_brush, imu_pitch, bump, wheel_drop], dtype=np.float32)
    rug_flag = 1.0 if slip > 0.55 and bump < 0.5 and wedge < 0.5 and tangle < 0.5 and high_center < 0.5 else 0.0
    hazards = np.array([rug_flag, tangle, wedge, bump, high_center], dtype=np.float32)
    return StepOutcome(pose=RoombaPose(nx, ny, new_yaw), proprio=proprio, hazards=hazards)


def random_valid_roomba_pose(rng: np.random.Generator, avoid_hazards: bool = False) -> RoombaPose:
    for _ in range(300):
        x = float(rng.uniform(-ROOM_HALF + ROBOT_R + 0.05, ROOM_HALF - ROBOT_R - 0.05))
        y = float(rng.uniform(-ROOM_HALF + ROBOT_R + 0.05, ROOM_HALF - ROBOT_R - 0.05))
        if _hits_solid(x, y):
            continue
        if avoid_hazards and any_hazard_at(x, y):
            continue
        yaw = float(rng.uniform(-math.pi, math.pi))
        return RoombaPose(x, y, yaw)
    return RoombaPose(-0.95, 0.92, -0.4)


def scan_lidar_2d(pose: RoombaPose, n_rays: int = 36) -> list[dict[str, float]]:
    """Simulate a 2D horizontal LiDAR at z=0.082.
    Sees walls and full-height solid furniture ONLY — completely blind to flat rugs (z=0.012),
    floor cables/socks (z=0.018), and low sofa overhangs (z=0.092)!
    """
    rays = []
    for i in range(n_rays):
        ang = pose.yaw + (2.0 * math.pi * i) / n_rays
        dx, dy = math.cos(ang), math.sin(ang)
        best_t = 4.0
        # Room walls
        if abs(dx) > 1e-6:
            tx = (ROOM_HALF - pose.x) / dx if dx > 0 else (-ROOM_HALF - pose.x) / dx
            if 0.01 < tx < best_t:
                best_t = tx
        if abs(dy) > 1e-6:
            ty = (ROOM_HALF - pose.y) / dy if dy > 0 else (-ROOM_HALF - pose.y) / dy
            if 0.01 < ty < best_t:
                best_t = ty
        # Solid column AABB
        inv_x = 1.0 / (dx if abs(dx) > 1e-6 else 1e-6)
        inv_y = 1.0 / (dy if abs(dy) > 1e-6 else 1e-6)
        tx0 = (SOLID_MIN[0] - pose.x) * inv_x
        tx1 = (SOLID_MAX[0] - pose.x) * inv_x
        ty0 = (SOLID_MIN[1] - pose.y) * inv_y
        ty1 = (SOLID_MAX[1] - pose.y) * inv_y
        tmin = max(min(tx0, tx1), min(ty0, ty1))
        tmax = min(max(tx0, tx1), max(ty0, ty1))
        if tmax >= max(tmin, 0.01) and 0.01 < tmin < best_t:
            best_t = tmin
        rays.append({
            "x": round(pose.x + dx * best_t, 3),
            "y": round(pose.y + dy * best_t, 3),
            "dist": round(best_t, 3),
        })
    return rays


class CoverageGrid:
    """Classical 2D SLAM floor coverage tracker (16x16 grid over the 2.4m x 2.4m apartment).
    Tracks cleaned cells and selects the next unvisited frontier waypoint.
    Knows ONLY walls & solid LiDAR obstacles — NEVER given hidden rug/clutter/overhang locations!
    """

    def __init__(self, grid_n: int = 16) -> None:
        self.grid_n = grid_n
        self.cell_size = (2.0 * ROOM_HALF) / grid_n
        self.visited = np.zeros((grid_n, grid_n), dtype=np.bool_)
        self.solid_mask = np.zeros((grid_n, grid_n), dtype=np.bool_)
        self.safe_cleanable_mask = np.zeros((grid_n, grid_n), dtype=np.bool_)
        self.jepa_hazard_votes = np.zeros((grid_n, grid_n), dtype=np.int32)
        self.jepa_hazard_mask = np.zeros((grid_n, grid_n), dtype=np.bool_)  # online JEPA-discovered trap cells!
        self.blacklist = np.zeros((grid_n, grid_n), dtype=np.int32)  # dynamic cooldown if blocked
        self.active_target: tuple[int, int] | None = None

        for r in range(grid_n):
            for c in range(grid_n):
                cx, cy = self.cell_center(r, c)
                if _hits_solid(cx, cy, r=ROBOT_R * 0.9):
                    self.solid_mask[r, c] = True
                elif not any_hazard_at(cx, cy):
                    self.safe_cleanable_mask[r, c] = True

    def cell_center(self, r: int, c: int) -> tuple[float, float]:
        x = -ROOM_HALF + (c + 0.5) * self.cell_size
        y = ROOM_HALF - (r + 0.5) * self.cell_size
        return x, y

    def world_to_rc(self, x: float, y: float) -> tuple[int, int]:
        c = int(np.clip((x + ROOM_HALF) / self.cell_size, 0, self.grid_n - 1))
        r = int(np.clip((ROOM_HALF - y) / self.cell_size, 0, self.grid_n - 1))
        return r, c

    def mark_visited(self, pose: RoombaPose) -> None:
        for r in range(self.grid_n):
            for c in range(self.grid_n):
                if self.solid_mask[r, c]:
                    continue
                cx, cy = self.cell_center(r, c)
                if (cx - pose.x) ** 2 + (cy - pose.y) ** 2 <= (ROBOT_R * 1.45) ** 2:
                    self.visited[r, c] = True

    def mark_jepa_hazard(self, x: float, y: float, votes: int = 1) -> None:
        if abs(x) < ROOM_HALF and abs(y) < ROOM_HALF:
            r, c = self.world_to_rc(x, y)
            if not self.solid_mask[r, c]:
                self.jepa_hazard_votes[r, c] += votes
                if self.jepa_hazard_votes[r, c] >= 2:
                    self.jepa_hazard_mask[r, c] = True

    def blacklist_active_target(self, steps: int = 80) -> None:
        if self.active_target is not None:
            r, c = self.active_target
            self.blacklist[r, c] = steps
            self.active_target = None

    def blacklist_cell(self, x: float, y: float, steps: int = 45) -> None:
        r, c = self.world_to_rc(x, y)
        self.blacklist[r, c] = steps
        if self.active_target == (r, c):
            self.active_target = None

    def tick(self) -> None:
        self.blacklist = np.maximum(self.blacklist - 1, 0)

    def coverage_pct(self) -> float:
        total = int(np.sum(self.safe_cleanable_mask))
        cleaned = int(np.sum(self.visited & self.safe_cleanable_mask))
        return round(100.0 * cleaned / max(total, 1), 1)

    def remaining_safe_cells(self) -> int:
        rem = self.safe_cleanable_mask & (~self.visited) & (~self.jepa_hazard_mask) & (self.blacklist == 0)
        return int(np.sum(rem))

    def next_waypoint(self, pose: RoombaPose, lookahead_cells: int = 5) -> tuple[float, float]:
        """Committed-frontier Dijkstra planner on the 16x16 SLAM grid.
        Solid LiDAR obstacles are impassable; JEPA-discovered hazard cells are skipped as targets
        and incur a high traversal cost (8x) so the robot routes cleanly around traps without ever
        accidentally sealing off narrow corridors.
        """
        import heapq

        sr, sc = self.world_to_rc(pose.x, pose.y)
        pq: list[tuple[int, int, int]] = [(0, sr, sc)]
        dist: dict[tuple[int, int], int] = {(sr, sc): 0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
        candidates: list[tuple[int, int, int]] = []
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while pq:
            d, r, c = heapq.heappop(pq)
            if d > dist.get((r, c), 10**9):
                continue
            if (
                (r, c) != (sr, sc)
                and not self.visited[r, c]
                and not self.solid_mask[r, c]
                and not self.jepa_hazard_mask[r, c]
                and self.blacklist[r, c] == 0
            ):
                candidates.append((d, r, c))
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_n and 0 <= nc < self.grid_n and not self.solid_mask[nr, nc]:
                    step_cost = 35 if self.jepa_hazard_mask[nr, nc] else 1
                    nd = d + step_cost
                    if nd < dist.get((nr, nc), 10**9):
                        dist[(nr, nc)] = nd
                        parent[(nr, nc)] = (r, c)
                        heapq.heappush(pq, (nd, nr, nc))

        # Keep committed target while valid & reachable
        tgt = self.active_target
        if tgt is not None:
            tr, tc = tgt
            if self.visited[tr, tc] or self.solid_mask[tr, tc] or self.jepa_hazard_mask[tr, tc] or self.blacklist[tr, tc] > 0 or tgt not in parent:
                tgt = None

        if tgt is None:
            if not candidates:
                self.active_target = None
                return (0.0, 0.0)
            candidates.sort()
            far = [item for item in candidates if item[0] >= 3]
            chosen = far[0] if far else candidates[0]
            tgt = (chosen[1], chosen[2])
            self.active_target = tgt

        path: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = tgt
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

        # Pure-pursuit line-of-sight lookahead: advance up to `lookahead_cells` along the Dijkstra path,
        # stopping BEFORE any corner where the straight line cuts through solid_mask or jepa_hazard_mask!
        best_idx = min(1, len(path) - 1)
        max_idx = min(lookahead_cells, len(path) - 1)
        for idx in range(1, max_idx + 1):
            wx, wy = self.cell_center(path[idx][0], path[idx][1])
            clear = True
            for k in range(1, 7):
                a = k / 7.0
                sx = pose.x + a * (wx - pose.x)
                sy = pose.y + a * (wy - pose.y)
                rr, cc = self.world_to_rc(sx, sy)
                if self.solid_mask[rr, cc] or self.jepa_hazard_mask[rr, cc]:
                    clear = False
                    break
            if clear:
                best_idx = idx
            else:
                break
        return self.cell_center(path[best_idx][0], path[best_idx][1])

    def to_list(self) -> list[list[int]]:
        """0=unvisited, 1=cleaned, 2=solid, 3=jepa_discovered_hazard."""
        out = np.zeros((self.grid_n, self.grid_n), dtype=np.int32)
        out[self.jepa_hazard_mask] = 3
        out[self.visited] = 1
        out[self.solid_mask] = 2
        return out.tolist()


class LiDARBaselineController:
    """Classical Q10-style Roomba controller: uses ONLY 2D LiDAR + Coverage Grid + bumper recovery.
    Completely blind to loose rugs, floor cables/socks, and low sofa overhangs until trapped!
    """

    def __init__(self) -> None:
        self.escape_steps = 0
        self.escape_turn = 1.0

    def act(self, pose: RoombaPose, grid: CoverageGrid, last_proprio: np.ndarray | None) -> tuple[float, float]:
        if last_proprio is not None and (last_proprio[5] > 0.5):  # bumper triggered
            self.escape_steps = 3
            self.escape_turn = -self.escape_turn

        if self.escape_steps > 0:
            self.escape_steps -= 1
            return (-0.75, 0.85 * self.escape_turn)

        wx, wy = grid.next_waypoint(pose)
        desired_yaw = math.atan2(wy - pose.y, wx - pose.x)
        ang_diff = (desired_yaw - pose.yaw + math.pi) % (2.0 * math.pi) - math.pi

        # Check front 2D LiDAR cone (ONLY sees walls & solid column, misses rugs/cables/overhang!)
        rays = scan_lidar_2d(pose, n_rays=24)
        front_min = min(rays[0]["dist"], rays[1]["dist"], rays[-1]["dist"])
        if front_min < 0.24:
            left_d = rays[3]["dist"]
            right_d = rays[-3]["dist"]
            return (0.10, 0.90 if left_d >= right_d else -0.90)

        w_cmd = float(np.clip(ang_diff / STEP_OMEGA, -1.0, 1.0))
        v_cmd = 0.92 if abs(ang_diff) < 0.55 else 0.28
        return (v_cmd, w_cmd)


def _ray_aabb_mlx(
    ro: mx.array,
    rd: mx.array,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> tuple[mx.array, mx.array]:
    inv_rd = 1.0 / mx.where(mx.abs(rd) < 1e-6, mx.where(rd >= 0, 1e-6, -1e-6), rd)
    bmin_a = mx.array(bmin, dtype=mx.float32)
    bmax_a = mx.array(bmax, dtype=mx.float32)
    t0 = (bmin_a - ro) * inv_rd
    t1 = (bmax_a - ro) * inv_rd
    tmin_v = mx.minimum(t0, t1)
    tmax_v = mx.maximum(t0, t1)
    t_enter = mx.max(tmin_v, axis=-1)
    t_exit = mx.min(tmax_v, axis=-1)
    hit = (t_exit >= mx.maximum(t_enter, 1e-3)) & (t_enter > 1e-3)
    t_hit = mx.where(hit, t_enter, mx.array(1e6, dtype=mx.float32))

    eps = 1e-4
    nx = mx.where(tmin_v[..., 0] >= t_enter - eps, mx.where(rd[..., 0] > 0, -1.0, 1.0), 0.0)
    ny = mx.where((tmin_v[..., 1] >= t_enter - eps) & (nx == 0.0), mx.where(rd[..., 1] > 0, -1.0, 1.0), 0.0)
    nz = mx.where((nx == 0.0) & (ny == 0.0), mx.where(rd[..., 2] > 0, -1.0, 1.0), 0.0)
    return t_hit, mx.stack([nx, ny, nz], axis=-1)


class RoombaRenderer:
    """Blazing-fast vectorized MLX Metal floor-level 3D raytracer for a vacuum robot camera.
    Renders hardwood planks, fringed shag rug, 4 floor clutter items, solid furniture, and the
    low hanging sofa overhang right at Roomba eye level (z=0.078, -11 deg pitch, 88 deg FOV).
    """

    def __init__(self, width: int = 32, height: int = 32, fov_deg: float = 88.0) -> None:
        self.width = width
        self.height = height
        half_tan = math.tan(math.radians(fov_deg) * 0.5)
        aspect = width / max(height, 1)
        u = np.linspace(-half_tan * aspect, half_tan * aspect, width, dtype=np.float32)
        v = np.linspace(half_tan, -half_tan, height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        # Apply downward camera pitch (-11 deg) in camera-local frame (fwd=1, right=u, up=v)
        pitch = math.radians(CAM_PITCH_DEG)
        cp, sp = math.cos(pitch), math.sin(pitch)
        fwd_l = cp - vv * sp
        up_l = sp + vv * cp
        self._fwd_l = mx.array(fwd_l)[None, :, :]
        self._right_l = mx.array(uu)[None, :, :]
        self._up_l = mx.array(up_l)[None, :, :]

        ld = mx.array([0.35, 0.25, 0.90], dtype=mx.float32)
        self._light_dir = ld / mx.sqrt(mx.sum(ld * ld))
        self._render_compiled = mx.compile(self._render_impl)

    def _render_impl(self, poses: mx.array) -> mx.array:
        """poses: [B, 3] float32 (x, y, yaw) -> [B, H, W, 3] float32 RGB in [0, 1]."""
        bsz = poses.shape[0]
        ro_x = poses[:, 0][:, None, None]
        ro_y = poses[:, 1][:, None, None]
        ro_z = mx.full((bsz, 1, 1), CAM_Z, dtype=mx.float32)
        ro = mx.stack([ro_x, ro_y, ro_z], axis=-1)

        yaw = poses[:, 2][:, None, None]
        cy = mx.cos(yaw)
        sy = mx.sin(yaw)

        rd_x = self._fwd_l * cy + self._right_l * sy
        rd_y = self._fwd_l * sy - self._right_l * cy
        rd_z = mx.broadcast_to(self._up_l, (bsz, self.height, self.width))
        rd = mx.stack([rd_x, rd_y, rd_z], axis=-1)
        rd = rd / mx.sqrt(mx.sum(rd * rd, axis=-1, keepdims=True) + 1e-8)

        big = mx.array(1e6, dtype=mx.float32)
        inv_rd = 1.0 / mx.where(mx.abs(rd) < 1e-6, mx.where(rd >= 0, 1e-6, -1e-6), rd)

        # 1. Room interior box (walls + oak plank floor + ceiling)
        t_x = mx.where(rd[..., 0] > 0, (ROOM_HALF - ro[..., 0]) * inv_rd[..., 0], (-ROOM_HALF - ro[..., 0]) * inv_rd[..., 0])
        t_y = mx.where(rd[..., 1] > 0, (ROOM_HALF - ro[..., 1]) * inv_rd[..., 1], (-ROOM_HALF - ro[..., 1]) * inv_rd[..., 1])
        t_z = mx.where(rd[..., 2] > 0, (CEIL_Z - ro[..., 2]) * inv_rd[..., 2], (0.0 - ro[..., 2]) * inv_rd[..., 2])
        t_x = mx.where(t_x > 1e-3, t_x, big)
        t_y = mx.where(t_y > 1e-3, t_y, big)
        t_z = mx.where(t_z > 1e-3, t_z, big)

        best_t = mx.minimum(mx.minimum(t_x, t_y), t_z)
        hp = ro + rd * best_t[..., None]
        is_x = (t_x <= t_y) & (t_x <= t_z)
        is_y = (~is_x) & (t_y <= t_z)
        is_z = (~is_x) & (~is_y)

        # Oak hardwood floor planks + loose fringed shag rug directly on floor
        plank_var = mx.where(((mx.floor((hp[..., 0] + 2.0) * 6.0) + mx.floor((hp[..., 1] + 2.0) * 2.0)) % 2.0) > 0.5, 1.06, 0.92)
        seam = (mx.abs(hp[..., 0] * 6.0 - mx.round(hp[..., 0] * 6.0)) < 0.05)
        floor_c = mx.array([0.46, 0.34, 0.22], dtype=mx.float32) * (mx.where(seam, 0.72, plank_var))[..., None]

        # Loose fringed rug (high-contrast cream center + crimson/dark fringe edges!)
        on_rug = (
            (hp[..., 0] >= RUG_MIN[0]) & (hp[..., 0] <= RUG_MAX[0])
            & (hp[..., 1] >= RUG_MIN[1]) & (hp[..., 1] <= RUG_MAX[1])
        )
        on_fringe = on_rug & (
            (hp[..., 0] < RUG_MIN[0] + 0.11) | (hp[..., 0] > RUG_MAX[0] - 0.11)
            | (hp[..., 1] < RUG_MIN[1] + 0.11) | (hp[..., 1] > RUG_MAX[1] - 0.11)
        )
        rug_weave = mx.where(((mx.floor(hp[..., 0] * 18.0) + mx.floor(hp[..., 1] * 18.0)) % 2.0) > 0.5, 1.05, 0.85)[..., None]
        rug_col = mx.where(
            on_fringe[..., None],
            mx.array([0.82, 0.20, 0.24], dtype=mx.float32) * rug_weave,
            mx.array([0.88, 0.82, 0.70], dtype=mx.float32) * rug_weave,
        )
        floor_c = mx.where(on_rug[..., None], rug_col, floor_c)

        ceil_c = mx.array([0.14, 0.17, 0.24], dtype=mx.float32)
        z_c = mx.where((rd[..., 2] < 0)[..., None], floor_c, ceil_c)
        z_n = mx.stack([mx.zeros_like(best_t), mx.zeros_like(best_t), mx.where(rd[..., 2] < 0, 1.0, -1.0)], axis=-1)

        # Distinct wall colors + subtle vertical panel grid + baseboard
        px = mx.where(((mx.floor((hp[..., 1] + 2.0) * 4.0) + mx.floor(hp[..., 2] * 4.0)) % 2.0) > 0.5, 1.08, 0.92)[..., None]
        py = mx.where(((mx.floor((hp[..., 0] + 2.0) * 4.0) + mx.floor(hp[..., 2] * 4.0)) % 2.0) > 0.5, 1.08, 0.92)[..., None]
        x_c = mx.where((rd[..., 0] > 0)[..., None], mx.array([0.74, 0.36, 0.30]), mx.array([0.26, 0.39, 0.70])) * px
        y_c = mx.where((rd[..., 1] > 0)[..., None], mx.array([0.24, 0.60, 0.46]), mx.array([0.76, 0.56, 0.24])) * py
        x_n = mx.stack([mx.where(rd[..., 0] > 0, -1.0, 1.0), mx.zeros_like(best_t), mx.zeros_like(best_t)], axis=-1)
        y_n = mx.stack([mx.zeros_like(best_t), mx.where(rd[..., 1] > 0, -1.0, 1.0), mx.zeros_like(best_t)], axis=-1)

        best_col = mx.where(is_x[..., None], x_c, mx.where(is_y[..., None], y_c, z_c))
        baseboard = mx.where((~is_z) & (hp[..., 2] < 0.08), 0.42, 1.0)
        best_col = best_col * baseboard[..., None]
        best_n = mx.where(is_x[..., None], x_n, mx.where(is_y[..., None], y_n, z_n))

        # 2. Solid full-height furniture block (dark slate-blue cabinet)
        t_sol, n_sol = _ray_aabb_mlx(ro, rd, SOLID_MIN, SOLID_MAX)
        hit_sol = t_sol < best_t
        best_t = mx.where(hit_sol, t_sol, best_t)
        best_col = mx.where(hit_sol[..., None], mx.array([0.22, 0.28, 0.38], dtype=mx.float32), best_col)
        best_n = mx.where(hit_sol[..., None], n_sol, best_n)

        # 3. Low Sofa Overhang (floating mahogany/purple apron at z in [0.092, 0.30] — dark underside!)
        t_ov, n_ov = _ray_aabb_mlx(ro, rd, OVERHANG_MIN, OVERHANG_MAX)
        hit_ov = t_ov < best_t
        hp_ov = ro + rd * t_ov[..., None]
        ov_stripe = mx.abs(hp_ov[..., 2] - 0.125) < 0.025
        ov_col = mx.where(
            (n_ov[..., 2] < -0.5)[..., None],
            mx.array([0.12, 0.09, 0.16], dtype=mx.float32),  # dark underside shadow!
            mx.where(ov_stripe[..., None], mx.array([0.86, 0.34, 0.90]), mx.array([0.38, 0.22, 0.44])),
        )
        best_t = mx.where(hit_ov, t_ov, best_t)
        best_col = mx.where(hit_ov[..., None], ov_col, best_col)
        best_n = mx.where(hit_ov[..., None], n_ov, best_n)

        # 3b. Long Thin Flush Floor Rail / Cantilevered Sled Leg (brushed chrome steel, z=0..2.2cm)
        t_rail, n_rail = _ray_aabb_mlx(ro, rd, RAIL_MIN, RAIL_MAX)
        hit_rail = t_rail < best_t
        rail_col = mx.where((n_rail[..., 2] > 0.5)[..., None], mx.array([0.88, 0.91, 0.96]), mx.array([0.52, 0.56, 0.62]))
        best_t = mx.where(hit_rail, t_rail, best_t)
        best_col = mx.where(hit_rail[..., None], rail_col, best_col)
        best_n = mx.where(hit_rail[..., None], n_rail, best_n)

        # 4. Floor clutter items (flattened 3D floor mounds / coiled cables / socks at z=0.025)
        for cx, cy, cr, rgb, _ in CLUTTER_ITEMS:
            # Ellipsoid scaled in z (squash z by 3.2x -> low floor cable/sock pile, height ~0.04m)
            oc = ro - mx.array([cx, cy, 0.012], dtype=mx.float32)
            s_vec = mx.array([1.0, 1.0, 3.2], dtype=mx.float32)
            oc_s = oc * s_vec
            rd_s = rd * s_vec
            a_v = mx.sum(rd_s * rd_s, axis=-1)
            b_v = mx.sum(oc_s * rd_s, axis=-1)
            c_v = mx.sum(oc_s * oc_s, axis=-1) - (cr * cr)
            disc = b_v * b_v - a_v * c_v
            t_cl = (-b_v - mx.sqrt(mx.maximum(disc, 0.0))) / (a_v + 1e-6)
            hit_cl = (disc > 0.0) & (t_cl > 1e-3) & (t_cl < best_t)
            hp_cl = ro + rd * t_cl[..., None]
            n_cl = (hp_cl - mx.array([cx, cy, 0.012], dtype=mx.float32)) * (s_vec * s_vec)
            n_cl = n_cl / (mx.sqrt(mx.sum(n_cl * n_cl, axis=-1, keepdims=True)) + 1e-6)
            best_t = mx.where(hit_cl, t_cl, best_t)
            best_col = mx.where(hit_cl[..., None], mx.array(rgb, dtype=mx.float32), best_col)
            best_n = mx.where(hit_cl[..., None], n_cl, best_n)

        # 5. Lighting + subtle floor fog
        ndotl = mx.maximum(mx.sum(best_n * self._light_dir, axis=-1), 0.0)
        shade = 0.52 + 0.56 * ndotl
        fog = mx.exp(-0.12 * mx.minimum(best_t, 5.0))
        rgb_out = best_col * shade[..., None] * fog[..., None] + mx.array([0.08, 0.09, 0.13]) * (1.0 - fog[..., None])
        return mx.clip(rgb_out, 0.0, 1.0)

    def render_batch(self, poses_np: np.ndarray) -> np.ndarray:
        out = self._render_compiled(mx.array(poses_np, dtype=mx.float32))
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)

    def render_one(self, pose: RoombaPose) -> np.ndarray:
        return self.render_batch(pose.as_array()[None, :])[0]


def generate_roomba_dataset(
    n_episodes: int = 1600,
    ep_len: int = 28,
    *,
    img_size: int = 32,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate self-supervised Roomba exploration logs across the apartment.
    JEPA sees ONLY frames, actions, proprioception, and self-supervised onboard hazard flags
    (zero world coordinates, zero hazard map!). `poses` is returned strictly for frozen evaluation probes.
    """
    rng = np.random.default_rng(seed)
    poses = np.zeros((n_episodes, ep_len + 1, 3), dtype=np.float32)
    actions = np.zeros((n_episodes, ep_len, 2), dtype=np.float32)
    proprios = np.zeros((n_episodes, ep_len + 1, PROPRIO_DIM), dtype=np.float32)
    hazards = np.zeros((n_episodes, ep_len + 1, HAZARD_DIM), dtype=np.float32)

    for ep in range(n_episodes):
        # Mix starts: 70% anywhere (including near traps), 30% clean floor
        p = random_valid_roomba_pose(rng, avoid_hazards=(rng.random() < 0.30))
        poses[ep, 0] = p.as_array()
        # Initial proprio at rest
        init_out = step_roomba(p, (0.0, 0.0))
        proprios[ep, 0] = init_out.proprio
        hazards[ep, 0] = init_out.hazards

        a_cur = np.array([rng.uniform(0.3, 1.0), rng.uniform(-0.8, 0.8)], dtype=np.float32)
        for t in range(ep_len):
            if rng.random() < 0.28:
                a_cur = np.array([rng.uniform(-0.7, 1.0), rng.uniform(-1.0, 1.0)], dtype=np.float32)
            else:
                a_cur = np.clip(a_cur + rng.normal(0.0, 0.30, size=2), -1.0, 1.0).astype(np.float32)
            out = step_roomba(p, a_cur)
            # If stalled hard (wall, overhang wedge, or high-centered on rail), occasionally reverse/turn so logs contain escapes!
            if out.proprio[5] > 0.5 or out.hazards[2] > 0.5 or out.hazards[4] > 0.5:
                if rng.random() < 0.55:
                    a_cur = np.array([rng.uniform(-0.9, -0.3), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0))], dtype=np.float32)
                    out = step_roomba(p, a_cur)
            actions[ep, t] = a_cur
            poses[ep, t + 1] = out.pose.as_array()
            proprios[ep, t + 1] = out.proprio
            hazards[ep, t + 1] = out.hazards
            p = out.pose

    renderer = RoombaRenderer(width=img_size, height=img_size)
    flat_poses = poses.reshape(-1, 3)
    chunks = [renderer.render_batch(flat_poses[i : i + 512]) for i in range(0, len(flat_poses), 512)]
    frames = np.concatenate(chunks, axis=0).reshape(n_episodes, ep_len + 1, img_size, img_size, 3)

    return {
        "frames": frames,
        "actions": actions,
        "proprio": proprios,
        "hazards": hazards,
        "poses": poses,
    }


def scene_metadata() -> dict[str, Any]:
    return {
        "room_half": ROOM_HALF,
        "robot_r": ROBOT_R,
        "solid_min": list(SOLID_MIN),
        "solid_max": list(SOLID_MAX),
        "overhang_min": list(OVERHANG_MIN),
        "overhang_max": list(OVERHANG_MAX),
        "rug_min": list(RUG_MIN),
        "rug_max": list(RUG_MAX),
        "rail_min": list(RAIL_MIN),
        "rail_max": list(RAIL_MAX),
        "clutter": [
            {"x": cx, "y": cy, "r": cr, "rgb": list(rgb), "label": lbl}
            for cx, cy, cr, rgb, lbl in CLUTTER_ITEMS
        ],
    }
