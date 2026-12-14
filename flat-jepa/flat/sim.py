from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

# 4.0m x 4.0m 4-Room Flat: x, y in [-2.0, 2.0], z in [0, 1.3]
FLAT_HALF = 2.0
CEIL_Z = 1.30
WALL_THICK = 0.04   # half-thickness -> 8cm interior partitions
ROBOT_R = 0.11
CAM_Z = 0.078
CAM_PITCH_DEG = -12.0

STEP_V = 0.13
STEP_OMEGA = 0.44

# 4 Interior Doorways (each 0.68m wide):
#   0: North (x=0, y in [0.66, 1.34])   hinge=(0.0, 0.66),  closed dir=(0, +1), swings into NE (+x)
#   1: South (x=0, y in [-1.34, -0.66]) hinge=(0.0, -0.66), closed dir=(0, -1), swings into SE (+x)
#   2: West  (y=0, x in [-1.34, -0.66]) hinge=(-0.66, 0.0), closed dir=(-1, 0), swings into NW (+y)
#   3: East  (y=0, x in [0.66, 1.34])   hinge=(0.66, 0.0),  closed dir=(+1, 0), swings into NE (+y)
DOOR_WIDTH = 0.68
DOOR_THICK = 0.032
DOOR_H = 1.15
DOOR_SPECS: tuple[tuple[float, float, float, float, str], ...] = (
    (0.0, 0.66, math.pi / 2, -1.0, "NW-NE (Living-Office)"),
    (0.0, -0.66, -math.pi / 2, 1.0, "SW-SE (Bed-Kitchen)"),
    (-0.66, 0.0, math.pi, -1.0, "NW-SW (Living-Bed)"),
    (0.66, 0.0, 0.0, 1.0, "NE-SE (Office-Kitchen)"),
)

# Fixed interior partition wall AABBs (6 segments around the 4 doorways)
PARTITION_BOXES: tuple[tuple[float, float, float, float, float, float], ...] = (
    (-WALL_THICK, 1.34, 0.0, WALL_THICK, FLAT_HALF, CEIL_Z),
    (-WALL_THICK, -0.66, 0.0, WALL_THICK, 0.66, CEIL_Z),
    (-WALL_THICK, -FLAT_HALF, 0.0, WALL_THICK, -1.34, CEIL_Z),
    (-FLAT_HALF, -WALL_THICK, 0.0, -1.34, WALL_THICK, CEIL_Z),
    (-0.66, -WALL_THICK, 0.0, 0.66, WALL_THICK, CEIL_Z),
    (1.34, -WALL_THICK, 0.0, FLAT_HALF, WALL_THICK, CEIL_Z),
)

# Proprioception (8D): [v_actual, slip, i_wheel, i_brush, imu_pitch, bump, wheel_drop, pet_prox]
PROPRIO_DIM = 8
# Self-supervised hazards (6D): [rug_slip, cable_tangle, overhang_wedge, bump, rail_high_center, pet_collision]
HAZARD_DIM = 6


@dataclass(frozen=True, slots=True)
class FlatPose:
    x: float
    y: float
    yaw: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw], dtype=np.float32)

    def as_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw, 4)}


@dataclass
class PetState:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    rgb: tuple[float, float, float]
    name: str


@dataclass
class ClutterItem:
    x: float
    y: float
    r: float
    rgb: tuple[float, float, float]
    pushable: bool
    label: str


@dataclass
class FlatLayout:
    """Complete procedural 4-room flat instance (doors, traps, pets, pushable clutter, color palette)."""

    seed: int
    door_angles_deg: list[float]                     # 4 angles in [0, 92]: 0=closed, ~38=ajar, 90=open
    solid_box: tuple[float, float, float, float, float, float]
    overhang_box: tuple[float, float, float, float, float, float]  # z in [0.092, 0.30]
    rail_box: tuple[float, float, float, float, float, float]      # z in [0, 0.022], thin flush sled leg
    rug_rect: tuple[float, float, float, float]                    # x0, y0, x1, y1
    clutter: list[ClutterItem]                                     # 4 items (2 tangling cables + 2 pushable)
    pets: list[PetState]                                           # 2 dynamic roaming pets
    wall_tint: tuple[float, float, float]

    def clone(self) -> FlatLayout:
        return FlatLayout(
            seed=self.seed,
            door_angles_deg=list(self.door_angles_deg),
            solid_box=self.solid_box,
            overhang_box=self.overhang_box,
            rail_box=self.rail_box,
            rug_rect=self.rug_rect,
            clutter=[ClutterItem(c.x, c.y, c.r, c.rgb, c.pushable, c.label) for c in self.clutter],
            pets=[PetState(p.x, p.y, p.vx, p.vy, p.radius, p.rgb, p.name) for p in self.pets],
            wall_tint=self.wall_tint,
        )

    def door_segment(self, idx: int) -> tuple[float, float, float, float, float]:
        """Return (hx, hy, ex, ey, world_angle_rad) of door leaf centerline."""
        hx, hy, base_ang, swing_dir, _ = DOOR_SPECS[idx]
        ang = base_ang + swing_dir * math.radians(self.door_angles_deg[idx])
        ex = hx + math.cos(ang) * DOOR_WIDTH
        ey = hy + math.sin(ang) * DOOR_WIDTH
        return hx, hy, ex, ey, ang

    def to_scene_dict(self) -> dict[str, Any]:
        doors = []
        for i in range(4):
            hx, hy, ex, ey, _ = self.door_segment(i)
            ang = self.door_angles_deg[i]
            state = "closed" if ang < 10 else ("ajar" if ang < 65 else "open")
            doors.append({
                "id": i,
                "name": DOOR_SPECS[i][4],
                "angle_deg": round(ang, 1),
                "state": state,
                "hx": round(hx, 3), "hy": round(hy, 3),
                "ex": round(ex, 3), "ey": round(ey, 3),
            })
        return {
            "flat_half": FLAT_HALF,
            "robot_r": ROBOT_R,
            "seed": self.seed,
            "partitions": [list(b) for b in PARTITION_BOXES],
            "doors": doors,
            "solid_box": list(self.solid_box),
            "overhang_box": list(self.overhang_box),
            "rail_box": list(self.rail_box),
            "rug_rect": list(self.rug_rect),
            "clutter": [
                {"x": round(c.x, 3), "y": round(c.y, 3), "r": c.r, "rgb": list(c.rgb), "pushable": c.pushable, "label": c.label}
                for c in self.clutter
            ],
            "pets": [
                {"x": round(p.x, 3), "y": round(p.y, 3), "vx": round(p.vx, 3), "vy": round(p.vy, 3), "r": p.radius, "rgb": list(p.rgb), "name": p.name}
                for p in self.pets
            ],
        }


def _room_bounds(room_id: int) -> tuple[float, float, float, float]:
    """0=NW, 1=NE, 2=SW, 3=SE -> (x0, y0, x1, y1) safe interior avoiding doorways."""
    if room_id == 0:
        return (-1.78, 0.24, -0.24, 1.78)
    if room_id == 1:
        return (0.24, 0.24, 1.78, 1.78)
    if room_id == 2:
        return (-1.78, -1.78, -0.24, -0.24)
    return (0.24, -1.78, 1.78, -0.24)


def room_of(x: float, y: float) -> int:
    if x < 0 and y >= 0:
        return 0
    if x >= 0 and y >= 0:
        return 1
    if x < 0 and y < 0:
        return 2
    return 3


def sample_random_flat(seed: int) -> FlatLayout:
    """Procedurally generate a brand-new 4-room flat with randomized doors, traps, pets, and wall palette!"""
    rng = np.random.default_rng(seed)

    # 1. Door states: 1 closed door, 1-2 partially ajar (34-46 deg), 1-2 wide open (88 deg)
    #    Because the 4 rooms form a cycle of 4 doors, closing at most 1 door guarantees 100% connectivity!
    states = ["closed", "ajar", "open", "ajar" if rng.random() < 0.5 else "open"]
    rng.shuffle(states)
    door_angles = []
    for st in states:
        if st == "closed":
            door_angles.append(0.0)
        elif st == "ajar":
            door_angles.append(float(rng.uniform(36.0, 48.0)))
        else:
            door_angles.append(88.0)

    # 2. Assign the 4 major floor elements to the 4 rooms in randomized permutation!
    perm = list(rng.permutation(4))
    r_rug, r_ov, r_rail, r_sol = int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3])

    def _place_box_in_room(rid: int, w: float, h: float) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = _room_bounds(rid)
        # Keep away from doorway swing zones by 0.22m
        cx = float(rng.uniform(x0 + w / 2 + 0.12, x1 - w / 2 - 0.12))
        cy = float(rng.uniform(y0 + h / 2 + 0.12, y1 - h / 2 - 0.12))
        return (round(cx - w / 2, 3), round(cy - h / 2, 3), round(cx + w / 2, 3), round(cy + h / 2, 3))

    rx0, ry0, rx1, ry1 = _place_box_in_room(r_rug, 0.72, 0.56)
    rug_rect = (rx0, ry0, rx1, ry1)

    ox0, oy0, ox1, oy1 = _place_box_in_room(r_ov, 0.66, 0.50)
    overhang_box = (ox0, oy0, 0.092, ox1, oy1, 0.30)

    # Thin flush sled-leg floor rail: randomly horizontal OR vertical (62cm x 4.5cm x 2.2cm)!
    if rng.random() < 0.5:
        lx0, ly0, lx1, ly1 = _place_box_in_room(r_rail, 0.62, 0.048)
    else:
        lx0, ly0, lx1, ly1 = _place_box_in_room(r_rail, 0.048, 0.62)
    rail_box = (lx0, ly0, 0.0, lx1, ly1, 0.022)

    sx0, sy0, sx1, sy1 = _place_box_in_room(r_sol, 0.42, 0.42)
    solid_box = (sx0, sy0, 0.0, sx1, sy1, 0.48)

    # 3. 4 Clutter items (2 tangling floor cables/socks + 2 pushable light toys/slippers)
    clutter_defs = [
        (0.12, (0.96, 0.80, 0.14), False, "charging_cable"),
        (0.12, (0.95, 0.24, 0.48), False, "sock_pile"),
        (0.10, (0.20, 0.90, 0.94), True, "cat_toy_ball"),
        (0.10, (0.94, 0.48, 0.18), True, "light_slipper"),
    ]
    clutter: list[ClutterItem] = []
    for i, (rad, rgb, pushable, lbl) in enumerate(clutter_defs):
        rid = i  # 1 per room
        x0, y0, x1, y1 = _room_bounds(rid)
        placed = False
        for _ in range(60):
            cx = float(rng.uniform(x0 + 0.18, x1 - 0.18))
            cy = float(rng.uniform(y0 + 0.18, y1 - 0.18))
            # Avoid overlapping solid box / overhang / rail
            if sx0 - 0.22 < cx < sx1 + 0.22 and sy0 - 0.22 < cy < sy1 + 0.22:
                continue
            if ox0 - 0.22 < cx < ox1 + 0.22 and oy0 - 0.22 < cy < oy1 + 0.22:
                continue
            if lx0 - 0.22 < cx < lx1 + 0.22 and ly0 - 0.22 < cy < ly1 + 0.22:
                continue
            clutter.append(ClutterItem(round(cx, 3), round(cy, 3), rad, rgb, pushable, lbl))
            placed = True
            break
        if not placed:
            clutter.append(ClutterItem(round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3), rad, rgb, pushable, lbl))

    # 4. 2 Dynamic Roaming Pets (Ginger Cat + Dark-Spotted Pup)
    pet_defs = [
        ((0.96, 0.50, 0.14), "ginger_cat", 0.13),
        ((0.28, 0.72, 0.96), "roaming_pup", 0.13),
    ]
    pets: list[PetState] = []
    for i, (rgb, nm, rad) in enumerate(pet_defs):
        rid = int((r_sol + i + 1) % 4)
        x0, y0, x1, y1 = _room_bounds(rid)
        px = float(rng.uniform(x0 + 0.25, x1 - 0.25))
        py = float(rng.uniform(y0 + 0.25, y1 - 0.25))
        ang = float(rng.uniform(-math.pi, math.pi))
        spd = 0.065
        pets.append(PetState(px, py, math.cos(ang) * spd, math.sin(ang) * spd, rad, rgb, nm))

    wall_tint = (
        float(rng.uniform(0.86, 1.12)),
        float(rng.uniform(0.86, 1.12)),
        float(rng.uniform(0.86, 1.12)),
    )

    return FlatLayout(
        seed=seed,
        door_angles_deg=door_angles,
        solid_box=solid_box,
        overhang_box=overhang_box,
        rail_box=rail_box,
        rug_rect=rug_rect,
        clutter=clutter,
        pets=pets,
        wall_tint=wall_tint,
    )


def _dist_point_seg(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def hits_solid_flat(layout: FlatLayout, x: float, y: float, r: float = ROBOT_R) -> bool:
    """Exterior walls, 6 interior partition segments, 4 hinged doors (at current angle!), and solid cabinet."""
    if abs(x) > FLAT_HALF - r or abs(y) > FLAT_HALF - r:
        return True
    for bx0, by0, _, bx1, by1, _ in PARTITION_BOXES:
        if bx0 - r < x < bx1 + r and by0 - r < y < by1 + r:
            return True
    sx0, sy0, _, sx1, sy1, _ = layout.solid_box
    if sx0 - r < x < sx1 + r and sy0 - r < y < sy1 + r:
        return True
    for i in range(4):
        hx, hy, ex, ey, _ = layout.door_segment(i)
        if _dist_point_seg(x, y, hx, hy, ex, ey) < r + DOOR_THICK * 0.5:
            return True
    return False


def in_overhang(layout: FlatLayout, x: float, y: float, pad: float = ROBOT_R * 0.82) -> bool:
    ox0, oy0, _, ox1, oy1, _ = layout.overhang_box
    return ox0 - pad < x < ox1 + pad and oy0 - pad < y < oy1 + pad


def in_rug(layout: FlatLayout, x: float, y: float, pad: float = ROBOT_R * 0.50) -> bool:
    rx0, ry0, rx1, ry1 = layout.rug_rect
    return rx0 - pad < x < rx1 + pad and ry0 - pad < y < ry1 + pad


def in_rail(layout: FlatLayout, x: float, y: float, pad: float = ROBOT_R * 0.62) -> bool:
    lx0, ly0, _, lx1, ly1, _ = layout.rail_box
    if (lx1 - lx0) >= (ly1 - ly0):
        return lx0 - pad * 0.45 < x < lx1 + pad * 0.45 and ly0 - pad < y < ly1 + pad
    return lx0 - pad < x < lx1 + pad and ly0 - pad * 0.45 < y < ly1 + pad * 0.45


def _sweeps_rail(layout: FlatLayout, x0: float, y0: float, x1: float, y1: float) -> bool:
    for a in (0.33, 0.67, 1.0):
        if in_rail(layout, x0 + a * (x1 - x0), y0 + a * (y1 - y0)):
            return True
    return False


def in_static_clutter(layout: FlatLayout, x: float, y: float, pad: float = ROBOT_R * 0.62) -> bool:
    for c in layout.clutter:
        if not c.pushable and (x - c.x) ** 2 + (y - c.y) ** 2 < (c.r + pad) ** 2:
            return True
    return False


def any_static_trap(layout: FlatLayout, x: float, y: float) -> bool:
    return in_overhang(layout, x, y) or in_rug(layout, x, y) or in_rail(layout, x, y) or in_static_clutter(layout, x, y)


def step_pets(layout: FlatLayout, rng: np.random.Generator) -> None:
    """Advance dynamic roaming pets smoothly through open/ajar doorways across the 4-room flat."""
    for pet in layout.pets:
        # Mild random heading drift
        ang = math.atan2(pet.vy, pet.vx) + float(rng.normal(0.0, 0.14))
        spd = 0.068
        nvx, nvy = math.cos(ang) * spd, math.sin(ang) * spd
        nx, ny = pet.x + nvx, pet.y + nvy
        if not hits_solid_flat(layout, nx, ny, r=pet.radius + 0.03):
            pet.x, pet.y, pet.vx, pet.vy = nx, ny, nvx, nvy
        else:
            # Bounce cleanly off walls/closed doors
            ang_b = ang + math.pi * float(rng.uniform(0.65, 1.35))
            pet.vx = math.cos(ang_b) * spd
            pet.vy = math.sin(ang_b) * spd


@dataclass(frozen=True, slots=True)
class FlatStepOutcome:
    pose: FlatPose
    proprio: np.ndarray   # [8]
    hazards: np.ndarray   # [6]: rug_slip, cable_tangle, overhang_wedge, bump, rail_hc, pet_collision


def step_flat_robot(
    layout: FlatLayout,
    pose: FlatPose,
    action: tuple[float, float] | np.ndarray,
    rng: np.random.Generator,
    *,
    advance_pets: bool = True,
) -> FlatStepOutcome:
    """Step the vacuum robot AND dynamic entities (pets + pushable clutter) in the 4-room flat."""
    if advance_pets:
        step_pets(layout, rng)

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
    pet_hit = 0.0
    i_wheel = 0.15 + 0.15 * abs(v_cmd)
    i_brush = 0.18
    imu_pitch = 0.0

    # 1. Dynamic Moving Pet safety collision!
    for pet in layout.pets:
        d_pet = math.hypot(tx - pet.x, ty - pet.y)
        if d_pet < ROBOT_R + pet.radius + 0.04:
            pet_hit = 1.0
            i_wheel = max(i_wheel, 0.72)
            # Safety stop + pet scurries slightly away
            tx = pose.x + dx * 0.10
            ty = pose.y + dy * 0.10
            away_ang = math.atan2(pet.y - pose.y, pet.x - pose.x)
            px_n = pet.x + math.cos(away_ang) * 0.10
            py_n = pet.y + math.sin(away_ang) * 0.10
            if not hits_solid_flat(layout, px_n, py_n, r=pet.radius + 0.02):
                pet.x, pet.y = px_n, py_n

    # 2. Pushable floor clutter (light toys / slippers slide dynamically when nudged!)
    for c in layout.clutter:
        if c.pushable:
            d_c = math.hypot(tx - c.x, ty - c.y)
            if d_c < ROBOT_R + c.r:
                push_ang = math.atan2(c.y - pose.y, c.x - pose.x)
                cx_n = c.x + math.cos(push_ang) * 0.14
                cy_n = c.y + math.sin(push_ang) * 0.14
                if not hits_solid_flat(layout, cx_n, cy_n, r=c.r + 0.02):
                    c.x, c.y = cx_n, cy_n
                i_wheel = max(i_wheel, 0.42)

    # 3. Low Furniture Overhang (turret wedges with bumper = OFF!)
    if in_overhang(layout, tx, ty):
        wedge = 1.0
        i_wheel = 0.96
        imu_pitch = 0.88
        ox0, oy0, _, ox1, oy1, _ = layout.overhang_box
        ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
        if (tx - ocx) ** 2 + (ty - ocy) ** 2 < (pose.x - ocx) ** 2 + (pose.y - ocy) ** 2:
            tx = pose.x + dx * 0.15
            ty = pose.y + dy * 0.15
            slip = 0.70

    # 4. Long Thin Flush Sled-Leg Floor Rail (swept high-centering!)
    if _sweeps_rail(layout, pose.x, pose.y, tx, ty):
        high_center = 1.0
        wheel_drop = 0.95
        slip = 0.96
        imu_pitch = max(imu_pitch, 0.78)
        i_wheel = 0.12
        lx0, ly0, _, lx1, ly1, _ = layout.rail_box
        rcx, rcy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
        already_on = in_rail(layout, pose.x, pose.y)
        horiz = (lx1 - lx0) >= (ly1 - ly0)
        away = (abs(ty - rcy) > abs(pose.y - rcy)) if horiz else (abs(tx - rcx) > abs(pose.x - rcx))
        if already_on and away and v_cmd < -0.35:
            tx = pose.x + (tx - pose.x) * 0.55
            ty = pose.y + (ty - pose.y) * 0.55
        elif not already_on:
            tx = 0.5 * (pose.x + tx) if horiz else (rcx + (0.015 if pose.x >= rcx else -0.015))
            ty = (rcy + (0.015 if pose.y >= rcy else -0.015)) if horiz else 0.5 * (pose.y + ty)
        else:
            tx = pose.x + (tx - pose.x) * 0.05
            ty = pose.y + (ty - pose.y) * 0.05

    # 5. Loose Fringed Rug
    if in_rug(layout, tx, ty):
        slip = max(slip, 0.85)
        i_wheel = max(i_wheel, 0.72)
        imu_pitch = max(imu_pitch, 0.22)
        tx = pose.x + (tx - pose.x) * 0.22
        ty = pose.y + (ty - pose.y) * 0.22

    # 6. Static Tangling Floor Cables/Socks
    if in_static_clutter(layout, tx, ty):
        tangle = 1.0
        i_brush = 0.96
        i_wheel = max(i_wheel, 0.65)
        slip = max(slip, 0.55)
        tx = pose.x + (tx - pose.x) * 0.16
        ty = pose.y + (ty - pose.y) * 0.16

    # 7. Solid walls / partitions / hinged doors / solid cabinet
    nx, ny = pose.x, pose.y
    if not hits_solid_flat(layout, tx, ty):
        nx, ny = tx, ty
    else:
        bump = 1.0
        i_wheel = max(i_wheel, 0.82)
        if not hits_solid_flat(layout, tx, ny):
            nx = tx
        if not hits_solid_flat(layout, nx, ty):
            ny = ty

    actual_dist = math.hypot(nx - pose.x, ny - pose.y)
    signed_prog = ((nx - pose.x) * math.cos(new_yaw) + (ny - pose.y) * math.sin(new_yaw)) / STEP_V
    if abs(v_cmd) > 0.25 and actual_dist < 0.35 * abs(v_cmd) * STEP_V:
        slip = max(slip, 0.65)

    proprio = np.array([signed_prog, slip, i_wheel, i_brush, imu_pitch, bump, wheel_drop, pet_hit], dtype=np.float32)
    rug_flag = 1.0 if slip > 0.55 and bump < 0.5 and wedge < 0.5 and tangle < 0.5 and high_center < 0.5 and pet_hit < 0.5 else 0.0
    hazards = np.array([rug_flag, tangle, wedge, bump, high_center, pet_hit], dtype=np.float32)
    return FlatStepOutcome(pose=FlatPose(nx, ny, new_yaw), proprio=proprio, hazards=hazards)


def random_valid_flat_pose(layout: FlatLayout, rng: np.random.Generator, avoid_traps: bool = False) -> FlatPose:
    for _ in range(300):
        x = float(rng.uniform(-FLAT_HALF + ROBOT_R + 0.06, FLAT_HALF - ROBOT_R - 0.06))
        y = float(rng.uniform(-FLAT_HALF + ROBOT_R + 0.06, FLAT_HALF - ROBOT_R - 0.06))
        if hits_solid_flat(layout, x, y):
            continue
        if avoid_traps and any_static_trap(layout, x, y):
            continue
        return FlatPose(x, y, float(rng.uniform(-math.pi, math.pi)))
    return FlatPose(-1.65, 1.65, -0.4)


def scan_lidar_flat(layout: FlatLayout, pose: FlatPose, n_rays: int = 36) -> list[dict[str, float]]:
    """2D horizontal LiDAR at z=8.2cm: sees walls, partitions, hinged doors, solid cabinet & tall pets,
    but is COMPLETELY BLIND to the loose rug, floor cables, 2.2cm flush rail, and 9.2cm sofa overhang!
    """
    rays = []
    # Collect all 2D AABBs (partitions + solid cabinet)
    aabbs = list(PARTITION_BOXES) + [layout.solid_box]
    door_segs = [layout.door_segment(i) for i in range(4)]

    for i in range(n_rays):
        ang = pose.yaw + (2.0 * math.pi * i) / n_rays
        dx, dy = math.cos(ang), math.sin(ang)
        best_t = 6.0
        # Exterior walls
        if abs(dx) > 1e-6:
            tx = (FLAT_HALF - pose.x) / dx if dx > 0 else (-FLAT_HALF - pose.x) / dx
            if 0.01 < tx < best_t:
                best_t = tx
        if abs(dy) > 1e-6:
            ty = (FLAT_HALF - pose.y) / dy if dy > 0 else (-FLAT_HALF - pose.y) / dy
            if 0.01 < ty < best_t:
                best_t = ty
        # AABBs
        inv_x = 1.0 / (dx if abs(dx) > 1e-6 else 1e-6)
        inv_y = 1.0 / (dy if abs(dy) > 1e-6 else 1e-6)
        for bx0, by0, _, bx1, by1, _ in aabbs:
            t0x, t1x = (bx0 - pose.x) * inv_x, (bx1 - pose.x) * inv_x
            t0y, t1y = (by0 - pose.y) * inv_y, (by1 - pose.y) * inv_y
            tmin = max(min(t0x, t1x), min(t0y, t1y))
            tmax = min(max(t0x, t1x), max(t0y, t1y))
            if tmax >= max(tmin, 0.01) and 0.01 < tmin < best_t:
                best_t = tmin
        # Hinged door segments (ray-segment intersection)
        for hx, hy, ex, ey, _ in door_segs:
            sx, sy = ex - hx, ey - hy
            denom = dx * sy - dy * sx
            if abs(denom) > 1e-6:
                qx, qy = hx - pose.x, hy - pose.y
                t = (qx * sy - qy * sx) / denom
                u = (qx * dy - qy * dx) / denom
                if 0.01 < t < best_t and 0.0 <= u <= 1.0:
                    best_t = t
        rays.append({"x": round(pose.x + dx * best_t, 3), "y": round(pose.y + dy * best_t, 3), "dist": round(best_t, 3)})
    return rays


# ---------------------------------------------------------------------------
# 32x32 Continuous Bayesian Log-Odds Hazard Costmap + Boustrophedon Coverage
# ---------------------------------------------------------------------------
class FlatCoverageMap:
    """32x32 (12.5cm) multi-room SLAM coverage & continuous Bayesian log-odds hazard costmap.
    - Tracks visited safe cells across all 4 rooms.
    - Maintains static_log_odds (rugs, cables, overhangs, flush rails) AND decaying dynamic_log_odds (moving pets!).
    - Uses room-first boustrophedon (lawnmower) frontier ordering + continuous-cost Dijkstra + LOS pure-pursuit.
    """

    def __init__(self, layout: FlatLayout, grid_n: int = 32) -> None:
        self.layout = layout
        self.grid_n = grid_n
        self.cell_size = (2.0 * FLAT_HALF) / grid_n
        self.visited = np.zeros((grid_n, grid_n), dtype=np.bool_)
        self.solid_mask = np.zeros((grid_n, grid_n), dtype=np.bool_)
        self.safe_cleanable_mask = np.zeros((grid_n, grid_n), dtype=np.bool_)
        self.static_log_odds = np.full((grid_n, grid_n), -2.4, dtype=np.float32)   # p ~ 0.08 clean prior
        self.dynamic_log_odds = np.full((grid_n, grid_n), -3.0, dtype=np.float32)  # decays fast as pets walk!
        self.blacklist = np.zeros((grid_n, grid_n), dtype=np.int32)
        self.active_target: tuple[int, int] | None = None
        self.refresh_solid_mask()

    def refresh_solid_mask(self) -> None:
        """Update LiDAR-visible solid mask (walls, partitions, current hinged door angles, solid cabinet)."""
        for r in range(self.grid_n):
            for c in range(self.grid_n):
                cx, cy = self.cell_center(r, c)
                solid = hits_solid_flat(self.layout, cx, cy, r=ROBOT_R * 0.85)
                self.solid_mask[r, c] = solid
                self.safe_cleanable_mask[r, c] = (not solid) and (not any_static_trap(self.layout, cx, cy))

    def cell_center(self, r: int, c: int) -> tuple[float, float]:
        x = -FLAT_HALF + (c + 0.5) * self.cell_size
        y = FLAT_HALF - (r + 0.5) * self.cell_size
        return x, y

    def world_to_rc(self, x: float, y: float) -> tuple[int, int]:
        c = int(np.clip((x + FLAT_HALF) / self.cell_size, 0, self.grid_n - 1))
        r = int(np.clip((FLAT_HALF - y) / self.cell_size, 0, self.grid_n - 1))
        return r, c

    def mark_visited(self, pose: FlatPose) -> None:
        r0, c0 = self.world_to_rc(pose.x, pose.y)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < self.grid_n and 0 <= c < self.grid_n and not self.solid_mask[r, c]:
                    cx, cy = self.cell_center(r, c)
                    if (cx - pose.x) ** 2 + (cy - pose.y) ** 2 <= (ROBOT_R * 1.55) ** 2:
                        self.visited[r, c] = True

    def update_static_hazard(self, x: float, y: float, prob: float, strength: float = 0.85) -> None:
        if abs(x) >= FLAT_HALF or abs(y) >= FLAT_HALF:
            return
        r, c = self.world_to_rc(x, y)
        if self.solid_mask[r, c]:
            return
        p_c = float(np.clip(prob, 0.05, 0.96))
        delta = strength * math.log(p_c / (1.0 - p_c))
        self.static_log_odds[r, c] = float(np.clip(self.static_log_odds[r, c] + delta, -3.0, 5.5))

    def update_dynamic_hazard(self, x: float, y: float, prob: float, strength: float = 1.2) -> None:
        if abs(x) >= FLAT_HALF or abs(y) >= FLAT_HALF:
            return
        r, c = self.world_to_rc(x, y)
        if self.solid_mask[r, c]:
            return
        p_c = float(np.clip(prob, 0.05, 0.96))
        if p_c > 0.45:
            delta = strength * math.log(p_c / (1.0 - p_c))
            self.dynamic_log_odds[r, c] = float(np.clip(self.dynamic_log_odds[r, c] + delta, -3.0, 5.0))

    def tick(self) -> None:
        self.blacklist = np.maximum(self.blacklist - 1, 0)
        # Dynamic pet cost decays exponentially toward clean prior (-3.0) so hallways reopen once pet leaves!
        self.dynamic_log_odds = -3.0 + (self.dynamic_log_odds + 3.0) * 0.80

    def blacklist_active_target(self, steps: int = 10000) -> None:
        if self.active_target is not None:
            r, c = self.active_target
            self.blacklist[r, c] = steps
            self.active_target = None

    def static_prob_grid(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.static_log_odds))

    def dynamic_prob_grid(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.dynamic_log_odds))

    def coverage_pct(self) -> float:
        total = int(np.sum(self.safe_cleanable_mask))
        cleaned = int(np.sum(self.visited & self.safe_cleanable_mask))
        return round(100.0 * cleaned / max(total, 1), 1)

    def remaining_safe_cells(self) -> int:
        p_st = self.static_prob_grid()
        rem = self.safe_cleanable_mask & (~self.visited) & (p_st < 0.62) & (self.blacklist == 0)
        return int(np.sum(rem))

    def next_waypoint(self, pose: FlatPose, lookahead_cells: int = 5) -> tuple[float, float]:
        """Room-first boustrophedon (lawnmower) frontier selection + continuous Bayesian Dijkstra + LOS pure-pursuit."""
        sr, sc = self.world_to_rc(pose.x, pose.y)
        cur_room = room_of(pose.x, pose.y)
        p_st = self.static_prob_grid()
        p_dy = self.dynamic_prob_grid()
        cell_cost = 1.0 + 38.0 * np.maximum(p_st - 0.25, 0.0) + 28.0 * np.maximum(p_dy - 0.30, 0.0)

        pq: list[tuple[float, int, int]] = [(0.0, sr, sc)]
        dist: dict[tuple[int, int], float] = {(sr, sc): 0.0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        candidates: list[tuple[float, int, int]] = []

        while pq:
            d, r, c = heapq.heappop(pq)
            if d > dist.get((r, c), 1e9):
                continue
            if (
                (r, c) != (sr, sc)
                and not self.visited[r, c]
                and not self.solid_mask[r, c]
                and p_st[r, c] < 0.58
                and self.blacklist[r, c] == 0
            ):
                cx, cy = self.cell_center(r, c)
                rm = room_of(cx, cy)
                # Boustrophedon (row-by-row) score: strongly prefer finishing current room in alternating rows!
                same_room_pen = 0.0 if rm == cur_room else 18.0
                row_serpentine = (c if (r % 2 == 0) else (self.grid_n - 1 - c)) * 0.08
                boustro_score = same_room_pen + d + 0.35 * abs(r - sr) + row_serpentine
                candidates.append((boustro_score, r, c))
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_n and 0 <= nc < self.grid_n and not self.solid_mask[nr, nc]:
                    nd = d + float(cell_cost[nr, nc])
                    if nd < dist.get((nr, nc), 1e9):
                        dist[(nr, nc)] = nd
                        parent[(nr, nc)] = (r, c)
                        heapq.heappush(pq, (nd, nr, nc))

        tgt = self.active_target
        if tgt is not None:
            tr, tc = tgt
            if self.visited[tr, tc] or self.solid_mask[tr, tc] or p_st[tr, tc] >= 0.58 or self.blacklist[tr, tc] > 0 or tgt not in parent:
                tgt = None

        if tgt is None:
            if not candidates:
                self.active_target = None
                return (pose.x, pose.y)
            candidates.sort()
            tgt = (candidates[0][1], candidates[0][2])
            self.active_target = tgt

        path: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = tgt
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

        best_idx = min(1, len(path) - 1)
        max_idx = min(lookahead_cells, len(path) - 1)
        for idx in range(1, max_idx + 1):
            wx, wy = self.cell_center(path[idx][0], path[idx][1])
            clear = True
            for k in range(1, 7):
                a = k / 7.0
                rr, cc = self.world_to_rc(pose.x + a * (wx - pose.x), pose.y + a * (wy - pose.y))
                if self.solid_mask[rr, cc] or p_st[rr, cc] >= 0.58:
                    clear = False
                    break
            if clear:
                best_idx = idx
            else:
                break
        return self.cell_center(path[best_idx][0], path[best_idx][1])

    def to_compact_grid(self) -> dict[str, Any]:
        """Compact representation for UI: state grid + continuous static/dynamic hazard probabilities."""
        st = np.zeros((self.grid_n, self.grid_n), dtype=np.int32)
        st[self.visited] = 1
        st[self.solid_mask] = 2
        p_st = np.round(self.static_prob_grid(), 2)
        p_dy = np.round(self.dynamic_prob_grid(), 2)
        return {
            "cells": st.tolist(),
            "static_p": p_st.tolist(),
            "dynamic_p": p_dy.tolist(),
        }


class FlatLiDARBaseline:
    """Q10-style 2D LiDAR + Boustrophedon SLAM baseline (blind to rugs, cables, overhang, flush rail, & reactive on pets)."""

    def __init__(self) -> None:
        self.escape_steps = 0
        self.escape_turn = 1.0

    def act(self, layout: FlatLayout, pose: FlatPose, cmap: FlatCoverageMap, last_proprio: np.ndarray | None) -> tuple[float, float]:
        if last_proprio is not None and (last_proprio[5] > 0.5 or last_proprio[7] > 0.5):
            self.escape_steps = 3
            self.escape_turn = -self.escape_turn
        if self.escape_steps > 0:
            self.escape_steps -= 1
            return (-0.75, 0.85 * self.escape_turn)

        wx, wy = cmap.next_waypoint(pose)
        desired = math.atan2(wy - pose.y, wx - pose.x)
        diff = (desired - pose.yaw + math.pi) % (2.0 * math.pi) - math.pi

        rays = scan_lidar_flat(layout, pose, n_rays=24)
        front_min = min(rays[0]["dist"], rays[1]["dist"], rays[-1]["dist"])
        if front_min < 0.24:
            return (0.10, 0.90 if rays[3]["dist"] >= rays[-3]["dist"] else -0.90)

        w_cmd = float(np.clip(diff / STEP_OMEGA, -1.0, 1.0))
        v_cmd = 0.92 if abs(diff) < 0.55 else 0.28
        return (v_cmd, w_cmd)


# ---------------------------------------------------------------------------
# Vectorized MLX Metal Procedural 4-Room Flat Raytracer (Compiles ONCE!)
# ---------------------------------------------------------------------------
def _ray_aabb_batch(ro: mx.array, rd: mx.array, bmin: mx.array, bmax: mx.array) -> tuple[mx.array, mx.array]:
    """ro: [B,1,1,3], rd: [B,H,W,3], bmin/bmax: [B,1,1,3] -> (t_hit [B,H,W], normal [B,H,W,3])."""
    inv_rd = 1.0 / mx.where(mx.abs(rd) < 1e-6, mx.where(rd >= 0, 1e-6, -1e-6), rd)
    t0 = (bmin - ro) * inv_rd
    t1 = (bmax - ro) * inv_rd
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


def pack_flat_scene(layout: FlatLayout) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack dynamic scene parameters into 6 compact float32 arrays for single-kernel Metal rendering!"""
    # 1. Dynamic boxes [3, 6]: solid, overhang, rail
    dyn_boxes = np.array([layout.solid_box, layout.overhang_box, layout.rail_box], dtype=np.float32)
    # 2. Doors [4, 4]: hx, hy, cos(ang), sin(ang)
    doors = np.zeros((4, 4), dtype=np.float32)
    for i in range(4):
        hx, hy, _, _, ang = layout.door_segment(i)
        doors[i] = [hx, hy, math.cos(ang), math.sin(ang)]
    # 3. Rug [4]
    rug = np.array(layout.rug_rect, dtype=np.float32)
    # 4. Objects [6, 5]: 4 clutter (flattened z=0.012, z_scale=3.2) + 2 pets (tall body z=0.11, z_scale=0.85)
    objs = np.zeros((6, 5), dtype=np.float32)
    obj_cols = np.zeros((6, 3), dtype=np.float32)
    for i, c in enumerate(layout.clutter[:4]):
        objs[i] = [c.x, c.y, 0.014, c.r, 3.0]
        obj_cols[i] = c.rgb
    for j, p in enumerate(layout.pets[:2]):
        objs[4 + j] = [p.x, p.y, 0.115, p.radius, 0.85]
        obj_cols[4 + j] = p.rgb
    # 5. Wall tint [3]
    tint = np.array(layout.wall_tint, dtype=np.float32)
    return dyn_boxes, doors, rug, objs, obj_cols, tint


class FlatRenderer:
    """Blazing-fast vectorized MLX Metal 3D raytracer for ANY procedural 4-room flat with
    animated hinged doors, roaming 3D pets, pushable clutter, and all 4 LiDAR-blind traps.
    Compiles ONCE on Metal GPU and renders arbitrary randomized layouts in batched passes!
    """

    def __init__(self, width: int = 64, height: int = 64, fov_deg: float = 88.0) -> None:
        self.width = width
        self.height = height
        half_tan = math.tan(math.radians(fov_deg) * 0.5)
        aspect = width / max(height, 1)
        u = np.linspace(-half_tan * aspect, half_tan * aspect, width, dtype=np.float32)
        v = np.linspace(half_tan, -half_tan, height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        pitch = math.radians(CAM_PITCH_DEG)
        cp, sp = math.cos(pitch), math.sin(pitch)
        self._fwd_l = mx.array(cp - vv * sp)[None, :, :]
        self._right_l = mx.array(uu)[None, :, :]
        self._up_l = mx.array(sp + vv * cp)[None, :, :]
        ld = mx.array([0.32, 0.28, 0.90], dtype=mx.float32)
        self._light_dir = ld / mx.sqrt(mx.sum(ld * ld))
        self._part_min = mx.array([b[:3] for b in PARTITION_BOXES], dtype=mx.float32)  # [6, 3]
        self._part_max = mx.array([b[3:] for b in PARTITION_BOXES], dtype=mx.float32)  # [6, 3]
        self._render_compiled = mx.compile(self._render_impl)

    def _render_impl(
        self,
        poses: mx.array,      # [B, 3]
        dyn_boxes: mx.array,  # [B, 3, 6] (solid, overhang, rail)
        doors: mx.array,      # [B, 4, 4] (hx, hy, ca, sa)
        rug: mx.array,        # [B, 4]
        objs: mx.array,       # [B, 6, 5] (cx, cy, cz, r, z_scale)
        obj_cols: mx.array,   # [B, 6, 3]
        tint: mx.array,       # [B, 3]
    ) -> mx.array:
        bsz = poses.shape[0]
        ro = mx.stack([poses[:, 0][:, None, None], poses[:, 1][:, None, None], mx.full((bsz, 1, 1), CAM_Z)], axis=-1)
        yaw = poses[:, 2][:, None, None]
        cy, sy = mx.cos(yaw), mx.sin(yaw)

        rd_x = self._fwd_l * cy + self._right_l * sy
        rd_y = self._fwd_l * sy - self._right_l * cy
        rd_z = mx.broadcast_to(self._up_l, (bsz, self.height, self.width))
        rd = mx.stack([rd_x, rd_y, rd_z], axis=-1)
        rd = rd / mx.sqrt(mx.sum(rd * rd, axis=-1, keepdims=True) + 1e-8)

        big = mx.array(1e6, dtype=mx.float32)
        inv_rd = 1.0 / mx.where(mx.abs(rd) < 1e-6, mx.where(rd >= 0, 1e-6, -1e-6), rd)

        # 1. Exterior 4m x 4m apartment box
        tx = mx.where(rd[..., 0] > 0, (FLAT_HALF - ro[..., 0]) * inv_rd[..., 0], (-FLAT_HALF - ro[..., 0]) * inv_rd[..., 0])
        ty = mx.where(rd[..., 1] > 0, (FLAT_HALF - ro[..., 1]) * inv_rd[..., 1], (-FLAT_HALF - ro[..., 1]) * inv_rd[..., 1])
        tz = mx.where(rd[..., 2] > 0, (CEIL_Z - ro[..., 2]) * inv_rd[..., 2], (0.0 - ro[..., 2]) * inv_rd[..., 2])
        tx = mx.where(tx > 1e-3, tx, big)
        ty = mx.where(ty > 1e-3, ty, big)
        tz = mx.where(tz > 1e-3, tz, big)
        best_t = mx.minimum(mx.minimum(tx, ty), tz)
        hp = ro + rd * best_t[..., None]
        is_x = (tx <= ty) & (tx <= tz)
        is_y = (~is_x) & (ty <= tz)
        is_z = (~is_x) & (~is_y)

        # Distinct room floors (NW oak, NE birch, SW ash, SE kitchen slate tile) + procedural fringed rug!
        plank = mx.where(((mx.floor((hp[..., 0] + 4.0) * 5.0) + mx.floor((hp[..., 1] + 4.0) * 2.5)) % 2.0) > 0.5, 1.06, 0.92)
        tile = mx.where(((mx.floor((hp[..., 0] + 4.0) * 4.0) + mx.floor((hp[..., 1] + 4.0) * 4.0)) % 2.0) > 0.5, 1.08, 0.90)
        in_se = (hp[..., 0] >= 0.0) & (hp[..., 1] < 0.0)
        in_ne = (hp[..., 0] >= 0.0) & (hp[..., 1] >= 0.0)
        floor_base = mx.where(
            in_se[..., None],
            mx.array([0.30, 0.34, 0.40]) * tile[..., None],
            mx.where(in_ne[..., None], mx.array([0.54, 0.43, 0.29]) * plank[..., None], mx.array([0.46, 0.34, 0.22]) * plank[..., None]),
        )
        # Procedural loose fringed rug
        rx0, ry0, rx1, ry1 = rug[:, 0][:, None, None], rug[:, 1][:, None, None], rug[:, 2][:, None, None], rug[:, 3][:, None, None]
        on_rug = (hp[..., 0] >= rx0) & (hp[..., 0] <= rx1) & (hp[..., 1] >= ry0) & (hp[..., 1] <= ry1)
        on_fr = on_rug & ((hp[..., 0] < rx0 + 0.10) | (hp[..., 0] > rx1 - 0.10) | (hp[..., 1] < ry0 + 0.10) | (hp[..., 1] > ry1 - 0.10))
        weave = mx.where(((mx.floor(hp[..., 0] * 18.0) + mx.floor(hp[..., 1] * 18.0)) % 2.0) > 0.5, 1.06, 0.86)[..., None]
        rug_c = mx.where(on_fr[..., None], mx.array([0.84, 0.20, 0.24]) * weave, mx.array([0.88, 0.82, 0.70]) * weave)
        floor_c = mx.where(on_rug[..., None], rug_c, floor_base)

        z_c = mx.where((rd[..., 2] < 0)[..., None], floor_c, mx.array([0.14, 0.17, 0.24]))
        z_n = mx.stack([mx.zeros_like(best_t), mx.zeros_like(best_t), mx.where(rd[..., 2] < 0, 1.0, -1.0)], axis=-1)

        tnt = tint[:, None, None, :]
        wx = mx.where((rd[..., 0] > 0)[..., None], mx.array([0.72, 0.38, 0.32]), mx.array([0.28, 0.40, 0.68])) * tnt
        wy = mx.where((rd[..., 1] > 0)[..., None], mx.array([0.25, 0.58, 0.46]), mx.array([0.74, 0.56, 0.26])) * tnt
        x_n = mx.stack([mx.where(rd[..., 0] > 0, -1.0, 1.0), mx.zeros_like(best_t), mx.zeros_like(best_t)], axis=-1)
        y_n = mx.stack([mx.zeros_like(best_t), mx.where(rd[..., 1] > 0, -1.0, 1.0), mx.zeros_like(best_t)], axis=-1)

        best_col = mx.where(is_x[..., None], wx, mx.where(is_y[..., None], wy, z_c))
        best_col = best_col * mx.where((~is_z) & (hp[..., 2] < 0.08), 0.45, 1.0)[..., None]
        best_n = mx.where(is_x[..., None], x_n, mx.where(is_y[..., None], y_n, z_n))

        # 2. 6 Fixed interior partition walls (warm off-white drywall)
        part_col = mx.array([0.76, 0.74, 0.70], dtype=mx.float32) * tnt
        for i in range(6):
            tp, np_ = _ray_aabb_batch(ro, rd, self._part_min[i][None, None, None, :], self._part_max[i][None, None, None, :])
            hit_p = tp < best_t
            best_t = mx.where(hit_p, tp, best_t)
            best_col = mx.where(hit_p[..., None], part_col, best_col)
            best_n = mx.where(hit_p[..., None], np_, best_n)

        # 3. 4 Hinged 3D Doors (exact rotated OBB in door-local frame!)
        door_min = mx.array([0.0, -DOOR_THICK * 0.5, 0.0], dtype=mx.float32)[None, None, None, :]
        door_max = mx.array([DOOR_WIDTH, DOOR_THICK * 0.5, DOOR_H], dtype=mx.float32)[None, None, None, :]
        door_col = mx.array([0.52, 0.34, 0.18], dtype=mx.float32)
        for i in range(4):
            hx = doors[:, i, 0][:, None, None]
            hy = doors[:, i, 1][:, None, None]
            ca = doors[:, i, 2][:, None, None]
            sa = doors[:, i, 3][:, None, None]
            dx_o = ro[..., 0] - hx
            dy_o = ro[..., 1] - hy
            ro_l = mx.stack([dx_o * ca + dy_o * sa, -dx_o * sa + dy_o * ca, ro[..., 2]], axis=-1)
            rd_l = mx.stack([rd[..., 0] * ca + rd[..., 1] * sa, -rd[..., 0] * sa + rd[..., 1] * ca, rd[..., 2]], axis=-1)
            td, nd_l = _ray_aabb_batch(ro_l, rd_l, door_min, door_max)
            hit_d = td < best_t
            nd_w = mx.stack([nd_l[..., 0] * ca - nd_l[..., 1] * sa, nd_l[..., 0] * sa + nd_l[..., 1] * ca, nd_l[..., 2]], axis=-1)
            best_t = mx.where(hit_d, td, best_t)
            best_col = mx.where(hit_d[..., None], door_col, best_col)
            best_n = mx.where(hit_d[..., None], nd_w, best_n)

        # 4. Dynamic Boxes: 0=Solid Cabinet, 1=Low Sofa Overhang, 2=Flush Brushed-Steel Rail
        # Solid cabinet
        t0, n0 = _ray_aabb_batch(ro, rd, dyn_boxes[:, 0, :3][:, None, None, :], dyn_boxes[:, 0, 3:][:, None, None, :])
        h0 = t0 < best_t
        best_t = mx.where(h0, t0, best_t)
        best_col = mx.where(h0[..., None], mx.array([0.22, 0.28, 0.38]), best_col)
        best_n = mx.where(h0[..., None], n0, best_n)

        # Low Sofa Overhang (dark underside + magenta trim!)
        t1, n1 = _ray_aabb_batch(ro, rd, dyn_boxes[:, 1, :3][:, None, None, :], dyn_boxes[:, 1, 3:][:, None, None, :])
        h1 = t1 < best_t
        hp1 = ro + rd * t1[..., None]
        ov_c = mx.where(
            (n1[..., 2] < -0.5)[..., None],
            mx.array([0.11, 0.08, 0.15]),
            mx.where((mx.abs(hp1[..., 2] - 0.125) < 0.025)[..., None], mx.array([0.88, 0.34, 0.92]), mx.array([0.38, 0.22, 0.45])),
        )
        best_t = mx.where(h1, t1, best_t)
        best_col = mx.where(h1[..., None], ov_c, best_col)
        best_n = mx.where(h1[..., None], n1, best_n)

        # Thin Flush Sled-Leg Floor Rail (bright brushed steel!)
        t2, n2 = _ray_aabb_batch(ro, rd, dyn_boxes[:, 2, :3][:, None, None, :], dyn_boxes[:, 2, 3:][:, None, None, :])
        h2 = t2 < best_t
        r_c = mx.where((n2[..., 2] > 0.5)[..., None], mx.array([0.90, 0.93, 0.98]), mx.array([0.52, 0.56, 0.64]))
        best_t = mx.where(h2, t2, best_t)
        best_col = mx.where(h2[..., None], r_c, best_col)
        best_n = mx.where(h2[..., None], n2, best_n)

        # 5. 6 Dynamic Ellipsoids (4 floor clutter + 2 roaming pets!)
        for i in range(6):
            ctr = objs[:, i, :3][:, None, None, :]
            rad = objs[:, i, 3][:, None, None]
            zsc = objs[:, i, 4][:, None, None]
            col = obj_cols[:, i, :][:, None, None, :]
            oc = ro - ctr
            oc_s = mx.stack([oc[..., 0], oc[..., 1], oc[..., 2] * zsc], axis=-1)
            rd_s = mx.stack([rd[..., 0], rd[..., 1], rd[..., 2] * zsc], axis=-1)
            av = mx.sum(rd_s * rd_s, axis=-1)
            bv = mx.sum(oc_s * rd_s, axis=-1)
            cv = mx.sum(oc_s * oc_s, axis=-1) - rad * rad
            disc = bv * bv - av * cv
            ts = (-bv - mx.sqrt(mx.maximum(disc, 0.0))) / (av + 1e-6)
            hs = (disc > 0.0) & (ts > 1e-3) & (ts < best_t)
            hps = ro + rd * ts[..., None]
            ns = hps - ctr
            ns = mx.stack([ns[..., 0], ns[..., 1], ns[..., 2] * zsc * zsc], axis=-1)
            ns = ns / (mx.sqrt(mx.sum(ns * ns, axis=-1, keepdims=True)) + 1e-6)
            best_t = mx.where(hs, ts, best_t)
            best_col = mx.where(hs[..., None], col, best_col)
            best_n = mx.where(hs[..., None], ns, best_n)

        # 6. Lighting + distance fog
        ndotl = mx.maximum(mx.sum(best_n * self._light_dir, axis=-1), 0.0)
        shade = 0.52 + 0.56 * ndotl
        fog = mx.exp(-0.10 * mx.minimum(best_t, 6.0))
        rgb = best_col * shade[..., None] * fog[..., None] + mx.array([0.08, 0.09, 0.13]) * (1.0 - fog[..., None])
        return mx.clip(rgb, 0.0, 1.0)

    def render_one(self, layout: FlatLayout, pose: FlatPose) -> np.ndarray:
        db, dr, rg, ob, oc, tn = pack_flat_scene(layout)
        out = self._render_compiled(
            mx.array(pose.as_array()[None, :]),
            mx.array(db[None, ...]),
            mx.array(dr[None, ...]),
            mx.array(rg[None, ...]),
            mx.array(ob[None, ...]),
            mx.array(oc[None, ...]),
            mx.array(tn[None, ...]),
        )
        mx.eval(out)
        return np.asarray(out[0], dtype=np.float32)

    def render_batch_packed(
        self,
        poses: np.ndarray,
        dyn_boxes: np.ndarray,
        doors: np.ndarray,
        rugs: np.ndarray,
        objs: np.ndarray,
        obj_cols: np.ndarray,
        tints: np.ndarray,
    ) -> np.ndarray:
        out = self._render_compiled(
            mx.array(poses),
            mx.array(dyn_boxes),
            mx.array(doors),
            mx.array(rugs),
            mx.array(objs),
            mx.array(obj_cols),
            mx.array(tints),
        )
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)


def generate_procedural_flat_dataset(
    n_episodes: int = 1200,
    ep_len: int = 24,
    *,
    img_size: int = 64,
    base_seed: int = 100,
) -> dict[str, np.ndarray]:
    """Generate self-supervised driving logs across N brand-new procedurally randomized 4-room flats!
    Every single episode has randomized door angles (closed/ajar/open), randomized trap placements & orientations,
    randomized wall palettes, pushable clutter, and animated roaming pets!
    """
    rng = np.random.default_rng(base_seed)
    total_f = n_episodes * (ep_len + 1)

    poses = np.zeros((n_episodes, ep_len + 1, 3), dtype=np.float32)
    actions = np.zeros((n_episodes, ep_len, 2), dtype=np.float32)
    proprios = np.zeros((n_episodes, ep_len + 1, PROPRIO_DIM), dtype=np.float32)
    hazards = np.zeros((n_episodes, ep_len + 1, HAZARD_DIM), dtype=np.float32)

    # Packed scene buffers per frame (since pets & pushable clutter move every step!)
    db_all = np.zeros((total_f, 3, 6), dtype=np.float32)
    dr_all = np.zeros((total_f, 4, 4), dtype=np.float32)
    rg_all = np.zeros((total_f, 4), dtype=np.float32)
    ob_all = np.zeros((total_f, 6, 5), dtype=np.float32)
    oc_all = np.zeros((total_f, 6, 3), dtype=np.float32)
    tn_all = np.zeros((total_f, 3), dtype=np.float32)

    idx = 0
    for ep in range(n_episodes):
        layout = sample_random_flat(base_seed * 10000 + ep)
        # Mix starts: 20% near a roaming pet (teaches dynamic pet velocity!), 25% clean floor, 55% anywhere
        u_start = rng.random()
        if u_start < 0.20 and layout.pets:
            pet = layout.pets[int(rng.integers(0, len(layout.pets)))]
            placed_near = False
            for _ in range(40):
                ang = float(rng.uniform(-math.pi, math.pi))
                dist = float(rng.uniform(0.32, 0.72))
                px, py = pet.x + math.cos(ang) * dist, pet.y + math.sin(ang) * dist
                if not hits_solid_flat(layout, px, py):
                    yaw_to_pet = math.atan2(pet.y - py, pet.x - px) + float(rng.normal(0.0, 0.35))
                    p = FlatPose(px, py, (yaw_to_pet + math.pi) % (2 * math.pi) - math.pi)
                    placed_near = True
                    break
            if not placed_near:
                p = random_valid_flat_pose(layout, rng, avoid_traps=False)
        else:
            p = random_valid_flat_pose(layout, rng, avoid_traps=(u_start > 0.75))
        poses[ep, 0] = p.as_array()
        init_out = step_flat_robot(layout, p, (0.0, 0.0), rng, advance_pets=False)
        proprios[ep, 0] = init_out.proprio
        hazards[ep, 0] = init_out.hazards
        db_all[idx], dr_all[idx], rg_all[idx], ob_all[idx], oc_all[idx], tn_all[idx] = pack_flat_scene(layout)
        idx += 1

        a_cur = np.array([rng.uniform(0.35, 1.0), rng.uniform(-0.8, 0.8)], dtype=np.float32)
        for t in range(ep_len):
            if rng.random() < 0.28:
                a_cur = np.array([rng.uniform(-0.65, 1.0), rng.uniform(-1.0, 1.0)], dtype=np.float32)
            else:
                a_cur = np.clip(a_cur + rng.normal(0.0, 0.30, size=2), -1.0, 1.0).astype(np.float32)
            out = step_flat_robot(layout, p, a_cur, rng, advance_pets=True)
            if out.proprio[5] > 0.5 or out.hazards[2] > 0.5 or out.hazards[4] > 0.5:
                if rng.random() < 0.55:
                    a_cur = np.array([rng.uniform(-0.9, -0.35), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0))], dtype=np.float32)
                    out = step_flat_robot(layout, p, a_cur, rng, advance_pets=False)
            actions[ep, t] = a_cur
            poses[ep, t + 1] = out.pose.as_array()
            proprios[ep, t + 1] = out.proprio
            hazards[ep, t + 1] = out.hazards
            db_all[idx], dr_all[idx], rg_all[idx], ob_all[idx], oc_all[idx], tn_all[idx] = pack_flat_scene(layout)
            idx += 1
            p = out.pose

    renderer = FlatRenderer(width=img_size, height=img_size)
    flat_poses = poses.reshape(-1, 3)
    chunks = []
    bs = 256
    for i in range(0, total_f, bs):
        j = min(i + bs, total_f)
        chunks.append(
            renderer.render_batch_packed(
                flat_poses[i:j], db_all[i:j], dr_all[i:j], rg_all[i:j], ob_all[i:j], oc_all[i:j], tn_all[i:j]
            )
        )
    frames = np.concatenate(chunks, axis=0).reshape(n_episodes, ep_len + 1, img_size, img_size, 3)
    return {"frames": frames, "actions": actions, "proprio": proprios, "hazards": hazards, "poses": poses}
