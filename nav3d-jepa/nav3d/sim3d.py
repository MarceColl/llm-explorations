from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

# 3D Room bounds: x, y in [-1, 1], z in [0, 1.35]
ROOM_HALF = 1.0
CEIL_Z = 1.35
AGENT_RADIUS = 0.11
Z_MIN = 0.18
Z_MAX = 1.12

# Central 3D monolith obstacle: solid block you can fly around (x/y) OR climb over (z > 0.72)!
PILLAR_MIN = (-0.18, -0.32, 0.0)
PILLAR_MAX = (0.18, 0.32, 0.68)

# 4 Shaded 3D Landmark Spheres: (cx, cy, cz, radius, (r, g, b))
LANDMARKS: tuple[tuple[float, float, float, float, tuple[float, float, float]], ...] = (
    (0.68, 0.68, 0.42, 0.15, (0.95, 0.24, 0.28)),   # NE: Coral Red
    (-0.68, 0.68, 0.42, 0.15, (0.98, 0.82, 0.22)),  # NW: Gold Yellow
    (0.68, -0.68, 0.42, 0.15, (0.86, 0.32, 0.94)),  # SE: Magenta
    (-0.68, -0.68, 0.42, 0.15, (0.20, 0.86, 0.95)), # SW: Cyan
)

# Egocentric action step scales: action = [fwd, turn_yaw, climb_z] in [-1, 1]^3
STEP_FWD = 0.15
STEP_YAW = 0.42   # ~24 deg max turn per step
STEP_Z = 0.11


@dataclass(frozen=True, slots=True)
class Pose3D:
    x: float
    y: float
    z: float
    yaw: float  # radians; 0 = facing +x (East), pi/2 = facing +y (North)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z, self.yaw], dtype=np.float32)

    def as_dict(self) -> dict[str, float]:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "z": round(self.z, 4),
            "yaw": round(self.yaw, 4),
        }


def _collides(x: float, y: float, z: float, r: float = AGENT_RADIUS) -> bool:
    if abs(x) > ROOM_HALF - r or abs(y) > ROOM_HALF - r or z < Z_MIN or z > Z_MAX:
        return True
    # Central 3D monolith collision (with radius padding)
    if (
        PILLAR_MIN[0] - r < x < PILLAR_MAX[0] + r
        and PILLAR_MIN[1] - r < y < PILLAR_MAX[1] + r
        and z < PILLAR_MAX[2] + r * 0.75
    ):
        return True
    # Landmark spheres collision
    for cx, cy, cz, sr, _ in LANDMARKS:
        dx, dy, dz = x - cx, y - cy, z - cz
        if dx * dx + dy * dy + dz * dz < (sr + r * 0.85) ** 2:
            return True
    return False


def step_pose(pose: Pose3D, action: tuple[float, float, float] | np.ndarray) -> Pose3D:
    """Apply egocentric 3D action (fwd, turn_yaw, climb_z) in [-1, 1]^3 with smooth axis-separated collision."""
    a_fwd = float(np.clip(action[0], -1.0, 1.0))
    a_yaw = float(np.clip(action[1], -1.0, 1.0))
    a_z = float(np.clip(action[2], -1.0, 1.0))

    new_yaw = (pose.yaw + a_yaw * STEP_YAW + math.pi) % (2.0 * math.pi) - math.pi
    dx = math.cos(new_yaw) * a_fwd * STEP_FWD
    dy = math.sin(new_yaw) * a_fwd * STEP_FWD
    dz = a_z * STEP_Z

    nx, ny, nz = pose.x, pose.y, pose.z
    # Try full move first, then slide per axis so camera glides cleanly along walls/monolith
    if not _collides(nx + dx, ny + dy, nz + dz):
        return Pose3D(nx + dx, ny + dy, nz + dz, new_yaw)
    if not _collides(nx + dx, ny, nz):
        nx += dx
    if not _collides(nx, ny + dy, nz):
        ny += dy
    if not _collides(nx, ny, nz + dz):
        nz += dz
    return Pose3D(nx, ny, nz, new_yaw)


def random_valid_pose(rng: np.random.Generator) -> Pose3D:
    for _ in range(200):
        x = float(rng.uniform(-0.85, 0.85))
        y = float(rng.uniform(-0.85, 0.85))
        z = float(rng.uniform(0.24, 1.02))
        if not _collides(x, y, z):
            yaw = float(rng.uniform(-math.pi, math.pi))
            return Pose3D(x, y, z, yaw)
    return Pose3D(-0.65, 0.0, 0.42, 0.0)


def _ray_aabb_mlx(
    ro: mx.array,
    rd: mx.array,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> tuple[mx.array, mx.array]:
    """Vectorized slab ray-AABB intersection in MLX.
    ro: [B, 1, 1, 3], rd: [B, H, W, 3]
    Returns (t_hit [B, H, W], normal [B, H, W, 3]); misses have t_hit = 1e6.
    """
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

    # Face normal: whichever axis achieved t_enter
    eps = 1e-4
    nx = mx.where(tmin_v[..., 0] >= t_enter - eps, mx.where(rd[..., 0] > 0, -1.0, 1.0), 0.0)
    ny = mx.where((tmin_v[..., 1] >= t_enter - eps) & (nx == 0.0), mx.where(rd[..., 1] > 0, -1.0, 1.0), 0.0)
    nz = mx.where((nx == 0.0) & (ny == 0.0), mx.where(rd[..., 2] > 0, -1.0, 1.0), 0.0)
    normal = mx.stack([nx, ny, nz], axis=-1)
    return t_hit, normal


class Renderer3D:
    """Blazing-fast vectorized MLX Metal 3D perspective raytracer.
    Renders batches of [B, H, W, 3] float32 RGB camera images directly on Apple Silicon GPU!
    """

    def __init__(self, width: int = 32, height: int = 32, fov_deg: float = 78.0) -> None:
        self.width = width
        self.height = height
        half_tan = math.tan(math.radians(fov_deg) * 0.5)
        aspect = width / max(height, 1)
        u = np.linspace(-half_tan * aspect, half_tan * aspect, width, dtype=np.float32)
        v = np.linspace(half_tan, -half_tan, height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)  # [H, W]
        self._uu = mx.array(uu)[None, :, :]  # [1, H, W]
        self._vv = mx.array(vv)[None, :, :]  # [1, H, W]
        self._light_dir = mx.array([0.45, 0.35, 0.82], dtype=mx.float32)
        self._light_dir = self._light_dir / mx.sqrt(mx.sum(self._light_dir * self._light_dir))
        self._render_compiled = mx.compile(self._render_impl)

    def _render_impl(self, poses: mx.array) -> mx.array:
        """poses: [B, 4] float32 (x, y, z, yaw) -> [B, H, W, 3] float32 RGB in [0, 1]."""
        bsz = poses.shape[0]
        ro = poses[:, :3][:, None, None, :]  # [B, 1, 1, 3]
        yaw = poses[:, 3][:, None, None]     # [B, 1, 1]
        cy = mx.cos(yaw)
        sy = mx.sin(yaw)

        # Right-handed camera basis: forward=(cos y, sin y, 0), right=(sin y, -cos y, 0), up=(0, 0, 1)
        u = self._uu
        v = self._vv
        rd_x = cy + u * sy
        rd_y = sy - u * cy
        rd_z = mx.broadcast_to(v, (bsz, self.height, self.width))
        rd = mx.stack([rd_x, rd_y, rd_z], axis=-1)
        rd = rd / mx.sqrt(mx.sum(rd * rd, axis=-1, keepdims=True) + 1e-8)

        big = mx.array(1e6, dtype=mx.float32)
        inv_rd = 1.0 / mx.where(mx.abs(rd) < 1e-6, mx.where(rd >= 0, 1e-6, -1e-6), rd)

        # 1. Room interior box (x in [-1, 1], y in [-1, 1], z in [0, CEIL_Z])
        tx_p = (ROOM_HALF - ro[..., 0]) * inv_rd[..., 0]
        tx_n = (-ROOM_HALF - ro[..., 0]) * inv_rd[..., 0]
        ty_p = (ROOM_HALF - ro[..., 1]) * inv_rd[..., 1]
        ty_n = (-ROOM_HALF - ro[..., 1]) * inv_rd[..., 1]
        tz_p = (CEIL_Z - ro[..., 2]) * inv_rd[..., 2]
        tz_n = (0.0 - ro[..., 2]) * inv_rd[..., 2]

        t_x = mx.where(rd[..., 0] > 0, tx_p, tx_n)
        t_y = mx.where(rd[..., 1] > 0, ty_p, ty_n)
        t_z = mx.where(rd[..., 2] > 0, tz_p, tz_n)
        t_x = mx.where(t_x > 1e-3, t_x, big)
        t_y = mx.where(t_y > 1e-3, t_y, big)
        t_z = mx.where(t_z > 1e-3, t_z, big)

        best_t = mx.minimum(mx.minimum(t_x, t_y), t_z)
        hp = ro + rd * best_t[..., None]

        # Distinct procedural textures for each of the 6 room surfaces so every orientation is unmistakable!
        is_x = (t_x <= t_y) & (t_x <= t_z)
        is_y = (~is_x) & (t_y <= t_z)
        is_z = (~is_x) & (~is_y)

        # Floor (z=0): crisp 3D checkerboard; Ceiling (z=CEIL_Z): dark slate grid
        chk = ((mx.floor((hp[..., 0] + 2.0) * 4.0) + mx.floor((hp[..., 1] + 2.0) * 4.0)) % 2.0) > 0.5
        floor_c = mx.where(
            chk[..., None],
            mx.array([0.34, 0.37, 0.42], dtype=mx.float32),
            mx.array([0.20, 0.23, 0.28], dtype=mx.float32),
        )
        ceil_grid = ((mx.abs(hp[..., 0] * 3.0 - mx.round(hp[..., 0] * 3.0)) < 0.06) | (mx.abs(hp[..., 1] * 3.0 - mx.round(hp[..., 1] * 3.0)) < 0.06))
        ceil_c = mx.where(
            ceil_grid[..., None],
            mx.array([0.19, 0.24, 0.34], dtype=mx.float32),
            mx.array([0.11, 0.14, 0.21], dtype=mx.float32),
        )
        z_c = mx.where((rd[..., 2] < 0)[..., None], floor_c, ceil_c)
        z_n = mx.stack([mx.zeros_like(best_t), mx.zeros_like(best_t), mx.where(rd[..., 2] < 0, 1.0, -1.0)], axis=-1)

        # Subtle 3D architectural panel grid + baseboard/crown trim on all 4 walls so distance, lateral
        # position, and elevation z are visually unambiguous from ANY camera distance (even close to walls).
        wall_panel_x = ((mx.floor((hp[..., 1] + 2.0) * 4.0) + mx.floor((hp[..., 2] + 2.0) * 4.0)) % 2.0) > 0.5
        wall_panel_y = ((mx.floor((hp[..., 0] + 2.0) * 4.0) + mx.floor((hp[..., 2] + 2.0) * 4.0)) % 2.0) > 0.5
        z_tint = 0.88 + 0.24 * (hp[..., 2] / CEIL_Z)
        mod_x = (mx.where(wall_panel_x, 1.10, 0.90) * z_tint)[..., None]
        mod_y = (mx.where(wall_panel_y, 1.10, 0.90) * z_tint)[..., None]

        # East (+x): Coral terracotta panels + bright vertical stripes; West (-x): Indigo + warm gold cross
        east_stripe = (mx.abs(hp[..., 1]) < 0.12) | (mx.abs(mx.abs(hp[..., 1]) - 0.55) < 0.055)
        east_c = mx.where(east_stripe[..., None], mx.array([0.96, 0.58, 0.44]), mx.array([0.72, 0.29, 0.25])) * mod_x
        west_stripe = (mx.abs(hp[..., 2] - 0.55) < 0.07) | (mx.abs(hp[..., 1]) < 0.10)
        west_c = mx.where(west_stripe[..., None], mx.array([0.94, 0.80, 0.36]), mx.array([0.23, 0.34, 0.68])) * mod_x
        x_c = mx.where((rd[..., 0] > 0)[..., None], east_c, west_c)
        x_n = mx.stack([mx.where(rd[..., 0] > 0, -1.0, 1.0), mx.zeros_like(best_t), mx.zeros_like(best_t)], axis=-1)

        # North (+y): Emerald green panels + white bands; South (-y): Warm amber panels + dark ribs
        north_band = (mx.abs(hp[..., 2] - 0.48) < 0.065) | (mx.abs(hp[..., 0]) < 0.11)
        north_c = mx.where(north_band[..., None], mx.array([0.84, 0.97, 0.89]), mx.array([0.18, 0.58, 0.44])) * mod_y
        south_rib = (mx.abs(hp[..., 2] - 0.62) < 0.06) | (((mx.floor((hp[..., 0] + 2.0) * 5.0)) % 2.0) < 0.5)
        south_c = mx.where(south_rib[..., None], mx.array([0.54, 0.35, 0.15]), mx.array([0.82, 0.58, 0.22])) * mod_y
        y_c = mx.where((rd[..., 1] > 0)[..., None], north_c, south_c)
        y_n = mx.stack([mx.zeros_like(best_t), mx.where(rd[..., 1] > 0, -1.0, 1.0), mx.zeros_like(best_t)], axis=-1)

        best_col = mx.where(is_x[..., None], x_c, mx.where(is_y[..., None], y_c, z_c))
        # Dark baseboard & bright crown trim on walls (single scalar multiplier = zero extra buffers!)
        wall_trim_mult = mx.where(
            (~is_z) & (hp[..., 2] < 0.12),
            0.35,
            mx.where((~is_z) & (hp[..., 2] > CEIL_Z - 0.12), 1.35, 1.0),
        )
        best_col = best_col * wall_trim_mult[..., None]
        best_n = mx.where(is_x[..., None], x_n, mx.where(is_y[..., None], y_n, z_n))

        # 2. Central 3D Monolith (slate pillar with glowing cyan trim + bright top cap)
        t_pil, n_pil = _ray_aabb_mlx(ro, rd, PILLAR_MIN, PILLAR_MAX)
        hit_pil = t_pil < best_t
        hp_pil = ro + rd * t_pil[..., None]
        is_trim = mx.abs(hp_pil[..., 2] - 0.42) < 0.055
        is_top = n_pil[..., 2] > 0.5
        pil_col = mx.where(
            is_top[..., None],
            mx.array([0.48, 0.62, 0.78], dtype=mx.float32),
            mx.where(
                is_trim[..., None],
                mx.array([0.22, 0.92, 0.96], dtype=mx.float32),
                mx.array([0.24, 0.27, 0.33], dtype=mx.float32),
            ),
        )
        best_t = mx.where(hit_pil, t_pil, best_t)
        best_col = mx.where(hit_pil[..., None], pil_col, best_col)
        best_n = mx.where(hit_pil[..., None], n_pil, best_n)

        # 3. 4 Shaded 3D Landmark Spheres
        for cx, cy, cz, sr, rgb in LANDMARKS:
            oc = ro - mx.array([cx, cy, cz], dtype=mx.float32)
            b_val = mx.sum(oc * rd, axis=-1)
            c_val = mx.sum(oc * oc, axis=-1) - (sr * sr)
            disc = b_val * b_val - c_val
            sqrt_d = mx.sqrt(mx.maximum(disc, 0.0))
            t_sp = -b_val - sqrt_d
            hit_sp = (disc > 0.0) & (t_sp > 1e-3) & (t_sp < best_t)
            hp_sp = ro + rd * t_sp[..., None]
            n_sp = (hp_sp - mx.array([cx, cy, cz], dtype=mx.float32)) / sr
            best_t = mx.where(hit_sp, t_sp, best_t)
            best_col = mx.where(hit_sp[..., None], mx.array(rgb, dtype=mx.float32), best_col)
            best_n = mx.where(hit_sp[..., None], n_sp, best_n)

        # 4. Lambertian 3D Lighting + Subtle Specular + Distance Fog
        ndotl = mx.maximum(mx.sum(best_n * self._light_dir, axis=-1), 0.0)
        shade = 0.54 + 0.56 * ndotl
        # Subtle specular highlight for crisp 3D depth cues
        half_v = self._light_dir - rd
        half_v = half_v / (mx.sqrt(mx.sum(half_v * half_v, axis=-1, keepdims=True)) + 1e-6)
        spec = mx.power(mx.maximum(mx.sum(best_n * half_v, axis=-1), 0.0), 16.0) * 0.20
        fog = mx.exp(-0.14 * mx.minimum(best_t, 5.0))
        fog_col = mx.array([0.09, 0.11, 0.17], dtype=mx.float32)

        lit = best_col * shade[..., None] + spec[..., None]
        rgb_out = lit * fog[..., None] + fog_col * (1.0 - fog[..., None])
        return mx.clip(rgb_out, 0.0, 1.0)

    def render_batch(self, poses_np: np.ndarray) -> np.ndarray:
        """Render [B, 4] float32 poses -> [B, H, W, 3] float32 RGB in [0, 1]."""
        out = self._render_compiled(mx.array(poses_np, dtype=mx.float32))
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)

    def render_one(self, pose: Pose3D) -> np.ndarray:
        """Render a single Pose3D -> [H, W, 3] float32 RGB in [0, 1]."""
        return self.render_batch(pose.as_array()[None, :])[0]


def generate_3d_dataset(
    n_episodes: int = 360,
    ep_len: int = 32,
    *,
    img_size: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D first-person navigation trajectories purely for JEPA training.
    Returns:
      frames:  [N, T+1, H, W, 3] float32 RGB camera images (ONLY thing JEPA sees!)
      actions: [N, T, 3]         float32 egocentric actions [fwd, turn_yaw, climb_z]
      poses:   [N, T+1, 4]       float32 ground-truth (x, y, z, yaw) (ONLY for frozen read-only pose probe!)
    """
    rng = np.random.default_rng(seed)
    poses_all = np.zeros((n_episodes, ep_len + 1, 4), dtype=np.float32)
    acts_all = np.zeros((n_episodes, ep_len, 3), dtype=np.float32)

    for ep in range(n_episodes):
        p = random_valid_pose(rng)
        poses_all[ep, 0] = p.as_array()
        # Smooth correlated exploration (mixture of smooth cruising + turns + vertical climbs)
        a_cur = np.array([rng.uniform(0.2, 0.9), rng.uniform(-0.7, 0.7), rng.uniform(-0.5, 0.5)], dtype=np.float32)
        for t in range(ep_len):
            if rng.random() < 0.30:
                a_cur = np.array(
                    [rng.uniform(-0.5, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-0.8, 0.8)],
                    dtype=np.float32,
                )
            else:
                a_cur = np.clip(a_cur + rng.normal(0.0, 0.25, size=3), -1.0, 1.0).astype(np.float32)
            nxt = step_pose(p, a_cur)
            # If blocked by wall/pillar, bounce heading so trajectories explore the whole 3D room
            if abs(nxt.x - p.x) + abs(nxt.y - p.y) < 0.02 and abs(a_cur[0]) > 0.3:
                a_cur[1] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0))
                a_cur[2] = float(rng.uniform(-0.8, 0.8))
                nxt = step_pose(p, a_cur)
            acts_all[ep, t] = a_cur
            poses_all[ep, t + 1] = nxt.as_array()
            p = nxt

    # Render ALL frames in batched Metal GPU passes!
    renderer = Renderer3D(width=img_size, height=img_size)
    flat_poses = poses_all.reshape(-1, 4)
    chunks = []
    for i in range(0, len(flat_poses), 512):
        chunks.append(renderer.render_batch(flat_poses[i : i + 512]))
    frames = np.concatenate(chunks, axis=0).reshape(n_episodes, ep_len + 1, img_size, img_size, 3)
    return frames, acts_all, poses_all


def _steer_toward(cur: Pose3D, tgt: Pose3D, rng: np.random.Generator, noise_std: float = 0.06) -> np.ndarray:
    """Geometric 3D waypoint follower (detours around or climbs over the central monolith)."""
    dx = tgt.x - cur.x
    dy = tgt.y - cur.y
    dist_xy = math.hypot(dx, dy)

    aim_x, aim_y, aim_z = tgt.x, tgt.y, tgt.z
    if dist_xy > 0.25 and cur.z < 0.78:
        blocked = False
        for frac in (0.25, 0.5, 0.75):
            if abs(cur.x + frac * dx) < 0.30 and abs(cur.y + frac * dy) < 0.44:
                blocked = True
                break
        if blocked:
            if cur.z > 0.52 or tgt.z > 0.65:
                aim_z = 0.88
            else:
                side = 1.0 if (cur.y + tgt.y) >= 0.0 else -1.0
                aim_x = 0.0
                aim_y = side * 0.62

    adx = aim_x - cur.x
    ady = aim_y - cur.y
    adist = math.hypot(adx, ady)

    if dist_xy > 0.14:
        desired_yaw = math.atan2(ady, adx)
        yaw_diff = (desired_yaw - cur.yaw + math.pi) % (2.0 * math.pi) - math.pi
        a_yaw = np.clip(yaw_diff / STEP_YAW, -1.0, 1.0)
        align = max(0.0, math.cos(yaw_diff))
        a_fwd = np.clip((adist / STEP_FWD) * (0.25 + 0.75 * align), 0.0, 1.0)
        if abs(yaw_diff) > 1.35:
            a_fwd = 0.08
    else:
        yaw_diff = (tgt.yaw - cur.yaw + math.pi) % (2.0 * math.pi) - math.pi
        a_yaw = np.clip(yaw_diff / STEP_YAW, -1.0, 1.0)
        a_fwd = np.clip((dx * math.cos(cur.yaw) + dy * math.sin(cur.yaw)) / STEP_FWD, -0.5, 0.5)

    a_z = np.clip((aim_z - cur.z) / STEP_Z, -1.0, 1.0)
    act = np.array([a_fwd, a_yaw, a_z], dtype=np.float32)
    if noise_std > 0:
        act = act + rng.normal(0.0, noise_std, size=3).astype(np.float32)
    return np.clip(act, -1.0, 1.0)


def generate_goal_3d_dataset(
    n_episodes: int = 2000,
    ep_len: int = 24,
    *,
    img_size: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate reward-free offline RGB+action trajectories moving coherently between 3D room poses.
    Records each episode's arrival step `arr_t` so INTACT goal-intent clips never cross waypoint switches.
    Zero coordinates ever enter JEPA!
    """
    rng = np.random.default_rng(seed)
    poses_all = np.zeros((n_episodes, ep_len + 1, 4), dtype=np.float32)
    acts_all = np.zeros((n_episodes, ep_len, 3), dtype=np.float32)
    arr_t = np.full((n_episodes,), ep_len, dtype=np.int32)

    for ep in range(n_episodes):
        p = random_valid_pose(rng)
        tgt = random_valid_pose(rng)
        for _ in range(12):
            if math.sqrt((p.x - tgt.x) ** 2 + (p.y - tgt.y) ** 2 + (p.z - tgt.z) ** 2) > 0.70:
                break
            tgt = random_valid_pose(rng)
        poses_all[ep, 0] = p.as_array()
        noise = 0.04 if (ep % 5 != 0) else 0.14
        reached = False
        for t in range(ep_len):
            d_xyz = math.sqrt((p.x - tgt.x) ** 2 + (p.y - tgt.y) ** 2 + (p.z - tgt.z) ** 2)
            ang = abs((p.yaw - tgt.yaw + math.pi) % (2.0 * math.pi) - math.pi)
            if not reached and d_xyz < 0.14 and ang < 0.25:
                arr_t[ep] = max(t, 6)
                reached = True
                tgt = random_valid_pose(rng)
            act = _steer_toward(p, tgt, rng, noise_std=noise)
            nxt = step_pose(p, act)
            if abs(nxt.x - p.x) + abs(nxt.y - p.y) + abs(nxt.z - p.z) < 0.012 and abs(act[0]) > 0.2:
                act = np.array([0.2, float(rng.choice([-1.0, 1.0])), float(rng.uniform(0.3, 1.0))], dtype=np.float32)
                nxt = step_pose(p, act)
            acts_all[ep, t] = act
            poses_all[ep, t + 1] = nxt.as_array()
            p = nxt

    renderer = Renderer3D(width=img_size, height=img_size)
    flat_poses = poses_all.reshape(-1, 4)
    chunks = [renderer.render_batch(flat_poses[i : i + 512]) for i in range(0, len(flat_poses), 512)]
    frames = np.concatenate(chunks, axis=0).reshape(n_episodes, ep_len + 1, img_size, img_size, 3)
    return frames, acts_all, poses_all, arr_t
