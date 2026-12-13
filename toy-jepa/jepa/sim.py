from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IMG_SIZE = 32
BALL_RADIUS = 0.08
DT = 1.0
MAX_ACCEL = 0.036
MAX_SPEED = 0.145
DRAG = 0.96
RESTITUTION = 0.85

# Solid vertical barrier in center-bottom leaving a doorway gap at the top (y < 0.30)
BARRIER = (0.46, 0.54, 0.30, 1.0)  # (x0, x1, y0, y1)

_LIN = (np.arange(IMG_SIZE, dtype=np.float32) + 0.5) / IMG_SIZE
_GX, _GY = np.meshgrid(_LIN, _LIN)  # [32, 32]
_BARRIER_IMG = (
    (_GX >= BARRIER[0]) & (_GX <= BARRIER[1]) & (_GY >= BARRIER[2]) & (_GY <= BARRIER[3])
).astype(np.float32) * 0.28


@dataclass(frozen=True, slots=True)
class BallState:
    x: float
    y: float
    vx: float
    vy: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float32)


def is_valid_pos(x: float, y: float, margin: float = 0.0) -> bool:
    """True if a ball centered at (x, y) does not overlap outer walls or the central barrier."""
    r = BALL_RADIUS + margin
    if x < r or x > 1.0 - r or y < r or y > 1.0 - r:
        return False
    bx0, bx1, by0, by1 = BARRIER
    cx = min(max(x, bx0), bx1)
    cy = min(max(y, by0), by1)
    return ((x - cx) ** 2 + (y - cy) ** 2) >= r * r


def _resolve_barrier(x: float, y: float, vx: float, vy: float) -> tuple[float, float, float, float]:
    bx0, bx1, by0, by1 = BARRIER
    cx = float(np.clip(x, bx0, bx1))
    cy = float(np.clip(y, by0, by1))
    dx = x - cx
    dy = y - cy
    dist_sq = dx * dx + dy * dy
    if dist_sq >= BALL_RADIUS * BALL_RADIUS:
        return x, y, vx, vy

    if dist_sq > 1e-10:
        dist = dist_sq ** 0.5
        nx, ny = dx / dist, dy / dist
        pen = BALL_RADIUS - dist
    else:
        # Center fell inside barrier: push out toward nearest face
        d_left = abs(x - bx0)
        d_right = abs(bx1 - x)
        d_top = abs(y - by0)
        m = min(d_left, d_right, d_top)
        if m == d_top:
            nx, ny, pen = 0.0, -1.0, d_top + BALL_RADIUS
        elif m == d_left:
            nx, ny, pen = -1.0, 0.0, d_left + BALL_RADIUS
        else:
            nx, ny, pen = 1.0, 0.0, d_right + BALL_RADIUS

    x += nx * pen
    y += ny * pen
    vn = vx * nx + vy * ny
    if vn < 0.0:
        vx -= (1.0 + RESTITUTION) * vn * nx
        vy -= (1.0 + RESTITUTION) * vn * ny
    return x, y, vx, vy


def step_physics(s: BallState, action: tuple[float, float]) -> BallState:
    """One deterministic 2D physics step: thrust + drag + outer walls + central barrier (2 substeps for tunneling safety)."""
    ax = float(np.clip(action[0], -1.0, 1.0)) * MAX_ACCEL
    ay = float(np.clip(action[1], -1.0, 1.0)) * MAX_ACCEL

    vx = float(np.clip((s.vx + ax * DT) * DRAG, -MAX_SPEED, MAX_SPEED))
    vy = float(np.clip((s.vy + ay * DT) * DRAG, -MAX_SPEED, MAX_SPEED))
    x, y = s.x, s.y

    # 2 substeps so a fast ball can never tunnel through the 0.08-wide barrier
    lo, hi = BALL_RADIUS, 1.0 - BALL_RADIUS
    for _ in range(2):
        x += vx * (DT * 0.5)
        y += vy * (DT * 0.5)
        if x < lo:
            x = lo + (lo - x)
            vx = abs(vx) * RESTITUTION
        elif x > hi:
            x = hi - (x - hi)
            vx = -abs(vx) * RESTITUTION
        if y < lo:
            y = lo + (lo - y)
            vy = abs(vy) * RESTITUTION
        elif y > hi:
            y = hi - (y - hi)
            vy = -abs(vy) * RESTITUTION
        x, y, vx, vy = _resolve_barrier(x, y, vx, vy)

    return BallState(x=float(np.clip(x, lo, hi)), y=float(np.clip(y, lo, hi)), vx=vx, vy=vy)


def render_frame(x: float, y: float) -> np.ndarray:
    """Render a 32x32 grayscale frame of the ball + faint static barrier."""
    dist = np.sqrt((_GX - x) ** 2 + (_GY - y) ** 2)
    ball = np.clip((BALL_RADIUS + 0.022 - dist) / 0.038, 0.0, 1.0)
    return np.maximum(ball, _BARRIER_IMG).astype(np.float32)


def render_obs(prev: BallState, curr: BallState) -> np.ndarray:
    return np.stack([render_frame(prev.x, prev.y), render_frame(curr.x, curr.y)], axis=-1)


def render_goal_obs(gx: float, gy: float) -> np.ndarray:
    f = render_frame(gx, gy)
    return np.stack([f, f], axis=-1)


def sample_episodes(
    n_episodes: int,
    horizon: int,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lo, hi = BALL_RADIUS + 0.015, 1.0 - BALL_RADIUS - 0.015

    obs = np.zeros((n_episodes, horizon + 1, IMG_SIZE, IMG_SIZE, 2), dtype=np.float32)
    actions = np.zeros((n_episodes, horizon, 2), dtype=np.float32)
    states = np.zeros((n_episodes, horizon + 1, 4), dtype=np.float32)

    for ep in range(n_episodes):
        while True:
            x0 = float(rng.uniform(lo, hi))
            y0 = float(rng.uniform(lo, hi))
            if is_valid_pos(x0, y0, margin=0.01):
                break
        s_prev = BallState(
            x=x0,
            y=y0,
            vx=float(rng.uniform(-0.10, 0.10)),
            vy=float(rng.uniform(-0.10, 0.10)),
        )
        s_curr = step_physics(s_prev, (0.0, 0.0))
        obs[ep, 0] = render_obs(s_prev, s_curr)
        states[ep, 0] = s_curr.as_array()

        mode = ep % 3
        a = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        for t in range(horizon):
            if mode == 0:
                a_t = np.zeros(2, dtype=np.float32)
            elif mode == 1:
                a = np.clip(0.70 * a + 0.50 * rng.uniform(-1.0, 1.0, size=(2,)), -1.0, 1.0).astype(np.float32)
                a_t = a
            else:
                if t % 3 == 0:
                    a = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                a_t = a
            actions[ep, t] = a_t
            s_next = step_physics(s_curr, (float(a_t[0]), float(a_t[1])))
            obs[ep, t + 1] = render_obs(s_curr, s_next)
            states[ep, t + 1] = s_next.as_array()
            s_curr = s_next

    return obs, actions, states
