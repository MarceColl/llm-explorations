from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IMG_SIZE = 32
BALL_RADIUS = 0.085
DT = 1.0
MAX_ACCEL = 0.032
MAX_SPEED = 0.14
DRAG = 0.96
RESTITUTION = 0.85

# Precomputed pixel center grid in [0, 1] x [0, 1]
_LIN = (np.arange(IMG_SIZE, dtype=np.float32) + 0.5) / IMG_SIZE
_GX, _GY = np.meshgrid(_LIN, _LIN)  # [32, 32]


@dataclass(frozen=True, slots=True)
class BallState:
    x: float
    y: float
    vx: float
    vy: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float32)


def step_physics(s: BallState, action: tuple[float, float]) -> BallState:
    """One deterministic 2D physics step: thrust + drag + elastic wall bounces."""
    ax = float(np.clip(action[0], -1.0, 1.0)) * MAX_ACCEL
    ay = float(np.clip(action[1], -1.0, 1.0)) * MAX_ACCEL

    vx = float(np.clip((s.vx + ax * DT) * DRAG, -MAX_SPEED, MAX_SPEED))
    vy = float(np.clip((s.vy + ay * DT) * DRAG, -MAX_SPEED, MAX_SPEED))
    x = s.x + vx * DT
    y = s.y + vy * DT

    lo, hi = BALL_RADIUS, 1.0 - BALL_RADIUS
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

    return BallState(x=float(np.clip(x, lo, hi)), y=float(np.clip(y, lo, hi)), vx=vx, vy=vy)


def render_frame(x: float, y: float) -> np.ndarray:
    """Render a crisp anti-aliased 32x32 grayscale frame of a ball at (x, y) in [0, 1]^2."""
    dist = np.sqrt((_GX - x) ** 2 + (_GY - y) ** 2)
    # Soft anti-aliased disk
    img = np.clip((BALL_RADIUS + 0.025 - dist) / 0.04, 0.0, 1.0)
    return img.astype(np.float32)


def render_obs(prev: BallState, curr: BallState) -> np.ndarray:
    """2-frame observation [32, 32, 2] (prev_frame, curr_frame) so velocity is observable from pixels."""
    return np.stack([render_frame(prev.x, prev.y), render_frame(curr.x, curr.y)], axis=-1)


def render_goal_obs(gx: float, gy: float) -> np.ndarray:
    """Static goal observation [32, 32, 2] (ball resting at goal -> zero velocity)."""
    f = render_frame(gx, gy)
    return np.stack([f, f], axis=-1)


def sample_episodes(
    n_episodes: int,
    horizon: int,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate training/eval episodes purely from physics simulation.
    Returns:
      obs:     [N, horizon + 1, 32, 32, 2] raw pixel pairs (t = 0..horizon)
      actions: [N, horizon, 2]             applied thrust actions a_t in [-1, 1]^2
      states:  [N, horizon + 1, 4]         ground-truth (x, y, vx, vy) — NEVER seen by JEPA training!
    """
    rng = np.random.default_rng(seed)
    lo, hi = BALL_RADIUS + 0.02, 1.0 - BALL_RADIUS - 0.02

    obs = np.zeros((n_episodes, horizon + 1, IMG_SIZE, IMG_SIZE, 2), dtype=np.float32)
    actions = np.zeros((n_episodes, horizon, 2), dtype=np.float32)
    states = np.zeros((n_episodes, horizon + 1, 4), dtype=np.float32)

    for ep in range(n_episodes):
        # Random initial state with realistic velocity
        s_prev = BallState(
            x=float(rng.uniform(lo, hi)),
            y=float(rng.uniform(lo, hi)),
            vx=float(rng.uniform(-0.09, 0.09)),
            vy=float(rng.uniform(-0.09, 0.09)),
        )
        # Step once with zero action to create an authentic (prev, curr) pair at t=0
        s_curr = step_physics(s_prev, (0.0, 0.0))
        obs[ep, 0] = render_obs(s_prev, s_curr)
        states[ep, 0] = s_curr.as_array()

        # Smooth correlated actions (mix of free coasting + smooth thrust curves so both inertia & control are learned)
        mode = ep % 3
        a = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        for t in range(horizon):
            if mode == 0:
                # Free coasting / pure bouncing
                a_t = np.zeros(2, dtype=np.float32)
            elif mode == 1:
                # Smooth random walk thrust
                a = np.clip(0.65 * a + 0.55 * rng.uniform(-1.0, 1.0, size=(2,)), -1.0, 1.0).astype(np.float32)
                a_t = a
            else:
                # Piecewise constant / sudden impulses
                if t % 3 == 0:
                    a = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                a_t = a
            actions[ep, t] = a_t
            s_next = step_physics(s_curr, (float(a_t[0]), float(a_t[1])))
            obs[ep, t + 1] = render_obs(s_curr, s_next)
            states[ep, t + 1] = s_next.as_array()
            s_curr = s_next

    return obs, actions, states
