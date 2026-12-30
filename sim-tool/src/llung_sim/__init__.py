from pathlib import Path
from dataclasses import dataclass
from collections import deque
from typing import Literal, Callable
import numpy as np
import torch
import genesis as gs


# Distinct high-contrast RGB colors for floor tiles and landmark walls
TILE_COLORS: dict[str, tuple[float, float, float]] = {
    ".": (0.22, 0.24, 0.28),  # Neutral slate floor
    "A": (0.90, 0.25, 0.25),  # Red
    "B": (0.20, 0.78, 0.35),  # Green
    "C": (0.25, 0.45, 0.92),  # Blue
    "D": (0.95, 0.80, 0.20),  # Yellow
}

WALL_PALETTE: list[tuple[float, float, float]] = [
    (0.65, 0.65, 0.70),  # Light stone
    (0.45, 0.35, 0.55),  # Muted purple landmark wall
    (0.30, 0.50, 0.52),  # Teal landmark wall
]


@dataclass
class SimObs:
    rgb: torch.Tensor       # (3, H, W) float32 in [0, 1] egocentric camera view
    proprio: torch.Tensor   # (4,) [v_cmd, omega_cmd, sin(yaw), cos(yaw)]
    target_idx: int         # Current index in the target sequence (0 .. len(seq)-1)


class TorusSequenceMaze:
    """
    Continuous-control 3D toroidal maze rendered in Genesis.

    The agent navigates a periodic WxW grid containing colored goal tiles
    (e.g., A, B, C, D) and colored obstacle walls, collecting tiles in a
    target sequence such as ("A", "B", "C", "D") or ("A", "B", "C", "B").
    """

    def __init__(
        self,
        grid_size: int = 8,
        tile_size: float = 1.0,
        wall_prob: float = 0.18,
        sequence: tuple[str, ...] = ("A", "B", "C", "B"),
        wrong_tile_mode: Literal["ignore", "penalize", "reset"] = "penalize",
        step_reward: float = 1.0,
        completion_bonus: float = 5.0,
        wrong_penalty: float = -0.5,
        agent_radius: float = 0.22,
        img_size: tuple[int, int] = (64, 64),
        seed: int = 0,
        randomize_colors: bool = False,
        wall_height: float = 0.6,
    ):
        self.grid_size = grid_size
        self.tile_size = tile_size
        self.span = grid_size * tile_size
        self.wall_prob = wall_prob
        self.sequence = tuple(sequence)
        self.wrong_tile_mode = wrong_tile_mode
        self.step_reward = step_reward
        self.completion_bonus = completion_bonus
        self.wrong_penalty = wrong_penalty
        self.agent_radius = agent_radius
        self.img_size = img_size
        self.randomize_colors = randomize_colors
        self.wall_height = wall_height
        self.rng = np.random.default_rng(seed)

        # Grid state: `tiles` holds ".", "A", "B", "C", "D"; `walls` is boolean
        self.tiles = np.full((grid_size, grid_size), ".", dtype="<U1")
        self.walls = np.zeros((grid_size, grid_size), dtype=bool)
        self.tile_colors: dict[str, tuple[float, float, float]] = dict(TILE_COLORS)
        self.wall_colors = np.tile(np.array(WALL_PALETTE[0], dtype=np.float64), (grid_size, grid_size, 1))
        self._last_tile_coord: tuple[int, int] | None = None

        if not getattr(gs, "_initialized", False):
            gs.init(backend=gs.cpu, logging_level="warning")

        self._build_scene(wall_prob)

    def _build_scene(self, wall_prob: float) -> None:
        """Samples a fresh layout and (re)builds the Genesis scene around it."""
        self._sample_layout(wall_prob)
        self.scene = gs.Scene(
            show_viewer=False,
            renderer=gs.renderers.Rasterizer(),
        )
        self._build_torus_world()
        self.cam = self.scene.add_camera(
            res=self.img_size,
            fov=80,
            GUI=False,
        )
        self.scene.build()

    def _resample_layout(self) -> None:
        """Destroys the current scene and rebuilds it with a newly sampled layout."""
        self.scene.destroy()
        self._build_scene(self.wall_prob)

    def _sample_layout(self, wall_prob: float) -> None:
        """
        Samples a connected WxW layout with unique goal tiles {A, B, C, D}
        and (optionally) a randomized color assignment per episode.
        """
        G = self.grid_size
        unique_goals = sorted(set(self.sequence))
        n_goals = len(unique_goals)
        min_open = n_goals + 4

        # 1. Sample walls while leaving enough open cells for all goal tiles
        for _ in range(200):
            walls = self.rng.random((G, G)) < wall_prob
            open_cells = ~walls
            if open_cells.sum() < min_open:
                continue

            # 2. Flood-fill over open cells on the torus; reject disconnected layouts
            seen = np.zeros((G, G), dtype=bool)
            start = tuple(int(v) for v in np.argwhere(open_cells)[0])
            stack = [start]
            seen[start] = True
            while stack:
                cx, cy = stack.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = (cx + dx) % G, (cy + dy) % G
                    if open_cells[nx, ny] and not seen[nx, ny]:
                        seen[nx, ny] = True
                        stack.append((nx, ny))
            if seen.sum() == open_cells.sum():
                break
        else:
            walls = np.zeros((G, G), dtype=bool)

        self.walls = walls
        self.tiles = np.full((G, G), ".", dtype="<U1")

        # 3. Scatter the unique goal tiles on distinct open cells
        open_idx = np.argwhere(~walls)
        choice = self.rng.choice(len(open_idx), size=n_goals, replace=False)
        for symbol, cell in zip(unique_goals, open_idx[choice]):
            self.tiles[int(cell[0]), int(cell[1])] = symbol

        # 4. Per-episode color variation: permute goal colors, randomize wall palette
        if self.randomize_colors:
            symbols = ("A", "B", "C", "D")
            base = [TILE_COLORS[s] for s in symbols]
            perm = self.rng.permutation(len(base))
            self.tile_colors = {
                s: tuple(float(c) for c in base[perm[i]]) for i, s in enumerate(symbols)
            }
            self.tile_colors["."] = TILE_COLORS["."]
            palette = np.array(WALL_PALETTE, dtype=np.float64)
            self.wall_colors = palette[self.rng.integers(0, len(palette), size=(G, G))]
        else:
            self.tile_colors = dict(TILE_COLORS)
            self.wall_colors = np.tile(np.array(WALL_PALETTE[0], dtype=np.float64), (G, G, 1))

    def _build_torus_world(self) -> None:
        """
        Instantiates the sampled layout as a 3x3 periodic replica so the
        egocentric camera sees seamlessly across torus wrap-around boundaries.
        """
        G = self.grid_size
        ts = self.tile_size
        rigid = gs.materials.Rigid()

        # Neutral floor slab covering the whole 3x3 replica area
        self.scene.add_entity(
            gs.morphs.Box(
                size=(3.0 * self.span + 2.0, 3.0 * self.span + 2.0, 0.2),
                pos=(self.span, self.span, -0.1),
                fixed=True,
                collision=False,
            ),
            material=rigid,
            surface=gs.surfaces.Default(color=self.tile_colors["."]),
        )

        for gx in range(G):
            for gy in range(G):
                symbol = self.tiles[gx, gy]
                wall = self.walls[gx, gy]
                if symbol == "." and not wall:
                    continue
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        px = (gx + 0.5) * ts + ox * self.span
                        py = (gy + 0.5) * ts + oy * self.span
                        if wall:
                            self.scene.add_entity(
                                gs.morphs.Box(
                                    size=(ts, ts, self.wall_height),
                                    pos=(px, py, self.wall_height / 2.0),
                                    fixed=True,
                                    collision=False,
                                ),
                                material=rigid,
                                surface=gs.surfaces.Default(color=tuple(self.wall_colors[gx, gy])),
                            )
                        else:
                            self.scene.add_entity(
                                gs.morphs.Box(
                                    size=(ts * 0.96, ts * 0.96, 0.02),
                                    pos=(px, py, 0.011),
                                    fixed=True,
                                    collision=False,
                                ),
                                material=rigid,
                                surface=gs.surfaces.Default(color=self.tile_colors[symbol]),
                            )

    def _pos_to_grid(self, pos: np.ndarray) -> tuple[int, int]:
        gx = int(np.floor((pos[0] % self.span) / self.tile_size)) % self.grid_size
        gy = int(np.floor((pos[1] % self.span) / self.tile_size)) % self.grid_size
        return gx, gy

    def _collides(self, pos: np.ndarray) -> bool:
        """Checks circle-vs-grid-cell collision on the torus."""
        r = self.agent_radius
        for dx in (-r, 0.0, r):
            for dy in (-r, 0.0, r):
                gx, gy = self._pos_to_grid(pos + np.array([dx, dy]))
                if self.walls[gx, gy]:
                    return True
        return False

    def _check_tile_event(self) -> tuple[float, bool, str]:
        """
        Evaluates whether the agent entered a goal tile and applies sequence logic.

        Returns:
            (reward, done, event_tag)
        """
        gx, gy = self._pos_to_grid(self.pos)
        current_cell = (gx, gy)

        # Debounce: only trigger when entering a new grid cell
        if current_cell == self._last_tile_coord:
            return 0.0, False, "none"
        self._last_tile_coord = current_cell

        symbol = self.tiles[gx, gy]
        if symbol == ".":
            return 0.0, False, "floor"

        expected = self.sequence[self.seq_step]

        # Case 1: Correct next tile in sequence (works for both ABCD and ABCB)
        if symbol == expected:
            self.seq_step += 1
            if self.seq_step >= len(self.sequence):
                # Completed full sequence; wrap seq_step for continuous episodes
                self.seq_step = 0
                return self.step_reward + self.completion_bonus, True, f"complete:{symbol}"
            return self.step_reward, False, f"hit:{symbol}"

        # Case 2: Wrong goal tile stepped on out of order
        if self.wrong_tile_mode == "ignore":
            return 0.0, False, f"ignored:{symbol}"

        if self.wrong_tile_mode == "penalize":
            # Keep progress, penalize mistake (useful early in training)
            return self.wrong_penalty, False, f"wrong_penalize:{symbol}"

        if self.wrong_tile_mode == "reset":
            # Strict finite-state rule: wrong tile resets sequence progress to 0
            # (unless the wrong tile itself is sequence[0], which starts a fresh attempt)
            self.seq_step = 1 if symbol == self.sequence[0] else 0
            return self.wrong_penalty, False, f"wrong_reset:{symbol}"

        return 0.0, False, "unknown"

    def reset(self, seed: int | None = None) -> SimObs:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Spawn on a random non-wall, non-goal floor cell
        while True:
            pos = self.rng.uniform(0.0, self.span, size=2)
            gx, gy = self._pos_to_grid(pos)
            if not self._collides(pos) and self.tiles[gx, gy] == ".":
                self.pos = pos
                break

        self.yaw = float(self.rng.uniform(-np.pi, np.pi))
        self.seq_step = 0
        self._last_tile_coord = self._pos_to_grid(self.pos)
        self._last_action = np.zeros(2, dtype=np.float32)
        return self._get_obs()

    def step(
        self,
        action: np.ndarray | torch.Tensor,
        dt: float = 0.1,
    ) -> tuple[SimObs, float, bool, dict]:
        """
        Advances agent kinematics by `dt` seconds.
        action: [linear_velocity, angular_velocity]
        """
        act = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        v = float(np.clip(act[0], -1.5, 1.5))
        omega = float(np.clip(act[1], -3.0, 3.0))
        self._last_action = np.array([v, omega], dtype=np.float32)

        self.yaw = float((self.yaw + omega * dt + np.pi) % (2.0 * np.pi) - np.pi)
        delta = np.array([np.cos(self.yaw), np.sin(self.yaw)]) * v * dt

        # Axis-separated sliding collision so the agent glides smoothly along walls
        cand_x = np.array([(self.pos[0] + delta[0]) % self.span, self.pos[1]])
        if not self._collides(cand_x):
            self.pos[0] = cand_x[0]
        cand_y = np.array([self.pos[0], (self.pos[1] + delta[1]) % self.span])
        if not self._collides(cand_y):
            self.pos[1] = cand_y[1]
        reward, done, event = self._check_tile_event()
        info = {
        "seq_step": self.seq_step,
        "expected": self.sequence[self.seq_step],
        "event": event,
        "pos": self.pos.copy(),
        "yaw": self.yaw,
        }
        return self._get_obs(), reward, done, info
    def _get_obs(self) -> SimObs:
        # Place camera in the center replica [span, 2*span)
        cx = float(self.pos[0] + self.span)
        cy = float(self.pos[1] + self.span)
        eye_z = 0.45
        look_x = cx + np.cos(self.yaw)
        look_y = cy + np.sin(self.yaw)
        self.cam.set_pose(
        pos=(cx, cy, eye_z),
        lookat=(look_x, look_y, eye_z - 0.12),
        )
        self.scene.step()
        rgb_np, _, _, _ = self.cam.render(rgb=True)
        rgb = torch.from_numpy(np.ascontiguousarray(rgb_np)).permute(2, 0, 1).float()
        if float(rgb.max()) > 1.0:
            rgb = rgb / 255.0
        proprio = torch.tensor(
        [self._last_action[0], self._last_action[1], np.sin(self.yaw), np.cos(self.yaw)],
        dtype=torch.float32,
        )
        return SimObs(rgb=rgb, proprio=proprio, target_idx=self.seq_step)

    def collect_dataset(
        self,
        save_path: str | Path,
        num_episodes: int = 64,
        steps_per_episode: int = 200,
        policy_fn: Callable[[SimObs, "TorusSequenceMaze"], np.ndarray | torch.Tensor] | None = None,
        dt_range: tuple[float, float] = (0.05, 0.20),
        reset_maze_every: int = 1,
        base_seed: int = 0,
    ) -> Path:
        """
        Rolls out trajectories with variable time steps `dt` and saves packed
        tensors to `save_path` (.pt) for offline Neural SDE / RNN training.

        Saved tensor shapes:
          - rgb:        (E, T + 1, 3, H, W) uint8   [0..255] (4x smaller than float32)
          - proprio:    (E, T + 1, 4)       float32 [v_cmd, omega_cmd, sin(yaw), cos(yaw)]
          - target_idx: (E, T + 1)          int64   oracle sequence index
          - pos:        (E, T + 1, 2)       float32 ground-truth torus (x, y) for probing
          - action:     (E, T, 2)           float32 [v_cmd, omega_cmd]
          - reward:     (E, T)              float32
          - done:       (E, T)              bool
          - dt:         (E, T)              float32 integration step size in seconds
        """
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        E, T = num_episodes, steps_per_episode
        H, W = self.img_size

        rgb_buf = torch.empty((E, T + 1, 3, H, W), dtype=torch.uint8)
        proprio_buf = torch.empty((E, T + 1, 4), dtype=torch.float32)
        target_buf = torch.empty((E, T + 1), dtype=torch.int64)
        pos_buf = torch.empty((E, T + 1, 2), dtype=torch.float32)

        action_buf = torch.empty((E, T, 2), dtype=torch.float32)
        reward_buf = torch.empty((E, T), dtype=torch.float32)
        done_buf = torch.empty((E, T), dtype=torch.bool)
        dt_buf = torch.empty((E, T), dtype=torch.float32)

        color_history: list[dict[str, tuple[float, float, float]]] = []
        wall_color_history: list[np.ndarray] = []

        for ep in range(E):
            ep_seed = base_seed + ep
            if reset_maze_every > 0 and (ep % reset_maze_every == 0):
                self.rng = np.random.default_rng(ep_seed)
                self._resample_layout()
            color_history.append({k: tuple(float(c) for c in v) for k, v in self.tile_colors.items()})
            wall_color_history.append(self.wall_colors.copy())

            obs = self.reset(seed=ep_seed)
            self._write_obs(rgb_buf, proprio_buf, target_buf, pos_buf, ep, 0, obs)

            # Smooth correlated exploration noise if no custom policy_fn is supplied
            v_state, omega_state = 0.6, 0.0

            for t in range(T):
                dt = float(self.rng.uniform(dt_range[0], dt_range[1]))

                if policy_fn is not None:
                    act = policy_fn(obs, self)
                    act_np = act.detach().cpu().numpy() if isinstance(act, torch.Tensor) else np.asarray(act)
                else:
                    # Ornstein-Uhlenbeck random walk: explores corridors smoothly
                    # instead of jittering in place like pure white noise
                    v_state = float(np.clip(0.85 * v_state + 0.15 * 0.8 + self.rng.normal(0, 0.25), -0.3, 1.4))
                    omega_state = float(np.clip(0.80 * omega_state + self.rng.normal(0, 0.9), -2.5, 2.5))
                    act_np = np.array([v_state, omega_state], dtype=np.float32)

                next_obs, reward, done, _ = self.step(act_np, dt=dt)

                action_buf[ep, t] = torch.from_numpy(act_np)
                reward_buf[ep, t] = reward
                done_buf[ep, t] = done
                dt_buf[ep, t] = dt
                self._write_obs(rgb_buf, proprio_buf, target_buf, pos_buf, ep, t + 1, next_obs)

                obs = next_obs

        payload = {
            "rgb": rgb_buf,
            "proprio": proprio_buf,
            "target_idx": target_buf,
            "pos": pos_buf,
            "action": action_buf,
            "reward": reward_buf,
            "done": done_buf,
            "dt": dt_buf,
            "meta": {
                "sequence": self.sequence,
                "grid_size": self.grid_size,
                "tile_size": self.tile_size,
                "wrong_tile_mode": self.wrong_tile_mode,
                "dt_range": dt_range,
                "tile_colors": color_history,
                "wall_colors": wall_color_history,
            },
        }
        torch.save(payload, out_path)
        return out_path

    def _write_obs(
        self,
        rgb_buf: torch.Tensor,
        proprio_buf: torch.Tensor,
        target_buf: torch.Tensor,
        pos_buf: torch.Tensor,
        ep: int,
        t: int,
        obs: SimObs,
    ) -> None:
        rgb_buf[ep, t] = (obs.rgb.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        proprio_buf[ep, t] = obs.proprio
        target_buf[ep, t] = obs.target_idx
        pos_buf[ep, t] = torch.from_numpy(self.pos.astype(np.float32))


class TorusOraclePolicy:
    """
    Shortest-path oracle controller on the WxW torus.

    Computes periodic BFS paths from the agent's current grid cell to the next
    expected sequence tile (`env.sequence[env.seq_step]`) while routing around
    walls and—when `wrong_tile_mode == "reset"`—avoiding out-of-order goal tiles.
    """

    def __init__(
        self,
        max_speed: float = 1.1,
        turn_gain: float = 2.8,
        noise_std: tuple[float, float] = (0.05, 0.15),
        random_action_prob: float = 0.0,
        seed: int = 0,
    ):
        self.max_speed = max_speed
        self.turn_gain = turn_gain
        self.noise_std = noise_std
        self.random_action_prob = random_action_prob
        self.rng = np.random.default_rng(seed)

    def _torus_delta(self, src: np.ndarray, dst: np.ndarray, span: float) -> np.ndarray:
        """Shortest signed displacement vector from `src` to `dst` on [0, span)^2."""
        diff = (dst - src + 0.5 * span) % span - 0.5 * span
        return diff

    def _bfs_next_cell(self, env: "TorusSequenceMaze", start: tuple[int, int], target_symbol: str) -> tuple[int, int]:
        """Returns the immediate next grid cell along the shortest valid torus path."""
        G = env.grid_size
        avoid_wrong_goals = env.wrong_tile_mode == "reset"

        queue: deque[tuple[int, int]] = deque([start])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        goal_cell: tuple[int, int] | None = None

        while queue:
            cx, cy = queue.popleft()
            if (cx, cy) != start and env.tiles[cx, cy] == target_symbol:
                goal_cell = (cx, cy)
                break

            # 4-connected neighbors with torus wrap-around
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = (cx + dx) % G, (cy + dy) % G
                if (nx, ny) in parent or env.walls[nx, ny]:
                    continue

                cell_sym = env.tiles[nx, ny]
                # If wrong tiles reset progress, treat other goal tiles as obstacles
                if avoid_wrong_goals and cell_sym not in (".", target_symbol):
                    continue

                parent[(nx, ny)] = (cx, cy)
                queue.append((nx, ny))

        # Fallback: if blocked by strict reset avoidance, relax goal-tile avoidance
        if goal_cell is None and avoid_wrong_goals:
            queue = deque([start])
            parent = {start: None}
            while queue:
                cx, cy = queue.popleft()
                if (cx, cy) != start and env.tiles[cx, cy] == target_symbol:
                    goal_cell = (cx, cy)
                    break
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = (cx + dx) % G, (cy + dy) % G
                    if (nx, ny) not in parent and not env.walls[nx, ny]:
                        parent[(nx, ny)] = (cx, cy)
                        queue.append((nx, ny))

        if goal_cell is None:
            return start

        # Backtrack from goal_cell to find the first step out of `start`
        curr = goal_cell
        while parent[curr] is not None and parent[curr] != start:
            curr = parent[curr]  # type: ignore[assignment]
        return curr

    def __call__(self, obs: SimObs, env: "TorusSequenceMaze") -> np.ndarray:
        # Optional epsilon-greedy exploration bursts to diversify state coverage
        if self.random_action_prob > 0.0 and self.rng.random() < self.random_action_prob:
            return np.array(
                [self.rng.uniform(0.0, self.max_speed), self.rng.uniform(-2.5, 2.5)],
                dtype=np.float32,
            )

        start_cell = env._pos_to_grid(env.pos)
        target_symbol = env.sequence[env.seq_step]
        next_cell = self._bfs_next_cell(env, start_cell, target_symbol)

        # Aim for the center of `next_cell` via the shortest torus displacement
        waypoint = (np.array(next_cell, dtype=np.float64) + 0.5) * env.tile_size
        delta = self._torus_delta(env.pos, waypoint, env.span)

        desired_yaw = float(np.arctan2(delta[1], delta[0]))
        heading_err = float((desired_yaw - env.yaw + np.pi) % (2.0 * np.pi) - np.pi)

        # Slow down smoothly on sharp turns so the agent doesn't clip wall corners
        alignment = max(0.0, np.cos(heading_err))
        v = self.max_speed * (alignment ** 2)
        omega = float(np.clip(self.turn_gain * heading_err, -3.0, 3.0))

        # Add small Gaussian jitter so demonstrations don't collapse to a single curve
        v += float(self.rng.normal(0.0, self.noise_std[0]))
        omega += float(self.rng.normal(0.0, self.noise_std[1]))

        return np.array([np.clip(v, -0.5, 1.5), np.clip(omega, -3.0, 3.0)], dtype=np.float32)

