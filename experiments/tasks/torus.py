"""tasks/torus.py -- EnvironmentAdapter/TeacherAdapter/DemoSource for the
Genesis torus sequence maze (sim-tool), wired for the hrl pipeline
(core/hrl, mode "hrl", HierarchicalActiveVisiTraining.md).

Pieces:
    V_BINS/OMEGA_BINS, bin_action   the bridge between the agent's
                                    categorical actor and the sim's
                                    continuous [v, omega] control
    TorusLiveEnv                    vectorized auto-reset env wrapping
                                    prep/genesis.py:RemoteTorusEnv (one
                                    genesis subprocess per env slot,
                                    spawned lazily on first reset so
                                    dataset-only runs need no sim)
    TorusTeacher                    BFS shortest-path oracle on the
                                    adapter-supplied grid: discrete
                                    actions, egocentric gaze targets,
                                    BFS distances for potential shaping
    TorusOracleDemos                Stage-A DemoSource over the recorded
                                    oracle dataset (.pt from
                                    TorusSequenceMaze.collect_dataset)

Goal features are [one_hot(target_idx), proprio] -- the legitimate actor
input (8 dims for a 4-step sequence). Privileged fields (pos, yaw, grid)
travel only through TimeStepBatch.info / SequenceBatch.privileged to the
teacher; the observation is the egocentric camera frame alone.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F


CORE = Path(__file__).resolve().parent.parent / "core"
PREP = Path(__file__).resolve().parent.parent / "prep"
for _p in (CORE, PREP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hrl.batch import SequenceBatch, TimeStepBatch  # noqa: E402

# 3 speeds x 3 turn rates: the discrete bridge to the continuous sim.
V_BINS = (0.0, 0.6, 1.2)
OMEGA_BINS = (-1.6, 0.0, 1.6)
NUM_ACTIONS = len(V_BINS) * len(OMEGA_BINS)


def discrete_to_continuous(action: torch.Tensor) -> torch.Tensor:
    """(B,) discrete ids -> (B,2) [v, omega] floats."""
    a = action.long().cpu()
    v = torch.as_tensor(V_BINS, dtype=torch.float32)[torch.div(a, 3, rounding_mode="floor")]
    w = torch.as_tensor(OMEGA_BINS, dtype=torch.float32)[a % 3]
    return torch.stack([v, w], dim=-1)


def bin_action(continuous: torch.Tensor) -> torch.Tensor:
    """(B,2) [v, omega] -> nearest discrete ids (B,)."""
    vb = torch.as_tensor(V_BINS)
    wb = torch.as_tensor(OMEGA_BINS)
    iv = (continuous[..., 0].float().cpu().unsqueeze(-1) - vb).abs().argmin(dim=-1)
    iw = (continuous[..., 1].float().cpu().unsqueeze(-1) - wb).abs().argmin(dim=-1)
    return (iv * 3 + iw).long()


def _goal_features(target_idx, proprio, seq_len) -> torch.Tensor:
    onehot = F.one_hot(torch.as_tensor(target_idx).long().view(-1), seq_len).float()
    return torch.cat([onehot, torch.as_tensor(proprio).float().view(-1, 4)], dim=-1)


def bearing_to_gaze(bearing: torch.Tensor, num_fixations: int,
                    radius: float = 0.75) -> torch.Tensor:
    """Egocentric bearing (rad, +left) -> (B,K,2) gaze targets. Ground-plane
    targets stay on the image's horizontal axis; left of heading is
    negative image x. All K fixations aim at the same route frontier."""
    x = (-torch.sin(bearing.float()) * radius).clamp(-0.9, 0.9)
    y = torch.zeros_like(x)
    return torch.stack([x, y], dim=-1).unsqueeze(1) \
        .expand(-1, num_fixations, 2).contiguous()


# ------------------------------------------------------------------ live env

class TorusLiveEnv:
    """Vectorized auto-reset EnvironmentAdapter over RemoteTorusEnv.

    Auto-reset semantics (hrl.adapters): step() returns the NEXT episode's
    first observation alongside terminated/truncated of the ending episode;
    info["terminal_observation"] holds the final frame of TRUNCATED episodes
    (value bootstrap). `reset_next` marks the boundary.

    `skip_in_check = True`: genesis renderers are heavy, so cli.py check
    validates the model/demos without spawning sims (flip to False for a
    full stack dry run on a machine with EGL).
    """

    version = "torus-live-v1"
    skip_in_check = True

    def __init__(self, grid_size: int = 10, sequence: str = "ABCB",
                 wrong_tile_mode: str = "reset", img_size: int = 64,
                 num_envs: int = 2, max_episode_steps: int = 200,
                 dt: float = 0.1, seed: int = 0, resample_every: int = 1):
        self.grid_size = grid_size
        self.sequence = tuple(sequence)
        self.seq_len = len(self.sequence)
        self.wrong_tile_mode = wrong_tile_mode
        self.img_size = img_size
        self.num_envs = num_envs
        self.max_episode_steps = max_episode_steps
        self.dt = dt
        self.seed = seed
        self.resample_every = max(0, int(resample_every))
        self._envs = None
        self._grids = None
        self._steps = [0] * num_envs
        self._episode = 0

    # -- genesis subprocesses (lazy so dataset-only runs need no sim)

    def _spawn(self):
        if self._envs is not None:
            return
        from genesis import RemoteTorusEnv  # lazy: requires sim-python

        # The sim interpreter needs sim-tool/src on its path for llung_sim
        # (repo-root/sim-tool; torus.py lives at experiments/tasks/).
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[2] / "sim-tool" / "src")
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        self._envs = [
            RemoteTorusEnv(grid_size=self.grid_size, sequence=self.sequence,
                           wrong_tile_mode=self.wrong_tile_mode,
                           img_size=(self.img_size, self.img_size),
                           seed=self.seed + i, env=env, startup_timeout=60.0)
            for i in range(self.num_envs)
        ]

    def close(self):
        if self._envs is not None:
            for env in self._envs:
                env.close()
            self._envs = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # -- EnvironmentAdapter API

    def _obs(self, rgb: torch.Tensor) -> torch.Tensor:
        rgb = rgb.float()
        return rgb / 255.0 if float(rgb.max()) > 1.5 else rgb

    def _info(self, pos, yaw, seq_step) -> dict:
        return {
            "pos": torch.from_numpy(np.asarray(pos, dtype=np.float32)).view(-1, 2),
            "yaw": torch.from_numpy(np.asarray(yaw, dtype=np.float32)).view(-1),
            "seq_step": torch.as_tensor(seq_step).long().view(-1),
            "walls": torch.tensor([g["walls"] for g in self._grids]),
            "tiles": [g["tiles"] for g in self._grids],
        }

    def reset(self, *, seed: Optional[int] = None):
        self._spawn()
        base = self.seed if seed is None else seed
        rgbs, props, tgts, pos, yaw = [], [], [], [], []
        self._grids = []
        for i, env in enumerate(self._envs):
            out = env.reset(seed=base + self._episode * self.num_envs + i)
            self._grids.append(out["grid"])
            rgbs.append(self._obs(out["rgb"]))
            props.append(out["proprio"])
            tgts.append(out["target_idx"])
            pos.append(out["pos"])
            yaw.append(out["yaw"])
        self._episode += 1
        self._steps = [0] * self.num_envs
        B = self.num_envs
        return TimeStepBatch(
            observation=torch.stack(rgbs),
            goal=_goal_features(tgts, torch.stack(props), self.seq_len),
            reward=torch.zeros(B),
            terminated=torch.zeros(B, dtype=torch.bool),
            truncated=torch.zeros(B, dtype=torch.bool),
            reset_next=torch.zeros(B, dtype=torch.bool),
            info=self._info(pos, yaw, tgts),
        )

    def step(self, action: torch.Tensor):
        self._spawn()
        act = discrete_to_continuous(action)
        rgbs, props, tgts = [], [], []
        rewards, terminated, truncated, reset_next = [], [], [], []
        pos, yaw, terminal_obs = [], [], {}
        B = self.num_envs
        for i, env in enumerate(self._envs):
            out, reward, done, info = env.step(act[i], dt=self.dt)
            self._steps[i] += 1
            term = bool(done)
            trunc = (not done) and self._steps[i] >= self.max_episode_steps
            end = term or trunc
            if trunc:
                # The frame the sim returned IS the final state of the
                # truncated episode (value bootstrap target).
                terminal_obs[i] = self._obs(out["rgb"])
            if end:
                if self.resample_every and (self._episode % self.resample_every == 0):
                    env.resample()
                reset = env.reset(seed=None)
                self._grids[i] = reset["grid"]
                self._steps[i] = 0
                self._episode += 1
                stream = reset
                pos.append(reset["pos"])
                yaw.append(reset["yaw"])
            else:
                stream = out
                # step responses carry the post-step state in info
                pos.append(info["pos"])
                yaw.append(info["yaw"])
            rgbs.append(self._obs(stream["rgb"]))
            props.append(stream["proprio"])
            tgts.append(stream["target_idx"])
            rewards.append(float(reward))
            terminated.append(term)
            truncated.append(trunc)
            reset_next.append(end)
        info = self._info(pos, yaw, tgts)
        if terminal_obs:
            frames = torch.stack(rgbs).clone()
            for i, frame in terminal_obs.items():
                frames[i] = frame
            info["terminal_observation"] = frames
        return TimeStepBatch(
            observation=torch.stack(rgbs),
            goal=_goal_features(tgts, torch.stack(props), self.seq_len),
            reward=torch.as_tensor(rewards),
            terminated=torch.as_tensor(terminated),
            truncated=torch.as_tensor(truncated),
            reset_next=torch.as_tensor(reset_next),
            info=info,
        )


# ------------------------------------------------------------------ teacher

class TorusTeacher:
    """Shortest-path oracle over the adapter-supplied grid (BFS on the
    torus, routing around walls and -- in 'reset' mode -- out-of-order goal
    tiles, like sim-tool's TorusOraclePolicy). Privileged inputs: pos, yaw,
    seq_step, walls, tiles (from TimeStepBatch.info)."""

    version = "torus-teacher-v1"

    def __init__(self, grid_size: int = 10, sequence: str = "ABCB",
                 wrong_tile_mode: str = "reset", num_fixations: int = 4,
                 max_speed: float = 1.1, turn_gain: float = 2.8):
        self.grid_size = grid_size
        self.sequence = tuple(sequence)
        self.wrong_tile_mode = wrong_tile_mode
        self.num_fixations = num_fixations
        self.max_speed = max_speed
        self.turn_gain = turn_gain

    # -- BFS on the torus

    def _bfs(self, walls, tiles, start, target_symbol):
        """(next_cell, distance) from start toward the nearest
        target_symbol cell; (start, 0) when already there or blocked."""
        G = self.grid_size
        start = (int(start[0]) % G, int(start[1]) % G)
        avoid = self.wrong_tile_mode == "reset"

        for relaxed in (False, True):
            queue = deque([(start, 0)])
            parent = {start: None}
            found = None
            while queue:
                (cx, cy), d = queue.popleft()
                if (cx, cy) != start and tiles[cx][cy] == target_symbol:
                    found = ((cx, cy), d)
                    break
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = (cx + dx) % G, (cy + dy) % G
                    if (nx, ny) in parent or walls[nx][ny]:
                        continue
                    sym = tiles[nx][ny]
                    if avoid and sym != "." and sym != target_symbol and not relaxed:
                        continue
                    parent[(nx, ny)] = (cx, cy)
                    queue.append(((nx, ny), d + 1))
            if found:
                cell, dist = found
                curr = cell
                while parent[curr] is not None and parent[curr] != start:
                    curr = parent[curr]
                return (curr if dist > 0 else start), dist
        return start, 0

    def _plan(self, privileged):
        walls = privileged["walls"]  # (B,G,G) bool
        tiles = privileged["tiles"]  # list of (G,G) str grids
        pos = privileged["pos"]      # (B,2) world coords
        seq_step = privileged["seq_step"]
        next_cells, dists = [], []
        for b in range(walls.shape[0]):
            start = self._pos_to_cell(pos[b])
            symbol = self.sequence[int(seq_step[b]) % len(self.sequence)]
            cell, dist = self._bfs(walls[b].tolist(), tiles[b], start, symbol)
            next_cells.append(cell)
            dists.append(float(dist))
        return next_cells, torch.as_tensor(dists)

    def _pos_to_cell(self, p):
        ts = 1.0  # tile_size: world span = grid_size * tile_size
        span = self.grid_size * ts
        return (int(math.floor(float(p[0]) % span / ts)) % self.grid_size,
                int(math.floor(float(p[1]) % span / ts)) % self.grid_size)

    def _waypoints(self, privileged):
        next_cells, dists = self._plan(privileged)
        ts = 1.0
        waypoints = torch.tensor(
            [[(c[0] + 0.5) * ts, (c[1] + 0.5) * ts] for c in next_cells]).float()
        return waypoints, dists

    @staticmethod
    def _torus_delta(src, dst, span):
        return (dst - src + 0.5 * span) % span - 0.5 * span

    def _bearing(self, privileged):
        waypoints, _ = self._waypoints(privileged)
        span = float(self.grid_size)
        delta = self._torus_delta(privileged["pos"], waypoints.to(privileged["pos"].device),
                                  span)
        desired = torch.atan2(delta[:, 1], delta[:, 0])
        err = (desired - privileged["yaw"] + math.pi) % (2 * math.pi) - math.pi
        return err, delta

    def action(self, observation, privileged):
        err, _ = self._bearing(privileged)
        alignment = err.cos().clamp(min=0.0)
        v = self.max_speed * alignment ** 2
        omega = (self.turn_gain * err).clamp(-3.0, 3.0)
        return bin_action(torch.stack([v, omega], dim=-1))

    def gaze_targets(self, observation, privileged):
        err, _ = self._bearing(privileged)
        return bearing_to_gaze(err, self.num_fixations)

    def distance_to_goal(self, privileged):
        _, dists = self._waypoints(privileged)
        return dists.to(privileged["pos"].device)


# ------------------------------------------------------------ oracle demos

class TorusOracleDemos:
    """Stage-A DemoSource over the recorded oracle dataset (.pt): packed
    episodes from TorusSequenceMaze.collect_dataset with the oracle policy.

    Observations are the recorded egocentric frames; goals are
    [one_hot(target_idx), proprio]; teacher actions are the recorded
    continuous controls binned to the discrete action set; gaze targets
    derive from the recorded ground-truth positions (the oracle's route
    frontier: bearing of pos[t+1]-pos[t] in the egocentric frame).
    """

    def __init__(self, path: str, num_fixations: int = 4, holdout_fraction: float = 0.25,
                 sequence_length: Optional[int] = None):
        """sequence_length: chop episodes into fixed-length chunks (the
        plan's Stage-A horizon knob). Chunks start from a fresh recurrent
        state (reset_mask[0]=True) -- the offline data carries no mid-
        episode initial states, so chunk starts are the documented
        approximation that also BOUNDS the closed-field horizon."""
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"demo dataset {self.path} does not exist")
        self.sequence_length = sequence_length
        data = torch.load(self.path, map_location="cpu", weights_only=False)
        self.rgb = data["rgb"].float() / 255.0          # (E,T+1,3,H,W)
        self.proprio = data["proprio"]                  # (E,T+1,4)
        self.target_idx = data["target_idx"]            # (E,T+1)
        self.pos = data["pos"]                          # (E,T+1,2) privileged
        self.action = data["action"]                    # (E,T,2)
        self.reward = data["reward"]
        self.done = data["done"]
        meta = data.get("meta", {})
        self.sequence = tuple(meta.get("sequence", ("A", "B", "C", "B")))
        self.seq_len = len(self.sequence)
        self.num_fixations = num_fixations
        self.E, self.T = self.action.shape[:2]
        n_hold = max(1, int(round(self.E * holdout_fraction)))
        self._train_idx = list(range(self.E - n_hold))
        self._holdout_idx = list(range(self.E - n_hold, self.E))

    def _episodes(self, indices) -> SequenceBatch:
        T = self.T
        obs, goals, actions, gaze = [], [], [], []
        rewards, terminated, reset_mask, pos = [], [], [], []
        for e in indices:
            o = self.rgb[e, :T]                                    # (T,3,H,W)
            g = _goal_features(self.target_idx[e, :T], self.proprio[e, :T],
                               self.seq_len)
            a = bin_action(self.action[e])                         # (T,)
            yaw = torch.atan2(self.proprio[e, :T, 2], self.proprio[e, :T, 3])
            disp = self.pos[e, 1:T + 1] - self.pos[e, :T]
            bearing = torch.atan2(disp[:, 1], disp[:, 0]) - yaw
            gz = bearing_to_gaze(bearing, self.num_fixations)
            # The recorded episodes PHYSICALLY continue across sequence
            # completion (the oracle wraps target_idx and keeps driving);
            # `done` marks completion for metrics/GAE, not an episode
            # boundary -- so no interior state resets.
            rm = torch.zeros(T, dtype=torch.bool)
            rm[0] = True
            obs.append(o)
            goals.append(g)
            actions.append(a)
            gaze.append(gz)
            rewards.append(self.reward[e])
            terminated.append(self.done[e])
            reset_mask.append(rm)
            pos.append(self.pos[e, :T])
        return SequenceBatch(
            observations=torch.stack(obs).permute(1, 0, 2, 3, 4).contiguous(),
            goals=torch.stack(goals).permute(1, 0, 2).contiguous(),
            actions=torch.stack(actions).permute(1, 0).contiguous(),
            rewards=torch.stack(rewards).permute(1, 0).contiguous(),
            terminated=torch.stack(terminated).permute(1, 0).contiguous(),
            truncated=torch.zeros(T, len(indices), dtype=torch.bool),
            reset_mask=torch.stack(reset_mask).permute(1, 0).contiguous(),
            valid_mask=torch.ones(T, len(indices), dtype=torch.bool),
            initial_state=None,
            teacher_actions=torch.stack(actions).permute(1, 0).contiguous(),
            teacher_gaze=torch.stack(gaze).permute(1, 0, 2, 3).contiguous(),
            privileged={"pos": torch.stack(pos).permute(1, 0, 2).contiguous()},
        )

    def _chunked(self, batch: SequenceBatch) -> list[SequenceBatch]:
        L = self.sequence_length
        if not L or batch.T <= L:
            return [batch]
        chunks = []
        for t0 in range(0, batch.T, L):
            t1 = min(t0 + L, batch.T)
            part = batch._map_tensors(lambda x: x[t0:t1])
            rm = part.reset_mask.clone()
            rm[0] = True  # every chunk replays from a fresh recurrent state
            chunks.append(replace(part, reset_mask=rm))
        return chunks

    def sample_sequences(self, n: int, step: int):
        g = torch.Generator().manual_seed(10_000 + step)
        idx = [self._train_idx[int(i) % len(self._train_idx)]
               for i in torch.randint(0, len(self._train_idx), (n,), generator=g)]
        out = []
        for chunk in self._chunked(self._episodes(idx)):
            out.append(chunk)
        return out

    def holdout(self) -> SequenceBatch:
        return self._episodes(self._holdout_idx)
