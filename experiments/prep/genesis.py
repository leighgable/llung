"""
SERVER USAGE EXAMPLE: 
    with RemoteTorusEnv(
        grid_size=10,
        sequence=("A", "B", "C", "B"),
        wrong_tile_mode="reset",
        img_size=(64, 64),
        seed=7,
    ) as env:
        obs = env.reset()
        for _ in range(10):
            obs, reward, done, info = env.step(torch.tensor([0.8, 0.1]), dt=0.1)
            print(info["event"], reward)
GENERATE OFFLINE DATASET EXAMPLE:
    PYOPENGL_PLATFORM=egl nix run .#sim-python -- -c '
    from llung_sim import TorusSequenceMaze
    env = TorusSequenceMaze(sequence=("A", "B", "C", "B"), wrong_tile_mode="reset", seed=42)
    path = env.collect_dataset("runs/torus_abcb.pt", num_episodes=32, steps_per_episode=200, reset_maze_every=0)
    print("Saved dataset to:", path)
    '
"""

import torch
from torch.utils.data import Dataset
import json
from multiprocessing import process as mp_process
from multiprocessing.connection import Client
import os
import subprocess
import tempfile
import time
import uuid
import torch

# Must match sim-tool's llung_sim.server.AUTHKEY: the unix socket AND torch
# tensor sharing (resource_sharer) authenticate with the process authkey,
# which is per-process random by default -- two independent interpreters
# (trainer + sim server) can never agree unless it is pinned.
SIM_AUTHKEY = b"llung-sim-v1"

class TorusRolloutDataset(Dataset):
    def __init__(self, path: str):
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.rgb = data["rgb"]               # (E, T+1, 3, H, W) uint8
        self.proprio = data["proprio"]       # (E, T+1, 4)
        self.action = data["action"]         # (E, T, 2)
        self.reward = data["reward"]         # (E, T)
        self.dt = data["dt"]                 # (E, T)
        self.pos = data["pos"]               # (E, T+1, 2)
        self.target_idx = data["target_idx"] # (E, T+1)

    def __len__(self) -> int:
        return self.rgb.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "rgb": self.rgb[idx].float() / 255.0,
            "proprio": self.proprio[idx],
            "action": self.action[idx],
            "reward": self.reward[idx],
            "dt": self.dt[idx],
            "pos": self.pos[idx],
            "target_idx": self.target_idx[idx],
        }

class RemoteTorusEnv:
    def __init__(
        self,
        socket_path: str | None = None,
        auto_spawn: bool = True,
        startup_timeout: float = 15.0,
        env: dict | None = None,
        **env_kwargs,
    ):
        if socket_path is None:
            socket_path = os.path.join(
                tempfile.gettempdir(), f"llung_sim_{uuid.uuid4().hex[:8]}.sock"
            )
        self.socket_path = socket_path
        self.proc: subprocess.Popen | None = None

        if auto_spawn:
            # Convert tuples to lists for clean JSON serialization
            serializable_kwargs = {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in env_kwargs.items()
            }
            sub_env = dict(env) if env is not None else os.environ.copy()
            sub_env.setdefault("PYOPENGL_PLATFORM", "egl")

            self.proc = subprocess.Popen(
                [
                    "sim-python",
                    "-m",
                    "llung_sim.server",
                    "--socket",
                    self.socket_path,
                    "--config-json",
                    json.dumps(serializable_kwargs),
                ],
                env=sub_env,
            )

            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if os.path.exists(self.socket_path):
                    break
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"sim-python server exited early with code {self.proc.returncode}"
                    )
                time.sleep(0.05)
            else:
                self.close()
                raise TimeoutError(
                    f"Timed out after {startup_timeout}s waiting for {self.socket_path}"
                )

        mp_process.current_process().authkey = SIM_AUTHKEY
        self.conn = Client(self.socket_path, family="AF_UNIX", authkey=SIM_AUTHKEY)

    def reset(self, seed: int | None = None) -> dict[str, torch.Tensor | int]:
        self.conn.send(("reset", seed))
        rgb, proprio, target_idx, grid, pos, yaw = self.conn.recv()
        return {"rgb": rgb, "proprio": proprio, "target_idx": target_idx,
                "grid": grid, "pos": pos, "yaw": yaw}

    def resample(self) -> None:
        """Ask the server to rebuild the world with a fresh layout (call
        between episodes for layout variety in live training)."""
        self.conn.send(("resample",))
        self.conn.recv()

    def step(
        self, action: torch.Tensor, dt: float = 0.1
    ) -> tuple[dict[str, torch.Tensor | int], float, bool, dict]:
        act_cpu = action.detach().cpu() if isinstance(action, torch.Tensor) else torch.as_tensor(action)
        self.conn.send(("step", act_cpu, float(dt)))
        rgb, proprio, target_idx, reward, done, info = self.conn.recv()
        return (
            {"rgb": rgb, "proprio": proprio, "target_idx": target_idx},
            reward,
            done,
            info,
        )

    def get_meta(self) -> dict:
        self.conn.send(("meta",))
        return self.conn.recv()

    def close(self) -> None:
        if hasattr(self, "conn") and self.conn is not None:
            try:
                self.conn.send(("close",))
                self.conn.close()
            except OSError:
                pass
            self.conn = None

        if self.proc is not None:
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            self.proc = None

    def __enter__(self) -> "RemoteTorusEnv":
        return self

    def __exit__(self, *_) -> None:
        self.close()
