import argparse
import json
from multiprocessing import process as mp_process
from multiprocessing.connection import Listener
from pathlib import Path
from llung_sim import TorusSequenceMaze

# Independent interpreters never share a default authkey (it is per-process
# random); the socket AND torch tensor sharing (resource_sharer) both
# authenticate with it. Pin it on both ends (client: prep/genesis.py).
AUTHKEY = b"llung-sim-v1"


def serve_env(socket_path: str, env_kwargs: dict) -> None:
    sock = Path(socket_path)
    if sock.exists():
        sock.unlink()

    env = TorusSequenceMaze(**env_kwargs)
    mp_process.current_process().authkey = AUTHKEY

    try:
        # Fixed authkey: Listener/Client default to a PER-PROCESS random
        # key, so an independent client process can never authenticate
        # ("digest received was wrong") unless the ambient environment
        # happens to align them. Both ends live in this repo.
        with Listener(str(sock), family="AF_UNIX", authkey=AUTHKEY) as listener:
            conn = listener.accept()
            with conn:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        break

                    cmd = msg[0]
                    if cmd == "reset":
                        obs = env.reset(seed=msg[1])
                        conn.send((obs.rgb, obs.proprio, obs.target_idx,
                                   {"tiles": env.tiles.tolist(),
                                    "walls": env.walls.tolist()},
                                   env.pos.copy(), float(env.yaw)))
                    elif cmd == "step":
                        _, action, dt = msg
                        obs, reward, done, info = env.step(action, dt=dt)
                        conn.send((obs.rgb, obs.proprio, obs.target_idx, reward, done, info))
                    elif cmd == "resample":
                        # Fresh layout for the next episode (DAgger/PPO need
                        # layout variety; collect_dataset manages its own).
                        env._resample_layout()
                        conn.send(None)
                    elif cmd == "meta":
                        conn.send({
                            "grid_size": env.grid_size,
                            "sequence": env.sequence,
                            "wrong_tile_mode": env.wrong_tile_mode,
                            "img_size": env.img_size,
                        })
                    elif cmd == "close":
                        break
    finally:
        if sock.exists():
            sock.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genesis TorusSequenceMaze socket server")
    parser.add_argument("--socket", type=str, default="/tmp/llung_sim.sock", help="Unix socket path")
    parser.add_argument("--config-json", type=str, default=None, help="JSON dict of TorusSequenceMaze kwargs")

    # Individual CLI overrides for convenience
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--wall-prob", type=float, default=0.18)
    parser.add_argument("--sequence", type=str, default="ABCB", help="Sequence string e.g. ABCD or ABCB")
    parser.add_argument("--wrong-tile-mode", choices=["ignore", "penalize", "reset"], default="reset")
    parser.add_argument("--img-size", type=int, nargs=2, default=[64, 64])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.config_json is not None:
        env_kwargs = json.loads(args.config_json)
        if "sequence" in env_kwargs and isinstance(env_kwargs["sequence"], str):
            env_kwargs["sequence"] = tuple(env_kwargs["sequence"])
        if "img_size" in env_kwargs and isinstance(env_kwargs["img_size"], list):
            env_kwargs["img_size"] = tuple(env_kwargs["img_size"])
    else:
        env_kwargs = {
            "grid_size": args.grid_size,
            "wall_prob": args.wall_prob,
            "sequence": tuple(args.sequence),
            "wrong_tile_mode": args.wrong_tile_mode,
            "img_size": tuple(args.img_size),
            "seed": args.seed,
        }

    serve_env(socket_path=args.socket, env_kwargs=env_kwargs)


if __name__ == "__main__":
    main()
