#!/usr/bin/env python3
"""Phase D bakeoff: baseline AR vs speculative Mode A/B on the warm-started
mux-cmhc-250m model (simplicial_schema_conditioning_plan-v3.md Section 6.4).

Measures wall-clock tok/s (cuda-synchronized), draft acceptance rate and
tokens-per-verify for greedy decoding at batch 1. The arms' conditioning is
UNTRAINED until the schema SFT arms run -- treat absolute acceptance as a
mechanics smoke, not a result.

Usage:
  result/bin/torch-python scripts/schema_bakeoff.py \
      --config experiments/configs/mux-cmhc-250m-schema-arm0-hostbound.yaml \
      --cond router_prior --tokens 64 --prompt-len 384
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

CORE = Path(__file__).resolve().parent.parent / "experiments" / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(CORE.parent))
sys.path.insert(0, str(CORE.parent / "models"))

import train  # noqa: E402
from speculative import SpeculativeDecoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cond", default=None,
                    help="override model.schema.cond_mode (default: config value)")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=384)
    ap.add_argument("--K-verify", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--ms", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--kds", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = train.load_config(cfg_path)
    if args.cond:
        cfg["model"].setdefault("schema", {})
        cfg["model"]["schema"]["cond_mode"] = args.cond
    exp = train.Experiment(cfg, train.search_path(cfg_path), args.device)
    mux = exp.model
    mux.eval()

    # prompt: the first val window, truncated to --prompt-len
    x, _ = exp.val
    prompt = x[:1, : args.prompt_len].to(args.device)

    def timed(fn, **kw):
        torch.cuda.synchronize() if args.device == "cuda" else None
        t0 = time.perf_counter()
        ids, stats = fn(**kw)
        torch.cuda.synchronize() if args.device == "cuda" else None
        dt = time.perf_counter() - t0
        n = ids.shape[1]
        return {"tok_s": round(n / dt, 2), "tokens": n, "wall_s": round(dt, 2), **stats}

    rows = []
    dec = SpeculativeDecoder(mux, K_verify=args.K_verify, draft_loops=2,
                             horizon=4, temperature=args.temperature)
    rows.append({"mode": "AR (baseline)"} | timed(dec.generate_ar, prompt_ids=prompt,
                                                  max_new_tokens=args.tokens, greedy=True))
    for kd in args.kds:
        for M in args.ms:
            dec = SpeculativeDecoder(mux, K_verify=args.K_verify, draft_loops=kd,
                                     horizon=M, temperature=args.temperature)
            rows.append({"mode": f"Mode B (Kd={kd}, M={M})"}
                        | timed(dec.generate, prompt_ids=prompt,
                                max_new_tokens=args.tokens, greedy=True))
    if getattr(mux, "schema_rollout", None) is not None:
        for M in args.ms:
            dec = SpeculativeDecoder(mux, K_verify=args.K_verify, draft_loops=0,
                                     horizon=M, temperature=args.temperature)
            rows.append({"mode": f"Mode A (M={M})"}
                        | timed(dec.generate, prompt_ids=prompt,
                                max_new_tokens=args.tokens, greedy=True))
    base = next(r["tok_s"] for r in rows if r["mode"].startswith("AR"))
    for r in rows:
        r["speedup"] = round(r["tok_s"] / base, 2)
    print(json.dumps({"config": str(cfg_path), "cond": args.cond,
                      "K_verify": args.K_verify, "tokens": args.tokens,
                      "results": rows}, indent=1))


if __name__ == "__main__":
    main()
