"""hrl/evaluate.py -- learner-only evaluation (plan: shared invariants).

Evaluation NEVER uses oracle actions, oracle gaze, teacher forcing, or
privileged actor inputs. The teacher (when present) is queried only for
DIAGNOSTICS on visited states: gaze error, correction rate (action
disagreement), and distance-derived path efficiency. Those labels do not
steer the agent.
"""

from __future__ import annotations

from typing import Optional

import torch

from .adapters import NULL_STATE, capabilities_of


@torch.no_grad()
def evaluate(
    agent,
    env,
    *,
    episodes: int,
    max_steps: int,
    device: str,
    teacher: Optional[object] = None,
    deterministic_gaze: bool = True,
) -> dict:
    """Roll out the learner on `episodes` episodes (across the vectorized
    env) and return task + sensing + correction metrics.

    Metric keys: success, return, ep_len, collisions (when the adapter
    reports them), gaze_err + gaze_hits (with a gaze teacher), correction
    (teacher-action disagreement on visited states).
    disagreement diagnostics; gaze diagnostics only when the agent
    declares the gaze_policy capability.
    """
    B = env.num_envs
    has_gaze = bool(capabilities_of(agent).get("gaze_policy"))
    ts = env.reset()
    state = agent.initial_state(B, device=device).detach() \
        if callable(getattr(agent, "initial_state", None)) else NULL_STATE
    reset_flags = torch.ones(B, dtype=torch.bool)

    remaining = int(episodes)
    ep_return = torch.zeros(B)
    ep_len = torch.zeros(B, dtype=torch.long)
    ep_collisions = torch.zeros(B, dtype=torch.long)
    done_return, done_len, done_collisions, done_success = [], [], [], []
    gaze_err_sum = gaze_err_n = 0.0
    gaze_hits = gaze_n = 0
    disagreements = disagreement_n = 0

    # Adapters auto-reset with per-episode time limits, so every episode
    # ends; the cap only bounds pathological never-ending configs.
    steps = 0
    step_cap = max_steps * (episodes // B + 2)
    while remaining > 0 and steps < step_cap:
        steps += 1
        out = agent.act(
            ts.observation.to(device),
            None if ts.goal is None else ts.goal.to(device),
            state=state, reset_mask=reset_flags.to(device),
            deterministic_gaze=deterministic_gaze,
        )
        action = out["action"]
        state = out["state"].detach()

        if teacher is not None:
            t_action = teacher.action(ts.observation, ts.info)
            disagreements += int((t_action.to(action.device) != action).sum())
            disagreement_n += B
            gaze = teacher.gaze_targets(ts.observation, ts.info)
            if gaze is not None and has_gaze and "policy_gaze_centers" in out:
                target = gaze.to(device)              # (B,K,2)
                centers = out["policy_gaze_centers"]  # (B,K,2)
                if target.shape != centers.shape:
                    raise ValueError(f"teacher gaze {tuple(target.shape)} != "
                                     f"policy gaze {tuple(centers.shape)}")
                err = torch.linalg.norm(centers - target, dim=-1).mean()
                gaze_err_sum += float(err) * B
                gaze_err_n += B
                hits = (torch.linalg.norm(centers - target, dim=-1) < 0.25).float().mean()
                gaze_hits += float(hits) * B
                gaze_n += B

        next_ts = env.step(action)
        reward = next_ts.reward.to(device)
        ep_return += reward.cpu()
        ep_len += 1
        if "collision" in next_ts.info:
            ep_collisions += next_ts.info["collision"].long().cpu()

        finished = (next_ts.terminated | next_ts.truncated).bool()
        for b in torch.nonzero(finished).flatten().tolist():
            remaining -= 1
            done_return.append(float(ep_return[b]))
            done_len.append(int(ep_len[b]))
            done_collisions.append(int(ep_collisions[b]))
            done_success.append(bool(next_ts.terminated[b]))
        # Reset accumulators for slots that auto-reset.
        reset = next_ts.reset_next.bool()
        ep_return = torch.where(reset, torch.zeros_like(ep_return), ep_return)
        ep_len = torch.where(reset, torch.zeros_like(ep_len), ep_len)
        ep_collisions = torch.where(reset, torch.zeros_like(ep_collisions), ep_collisions)
        ts = next_ts
        reset_flags = reset

    n = max(1, len(done_return))
    metrics = {
        "success": sum(done_success) / n,
        "return": sum(done_return) / n,
        "ep_len": sum(done_len) / n,
        "collisions": sum(done_collisions) / n,
        "episodes": len(done_return),
    }
    if disagreement_n:
        metrics["correction"] = disagreements / disagreement_n
    if gaze_n:
        metrics["gaze_err"] = gaze_err_sum / gaze_n
        metrics["gaze_hits"] = gaze_hits / gaze_n
    return metrics
