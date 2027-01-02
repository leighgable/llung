"""hrl/rollout.py -- vectorized rollout collection shared by Stages B and C.

Collects fixed-length (T, num_envs) chunks with explicit recurrent state:
the agent's live state is captured BEFORE observation[0] and stored as the
chunk's initial_state, so PPO/DAgger replay recomputes the sequence from
exactly the state that produced it (plan 3.2 invariant 3). The agent state
is reset wherever an observation starts a new episode (invariant 1).

Oracle intervention (Stage B): the LEARNER proposes every action; with
probability p the teacher's action is executed instead. The chunk records
the EXECUTED action, and act() advances the live state with that same
executed action -- never the rejected proposal (plan 3.2 invariant 2).

Truncation bootstrap: adapters auto-reset, so the final observation of a
truncated episode is not in the stream. When `want_bootstrap` is set, the
collector evaluates V(final_obs, final_goal) for truncated episodes (no
grad) and stores it in bootstrap_values; terminated steps get 0.

Reward shaping (Stage C) happens HERE and only here (plan 6.2):
    r'_t = r_t + gamma*Phi(s_{t+1}) - Phi(s_t),   Phi(s) = -potential_coef * dist(s, g)
applied only while the episode continues; the terminal transition is left
unshaped so potential differences never leak across episodes. Raw rewards
are kept in privileged["raw_reward"] for diagnostics.
"""

from __future__ import annotations

from typing import Optional

import torch

from .adapters import NULL_STATE
from .batch import SequenceBatch, TimeStepBatch


@torch.no_grad()
def collect_rollout(
    agent,
    env,
    teacher: Optional[object],
    *,
    steps: int,
    device: str,
    intervention_prob: float = 0.0,
    label_teacher: bool = True,
    deterministic_gaze: bool = True,
    want_bootstrap: bool = False,
    potential_coef: float = 0.0,
    gamma: float = 0.99,
    act_kwargs: Optional[dict] = None,
) -> SequenceBatch:
    """Run `steps` vectorized env steps and return the (T,B) chunk.

    `act_kwargs` are extra agent.forward kwargs for every collection step
    (e.g. stochastic_sde/write_gate; MANIFOLD_FIXES #3) so collection
    matches the stage's training mode."""
    act_kwargs = act_kwargs or {}
    B = env.num_envs
    ts = env.reset()
    state = agent.initial_state(B, device=device).detach() \
        if callable(getattr(agent, "initial_state", None)) else NULL_STATE
    initial_state = state.detach()

    steps_out: list[TimeStepBatch] = []
    actions_exec: list[torch.Tensor] = []
    teacher_actions: list[torch.Tensor] = []
    teacher_gaze: list[torch.Tensor] = []
    old_log_prob: list[torch.Tensor] = []
    old_values: list[torch.Tensor] = []
    privileged_acc: dict[str, list[torch.Tensor]] = {}
    terminal_obs: dict[int, torch.Tensor] = {}
    terminal_goal: dict[int, torch.Tensor] = {}
    reset_flags = torch.ones(B, dtype=torch.bool)  # env.reset() -> fresh episodes

    for t in range(steps):
        obs = ts.observation.to(device)
        goal = None if ts.goal is None else ts.goal.to(device)
        out = agent.act(
            obs, goal, state=state, reset_mask=reset_flags.to(device),
            deterministic_gaze=deterministic_gaze, **act_kwargs,
        )
        learner_action = out["action"]

        t_action = None
        if teacher is not None and label_teacher:
            t_action = teacher.action(ts.observation, ts.info)
            t_gaze = teacher.gaze_targets(ts.observation, ts.info)
            teacher_actions.append(t_action)
            if t_gaze is not None:
                teacher_gaze.append(t_gaze)

        executed = learner_action
        if teacher is not None and intervention_prob > 0.0:
            swap = torch.rand(B, device=learner_action.device) < intervention_prob
            executed = torch.where(swap, t_action.to(learner_action.device), learner_action)
            # The state must advance with the EXECUTED action, not the
            # rejected learner proposal (plan 3.2 invariant 2). act()
            # recorded the sample; re-record what actually happened.
            out["state"] = out["state"].with_action(executed.long())

        next_ts = env.step(executed)
        reward = next_ts.reward.to(device)

        if potential_coef > 0.0 and teacher is not None:
            dist = teacher.distance_to_goal(ts.info)       # D(s_t, g)
            dist_next = teacher.distance_to_goal(next_ts.info)  # D at the returned obs
            if dist is not None and dist_next is not None:
                phi_t = -potential_coef * dist.to(device).float()
                phi_next = -potential_coef * dist_next.to(device).float()
                continuing = ~next_ts.reset_next.to(device)
                shaped = reward + torch.where(
                    continuing, gamma * phi_next - phi_t, torch.zeros_like(reward))
                privileged_acc.setdefault("raw_reward", []).append(reward)
                reward = shaped

        for key, value_info in (next_ts.info or {}).items():
            # terminal_observation is consumed above for value bootstrapping;
            # it is present only on truncation steps and would make the
            # per-step stack ragged.
            if key == "terminal_observation":
                continue
            if isinstance(value_info, torch.Tensor) and value_info.dim() >= 1 \
                    and value_info.shape[0] == B:
                privileged_acc.setdefault(key, []).append(value_info)

        # The step record pairs the INPUT observation (ts) with the OUTCOME
        # of acting in it (next_ts): obs[t] fed the policy that took
        # actions[t]; rewards/flags describe that transition.
        steps_out.append(TimeStepBatch(
            observation=ts.observation, goal=ts.goal,
            reward=next_ts.reward, terminated=next_ts.terminated,
            truncated=next_ts.truncated, reset_next=next_ts.reset_next,
            info=next_ts.info))
        actions_exec.append(executed)
        old_log_prob.append(out["action_log_prob"])
        old_values.append(out["value"])
        if want_bootstrap:
            just_truncated = next_ts.truncated.bool()
            if just_truncated.any():
                term = next_ts.info.get("terminal_observation")
                if term is None:
                    raise ValueError("env adapter must provide info['terminal_observation'] "
                                     "on truncation for value bootstrapping")
                for b in torch.nonzero(just_truncated).flatten().tolist():
                    terminal_obs[t * B + b] = term[b]
                    terminal_goal[t * B + b] = ts.goal[b] if ts.goal is not None else None
        state = out["state"].detach()
        ts = next_ts
        reset_flags = next_ts.reset_next.bool()

    T = steps
    privileged = {}
    for name, lst in privileged_acc.items():
        try:
            privileged[name] = torch.stack(lst, dim=0)
        except RuntimeError:
            pass  # non-uniform shapes: adapter-specific, not batchable

    batch = SequenceBatch.from_timesteps(
        steps_out,
        actions=torch.stack(actions_exec, dim=0),
        initial_state=initial_state,
        teacher_actions=(torch.stack(teacher_actions, dim=0) if teacher_actions else None),
        teacher_gaze=(torch.stack(teacher_gaze, dim=0) if teacher_gaze else None),
        old_log_prob=torch.stack(old_log_prob, dim=0),
        old_values=torch.stack(old_values, dim=0),
        privileged=privileged,
    )

    if want_bootstrap:
        boot = torch.zeros(T, B, device=device)
        if terminal_obs:
            idx = sorted(terminal_obs)
            obs = torch.stack([terminal_obs[i] for i in idx]).to(device)
            has_goal = terminal_goal[idx[0]] is not None
            goal = (torch.stack([terminal_goal[i] for i in idx]).to(device)
                    if has_goal else None)
            vals = []
            CH = 256
            for i in range(0, obs.shape[0], CH):
                out = agent(obs[i:i + CH], goal[i:i + CH] if has_goal else None,
                            stochastic_gaze=False)
                vals.append(out["value"])
            for n, val in zip(idx, torch.cat(vals).tolist()):
                boot[n // B, n % B] = val
        batch.bootstrap_values = boot

    # V of the live state at the cut, for GAE when the chunk ends mid-episode.
    out = agent.act(ts.observation.to(device),
                    None if ts.goal is None else ts.goal.to(device),
                    state=state, reset_mask=reset_flags.to(device),
                    deterministic_gaze=True, **act_kwargs)
    batch.next_value = out["value"]
    return batch
