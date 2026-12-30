"""hrl/batch.py -- canonical sequence batches and GAE.

The format every stage trains on (HierarchicalActiveVisiTraining.md 3.1).
One SequenceBatch is (T, B): T timesteps of B parallel sequences sharing a
recurrent initial state. Sequences are never shuffled by timestep for
recurrent agents -- only whole sequences (the B dimension) are minibatched.

Reset semantics (the source of most recurrent-RL bugs, hence fixed here):

    reset_mask[t] = 1  -> observation[t] starts a NEW episode; the agent
                          must reset its recurrent state BEFORE consuming it.
    terminated[t] = 1  -> MDP terminal after action[t]; no bootstrap.
    truncated[t]  = 1  -> external interruption (time limit) after action[t];
                          bootstrap from the final state's value. The final
                          observation itself is NOT in the stream (the
                          environment reset before observation[t+1]); its
                          value is carried by `bootstrap_values[t]`.

Invariant tying them together: reset_mask[t+1] == 1 whenever the episode
ended at t (terminated or truncated). Enforced by from_timesteps().
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Iterator, Optional

import torch


@dataclass
class TimeStepBatch:
    """One vectorized environment step (B parallel envs)."""

    observation: torch.Tensor                    # (B,C,H,W)
    goal: Optional[torch.Tensor]                 # (B,G) or None
    reward: torch.Tensor                         # (B,)
    terminated: torch.Tensor                     # (B,) bool
    truncated: torch.Tensor                      # (B,) bool
    reset_next: torch.Tensor                     # (B,) bool: reset BEFORE the next obs
    info: dict = field(default_factory=dict)     # privileged; never an actor input


@dataclass
class SequenceBatch:
    """(T,B) sequence chunk with explicit recurrent state and teacher labels."""

    observations: torch.Tensor                   # (T,B,C,H,W)
    goals: Optional[torch.Tensor]                # (T,B,G) or None
    actions: torch.Tensor                        # (T,B) action actually EXECUTED
    rewards: torch.Tensor                        # (T,B)
    terminated: torch.Tensor                     # (T,B) bool
    truncated: torch.Tensor                      # (T,B) bool
    reset_mask: torch.Tensor                     # (T,B) bool: reset BEFORE observations[t]
    valid_mask: torch.Tensor                     # (T,B) bool: 0 = padding after completion
    initial_state: Any = None                    # AgentState before observations[0]
    teacher_actions: Optional[torch.Tensor] = None    # (T,B) optional
    teacher_gaze: Optional[torch.Tensor] = None       # (T,B,K,2) optional
    old_log_prob: Optional[torch.Tensor] = None       # (T,B) PPO
    old_values: Optional[torch.Tensor] = None         # (T,B) PPO
    bootstrap_values: Optional[torch.Tensor] = None   # (T,B) V(final obs) at truncated steps
    next_value: Optional[torch.Tensor] = None         # (B,) V(live state) when the chunk was cut
    advantages: Optional[torch.Tensor] = None         # (T,B) filled by GAE
    returns: Optional[torch.Tensor] = None            # (T,B) filled by GAE
    privileged: dict = field(default_factory=dict)    # critic-only path, never the actor

    # ---------------------------------------------------------------- shapes

    @property
    def T(self) -> int:
        return int(self.actions.shape[0])

    @property
    def B(self) -> int:
        return int(self.actions.shape[1])

    @property
    def numel(self) -> int:
        return int(self.valid_mask.sum())

    # ------------------------------------------------------------- transforms

    @staticmethod
    def _map_value(v, fn):
        if isinstance(v, torch.Tensor):
            return fn(v)
        if isinstance(v, dict):
            return {k: SequenceBatch._map_value(x, fn) for k, x in v.items()}
        return v

    def _map_tensors(self, fn, exclude: tuple = ("initial_state",)):
        """Apply fn to every tensor field (incl. nested `privileged`),
        rebuilding the dataclass. `initial_state` is an AgentState and
        `next_value` is (B,) not (T,B,...) -- callers handle both."""
        mapped = {f.name: self._map_value(getattr(self, f.name), fn)
                  for f in fields(self) if f.name not in exclude}
        return replace(self, **mapped)

    def to(self, device) -> "SequenceBatch":
        moved = self._map_tensors(lambda t: t.to(device))
        state = self.initial_state.to(device) if self.initial_state is not None else None
        return replace(moved, initial_state=state)

    def detach(self) -> "SequenceBatch":
        moved = self._map_tensors(lambda t: t.detach())
        state = self.initial_state.detach() if self.initial_state is not None else None
        return replace(moved, initial_state=state)

    def slice_batch(self, indices) -> "SequenceBatch":
        """Slice the B dimension (whole sequences stay intact). Tensor fields
        -- including `privileged` -- are indexed at dim 1; `next_value` is
        (B,) and indexes dim 0; the recurrent state is sliced through its
        adapter."""
        idx = torch.as_tensor(indices, device=self.actions.device)
        sliced = self._map_tensors(lambda t: t.index_select(1, idx),
                                   exclude=("initial_state", "next_value"))
        next_value = None
        if self.next_value is not None:
            next_value = self.next_value.index_select(0, idx.to(self.next_value.device))
        state = self.initial_state.slice(idx) if self.initial_state is not None else None
        return replace(sliced, initial_state=state, next_value=next_value)

    def cat_time(self, other: "SequenceBatch") -> "SequenceBatch":
        """Append another chunk with the same B (continuation in time).
        initial_state comes from `self`; per-step fields concatenate."""
        if self.B != other.B:
            raise ValueError(f"B mismatch: {self.B} vs {other.B}")
        if self.initial_state is None or other.initial_state is None:
            raise ValueError("cat_time needs both initial states (state carried across the seam)")
        def cat(a, b):
            if a is None and b is None:
                return None
            if a is None or b is None:
                raise ValueError("field present on one side only")
            return torch.cat([a, b], dim=0)
        fields = {}
        for name in ("observations", "actions", "rewards", "terminated", "truncated",
                     "reset_mask", "valid_mask", "teacher_actions", "teacher_gaze",
                     "old_log_prob", "old_values", "bootstrap_values", "advantages",
                     "returns"):
            fields[name] = cat(getattr(self, name), getattr(other, name))
        goals = cat(self.goals, other.goals)
        priv = {k: torch.cat([self.privileged[k], other.privileged[k]], dim=0)
                for k in self.privileged}
        next_value = other.next_value
        return replace(self, goals=goals, initial_state=self.initial_state,
                       privileged=priv, next_value=next_value, **fields)

    @classmethod
    def from_timesteps(
        cls,
        steps: list[TimeStepBatch],
        *,
        actions: torch.Tensor,
        initial_state: Any = None,
        teacher_actions: Optional[torch.Tensor] = None,
        teacher_gaze: Optional[torch.Tensor] = None,
        old_log_prob: Optional[torch.Tensor] = None,
        old_values: Optional[torch.Tensor] = None,
        privileged: Optional[dict] = None,
    ) -> "SequenceBatch":
        """Stack per-step TimeStepBatches into a (T,B) SequenceBatch.

        reset_mask is DERIVED: observation[t] starts a new episode iff the
        previous step asked for a reset (reset_next) -- or t == 0, where the
        caller's env.reset() guarantees fresh episodes. The invariant
        reset_mask[t+1] == reset_next[t] is asserted, not assumed.
        """
        if not steps:
            raise ValueError("from_timesteps needs at least one step")
        T, B = len(steps), steps[0].observation.shape[0]
        if actions.shape != (T, B):
            raise ValueError(f"actions must be (T,B)={(T, B)}, got {tuple(actions.shape)}")

        obs = torch.stack([s.observation for s in steps])
        goals = None
        if steps[0].goal is not None:
            goals = torch.stack([s.goal for s in steps])
        rewards = torch.stack([s.reward for s in steps])
        terminated = torch.stack([s.terminated for s in steps]).bool()
        truncated = torch.stack([s.truncated for s in steps]).bool()
        reset_next = torch.stack([s.reset_next for s in steps]).bool()

        reset_mask = torch.zeros(T, B, dtype=torch.bool)
        reset_mask[0] = True  # env.reset() preceded observation[0]
        if T > 1:
            reset_mask[1:] = reset_next[:-1]
        # Invariant: an episode ending at t means a fresh episode at t+1.
        ended = terminated | truncated
        if T > 1 and not torch.equal(reset_mask[1:], ended[:-1]):
            raise ValueError(
                "reset invariant violated: reset_mask[t+1] must equal "
                "terminated[t] | truncated[t] (adapters must auto-reset)"
            )
        return cls(
            observations=obs,
            goals=goals,
            actions=actions,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
            reset_mask=reset_mask,
            valid_mask=torch.ones(T, B, dtype=torch.bool),
            initial_state=initial_state,
            teacher_actions=teacher_actions,
            teacher_gaze=teacher_gaze,
            old_log_prob=old_log_prob,
            old_values=old_values,
            privileged=dict(privileged or {}),
        )


# ----------------------------------------------------------------------- GAE


def generalized_advantages(
    batch: SequenceBatch,
    values: torch.Tensor,
    next_value: torch.Tensor,
    *,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE(lambda) with correct terminal/truncation bootstrapping.

    values:     (T,B) V(observations[t]) from the OLD policy (rollout time).
    next_value: (B,) V of the live state when the chunk was CUT mid-episode
                (no terminal/truncation at T-1).

    Backward recursion A[t] = delta[t] + gamma*lam*A[t+1]*same_episode[t+1]:
    terminated steps fold the zero-bootstrap into delta itself, so credit
    still flows INTO them from earlier same-episode steps; a reset boundary
    (truncation/reset) stops the flow because A[t+1] then belongs to a new
    episode -- the truncated step's own delta already carries the terminal
    bootstrap from `bootstrap_values`.
    """
    T, B = values.shape
    device, dtype = values.device, values.dtype
    rewards = batch.rewards.to(dtype)
    terminated = batch.terminated.to(device)
    truncated = batch.truncated.to(device)
    reset_mask = batch.reset_mask.to(device)

    same_next = torch.zeros(T, B, dtype=torch.bool, device=device)
    if T > 1:
        same_next[:-1] = ~reset_mask[1:]

    v_next = torch.zeros(T, B, dtype=dtype, device=device)
    if T > 1:
        v_next[:-1] = torch.where(same_next[:-1], values[1:], torch.zeros_like(values[1:]))
    # Truncated steps bootstrap the FINAL state's value (not in the stream).
    if batch.bootstrap_values is not None:
        v_next = torch.where(truncated, batch.bootstrap_values.to(device=device, dtype=dtype), v_next)
    # Chunk cut mid-episode: bootstrap the collector's value of the live state.
    last_open = ~(terminated[-1] | truncated[-1])
    v_next[-1] = torch.where(last_open, next_value.to(device=device, dtype=dtype), v_next[-1])
    # True terminals never bootstrap.
    v_next = torch.where(terminated, torch.zeros_like(v_next), v_next)

    delta = rewards + gamma * v_next - values
    adv = torch.zeros(T, B, dtype=dtype, device=device)
    running = torch.zeros(B, dtype=dtype, device=device)
    for t in range(T - 1, -1, -1):
        running = delta[t] + gamma * lam * running * same_next[t].to(dtype)
        adv[t] = running
    returns = adv + values
    return adv, returns


def sequence_minibatches(batch: SequenceBatch, k: int,
                         generator: Optional[torch.Generator] = None) -> Iterator[SequenceBatch]:
    """Split a (T,B) batch into k whole-sequence minibatches (B shuffled,
    time never shuffled)."""
    k = max(1, min(int(k), batch.B))
    perm = torch.randperm(batch.B, generator=generator)
    bounds = [round(i * batch.B / k) for i in range(k + 1)]
    for i in range(k):
        lo, hi = bounds[i], bounds[i + 1]
        if hi > lo:
            yield batch.slice_batch(perm[lo:hi])
