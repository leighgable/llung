"""hrl/adapters.py -- the contracts between trainers and worlds.

Trainers never see a concrete environment, teacher, or agent state; they
see these protocols (HierarchicalActiveVisiTraining.md 2). Adapters hide
simulator specifics (genesis subprocess, dataset files, toy grids).

EnvironmentAdapter contract:
    * Vectorized: reset()/step() return TimeStepBatch with B = num_envs.
    * AUTO-RESET: after terminated OR truncated the adapter resets the
      affected envs internally and reports reset_next=1; the next
      observation in the stream belongs to the new episode. This is what
      makes reset_mask[t+1] == ended[t] hold everywhere downstream.
    * Privileged data (maps, positions, oracle internals) lives in
      TimeStepBatch.info and SequenceBatch.privileged. It feeds the
      teacher, reward shaping, and (optionally) the critic -- never the
      actor. Adapters MUST NOT copy privileged fields into observations
      or goals.

TeacherAdapter contract:
    * Training-only. Evaluation never calls it to steer the agent.
    * Every method may return None where a capability is absent; action
      imitation must remain usable without gaze targets.

AgentState contract:
    * Explicit per-episode state; rollout code detaches between steps and
      trainers replay sequences from `initial_state` + reset flags.
    * to_dict()/from_dict() enable shard storage and device moves of
      stacked states. from_dict receives tensors for ONE batch row-slice;
      the implementation reshapes to its own layout.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import torch


@runtime_checkable
class AgentState(Protocol):
    """Explicit recurrent state. All implementations must be detached by
    rollout workers between steps (`.detach()`), sliceable across vector
    envs (`.slice(indices)`), and movable across devices (`.to`)."""

    def detach(self) -> "AgentState": ...
    def to(self, device) -> "AgentState": ...
    def slice(self, indices) -> "AgentState": ...
    def to_dict(self) -> dict[str, torch.Tensor]: ...

    @classmethod
    def from_dict(cls, tensors: dict[str, torch.Tensor]) -> "AgentState": ...

    def with_action(self, action) -> "AgentState":
        """Re-record the EXECUTED action after oracle intervention rejected
        the sample (rollout collectors call this only when intervening)."""
        ...


class NullAgentState:
    """The singleton state for non-recurrent agents. Truthiness is False,
    so `if state.initial_state is not None` stays meaningful while
    `initial_state or NULL_STATE` yields a state with no-op methods."""

    _instance: "NullAgentState | None" = None

    def __new__(cls) -> "NullAgentState":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __bool__(self) -> bool:
        return False

    def detach(self) -> "NullAgentState":
        return self

    def to(self, device) -> "NullAgentState":
        return self

    def slice(self, indices) -> "NullAgentState":
        return self

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {}

    @classmethod
    def from_dict(cls, tensors) -> "NullAgentState":
        return cls()

    def with_action(self, action) -> "NullAgentState":
        return self


NULL_STATE = NullAgentState()


def stack_states(states: Sequence[AgentState]) -> AgentState:
    """Concatenate per-shard initial states along a leading batch dim.
    All states must share an implementation (same to_dict keys)."""
    states = [s for s in states if s is not None]
    if not states:
        return NULL_STATE
    first = states[0]
    if not any(first.to_dict()):  # NullAgentState and friends
        return first
    keys = first.to_dict().keys()
    for s in states[1:]:
        if s.to_dict().keys() != keys:
            raise ValueError("cannot stack agent states with different fields")
    merged = {k: torch.cat([s.to_dict()[k] for s in states], dim=0) for k in keys}
    return type(first).from_dict(merged)


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """Vectorized, auto-resetting environment (see module docstring)."""

    num_envs: int
    max_episode_steps: int
    version: str

    def reset(self, *, seed: Optional[int] = None) -> "TimeStepBatch": ...
    def step(self, action: torch.Tensor) -> "TimeStepBatch": ...
    def close(self) -> None: ...


@runtime_checkable
class TeacherAdapter(Protocol):
    """Training-only expert: labels actions/gaze and distances on any
    visited state. Never steers evaluation."""

    version: str

    def action(self, observation: torch.Tensor, privileged: dict) -> torch.Tensor: ...
    def gaze_targets(self, observation: torch.Tensor, privileged: dict) -> Optional[torch.Tensor]: ...
    def distance_to_goal(self, privileged: dict) -> Optional[torch.Tensor]: ...


@runtime_checkable
class DemoSource(Protocol):
    """Offline oracle demonstrations for Stage A (e.g. the torus .pt).
    Yields canonical SequenceBatches with teacher labels already attached."""

    def sample_sequences(self, n: int, step: int) -> "SequenceBatch": ...
    def holdout(self) -> "SequenceBatch": ...


# ------------------------------------------------------------- capabilities

DEFAULT_CAPABILITIES = {
    "recurrent_state": True,        # initial_state/act carry explicit state
    "gaze_policy": False,           # proposes fixation centers
    "gaze_log_prob": False,        # gaze is a stochastic policy with log-probs
    "representation_sequence": False,  # exposes readout_seq for future ALLO terms
    "closure_regularizers": False,  # closure_kl/crit/usage outputs
    "privileged_critic": False,     # critic consumes privileged inputs
    "sde_routing": False,           # honors stochastic_sde/write_gate forward kwargs
}


def capabilities_of(agent: Any) -> dict[str, bool]:
    """The agent's capability map. An agent may declare `capabilities`
    explicitly; otherwise infer the cheap signals (the gaze/closure flags
    are asserted again by the stage trainers when outputs are missing --
    a mismatch fails loudly there, not silently here)."""
    declared = getattr(agent, "capabilities", None)
    caps = dict(DEFAULT_CAPABILITIES)
    if isinstance(declared, dict):
        for key in caps:
            if key in declared:
                caps[key] = bool(declared[key])
    caps["recurrent_state"] = callable(getattr(agent, "initial_state", None))
    caps["gaze_policy"] = bool(declared.get("gaze_policy")) if isinstance(declared, dict) \
        else hasattr(agent, "gaze_policy")
    return caps


def require_capabilities(caps: dict[str, bool], needed: set[str], where: str) -> None:
    missing = sorted(k for k in needed if not caps.get(k))
    if missing:
        raise ValueError(f"{where} requires capabilities {missing}; "
                         f"agent declares {sorted(k for k, v in caps.items() if v)}")
