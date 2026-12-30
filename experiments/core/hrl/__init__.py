"""core/hrl -- the three-stage active-agent training harness.

Implements HierarchicalActiveVisiTraining.md as an architecture-agnostic
pipeline the engine (core/train.py, mode "hrl") drives:

    Stage A  oracle sensory + imitation warmup (offline demos or live oracle)
    Stage B  DAgger distribution correction (learner rollouts, teacher labels)
    Stage C  PPO fine-tuning (critic warmup -> clipped surrogate updates)

Trainers depend only on the adapters in hrl.adapters -- EnvironmentAdapter,
TeacherAdapter, DemoSource -- and on the agent's act()/forward_sequence()/
evaluate_actions() surface (see models/hierarchical_active_agent.py for the
reference implementation). Anything implementing the protocols runs through
the same stages: the closed MC-Conv/SDE agent, dense baselines, future
representation objectives.

Module map:
    batch.py       TimeStepBatch / SequenceBatch / GAE / minibatching
    adapters.py    protocols + NullAgentState + capabilities_of
    objectives.py  ObjectiveTerm registry (the ALLO extension point)
    data.py        ShardStore -- bounded, resumable DAgger aggregation
    rollout.py     vectorized rollout collection (shared by B and C)
    evaluate.py    learner-only evaluation (no oracle actions/gaze/forcing)
    stages.py      the three stage trainers
    controller.py  the A -> B -> C machine: gates, exports, resume state
"""

from .adapters import (  # noqa: F401
    AgentState,
    DemoSource,
    EnvironmentAdapter,
    NullAgentState,
    TeacherAdapter,
    capabilities_of,
)
from .batch import SequenceBatch, TimeStepBatch, generalized_advantages, sequence_minibatches  # noqa: F401
from .objectives import ObjectiveRegistry  # noqa: F401
