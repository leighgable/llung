# Architecture-Agnostic Training Plan for Hierarchical Active-Vision Agents

**Purpose.** Implement Stages A–C as reusable capabilities in an agentic ML research harness: Stage A performs oracle-guided sensory and behavior warmup, Stage B performs DAgger-style distribution correction, and Stage C performs PPO fine-tuning. The harness should support the hierarchical MC-Conv/closed-manifold agent, dense-encoder baselines, continuous-gating ablations, and future representation objectives without stage-specific rewrites.

<callout icon="shield">**Core design rule:** trainers depend on environment, agent, teacher, objective, and batch adapters—not concrete architectures. Advance between stages only when measured gates pass, never merely because an epoch counter expires.</callout>

# 1. Training stages and responsibilities

| Stage | Primary question | Policy being executed | Main outputs |
| :--- | :--- | :--- | :--- |
| **A: Sensory and imitation warmup** | Can the representation support the oracle when sensing and actions are supervised? | Oracle, with scheduled learner-gaze substitution | Initialized sensing stack, gaze policy, actor, recurrent state handling, optional reconstruction head |
| **B: DAgger correction** | Can the learner act and look appropriately in states induced by its own mistakes? | Mostly learner; optional decaying oracle intervention | Aggregated learner-state dataset, corrected actor and gaze policies, learner-only validation checkpoint |
| **C: PPO fine-tuning** | Can the agent improve return and efficiency without forgetting useful oracle behavior? | Learner only | Deployed actor-critic, normalized reward/value statistics, final sensing and closure diagnostics |

## Shared invariants

- Internal gaze operations and external environment actions remain separate policies with separate log-probabilities and losses.
- Oracle observations, full maps, shortest paths, and distances are restricted to the teacher, gaze targets, reward shaping, and optionally the training critic. They must never enter the actor’s observation path.
- All recurrent state is explicit. Rollout workers detach state between steps; trainers reconstruct sequence gradients from the sequence’s initial state and reset flags.
- Every stage uses the same sequence batch format and episode-reset semantics, including for non-recurrent variants.
- Evaluation always runs without oracle actions, oracle gaze, teacher forcing, or privileged actor inputs.

# 2. Harness contracts

## 2.1 Environment adapter

Use a Gymnasium-like interface with explicit termination semantics and a separate privileged teacher interface. Vector environments should return batches, while the adapter hides simulator-specific details.

```python

class EnvironmentAdapter(Protocol):
    observation_spec: ObservationSpec
    action_spec: ActionSpec

    def reset(self, *, seed: int | None = None) -> TimeStepBatch: ...
    def step(self, action: Tensor) -> TimeStepBatch: ...
    def render_observation(self) -> Tensor: ...

class TimeStepBatch:
    observation: Tensor       # (B,C,H,W), or architecture-specific equivalent
    goal: Tensor | None       # (B,G)
    reward: Tensor            # (B,)
    terminated: Tensor        # (B,), terminal MDP state
    truncated: Tensor         # (B,), time-limit/external interruption
    reset_next: Tensor        # (B,), reset before next policy observation
    info: dict                # privileged fields quarantined from the actor

```

`terminated` and `truncated` must remain distinct. PPO bootstraps through truncation but not through a true terminal state. The reset flag applies *before* the next observation, not after the current policy computation.

## 2.2 Agent adapter

```python

class AgentAdapter(Protocol):
    def initial_state(self, batch_size: int, *, device, dtype) -> AgentState: ...

    def act(self, observation, goal, state, reset_mask, *,
            deterministic_action: bool = False,
            deterministic_gaze: bool = True) -> ActOutput: ...

    def forward(self, observation, goal, state, reset_mask = None,
                action = None, **kwargs) -> ForwardOutput: ...

    def evaluate_actions(self, observations, goals, actions,
                         initial_state, reset_mask, **kwargs) -> EvalOutput: ...

class AgentState(Protocol):
    def detach(self) -> AgentState: ...
    def to(self, device) -> AgentState: ...
    def slice(self, indices) -> AgentState: ...

```

Non-recurrent agents return a singleton null state. Dense agents may ignore gaze arguments. Agents with internal sensing expose optional outputs through a capability map rather than trainer-side `isinstance` checks.

```python

capabilities = {
    "recurrent_state": True,
    "gaze_policy": True,
    "gaze_log_prob": True,
    "representation_sequence": True,
    "closure_regularizers": True,
    "privileged_critic": False,
}

```

## 2.3 Teacher adapter

The teacher is a training-only service backed by the shortest-path solver or another expert. It should support batched queries and be versioned alongside the environment layout.

```python

class TeacherAdapter(Protocol):
    def action(self, observation, privileged_state) -> Tensor: ...
    def path(self, privileged_state) -> PathBatch: ...
    def gaze_targets(self, observation, path: PathBatch) -> Tensor | None: ...
    def distance_to_goal(self, privileged_state) -> Tensor | None: ...

```

A `GazeTargetStrategy` chooses visible path waypoints, unexplored route cells, direction-changing junctions, or the forward route frontier. If no gaze teacher exists, return `None`; Stage A/B action imitation must remain usable.

## 2.4 Objective registry

Implement losses as named plugins with required outputs and weight schedules. This is the main extension point for future ALLO/Laplacian representation learning.

```python

class ObjectiveTerm(Protocol):
    name: str
    required_capabilities: set[str]

    def compute(self, *, batch, model_outputs, agent, stage: str) -> Tensor: ...

class ObjectiveRegistry:
    def terms_for(self, stage: str, capabilities: dict) -> list[WeightedObjective]: ...

```

Initial terms are actor behavior cloning, gaze behavior cloning, value loss, PPO clipped loss, entropy, reconstruction/distillation, closure KL, criticality, degeneracy, and operator usage. A later ALLO term can consume `readout_seq`, `agent_states`, actions, and reset masks without changing the stage controller.

# 3. Common batch, state, and checkpoint infrastructure

## 3.1 Canonical sequence batch

```python

SequenceBatch:
    observations       # (T,B,...)
    goals              # (T,B,G) or broadcastable static goal
    actions            # (T,B), action actually executed
    teacher_actions    # (T,B), optional
    teacher_gaze       # (T,B,K,2), optional
    rewards            # (T,B)
    terminated         # (T,B)
    truncated          # (T,B)
    reset_mask         # (T,B), reset before observation[t]
    valid_mask         # (T,B), masks padding after episode completion
    initial_state      # recurrent state before observation[0]
    old_log_prob       # (T,B), populated for PPO
    old_values         # (T,B), populated for PPO
    advantages         # (T,B), populated by GAE
    returns            # (T,B), populated by GAE
    privileged_critic  # optional, never passed to actor

```

Store full episodes or fixed-length sequence chunks with their initial recurrent state. Do not shuffle individual timesteps for recurrent agents. Architecture-specific state is sliced and moved through its adapter, so replay code never accesses field, basin, or GRU tensors directly.

## 3.2 Required state invariants

1. Reset field, basin, fast-weight, environment-memory, previous-action, and gaze state exactly where `reset_mask=1`.
2. When the oracle intervenes in Stage B, record the action actually executed. The next policy step must receive that executed action as `prev_action`, not the learner’s rejected proposal.
3. Rollout `act()` returns detached state. PPO replay recomputes the sequence from its stored initial state.
4. With unchanged weights and deterministic sensing, `evaluate_actions()` must reproduce rollout log-probabilities within numerical tolerance. This is a critical regression test.
5. Privileged critic observations follow a separate data path and are covered by an explicit no-actor-leakage test.

## 3.3 Checkpoint and run manifest

Each checkpoint contains model weights, optimizer and scaler state, parameter-group learning rates, observation/reward normalizers, stage and global-step counters, RNG states, dataset cursor, parent checkpoint, and the full resolved configuration. The run manifest additionally records environment and teacher versions, data seeds, code revision, capability map, objective registry, and stage-gate results.

Resuming must restore the exact stage-specific data position and schedules. Loading weights for a different stage is a `warm_start`, not a resume.

# 4. Stage A — sensory and imitation warmup

## 4.1 Data collection

1. Generate training layouts and episode seeds. Keep separate layout seeds for validation and final evaluation.
2. Execute the shortest-path oracle and store raw actor observations, goals, executed actions, reset flags, teacher actions, shortest paths, optional gaze targets, and optional privileged critic states.
3. Derive normalized gaze targets using the environment’s coordinate adapter. Store the coordinate-transform version with the dataset.
4. Record optional reconstruction targets or dense-teacher features if those objectives are enabled.

## 4.2 Optimization

Train on sequence batches with deterministic SDE integration and initially deterministic gaze. Begin with high teacher-gaze mixing and decay it according to validation performance. Supervise the policy’s *proposed* fixation centers so gaze loss does not vanish under full teacher forcing.

<p align="center">$\mathcal L_A = \mathcal L_{actorBC} + \lambda_g(t)\mathcal L_{gazeBC} + \lambda_r\mathcal L_{recon} + \lambda_d\mathcal L_{distill} + \lambda_{KL}\mathcal L_{KL} + \lambda_c\mathcal L_{crit} + \lambda_u\mathcal L_{usage}$</p>

Use hard-forward/straight-through discrete selection where applicable. Keep optional stochastic sensing and adaptive fixation counts disabled. The critic can be initialized here, but it is not required.

## 4.3 Stage A evaluation and gates

| Evaluation | Purpose | Example gate |
| :--- | :--- | :--- |
| Held-out teacher-action accuracy | Actor supervision quality | Task-specific minimum, reported with confidence intervals across seeds |
| Oracle episodes replayed with learned gaze | Sensing policy quality independent of learner-induced states | Minimum success or path-efficiency threshold |
| Learner-only validation episodes | Initial closed-loop competence | Nonzero or specified baseline success; no requirement to match the oracle yet |
| Reconstruction/distillation and closure metrics | Detect representation or operator collapse | Stable validation loss; no single-regime monopoly unless justified by the task |

Export `stage_a_best` using learner-only validation return as the primary selection metric, with action accuracy and gaze error as diagnostics. If oracle-gaze performance is poor, remain in Stage A rather than expecting DAgger or PPO to repair a sensing bottleneck.

# 5. Stage B — DAgger distribution correction

## 5.1 Iteration loop

1. Load `stage_a_best` and create or resume an aggregated DAgger dataset.
2. Roll out the learner on training layouts. Query the teacher for the correct action and optional gaze target at **every visited state**, even when the learner makes a mistake.
3. Optionally execute a mixture of learner and oracle actions early in training. Decay oracle intervention independently from teacher-gaze mixing.
4. Store the action actually executed, full reset information, and initial recurrent state for each sequence.
5. Append the new shard to the aggregated dataset and train with actor/gaze imitation losses plus the enabled regularizers.
6. Evaluate with no teacher intervention and advance only after the learner-only gate passes.

## 5.2 Dataset management

Use bounded per-iteration shards or reservoir sampling rather than allowing unbounded memory growth. Retain some earlier shards to prevent catastrophic forgetting, while optionally weighting recent learner states more strongly. Record which policy checkpoint generated each shard.

Do not replace learner trajectories with fresh oracle trajectories during optimization; that recreates Stage A and removes DAgger’s distribution correction. The teacher supplies labels for the learner’s states, not a new state distribution.

## 5.3 Diagnostics and gates

- Learner-only success, path efficiency, collision/failure rate, and episodes per improvement.
- DAgger correction rate: fraction of visited states where learner and oracle actions disagree.
- Distribution coverage: visited-cell entropy, distance from the oracle route, and recovery behavior after deviation.
- Gaze error and relevant-region hit rate on learner-visited states.
- Validation performance across several seeds and previously unseen layouts.

Advance when learner-only performance has stabilized above the configured threshold and additional DAgger shards no longer materially reduce correction rate or validation loss. Export `stage_b_best` and its aggregated dataset manifest.

# 6. Stage C — PPO fine-tuning

## 6.1 Initialization and critic warmup

Initialize actor and sensing from `stage_b_best`. Initialize or recalibrate the critic using learner rollouts without updating the actor or sensing stack. This prevents a poorly calibrated critic from producing large, misleading advantages at the start of PPO.

Use learner-only rollouts. The oracle may provide potential-based distances and optional auxiliary labels, but it does not select executed actions.

## 6.2 Rollout collection

1. Run vectorized environments for a fixed rollout length, preserving episode state across chunk boundaries.
2. Store actions, old log-probabilities, old values, rewards, terminated/truncated flags, reset masks, and initial recurrent state.
3. Compute potential-based shaping only through the reward adapter: $r'_t=r_t+\gamma\Phi(s_{t+1})-\Phi(s_t)$, with $\Phi(s)=-D(s,g)$ when oracle distance is available.
4. Compute GAE with correct terminal and truncation bootstrapping. Store normalized advantages while keeping raw returns for value diagnostics.

## 6.3 Update

```python

for minibatch in sequence_minibatches(rollout_batch):
    output = agent.evaluate_actions(
        minibatch.observations,
        minibatch.goals,
        minibatch.actions,
        initial_state=minibatch.initial_state.detach(),
        reset_mask=minibatch.reset_mask,
        deterministic_gaze=True,
        criticality=False,
    )
    ratio = exp(output.action_log_prob - minibatch.old_log_prob)
    ppo = clipped_surrogate(ratio, minibatch.advantages, clip_epsilon)
    loss = (
        -ppo
        + value_coef * value_loss(output.values, minibatch.returns)
        - entropy_coef * output.action_entropy.mean()
        + bc_weight(step) * auxiliary_actor_bc(output, minibatch)
        + gaze_weight(step) * auxiliary_gaze_bc(output, minibatch)
        + closure_weight * closure_regularization(output)
    )
    optimizer_step_with_gradient_clipping(loss)

```

Begin with deterministic gaze, fixed fixation counts, and frozen or low-learning-rate sensing parameters. Only unfreeze them after actor-critic updates are stable. Do not include stochastic gaze or internal operator log-probabilities in the PPO action ratio without a deliberate joint-policy objective.

## 6.4 Parameter groups and schedules

| Group | Initial treatment | Later treatment |
| :--- | :--- | :--- |
| Actor and environment GRU | Full PPO learning rate | Continue with gradient clipping and KL monitoring |
| Critic | Warm up first; optional privileged inputs | Track explained variance and scale learning rate if value error dominates |
| MC-Conv and field encoder | Frozen or reduced learning rate | Unfreeze only if PPO is stable and validation return does not regress |
| Closed SDE and gaze policy | Deterministic; auxiliary supervision decays slowly | Optional later stochastic exploration under a separate objective |

The total update objective is:

<p align="center">$\mathcal L_C = \mathcal L_{PPO} + c_v\mathcal L_V - c_e\mathcal H + \lambda_{BC}(t)\mathcal L_{BC} + \lambda_g(t)\mathcal L_{gaze} + \lambda_{closure}\mathcal L_{closure}$</p>

Decay auxiliary behavior cloning rather than removing it abruptly if PPO forgets the oracle’s recovery behavior. Monitor policy KL, clip fraction, gradient norms, value explained variance, and action entropy in addition to return.

## 6.5 Stage C gates and export

Evaluate periodically on held-out layouts without oracle inputs. Export the checkpoint with the best validation task metric subject to compute and stability constraints. Useful gates are improvement over `stage_b_best`, stable performance across several evaluation seeds, acceptable wall-clock/sample cost, and no major degradation under closure-lesion diagnostics.

# 7. Stage controller and resumability

```

A_COLLECT -> A_TRAIN -> A_EVALUATE
          -> B_COLLECT -> B_TRAIN -> B_EVALUATE -> (loop or advance)
          -> C_CRITIC_WARMUP -> C_ROLLOUT -> C_UPDATE -> C_EVALUATE
          -> EXPORT

```

Each transition is idempotent. A rerun after failure must not duplicate DAgger shards, advance schedules twice, or silently reuse data generated by a different teacher/environment version. Every stage accepts an explicit parent checkpoint and can be skipped only by configuration.

# 8. Configuration skeleton

```yaml

experiment:
  name: active_grid_navigation
  seed: 0
  environment_id: grid_v1
  teacher_id: shortest_path_v1
  agent_factory: hierarchical_active_agent

agent:
  variant: closed_mc_sde       # dense_gru, continuous_gate, closed_mc_sde, ...
  capabilities:
    recurrent_state: true
    gaze_policy: true
    closure_regularizers: true

stage_a:
  oracle_episodes: 10000       # example starting point, not a universal default
  sequence_length: 32
  batch_size: 32
  teacher_gaze_mix: [1.0, 0.0]
  deterministic_gaze: true
  gates:
    min_validation_success: null
    max_validation_gaze_error: null

stage_b:
  iterations: null             # stop by gate, not by this field alone
  learner_episodes_per_iteration: 256
  oracle_action_probability: [0.5, 0.0]
  aggregated_shards: 20
  gates:
    min_validation_success: null
    correction_rate_plateau: true

stage_c:
  total_environment_steps: null
  rollout_length: 128
  ppo_epochs: 4
  minibatches: 4
  clip_epsilon: 0.2
  gamma: 0.99
  gae_lambda: 0.95
  freeze_sensing_steps: 0
  auxiliary_bc_weight: [0.1, 0.0]
  deterministic_gaze: true
  criticality_during_update: false

evaluation:
  layouts: held_out_v1
  episodes_per_seed: 100
  seeds: [0, 1, 2]
  oracle_allowed: false

```

All thresholds and schedules are experiment metadata. The harness should reject silently missing gates when stage transitions are configured as automatic.

# 9. Evaluation and ablation matrix

Run the same stage pipeline for each applicable variant with matched environment steps and evaluation layouts:

- Fully closed active agent.
- Dense-frame encoder plus environment GRU.
- Active MC-Conv without the manifold field.
- Continuous-gated SDE without discrete operators.
- Closed SDE without persistent field state.
- Oracle-gaze and random-gaze controls.

## Metrics by stage

| Category | Metrics |
| :--- | :--- |
| Task | Success, path efficiency/SPL where appropriate, collisions, return, recovery after route deviation |
| Training efficiency | Environment steps, oracle queries, DAgger shards, optimizer updates, wall-clock time |
| Sensing efficiency | Fixations per observation, MC samples, relevant-region hit rate, revisit rate, latency and memory |
| Closure | Operator usage, switching rate, Write coverage, Explore response, field persistence, performance under operator/frozen-basin lesions |
| PPO health | Approximate KL, clip fraction, entropy, value explained variance, gradient norms, reward scale |

# 10. Implementation work packages and tests

## WP1 — Core contracts and sequence engine

Implement environment/agent/teacher adapters, state slicing and detachment, canonical batches, vectorized resets, sequence minibatching, and run manifests. Test terminal versus truncated bootstrapping, reset placement, previous-action correctness, replay log-probability agreement, and privileged-information isolation.

## WP2 — Stage A trainer

Implement oracle collection, gaze-target strategies, scheduled teacher-gaze mixing, objective registration, and Stage A evaluation. Test that full teacher forcing does not zero the proposed-gaze loss and that a dense agent can run through the same trainer with null gaze outputs.

## WP3 — Stage B trainer

Implement DAgger shard aggregation, mixed-execution policies, teacher labeling on learner states, and learner-only gates. Test that executed actions—not rejected learner proposals—enter `prev_action`, and that resume does not duplicate shards.

## WP4 — Stage C trainer

Implement critic warmup, recurrent PPO replay, GAE, clipped updates, parameter groups, auxiliary losses, and checkpoint selection. Test PPO ratio reconstruction, sequence-boundary state continuity, truncation bootstrapping, and frozen-parameter guarantees.

## WP5 — Evaluation and future objectives

Implement the ablation runner, closure lesions, efficiency profiling, and objective-plugin documentation. Add a synthetic dummy objective consuming representation sequences to prove that ALLO can later be registered without modifying Stages A–C.

# 11. Recommended implementation order

1. Build the canonical sequence batch and reset tests first; most recurrent RL errors originate there.
2. Make a dense-encoder baseline pass through all three stages before adding the closed active agent.
3. Run the closed agent through Stage A with oracle gaze and deterministic dynamics.
4. Enable learned gaze and DAgger only after oracle-gaze sensing is adequate.
5. Start PPO with frozen sensing and a warmed critic, then selectively unfreeze components based on validation evidence.
6. Add stochastic gaze, adaptive fixation counts, and ALLO only after the deterministic pipeline is stable and measurable.

This ordering keeps the research harness reusable while ensuring that failures can be attributed to representation learning, imitation distribution shift, RL optimization, or closure dynamics rather than to interactions among all four.
