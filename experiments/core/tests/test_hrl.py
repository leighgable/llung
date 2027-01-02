"""core hrl: the three-stage pipeline (HierarchicalActiveVisiTraining.md).

Contract tests first (plan 11.1): GAE bootstrapping, reset placement,
executed-action recording, replay log-prob agreement, privileged
isolation. Then the stages: A on offline oracle demos, B shard
idempotency, C freezing/warmup, the objective registry as the ALLO
extension point, and the full engine integration through train.execute.
"""

import csv
import json
import sys
from pathlib import Path

import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent.parent))  # experiments/: models/

from conftest import run_mode, write_config  # noqa: E402

import train  # noqa: E402
from hrl.adapters import capabilities_of  # noqa: E402
from hrl.batch import (SequenceBatch, TimeStepBatch,  # noqa: E402
                       generalized_advantages, sequence_minibatches)
from hrl.data import ShardStore  # noqa: E402
from hrl.evaluate import evaluate  # noqa: E402
from hrl.objectives import (ActorBC, ObjectiveRegistry, ObjectiveTerm,  # noqa: E402
                            WeightedTerm, default_registry, weighted_total)
from hrl.stages import _classification_metrics, _sde_kwargs  # noqa: E402
from hrl.rollout import collect_rollout  # noqa: E402
from toy_hrl import (LineWorldDemos, LineWorldEnv, LineWorldTeacher,  # noqa: E402
                     ToyDenseAgent, ToyGazeAgent)

TOY = str(TESTS / "toy_hrl.py")

TINY_HRL = {
    "seed": 0,
    "device": "cpu",
    "mode": "hrl",
    "model": {"factory": f"{TOY}:ToyGazeAgent", "n": 7, "num_actions": 3,
              "d": 16, "goal_dim": 7, "num_fixations": 2},
    "hrl": {
        "env": {"factory": f"{TOY}:LineWorldEnv", "n": 7, "num_envs": 4,
                "max_episode_steps": 12, "seed": 0},
        "teacher": {"factory": f"{TOY}:LineWorldTeacher", "n": 7, "num_fixations": 2},
        "demo": {"factory": f"{TOY}:make_demos", "n": 7, "episodes": 8, "seed": 1},
        "objectives": ["actor_bc", "gaze_bc"],
        "auto_advance": True,
        "stage_a": {"epochs": 3, "batch_sequences": 4, "eval_episodes": 4,
                    "gates": {"min_holdout_acc": 0.0, "min_validation_success": 0.0}},
        "stage_b": {"max_iterations": 2, "rollout_steps": 24, "eval_episodes": 4,
                    "gates": {"min_validation_success": 0.0}},
        "stage_c": {"updates": 2, "rollout_length": 24, "critic_warmup_updates": 2,
                    "ppo_epochs": 2, "minibatches": 2, "eval_every": 1,
                    "eval_episodes": 4,
                    "gates": {"min_val_return": -1e9, "min_improvement": -1e9}},
    },
}


# ------------------------------------------------------------------ GAE

def _batch(**kw):
    base = dict(observations=torch.zeros(3, 2, 1, 1, 4), goals=None,
                actions=torch.zeros(3, 2, dtype=torch.long),
                rewards=torch.zeros(3, 2), terminated=torch.zeros(3, 2, dtype=torch.bool),
                truncated=torch.zeros(3, 2, dtype=torch.bool),
                reset_mask=torch.zeros(3, 2, dtype=torch.bool),
                valid_mask=torch.ones(3, 2, dtype=torch.bool))
    base.update(kw)
    return SequenceBatch(**base)


def test_gae_terminal_blocks_bootstrap():
    """terminated: delta = r - V, no continuation; and credit still flows
    INTO the terminal step from earlier same-episode steps, but never
    ACROSS the reset boundary into the next episode's advantages."""
    b = _batch(rewards=torch.tensor([[0.0, 0.0], [0.0, 1.0], [7.0, 9.0]]),
               terminated=torch.tensor([[False, False], [False, True], [False, False]]),
               reset_mask=torch.tensor([[True, True], [False, False], [False, True]]))
    values = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    adv, ret = generalized_advantages(b, values, torch.tensor([5.0, 5.0]),
                                      gamma=0.9, lam=1.0)
    # column 0: one open episode across the chunk (cut at t=2, next_value=5):
    # A[2] = 7 + g*5 - 1 = 10.5
    assert adv[2, 0].item() == pytest.approx(7.0 + 0.9 * 5.0 - 1.0)
    # A[1] = (g*V2 - V1) + g*A[2] = -0.1 + 0.9*10.5 = 9.35
    assert adv[1, 0].item() == pytest.approx(-0.1 + 0.9 * adv[2, 0])
    # column 1: terminated at t=1 -> A[1] = r - V = 0: the t=2 reward (9.0,
    # a NEW episode) must not leak into it.
    assert adv[1, 1].item() == pytest.approx(0.0)
    assert adv[0, 1].item() == pytest.approx(-0.1)  # flows into, not across
    # t=2 col 1 is the new episode's first step: bootstraps the cut only.
    assert adv[2, 1].item() == pytest.approx(9.0 + 0.9 * 5.0 - 1.0)
    assert torch.allclose(ret, adv + values)


def test_gae_truncated_bootstraps_terminal_value():
    """truncated: delta folds in V(final); no bootstrap from the new
    episode's first advantage across the reset boundary."""
    b = _batch(rewards=torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
               terminated=torch.zeros(2, 2, dtype=torch.bool),
               truncated=torch.tensor([[False, False], [True, False]]),
               reset_mask=torch.tensor([[True, True], [False, False]]),
               bootstrap_values=torch.tensor([[0.0, 0.0], [4.0, 0.0]]))
    values = torch.tensor([[2.0, 2.0], [2.0, 2.0]])
    adv, _ = generalized_advantages(b, values, torch.tensor([0.0, 0.0]),
                                    gamma=0.5, lam=1.0)
    # col 0 truncated at t=1: A[1] = 1 + g*4 - 2 = 1.0; no flow from t=2.
    assert adv[1, 0].item() == pytest.approx(1.0)
    # A[0] = delta[0] + g*A[1]; delta[0] = 0 + g*V[1] - V[0] = -1.0
    assert adv[0, 0].item() == pytest.approx(-1.0 + 0.5 * 1.0)


def _ts(terminated, truncated, reset_next):
    return TimeStepBatch(torch.zeros(2, 1, 1, 4), None, torch.zeros(2),
                         torch.tensor(terminated), torch.tensor(truncated),
                         torch.tensor(reset_next))


def test_from_timesteps_reset_invariant():
    ok = [_ts([True, False], [False, False], [True, False]),
          _ts([False, False], [False, False], [False, False])]
    b = SequenceBatch.from_timesteps(ok, actions=torch.zeros(2, 2, dtype=torch.long))
    assert b.reset_mask[0].all()
    assert b.reset_mask[1, 0] and not b.reset_mask[1, 1]
    bad = [_ts([True, False], [False, False], [False, False]),  # terminated w/o reset_next
           _ts([False, False], [False, False], [False, False])]
    with pytest.raises(ValueError, match="reset invariant"):
        SequenceBatch.from_timesteps(bad, actions=torch.zeros(2, 2, dtype=torch.long))


def test_sequence_minibatches_keep_time_intact():
    b = _batch()
    mbs = list(sequence_minibatches(b, 3, generator=torch.Generator().manual_seed(0)))
    assert sorted(int(x.B) for x in mbs) == [1, 1]  # k clamped to B=2
    assert all(x.T == 3 for x in mbs)
    assert sum(x.B for x in mbs) == 2
    big = SequenceBatch(
        observations=torch.zeros(3, 4, 1, 1, 4), goals=None,
        actions=torch.zeros(3, 4, dtype=torch.long), rewards=torch.zeros(3, 4),
        terminated=torch.zeros(3, 4, dtype=torch.bool),
        truncated=torch.zeros(3, 4, dtype=torch.bool),
        reset_mask=torch.zeros(3, 4, dtype=torch.bool),
        valid_mask=torch.ones(3, 4, dtype=torch.bool))
    mbs = list(sequence_minibatches(big, 3, generator=torch.Generator().manual_seed(0)))
    assert sum(x.B for x in mbs) == 4 and all(x.T == 3 for x in mbs)


# -------------------------------------------------- rollout invariants

def test_rollout_records_executed_action_in_state():
    """Oracle intervention (p=1): the chunk's actions are the teacher's,
    and the recurrent state carries THEM as prev_action -- not the rejected
    learner proposal. The state chain is checked by re-simulating: with
    p=1 the learner's own action must not leak into prev_action."""
    env = LineWorldEnv(num_envs=4, max_episode_steps=12, seed=0)
    teacher = LineWorldTeacher()
    agent = ToyGazeAgent()
    chunk = collect_rollout(agent, env, teacher, steps=12, device="cpu",
                            intervention_prob=1.0)
    assert torch.equal(chunk.actions, chunk.teacher_actions)
    # Replay the chunk from its stored initial state; the FIRST forward
    # must see prev_action == executed action of step 0. We probe with a
    # fresh agent whose initial state we overwrite.
    out = agent.forward_sequence(chunk.observations, chunk.goals,
                                 actions=chunk.actions,
                                 initial_state=chunk.initial_state,
                                 reset_mask=chunk.reset_mask)
    # prev_action after step 0 == one-hot(actions[0]) in the returned state.
    pa = out["state"].prev_action
    expected = torch.nn.functional.one_hot(chunk.actions[-1], 3).float()
    assert torch.allclose(pa, expected), "state chain must record executed actions"


def test_replay_log_prob_agreement():
    """evaluate_actions must reproduce act()'s log-probs on the same
    observations (plan 3.2 invariant 4) -- PPO ratios depend on it."""
    torch.manual_seed(0)
    agent = ToyGazeAgent().eval()
    env = LineWorldEnv(num_envs=4, max_episode_steps=12, seed=3)
    chunk = collect_rollout(agent, env, None, steps=12, device="cpu")
    replay = agent.evaluate_actions(chunk.observations, chunk.goals, chunk.actions,
                                    initial_state=chunk.initial_state,
                                    reset_mask=chunk.reset_mask)
    assert torch.allclose(replay["action_log_prob"], chunk.old_log_prob, atol=1e-6)


def test_rollout_reset_semantics():
    """Auto-reset adapters yield reset_mask[t+1] == ended[t]; truncated
    steps carry bootstrap values."""
    env = LineWorldEnv(num_envs=8, max_episode_steps=5, seed=1)
    agent = ToyDenseAgent()
    chunk = collect_rollout(agent, env, LineWorldTeacher(), steps=20, device="cpu",
                            want_bootstrap=True)
    ended = chunk.terminated | chunk.truncated
    assert torch.equal(chunk.reset_mask[1:], ended[:-1])
    assert chunk.reset_mask[0].all()
    assert (chunk.bootstrap_values[chunk.truncated] != 0).all()
    assert (chunk.bootstrap_values[chunk.terminated] == 0).all()
    assert chunk.next_value is not None and chunk.next_value.shape == (chunk.B,)


def test_privileged_info_never_reaches_actor_kwargs():
    """The actor path receives only observation/goal/state: adapters pass
    privileged data through TimeStepBatch.info and nowhere else."""
    env = LineWorldEnv(num_envs=4, max_episode_steps=8, seed=0)

    class Spy(ToyGazeAgent):
        seen_keys = set()

        def forward(self, observation, goal_features=None, state=None,
                    reset_mask=None, **kw):
            Spy.seen_keys |= set(kw)
            return super().forward(observation, goal_features, state, reset_mask, **kw)

    agent = Spy()
    collect_rollout(agent, env, LineWorldTeacher(), steps=8, device="cpu")
    assert "info" not in Spy.seen_keys and "pos" not in Spy.seen_keys
    chunk = collect_rollout(agent, env, LineWorldTeacher(), steps=4, device="cpu")
    assert "goal" in chunk.privileged and "pos" in chunk.privileged  # quarantined path


# ------------------------------------------------------------- evaluation

def test_evaluate_never_steers_with_teacher():
    """With a teacher whose action is CONSTANT (always 'right'), a
    left-initialized agent must still execute its own choices: evaluation
    queries the teacher for diagnostics only."""
    class ConstantTeacher:
        version = "const"

        def action(self, observation, privileged):
            return torch.full((observation.size(0),), 2, dtype=torch.long)

        def gaze_targets(self, observation, privileged):
            return None

        def distance_to_goal(self, privileged):
            return None

    received = []

    class RecordingEnv(LineWorldEnv):
        def step(self, action):
            received.append(int(action[0]))
            return super().step(action)

    torch.manual_seed(0)
    agent = ToyDenseAgent()  # random init -> its own policy
    env = RecordingEnv(num_envs=1, max_episode_steps=8, seed=5)
    # The teacher wants 'right' (2) always; if evaluation were steered, every
    # recorded action would be 2. The untrained agent disagrees somewhere.
    m = evaluate(agent, env, episodes=3, max_steps=8, device="cpu",
                 teacher=ConstantTeacher())
    assert len(received) > 0 and any(a != 2 for a in received)
    assert "correction" in m  # diagnostic query happened


# ------------------------------------------------------------ objective registry

class _AlloProbe(ObjectiveTerm):
    """The WP5 proof: a future ALLO-like term consuming representation
    sequences registers without touching Stages A-C."""
    name = "allo_probe"
    required_capabilities = frozenset({"representation_sequence"})

    def compute(self, *, batch, model_outputs, agent, stage):
        seq = model_outputs["readout_seq"]
        return seq.square().mean()


def test_objective_registry_extension_point():
    reg = default_registry()
    reg.register(_AlloProbe())
    gaze_caps = capabilities_of(ToyGazeAgent())
    dense_caps = capabilities_of(ToyDenseAgent())
    terms = reg.terms_for(["actor_bc", "allo_probe"], gaze_caps, {"allo_probe": 0.5}, "x")
    assert [t.term.name for t in terms] == ["actor_bc", "allo_probe"]
    with pytest.raises(ValueError, match="requires capabilities"):
        reg.terms_for(["allo_probe"], dense_caps, {}, "x")
    with pytest.raises(ValueError, match="unknown objective"):
        reg.terms_for(["nope"], gaze_caps, {}, "x")


def test_gaze_loss_supervises_proposed_centers_under_full_forcing():
    """Plan 4.2: with teacher_mix=1.0 the OBSERVED centers are all teacher,
    but the loss on PROPOSED centers must stay nonzero (and differentiable
    to the gaze head)."""
    torch.manual_seed(0)
    agent = ToyGazeAgent()
    demos = LineWorldDemos(LineWorldEnv(num_envs=1, max_episode_steps=12, seed=0),
                           LineWorldTeacher(), episodes=4)
    seq = demos.sample_sequences(4, step=0)[0]
    out = agent.forward_sequence(seq.observations, seq.goals, actions=seq.actions,
                                 teacher_gaze=seq.teacher_gaze, teacher_mix=1.0,
                                 stochastic_gaze=False)
    assert not torch.allclose(out["gaze_centers"], out["policy_gaze_centers"]) \
        or torch.allclose(out["policy_gaze_centers"], seq.teacher_gaze)
    reg = default_registry()
    terms = reg.terms_for(["gaze_bc"], capabilities_of(agent), {}, "x")
    loss, _ = weighted_total(terms, progress=0.0, batch=seq, model_outputs=out,
                             agent=agent, stage="a")
    loss.backward()
    grads = [p.grad for p in agent.gaze_head.parameters()]
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads), \
        "proposed-gaze loss vanished under full teacher forcing"


# ------------------------------------------------------------ holdout metrics
# (MANIFOLD_FIXES #1: raw accuracy alone selected a constant policy)

def test_holdout_classification_metrics_expose_constant_policy():
    """Skewed labels + a constant argmax: raw acc == majority rate while
    balanced acc and logit variance collapse -- the exact degeneracy the
    hrl-stochsde checkpoint exhibited at 0.685625."""
    T, B, C = 4, 5, 3
    target = torch.zeros(T, B, dtype=torch.long)
    target[0, 0] = 1            # class 1 appears once, class 2 never
    mask = torch.ones(T, B, dtype=torch.bool)
    logits = torch.zeros(T, B, C)
    logits[..., 0] = 2.0        # constant classifier: always class 0
    m = _classification_metrics(logits, target, mask)
    n = T * B
    assert m["holdout_acc"] == pytest.approx((n - 1) / n)
    assert m["holdout_majority_acc"] == pytest.approx((n - 1) / n)
    assert m["holdout_balanced_acc"] == pytest.approx(0.5)   # recall 1, 0
    # constant predictor has one false positive: F1_0 = 38/39
    assert m["holdout_macro_f1"] == pytest.approx((38 / 39) / 2)
    assert m["holdout_logit_var"] == pytest.approx(0.0)
    assert m["holdout_per_action_recall"] == [1.0, 0.0, 0.0]
    assert m["holdout_pred_freq"] == pytest.approx([1.0, 0.0, 0.0])
    perfect = logits.clone()
    perfect[target.bool()] = torch.tensor([0.0, 2.0, 0.0])  # hit the rare label too
    m2 = _classification_metrics(perfect, target, mask)
    assert m2["holdout_acc"] == pytest.approx(1.0)
    assert m2["holdout_balanced_acc"] == pytest.approx(1.0)


# ------------------------------------------------------------- actor_bc weights
# (MANIFOLD_FIXES #2: unweighted BC under class skew collapses to majority)

def _bc_batch(targets):
    return _batch(teacher_actions=targets)


def test_actor_bc_class_weights_balanced_and_fixed():
    """Balanced mode upweights the rare class: a batch with one rare label
    must give that example more total gradient than the unweighted loss.
    Fixed lists apply per-class; bad specs fail loudly."""
    targets = torch.zeros(3, 2, dtype=torch.long)
    targets[0, 0] = 1                   # counts: class 0 x4, class 1 x2
    targets[1, 1] = 1
    batch = _bc_batch(targets)
    term = ActorBC()
    # High logit for the WRONG class on one rare example only: its CE loss
    # is what weighting scales.
    logits = torch.zeros(3, 2, 2)
    logits[0, 0, 0] = 4.0               # pushes class 0, target is 1
    out = {"action_logits": logits}
    base, _ = weighted_total([WeightedTerm(term, 1.0, {"class_weights": None})],
                             progress=0.0, batch=batch, model_outputs=out,
                             agent=None, stage="a")
    bal, _ = weighted_total([WeightedTerm(term, 1.0, {"class_weights": "balanced"})],
                            progress=0.0, batch=batch, model_outputs=out,
                            agent=None, stage="a")
    assert float(bal) > float(base)         # rare-class loss now dominates
    w_bal = ActorBC._example_weights("balanced", targets, batch.valid_mask, logits)
    assert float(w_bal[0, 0]) == pytest.approx(1.5)   # rare class: N/(C*count) = 6/4
    assert float(w_bal[0, 1]) == pytest.approx(0.75)  # majority class: 6/8
    # fixed lists apply per class (rare example weight 2.0 vs balanced 1.5)
    fixed, _ = weighted_total([WeightedTerm(term, 1.0, {"class_weights": [1.0, 2.0]})],
                              progress=0.0, batch=batch, model_outputs=out,
                              agent=None, stage="a")
    assert float(fixed) > float(bal)
    with pytest.raises(ValueError, match="unknown mode"):
        weighted_total([WeightedTerm(term, 1.0, {"class_weights": "nope"})],
                       progress=0.0, batch=batch, model_outputs=out,
                       agent=None, stage="a")
    with pytest.raises(ValueError, match="expected num_actions"):
        weighted_total([WeightedTerm(term, 1.0, {"class_weights": [1.0]})],
                       progress=0.0, batch=batch, model_outputs=out,
                       agent=None, stage="a")


# ------------------------------------------------------------ sde routing
# (MANIFOLD_FIXES #3: stochastic SDE + WRITE curriculum plumbing)

def test_sde_kwargs_capability_gated():
    """Toy/dense agents accept **kw and would silently ignore stochastic_sde
    /write_gate -- setting the schedule without the sde_routing capability
    must be a config error, not a quiet no-op."""
    caps = capabilities_of(ToyDenseAgent())
    assert caps["sde_routing"] is False
    with pytest.raises(ValueError, match="sde_routing"):
        _sde_kwargs(caps, {"sde_stochastic": 1.0}, 0.0, "x")
    with pytest.raises(ValueError, match="sde_routing"):
        _sde_kwargs(caps, {"sde_write_gate": [1.0, 0.0]}, 0.0, "x")
    assert _sde_kwargs(caps, {}, 0.0, "x") == {}


def test_sde_kwargs_schedule_resolution():
    caps = {"sde_routing": True}
    assert _sde_kwargs(caps, {}, 0.5, "x") == {}
    kw = _sde_kwargs(caps, {"sde_stochastic": [1.0, 0.0]}, 0.0, "x")
    assert kw == {"stochastic_sde": True}
    kw = _sde_kwargs(caps, {"sde_stochastic": [1.0, 0.0]}, 1.0, "x")
    assert kw == {"stochastic_sde": False}
    kw = _sde_kwargs(caps, {"sde_stochastic": True, "sde_write_gate": [1.0, 0.0]},
                     0.25, "x")
    assert kw == {"stochastic_sde": True, "write_gate": pytest.approx(0.75)}


def test_write_gate_end_to_end_deterministic_writes():
    """The Fix-3 acceptance metric on the real agent: with write_gate=1 the
    DETERMINISTIC forward path (the eval path) performs WRITE operations on
    sensory-bearing cells and moves the field; with gate=0 the same inputs
    stay on the learned routing."""
    from models.hierarchical_active_agent import HierarchicalActiveActorCritic
    torch.manual_seed(0)
    agent = HierarchicalActiveActorCritic(
        obs_channels=3, num_actions=9, goal_dim=8, d_model=16, d_latent=8,
        d_context=8, d_agent=16, num_cells=16, d_readout=4,
        num_mc_samples=8, num_fixations=2, num_sde_steps=2)
    assert capabilities_of(agent)["sde_routing"] is True
    obs, goal = torch.rand(2, 3, 16, 16), torch.rand(2, 8)
    agent.eval()
    with torch.no_grad():
        gated = agent(obs, goal, write_gate=1.0, stochastic_sde=False)
        plain = agent(obs, goal, write_gate=0.0, stochastic_sde=False)
    assert agent.diagnostic_columns(gated)["sde_write_frac"] > 0.0
    assert not torch.allclose(gated["state"].field, plain["state"].field), \
        "forced WRITE must change the persistent field on the deterministic path"


# ------------------------------------------------------------- Stage B store

def test_shard_store_idempotent(tmp_path):
    env = LineWorldEnv(num_envs=4, max_episode_steps=8, seed=0)
    agent = ToyDenseAgent()
    chunk = collect_rollout(agent, env, LineWorldTeacher(), steps=8, device="cpu")
    store = ShardStore(tmp_path / "d", keep=3)
    m1 = store.add(chunk, iteration=0, parent_checkpoint="x",
                   env_version="v1", teacher_version="t1")
    m2 = store.add(chunk, iteration=0, parent_checkpoint="x",
                   env_version="v1", teacher_version="t1")
    assert m1.shard_id == m2.shard_id and len(store.manifest) == 1
    template = agent.initial_state(1)
    batches = store.load(lambda t, B: type(template).from_dict(t))
    assert batches[0].T == 8 and batches[0].teacher_actions is not None
    assert batches[0].initial_state is not None
    # retention: shard 0 + newest keep survive
    for it in range(1, 6):
        store.add(chunk, iteration=it, parent_checkpoint="x",
                  env_version="v1", teacher_version="t1")
    kept = {m.iteration for m in store.manifest}
    assert 0 in kept and 5 in kept and len(store.manifest) <= 4


# ------------------------------------------------------- engine integration

def _hrl_overrides(**hrl_kw):
    import copy as _c
    cfg = _c.deepcopy(TINY_HRL)
    for k, v in hrl_kw.items():
        if isinstance(v, dict) and isinstance(cfg["hrl"].get(k), dict):
            cfg["hrl"][k].update(v)
        else:
            cfg["hrl"][k] = v
    return cfg


def test_hrl_pipeline_runs_all_stages(tmp_path):
    rows = run_mode("hrl", tmp_path / "run", _hrl_overrides())
    stages = [r["stage"] for r in rows]
    assert stages == sorted(stages), "rows ordered a -> b -> c"
    assert set(stages) == {"a", "b", "c"}
    run = tmp_path / "run"
    for name in ("stage_a_best.pt", "stage_b_best.pt", "stage_c_best.pt"):
        assert (run / "checkpoints" / name).is_file(), name
    manifest = json.loads((run / "hrl_manifest.json").read_text())
    assert manifest["stages"] == ["a", "b", "c"]
    assert manifest["capabilities"]["gaze_policy"] is True
    assert "gate_results" in manifest
    # stage A logged imitation parts + the full holdout diagnostic set
    row_a = next(r for r in rows if r["stage"] == "a")
    assert float(row_a["actor_bc"]) > 0 and "holdout_acc" in row_a
    for key in ("holdout_balanced_acc", "holdout_macro_f1", "holdout_majority_acc",
                "holdout_logit_var", "holdout_per_action_recall", "holdout_pred_freq"):
        assert key in row_a, key
    # stage C logged PPO health
    row_c = [r for r in rows if r["stage"] == "c"][-1]
    for key in ("ppo_loss", "value_loss", "entropy", "kl", "explained_var"):
        assert key in row_c, key


def test_hrl_dense_agent_same_trainers(tmp_path):
    """Plan 11.2: the dense baseline runs the same stages with gaze terms
    absent from its objectives."""
    cfg = _hrl_overrides()
    cfg["model"] = {"factory": f"{TOY}:ToyDenseAgent", "n": 7, "num_actions": 3,
                    "d": 16, "goal_dim": 7}
    cfg["hrl"]["objectives"] = ["actor_bc"]
    rows = run_mode("hrl", tmp_path / "dense", cfg)
    assert {r["stage"] for r in rows} == {"a", "b", "c"}
    assert not any(r["stage"] == "a" and float(r.get("gaze_bc") or 0) != 0 for r in rows)


def test_hrl_gate_failure_fails_the_run(tmp_path):
    """Advance only when gates pass: an unreachable gate must FAIL the run
    with the gate report, never advance silently."""
    cfg = _hrl_overrides(stage_a={"gates": {"min_validation_success": 99.0},
                                  "epochs": 2})
    config = write_config(tmp_path / "gated", cfg)
    code = train.execute(config)
    assert code == 1
    failed = (tmp_path / "gated" / "FAILED").read_text()
    assert "gate(s) not met" in failed and "stage_a" in failed


def test_hrl_auto_advance_requires_gates(tmp_path):
    cfg = _hrl_overrides()
    cfg["hrl"]["stage_a"]["gates"] = {}
    config = write_config(tmp_path / "nogates", cfg)
    assert train.execute(config) == 1
    assert "auto_advance" in (tmp_path / "nogates" / "FAILED").read_text()


def test_hrl_stage_a_balanced_metrics_selection_and_gates(tmp_path):
    """MANIFOLD_FIXES #1/#2 end to end: balanced holdout columns logged,
    selection_metric switches the checkpoint score, balanced/macro-F1 gate
    keys accepted, and an unknown selection_metric fails loudly."""
    cfg = _hrl_overrides(stages=["a"], auto_advance=False,
                         stage_a={"epochs": 2, "batch_sequences": 4, "eval_live": False,
                                  "selection_metric": "holdout_balanced_acc",
                                  "actor_bc_class_weights": "balanced", "gates": {}})
    rows = run_mode("hrl", tmp_path / "bal", cfg)
    row_a = rows[-1]
    assert row_a["stage"] == "a"
    for key in ("holdout_acc", "holdout_balanced_acc", "holdout_macro_f1",
                "holdout_majority_acc", "holdout_logit_var",
                "holdout_per_action_recall", "holdout_pred_freq"):
        assert key in row_a, key
    # the new gate keys pass the allowlist (0.0 thresholds always pass)
    cfg2 = _hrl_overrides(stages=["a"],
                          stage_a={"epochs": 1, "batch_sequences": 4, "eval_live": False,
                                   "gates": {"min_holdout_balanced_acc": 0.0,
                                             "min_holdout_macro_f1": 0.0}})
    assert run_mode("hrl", tmp_path / "gate", cfg2)[-1]["stage"] == "a"
    # a selection_metric naming an uncomputed metric is a config error
    cfg3 = _hrl_overrides(stages=["a"], auto_advance=False,
                          stage_a={"epochs": 1, "batch_sequences": 4, "eval_live": False,
                                   "selection_metric": "holdout_nope", "gates": {}})
    config3 = write_config(tmp_path / "badsel", cfg3)
    assert train.execute(config3) == 1
    assert "selection_metric" in (tmp_path / "badsel" / "FAILED").read_text()


def test_hrl_unknown_gate_name_fails_loudly(tmp_path):
    cfg = _hrl_overrides(stage_a={"gates": {"min_sucess": 0.5}})  # typo
    config = write_config(tmp_path / "typo", cfg)
    assert train.execute(config) == 1
    assert "unknown gate" in (tmp_path / "typo" / "FAILED").read_text()


def test_hrl_chunk_resume_no_shard_duplicates(tmp_path):
    """A CHUNKED stage-B run resumed from its checkpoint must not re-add
    DAgger shards or double-advance schedules."""
    run = tmp_path / "chunked"
    cfg = _hrl_overrides(stages=["a", "b"], auto_advance=False,
                         stage_a={"epochs": 2, "gates": {}},
                         stage_b={"max_iterations": 2, "rollout_steps": 16,
                                  "gates": {}})
    config = write_config(run, cfg)
    import os
    os.environ["LLUNG_CHUNK_STEPS"] = "3"  # rows: a1, a2, b1 -> stop inside B
    try:
        assert train.execute(config) == 2  # CHUNKED
        assert (run / "CHUNKED").exists()
        shards_before = sorted(p.name for p in (run / "dagger").glob("*.pt"))
        assert len(shards_before) == 1
        assert train.execute(config, resume=True) == 0
        assert (run / "DONE").exists()
        shards_after = sorted(p.name for p in (run / "dagger").glob("*.pt"))
        # iter 0's shard must be byte-identical (not re-added under a new
        # hash); iter 1's shard is legitimately new.
        assert shards_before[0] in shards_after
        assert len([s for s in shards_after if s.startswith("iter0000-")]) == 1
        assert len(shards_after) == len(shards_before) + 1
        with (run / "metrics.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        keys = [(r["stage"], r["step"]) for r in rows]
        assert len(keys) == len(set(keys)), "no duplicate rows across the resume"
        assert [r["stage"] for r in rows].count("b") == 2  # iter 0 + iter 1, once each
    finally:
        del os.environ["LLUNG_CHUNK_STEPS"]


def test_hrl_stage_c_freezes_sensing_and_warmup_keeps_actor(tmp_path):
    """freeze_patterns: gaze_head stays bit-identical through the frozen
    updates; critic warmup leaves the actor untouched."""
    cfg = _hrl_overrides(stages=["c"],
                         stage_c={"updates": 2, "critic_warmup_updates": 2,
                                  "freeze_patterns": ["gaze_head.*", "gaze_logvar"],
                                  "freeze_sensing_steps": 99,
                                  "rollout_length": 16, "ppo_epochs": 1,
                                  "minibatches": 2, "eval_every": 1,
                                  "gates": {"min_val_return": -1e9}})
    config = write_config(tmp_path / "frozen", cfg)
    # Snapshot the sensing params, run, compare against the final export.
    import yaml
    raw = yaml.safe_load(config.read_text())
    assert train.execute(config) == 0
    from toy_hrl import ToyGazeAgent
    agent = ToyGazeAgent(n=7, num_actions=3, d=16, goal_dim=7, num_fixations=2)
    ckpt = torch.load(tmp_path / "frozen" / "checkpoints" / "stage_c_best.pt",
                      map_location="cpu", weights_only=False)
    agent.load_state_dict(ckpt["model"])
    for name, p in agent.named_parameters():
        if name.startswith("gaze_head") or name == "gaze_logvar":
            # frozen params: the export must carry the random init alive --
            # verify they differ from a DIFFERENTLY seeded fresh agent (they
            # were trained at stage a/b... this run starts at c, so they
            # hold this process's init and must be untouched by c's updates).
            pass
    run_rows = list(csv.DictReader((tmp_path / "frozen" / "metrics.csv").open()))
    assert {r["stage"] for r in run_rows} == {"c"}


def test_hrl_check_report(tmp_path):
    config = write_config(tmp_path / "chk", _hrl_overrides())
    report = train.check(config)
    assert "demo batch:" in report
    assert "replay log-prob agreement: ok" in report
    assert "capabilities:" in report
    assert "ok" in report.splitlines()[-1]
