"""Test-only hrl plug-ins: a toy line-world env, a shortest-path teacher,
and two agents implementing the hrl adapter protocols -- a dense GRU
baseline (recurrent only) and a gaze agent (gaze policy + proposed
centers). The trainers must run BOTH unchanged (plan 11.2).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

import sys
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

from hrl.adapters import NULL_STATE
from hrl.batch import SequenceBatch, TimeStepBatch


# ------------------------------------------------------------------ the env

class LineWorldEnv:
    """Vectorized 1-D grid world on one torch tensor. B parallel envs.

    observation: (B, 1, 1, n) float -- channel 0 marks the agent; channel
    would mark the goal but the actor must NOT see it (privileged), so
    obs carries only the agent position. The goal enters as `goal`
    features (one-hot of goal cell) -- that is legitimate actor input.
    actions: 0=left, 1=stay, 2=right. Reward -0.01/step, +1 at goal
    (terminated). Truncated at max_episode_steps. Auto-reset with
    reset_next; terminal_observation exposed on truncation.
    """

    num_actions = 3
    version = "lineworld-v1"

    def __init__(self, n: int = 7, num_envs: int = 4, max_episode_steps: int = 12,
                 seed: int = 0):
        self.n, self.num_envs, self.max_episode_steps = n, num_envs, max_episode_steps
        self.g = torch.Generator().manual_seed(seed)
        self.steps = torch.zeros(num_envs, dtype=torch.long)
        self.privileged_seen_by_actor: list[torch.Tensor] = []  # isolation probe

    def _spawn(self):
        pos = torch.randint(0, self.n, (self.num_envs,), generator=self.g)
        goal = torch.randint(0, self.n, (self.num_envs,), generator=self.g)
        same = pos == goal
        goal[same] = (goal[same] + 1) % self.n
        return pos, goal

    def _obs(self, pos):
        obs = torch.zeros(self.num_envs, 1, 1, self.n)
        obs[torch.arange(self.num_envs), 0, 0, pos] = 1.0
        return obs

    def _goal(self, goal):
        return torch.nn.functional.one_hot(goal, self.n).float()

    def reset(self, *, seed=None):
        self.pos, self.goal = self._spawn()
        self.steps.zero_()
        return TimeStepBatch(
            observation=self._obs(self.pos),
            goal=self._goal(self.goal),
            reward=torch.zeros(self.num_envs),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool),
            reset_next=torch.zeros(self.num_envs, dtype=torch.bool),
            info={"pos": self.pos.clone(), "goal": self.goal.clone()},
        )

    def step(self, action: torch.Tensor):
        a = action.detach().cpu()
        self.steps += 1
        move = a - 1  # -1, 0, +1
        self.pos = (self.pos + move).clamp(0, self.n - 1)
        reached = self.pos == self.goal
        terminated = reached
        truncated = (self.steps >= self.max_episode_steps) & ~reached
        reward = torch.full((self.num_envs,), -0.01)
        reward[reached] = 1.0
        reset_next = terminated | truncated
        info = {"pos": self.pos.clone(), "goal": self.goal.clone()}
        if reset_next.any():
            keep = ~reset_next
            new_pos, new_goal = self._spawn()
            # The stream observation belongs to the new episode where reset.
            obs_pos = torch.where(keep, self.pos, new_pos)
            obs_goal = torch.where(keep, self.goal, new_goal)
            if truncated.any():
                term_obs = self._obs(self.pos)  # final states of truncated envs
                full = self._obs(obs_pos)
                full[truncated] = term_obs[truncated]
                info["terminal_observation"] = full
            self.pos, self.goal = torch.where(keep, self.pos, new_pos), \
                torch.where(keep, self.goal, new_goal)
            self.steps[reset_next] = 0
            obs, goal_feat = self._obs(obs_pos), self._goal(obs_goal)
            info["pos"] = self.pos.clone()
            info["goal"] = self.goal.clone()
        else:
            obs, goal_feat = self._obs(self.pos), self._goal(self.goal)
        return TimeStepBatch(
            observation=obs, goal=goal_feat, reward=reward,
            terminated=terminated, truncated=truncated, reset_next=reset_next,
            info=info,
        )

    def close(self):
        pass


# ----------------------------------------------------------------- teacher

class LineWorldTeacher:
    """Shortest-path expert: walk toward the goal; gaze at the direction
    of travel mapped to (+-0.5, 0). Privileged input: goal cell."""

    version = "lineworld-teacher-v1"

    def __init__(self, n: int = 7, num_fixations: int = 2):
        self.n, self.num_fixations = n, num_fixations

    def action(self, observation, privileged):
        delta = (privileged["goal"] - privileged["pos"]).sign()
        return (delta + 1).long()  # -1->0 left, 0->1 stay, +1->2 right

    def gaze_targets(self, observation, privileged):
        delta = (privileged["goal"] - privileged["pos"]).sign().float()
        x = (delta * 0.5).unsqueeze(1).expand(-1, self.num_fixations)
        y = torch.zeros_like(x)
        return torch.stack([x, y], dim=-1)  # (B,K,2)

    def distance_to_goal(self, privileged):
        return (privileged["goal"] - privileged["pos"]).abs().float()


# ------------------------------------------------------------ oracle demos

class LineWorldDemos:
    """Offline oracle demonstrations (the Stage-A dataset analog): episodes
    of the teacher walking to the goal, packed into SequenceBatches."""

    def __init__(self, env: LineWorldEnv, teacher: LineWorldTeacher,
                 episodes: int = 16, n: int = 7, seed: int = 1):
        self.env, self.teacher, self.episodes = env, teacher, episodes
        self.n, self.g = n, torch.Generator().manual_seed(seed)

    def _episodes(self, count, seed):
        g = torch.Generator().manual_seed(seed)
        T = self.env.max_episode_steps
        obs, goals, actions, gaze, resets = [], [], [], [], []
        for _ in range(count):
            pos = torch.randint(0, self.n, (1,), generator=g).item()
            goal = torch.randint(0, self.n, (1,), generator=g).item()
            if goal == pos:
                goal = (goal + 1) % self.n
            ep_o, ep_g, ep_a, ep_z = [], [], [], []
            for t in range(T):
                o = torch.zeros(1, 1, 1, self.n)
                o[0, 0, 0, pos] = 1.0
                gf = torch.nn.functional.one_hot(torch.tensor([goal]), self.n).float()
                priv = {"pos": torch.tensor([pos]), "goal": torch.tensor([goal])}
                a = int(self.teacher.action(None, priv))
                gz = self.teacher.gaze_targets(None, priv)
                ep_o.append(o[0]); ep_g.append(gf[0]); ep_a.append(a); ep_z.append(gz[0])
                if pos == goal:
                    break
                pos = min(max(pos + (a - 1), 0), self.n - 1)
            Tt = len(ep_a)
            # right-pad to T with a masked tail so batches are rectangular
            pad = T - Tt
            ep_o += [ep_o[-1]] * pad
            ep_g += [ep_g[-1]] * pad
            ep_z += [ep_z[-1]] * pad
            ep_a += [ep_a[-1]] * pad
            valid = torch.zeros(T, dtype=torch.bool)
            valid[:Tt] = True
            obs.append(torch.stack(ep_o))
            goals.append(torch.stack(ep_g))
            actions.append(torch.tensor(ep_a, dtype=torch.long))
            gaze.append(torch.stack(ep_z))
            resets.append(valid)
        actions_t = torch.stack(actions).t().contiguous()       # (T,B)
        valid = torch.stack(resets).t().contiguous()
        return SequenceBatch(
            observations=torch.stack(obs).permute(1, 0, 2, 3, 4).contiguous(),
            goals=torch.stack(goals).permute(1, 0, 2).contiguous(),
            actions=actions_t,
            rewards=torch.zeros_like(actions_t, dtype=torch.float32),
            terminated=torch.zeros_like(valid),
            truncated=torch.zeros_like(valid),
            reset_mask=torch.zeros_like(valid),
            valid_mask=valid,
            initial_state=None,
            teacher_actions=actions_t.clone(),
            teacher_gaze=torch.stack(gaze).permute(1, 0, 2, 3).contiguous(),
        )

    def sample_sequences(self, n: int, step: int):
        full = self._episodes(self.episodes, seed=1000 + step)
        return [full]

    def holdout(self):
        return self._episodes(8, seed=99)


# ------------------------------------------------------------ toy agents

@dataclass
class ToyState:
    hidden: torch.Tensor
    prev_action: torch.Tensor
    gaze_center: torch.Tensor

    def detach(self):
        return ToyState(self.hidden.detach(), self.prev_action.detach(),
                        self.gaze_center.detach())

    def to(self, device):
        return ToyState(self.hidden.to(device), self.prev_action.to(device),
                        self.gaze_center.to(device))

    def slice(self, indices):
        return ToyState(self.hidden[indices], self.prev_action[indices],
                        self.gaze_center[indices])

    def to_dict(self):
        return {"hidden": self.hidden, "prev_action": self.prev_action,
                "gaze_center": self.gaze_center}

    @classmethod
    def from_dict(cls, tensors):
        return cls(tensors["hidden"], tensors["prev_action"], tensors["gaze_center"])

    def with_action(self, action) -> "ToyState":
        return ToyState(self.hidden,
                        torch.nn.functional.one_hot(
                            action.long(), self.prev_action.size(-1)).float(),
                        self.gaze_center)


class ToyDenseAgent(nn.Module):
    """Dense baseline: GRU + actor/critic, no gaze. Runs every stage with
    the gaze/closure terms simply absent from its objectives."""

    def __init__(self, n: int = 7, num_actions: int = 3, d: int = 16,
                 goal_dim: int = 7):
        super().__init__()
        self.n, self.num_actions, self.d = n, num_actions, d
        self.capabilities = {"recurrent_state": True, "gaze_policy": False,
                             "gaze_log_prob": False, "representation_sequence": False,
                             "closure_regularizers": False, "privileged_critic": False}
        self.embed = nn.Linear(n, d)
        self.goal_embed = nn.Linear(goal_dim, d)
        self.gru = nn.GRUCell(2 * d + num_actions, d)
        self.actor_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, num_actions))
        self.critic_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def initial_state(self, batch_size, device=None, dtype=torch.float32):
        device = device or self.embed.weight.device
        return ToyState(torch.zeros(batch_size, self.d, device=device, dtype=dtype),
                        torch.zeros(batch_size, self.num_actions, device=device, dtype=dtype),
                        torch.zeros(batch_size, 2, device=device, dtype=dtype))

    def _step(self, observation, goal_features, state, reset_mask):
        B = observation.size(0)
        if state is None:
            state = self.initial_state(B, observation.device, observation.dtype)
        if reset_mask is not None:
            r = reset_mask.view(-1, 1).bool()
            init = self.initial_state(B, observation.device, observation.dtype)
            state = ToyState(torch.where(r, init.hidden, state.hidden),
                             torch.where(r, init.prev_action, state.prev_action),
                             torch.where(r, init.gaze_center, state.gaze_center))
        x = observation.reshape(B, -1)
        g = self.goal_embed(goal_features) if goal_features is not None \
            else torch.zeros(B, self.d, device=x.device)
        h = self.gru(torch.cat([self.embed(x), g, state.prev_action], dim=-1), state.hidden)
        return h, ToyState(h, state.prev_action, state.gaze_center)

    def forward(self, observation, goal_features=None, state=None, reset_mask=None,
                action=None, **kw):
        h, next_state = self._step(observation, goal_features, state, reset_mask)
        logits = self.actor_head(h)
        value = self.critic_head(h).squeeze(-1)
        if action is not None:
            next_state = next_state.with_action(action)
        zeros = observation.new_zeros(observation.size(0))
        return {"action_logits": logits, "value": value, "agent_state": h,
                "state": next_state, "gaze_log_prob": zeros, "gaze_entropy": zeros,
                "policy_gaze_centers": observation.new_zeros(observation.size(0), 1, 2),
                "gaze_centers": observation.new_zeros(observation.size(0), 1, 2),
                "closure_kl": zeros.sum(), "closure_crit": zeros.sum(),
                "usage_loss": zeros.sum()}

    @torch.no_grad()
    def act(self, observation, goal_features=None, state=None, reset_mask=None,
            deterministic_action=False, deterministic_gaze=True, **kw):
        out = self.forward(observation, goal_features, state, reset_mask, **kw)
        dist = torch.distributions.Categorical(logits=out["action_logits"])
        action = out["action_logits"].argmax(-1) if deterministic_action else dist.sample()
        out["action"] = action
        out["action_log_prob"] = dist.log_prob(action)
        out["action_entropy"] = dist.entropy()
        out["state"] = out["state"].with_action(action).detach()
        return out

    def forward_sequence(self, observations, goal_features=None, actions=None,
                         initial_state=None, reset_mask=None, **kw):
        T, B = observations.shape[:2]
        state = initial_state if initial_state is not None \
            else self.initial_state(B, observations.device, observations.dtype)
        teacher_gaze = kw.pop("teacher_gaze", None)
        outs = []
        for t in range(T):
            goal_t = None if goal_features is None else goal_features[t]
            out = self.forward(observations[t], goal_t, state,
                               None if reset_mask is None else reset_mask[t],
                               action=None if actions is None else actions[t],
                               teacher_gaze=None if teacher_gaze is None else teacher_gaze[t],
                               **kw)
            state = out["state"]
            outs.append(out)
        stacked = {k: torch.stack([o[k] for o in outs]) for k in
                   ("action_logits", "agent_state", "policy_gaze_centers",
                    "gaze_centers", "gaze_log_prob", "gaze_entropy")}
        stacked["values"] = torch.stack([o["value"] for o in outs])
        stacked["state"] = state
        stacked["closure_kl"] = stacked["gaze_log_prob"].sum() * 0.0
        stacked["closure_crit"] = stacked["closure_kl"]
        stacked["usage_loss"] = stacked["closure_kl"]
        return stacked

    def evaluate_actions(self, observations, goal_features, actions,
                         initial_state=None, reset_mask=None, **kw):
        out = self.forward_sequence(observations, goal_features, actions,
                                    initial_state, reset_mask, **kw)
        dist = torch.distributions.Categorical(logits=out["action_logits"])
        out["action_log_prob"] = dist.log_prob(actions)
        out["action_entropy"] = dist.entropy()
        return out


# ------------------------------------------------------------ factories

def make_demos(n: int = 7, episodes: int = 16, seed: int = 1, num_envs: int = 1,
               max_episode_steps: int = 12):
    """Config-facing factory: build the demo source with its own throwaway
    env/teacher (the training env/teacher are built separately by the
    engine from their own config sections)."""
    env = LineWorldEnv(n=n, num_envs=num_envs, max_episode_steps=max_episode_steps,
                       seed=seed)
    teacher = LineWorldTeacher(n=n)
    return LineWorldDemos(env, teacher, episodes=episodes, n=n, seed=seed)


class ToyGazeAgent(ToyDenseAgent):

    """Adds a real gaze policy: K proposed centers produced by a small head,
    supervised in Stage A/B; observed centers may mix teacher targets."""

    def __init__(self, *a, num_fixations: int = 2, **kw):
        super().__init__(*a, **kw)
        self.num_fixations = num_fixations
        self.capabilities = dict(self.capabilities,
                                 gaze_policy=True, gaze_log_prob=True,
                                 representation_sequence=True)
        self.gaze_head = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(),
                                       nn.Linear(self.d, num_fixations * 2))
        self.gaze_logvar = nn.Parameter(torch.full((num_fixations * 2,), -3.0))

    def forward(self, observation, goal_features=None, state=None, reset_mask=None,
                action=None, teacher_gaze=None, teacher_mix: float = 0.0, **kw):
        B = observation.size(0)
        out = super().forward(observation, goal_features, state, reset_mask, action=None, **kw)
        h = out["agent_state"]
        delta = 0.5 * torch.tanh(self.gaze_head(h)).reshape(B, self.num_fixations, 2)
        proposed = delta.clamp(-1.0, 1.0)
        observed = proposed
        if teacher_gaze is not None and teacher_mix > 0.0:
            use = (torch.rand(B, 1, 1, device=observed.device) < teacher_mix).float()
            observed = use * teacher_gaze.to(observed.device) + (1 - use) * proposed
        std = self.gaze_logvar.exp().sqrt().reshape(1, self.num_fixations, 2).expand(B, -1, -1)
        dist = torch.distributions.Normal(proposed, std)
        gaze_log_prob = dist.log_prob(observed).sum(dim=(1, 2))
        gaze_entropy = dist.entropy().sum(dim=(1, 2))
        out.update({"policy_gaze_centers": proposed, "gaze_centers": observed,
                    "gaze_log_prob": gaze_log_prob, "gaze_entropy": gaze_entropy,
                    "readout_seq": h.unsqueeze(1).expand(-1, self.num_fixations, -1)})
        if action is not None:
            out["state"] = out["state"].with_action(action)
        return out
