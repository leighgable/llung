"""P0 primitives: the OptimizerStack behind the engine's optimizer
protocol, plus HOLON finite-update and state round-trip checks.

Covers core/optimization.py: flattened LR-schedulable param_groups,
delegated zero_grad, all-optimizers-then-CBP step ordering, per-route
LR/CBP metrics, versioned state_dict with route fingerprint, ownership
repair, and exception-safe close.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from continual_backprop import ContinualBackprop, normalize_units  # noqa: E402
from holon_optimizer import HOLON  # noqa: E402
from optimization import (  # noqa: E402
    OptimizerStack,
    Route,
    STACK_FORMAT,
    reset_optimizer_state_slices,
)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.mat = nn.Linear(8, 16)
        self.vec = nn.Linear(16, 4)

    def forward(self, x):
        return self.vec(torch.relu(self.mat(x)))

    def continual_backprop_units(self):
        return [{"name": "mat", "in": (self.mat,), "out": self.vec}]  # vec: 16->4


def _two_routes(model=None):
    m = model or Toy()
    r1 = Route("hidden", "adamw", torch.optim.AdamW([m.mat.weight], lr=1e-3))
    r2 = Route("head", "sgd", torch.optim.SGD(
        [{"params": [m.mat.bias, m.vec.weight], "weight_decay": 0.1},
         {"params": [m.vec.bias]}], lr=1e-2, momentum=0.9))
    return m, [r1, r2]


# ------------------------------------------------------- engine protocol
def test_param_groups_flatten_and_schedule():
    m, routes = _two_routes()
    stack = OptimizerStack(routes)
    assert len(stack.param_groups) == 3  # 1 + 2 sub-groups
    for g in stack.param_groups:
        g["lr"] = 0.123
    assert routes[0].optimizer.param_groups[0]["lr"] == pytest.approx(0.123)
    assert routes[1].optimizer.param_groups[0]["lr"] == pytest.approx(0.123)
    assert routes[1].optimizer.param_groups[1]["lr"] == pytest.approx(0.123)


def test_zero_grad_delegates():
    m, routes = _two_routes()
    m(torch.randn(2, 8)).sum().backward()
    stack = OptimizerStack(routes)
    assert m.mat.weight.grad is not None
    stack.zero_grad(set_to_none=True)
    assert m.mat.weight.grad is None
    assert routes[1].optimizer.param_groups[0]["params"][0].grad is None


def test_step_runs_all_optimizers_then_cbp():
    calls = []

    class FakeOpt:
        def __init__(self, tag):
            self.tag, self.param_groups = tag, []

        def zero_grad(self, set_to_none=True):
            calls.append(("zero", self.tag))

        def step(self):
            calls.append(("step", self.tag))

    class FakeCBP:
        def __init__(self):
            self.seen = None

        def step(self, optimizers):
            calls.append(("cbp", tuple(o.tag for o in optimizers)))
            return 0

    stack = OptimizerStack([Route("a", "fake", FakeOpt("a")),
                            Route("b", "fake", FakeOpt("b"))], cbp=FakeCBP())
    stack.step()
    assert calls == [("step", "a"), ("step", "b"), ("cbp", ("a", "b"))]


def test_metrics_report_route_lrs_and_cbp_counters():
    m, routes = _two_routes()
    cbp = ContinualBackprop(normalize_units(m.continual_backprop_units()),
                            replacement_rate=1.0 / 16, maturity_threshold=0)
    stack = OptimizerStack(routes, cbp=cbp)
    for g in stack.param_groups:
        g["lr"] = 0.2
    x = torch.randn(2, 8)
    m(x).sum().backward()
    stack.step()
    metrics = stack.metrics()
    assert metrics["lr_hidden"] == pytest.approx(0.2)
    assert metrics["lr_head"] == pytest.approx(0.2)
    assert metrics["cbp_recycled"] == 1.0       # budget 1 unit per unit (rate 1/d_ff)
    assert metrics["cbp_recycled_total"] == 1.0
    assert metrics["cbp_units"] == 1.0
    stack.close()


# ------------------------------------------------------------ ownership
def test_owner_of_and_reset_repairs_only_owner():
    m, routes = _two_routes()
    stack = OptimizerStack(routes)
    assert stack.owner_of(m.mat.weight).name == "hidden"
    assert stack.owner_of(m.vec.weight).name == "head"
    assert stack.owner_of(nn.Linear(2, 2).weight) is None

    m(torch.randn(2, 8)).sum().backward()
    routes[0].optimizer.step()
    routes[1].optimizer.step()
    victim = m.vec.weight
    other = m.mat.weight.clone()
    assert stack.reset_parameter_state(victim, torch.tensor([0, 2]), dim=1)
    assert torch.allclose(m.mat.weight, other)        # other route's param values intact
    buf = stack.routes[1].optimizer.state[victim]["momentum_buffer"]
    assert torch.all(buf[:, 0] == 0.0)                # only the dead column reset
    assert torch.any(buf[:, 1] != 0.0)
    assert not stack.reset_parameter_state(nn.Linear(2, 2).weight, torch.tensor([0]), dim=0)


# ------------------------------------------------------------ checkpoint
def test_state_dict_round_trip_with_real_optimizers():
    torch.manual_seed(0)
    m, routes = _two_routes()
    stack = OptimizerStack(routes)
    for _ in range(2):
        stack.zero_grad()
        m(torch.randn(4, 8)).sum().backward()
        stack.step()
    torch.save(stack.state_dict(), "/tmp/_stack_sd.pt")
    loaded = torch.load("/tmp/_stack_sd.pt", weights_only=True)

    torch.manual_seed(0)
    m2, routes2 = _two_routes()
    m2.load_state_dict(m.state_dict())  # engine restores weights separately
    stack2 = OptimizerStack(routes2)
    stack2.load_state_dict(loaded)
    for p1, p2 in zip(m.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)
    # same subsequent update from identical batch
    torch.manual_seed(1)
    x = torch.randn(4, 8)
    for s in (stack, stack2):
        s.zero_grad()
    loss1 = m(x).sum()
    loss2 = m2(x).sum()
    loss1.backward()
    loss2.backward()
    stack.step()
    stack2.step()
    for p1, p2 in zip(m.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)


def test_state_dict_rejects_route_changes():
    m, routes = _two_routes()
    stack = OptimizerStack(routes)
    sd = stack.state_dict()
    other = OptimizerStack([Route("renamed", "adamw", torch.optim.AdamW([m.mat.weight]))])
    with pytest.raises(ValueError, match="changed"):
        other.load_state_dict(sd)
    solo = torch.optim.AdamW(m.parameters())
    with pytest.raises(ValueError, match="not an OptimizerStack"):
        OptimizerStack([Route("x", "adamw", solo)]).load_state_dict({"format": "nope"})
    with pytest.raises(ValueError, match="route names must be unique"):
        OptimizerStack([Route("x", "adamw", solo), Route("x", "adamw", solo)])


def test_state_dict_carries_and_restores_cbp():
    torch.manual_seed(0)
    m, routes = _two_routes()
    cbp = ContinualBackprop(normalize_units(m.continual_backprop_units()),
                            replacement_rate=1.0 / 16, maturity_threshold=0)
    stack = OptimizerStack(routes, cbp=cbp)
    m(torch.randn(2, 8)).sum().backward()
    stack.step()
    sd = stack.state_dict()
    assert sd["cbp"] is not None and sd["cbp"]["total_recycled"] == 1

    m2, routes2 = _two_routes()
    cbp2 = ContinualBackprop(normalize_units(m2.continual_backprop_units()),
                             replacement_rate=1.0 / 16, maturity_threshold=0)
    stack2 = OptimizerStack(routes2, cbp=cbp2)
    stack2.load_state_dict(sd)
    assert cbp2.total_recycled == 1
    assert torch.equal(cbp.records[0]["utility"], cbp2.records[0]["utility"])

    no_cbp = OptimizerStack(_two_routes()[1])
    with pytest.raises(ValueError, match="CBP state"):
        no_cbp.load_state_dict(sd)
    stack.close()
    stack2.close()


# ------------------------------------------------------------ lifecycle
def test_close_removes_cbp_hooks_and_is_idempotent():
    m, routes = _two_routes()
    cbp = ContinualBackprop(normalize_units(m.continual_backprop_units()))
    stack = OptimizerStack(routes, cbp=cbp)
    assert cbp.handles
    stack.close()
    assert cbp.handles == []
    stack.close()


def test_context_manager_closes_on_exception():
    m, routes = _two_routes()
    cbp = ContinualBackprop(normalize_units(m.continual_backprop_units()))
    with pytest.raises(RuntimeError):
        with OptimizerStack(routes, cbp=cbp):
            raise RuntimeError("boom")
    assert cbp.handles == []


# ---------------------------------------------------------------- HOLON
def test_holon_finite_updates_and_state_round_trip():
    torch.manual_seed(0)
    lin = nn.Linear(8, 16)
    opt = HOLON([{"params": list(lin.parameters()), "lr": 0.01}],
                lr=0.01, hypergrad_lr=0.06, weight_decay=0.01)
    x = torch.randn(4, 8)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = lin(x).square().mean()
        loss.backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in lin.parameters())

    # Route through disk: Optimizer.state_dict() shares tensor storage
    # with the live optimizer, so loading it into a second optimizer in
    # the same process would alias state (the engine torch.save()s
    # immediately, which serializes -- this mirrors that).
    torch.save(opt.state_dict(), "/tmp/_holon_sd.pt")
    sd = torch.load("/tmp/_holon_sd.pt", weights_only=True)
    lin2 = nn.Linear(8, 16)
    lin2.load_state_dict(lin.state_dict())
    opt2 = HOLON([{"params": list(lin2.parameters()), "lr": 0.01}],
                 lr=0.01, hypergrad_lr=0.06, weight_decay=0.01)
    opt2.load_state_dict(sd)

    opt.zero_grad(set_to_none=True)
    opt2.zero_grad(set_to_none=True)
    lin(x).square().mean().backward()
    lin2(x).square().mean().backward()
    opt.step()
    opt2.step()
    for p1, p2 in zip(lin.parameters(), lin2.parameters()):
        assert torch.allclose(p1, p2), "restored HOLON must reproduce the next update"
    opt.close()
    opt2.close()


def test_holon_state_slices_reset_preserves_log_alpha():
    torch.manual_seed(0)
    lin = nn.Linear(8, 16)
    opt = HOLON([{"params": [lin.weight], "lr": 0.01}],
                lr=0.01, hypergrad_lr=0.06)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        lin(torch.randn(4, 8)).square().mean().backward()
        opt.step()
    assert float(opt.state[lin.weight]["buf"].abs().sum()) > 0.0
    alpha_before = opt.state[lin.weight]["log_alpha"].clone()
    step_before = int(opt.state[lin.weight]["step"])
    reset_optimizer_state_slices(opt, lin.weight, torch.tensor([0, 5]), dim=0)
    assert torch.all(opt.state[lin.weight]["buf"][0] == 0.0)
    assert torch.all(opt.state[lin.weight]["buf"][5] == 0.0)
    assert torch.allclose(opt.state[lin.weight]["log_alpha"], alpha_before)
    assert int(opt.state[lin.weight]["step"]) == step_before
    opt.close()
