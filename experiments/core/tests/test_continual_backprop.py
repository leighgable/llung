"""P0 primitives: architecture-agnostic continual backpropagation.

Covers core/continual_backprop.py: the model-declared unit protocol,
hook gating (real training forwards only), utility/age tracking,
maturity + fractional-budget recycling, gated and standard MLPs,
optimizer-state slice repair, and the versioned state round-trip.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from continual_backprop import (  # noqa: E402
    CBPUnit,
    ContinualBackprop,
    build_cbp,
    normalize_units,
    select_units,
)
from optimization import reset_optimizer_state_slices  # noqa: E402


class FF(nn.Module):
    """Standard (up, down) MLP."""

    def __init__(self, d=8, d_ff=16):
        super().__init__()
        self.up = nn.Linear(d, d_ff)
        self.down = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class GatedFF(nn.Module):
    """Gated (up, gate, down) MLP."""

    def __init__(self, d=8, d_ff=16):
        super().__init__()
        self.up = nn.Linear(d, d_ff, bias=False)
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.down(torch.relu(self.gate(x)) * self.up(x))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = FF()
        self.b = FF()
        self.g = GatedFF()

    def forward(self, x):
        return self.g(self.b(self.a(x)))

    def continual_backprop_units(self):
        return [
            {"name": "a.ff", "in": (self.a.up,), "out": self.a.down},
            {"name": "b.ff", "in": (self.b.up,), "out": self.b.down},
            {"name": "g.ff", "in": (self.g.up, self.g.gate), "out": self.g.down},
        ]


def make(rate=0.0, maturity=500, decay=0.99, model=None, include=None, exclude=None):
    m = model or Toy().train()
    units = normalize_units(m.continual_backprop_units())
    if include is not None or exclude is not None:
        units = select_units(units, include=include, exclude=exclude)
    cbp = ContinualBackprop(units, replacement_rate=rate,
                            maturity_threshold=maturity, utility_decay=decay)
    return m, cbp


# ------------------------------------------------------------ hook gating
def test_hooks_advance_only_on_real_training_forwards():
    m, cbp = make()
    x = torch.randn(4, 8)
    m.eval()
    m(x)
    assert all(float(r["utility"].sum()) == 0.0 for r in cbp.records)
    assert all(int(r["age"].sum()) == 0 for r in cbp.records)

    m.train()
    with torch.no_grad():  # the engine's train_part_names dry call shape
        m(x)
    assert all(float(r["utility"].sum()) == 0.0 for r in cbp.records)
    assert all(int(r["age"].sum()) == 0 for r in cbp.records)

    m(x).sum().backward()  # real training forward
    assert all(float(r["utility"].sum()) > 0.0 for r in cbp.records)
    assert all(torch.all(r["age"] == 1) for r in cbp.records)  # one call per unit
    cbp.close()


def test_age_counts_every_forward_call():
    m, cbp = make()
    x = torch.randn(2, 8)
    for _ in range(3):
        m(x).sum().backward()
        m.zero_grad()
    assert all(torch.all(r["age"] == 3) for r in cbp.records)
    cbp.close()


# ------------------------------------------------------------- validation
def test_normalize_rejects_duplicate_names():
    m = Toy()
    raw = m.continual_backprop_units()
    raw[1]["name"] = "a.ff"
    with pytest.raises(ValueError, match="duplicate"):
        normalize_units(raw)


def test_normalize_rejects_dim_mismatch():
    m = Toy()
    raw = m.continual_backprop_units()
    raw[0]["out"] = nn.Linear(7, 8)  # in_features != up.out_features
    with pytest.raises(ValueError, match="out_features"):
        normalize_units(raw)


def test_normalize_rejects_non_linear():
    m = Toy()
    raw = m.continual_backprop_units()
    raw[0]["in"] = (nn.Conv2d(1, 1, 1),)
    with pytest.raises(ValueError, match="nn.Linear"):
        normalize_units(raw)


def test_normalize_rejects_frozen_weights():
    m = Toy()
    m.a.up.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="not trainable"):
        normalize_units(m.continual_backprop_units())


def test_normalize_rejects_shared_parameters():
    m = Toy()
    raw = m.continual_backprop_units()
    raw[1]["out"] = raw[0]["out"]  # alias a unit across the selection
    with pytest.raises(ValueError, match="share a parameter"):
        ContinualBackprop(normalize_units(raw))


def test_select_units_unmatched_glob_fails_loudly():
    units = normalize_units(Toy().continual_backprop_units())
    with pytest.raises(ValueError, match="no advertised unit"):
        select_units(units, include=["nope.*"])
    with pytest.raises(ValueError, match="no advertised unit"):
        select_units(units, exclude=["nope.*"])


def test_select_units_include_exclude():
    units = normalize_units(Toy().continual_backprop_units())
    got = select_units(units, include=["a.*", "g.*"], exclude=["g.*"])
    assert [u.name for u in got] == ["a.ff"]
    with pytest.raises(ValueError, match="empty"):
        select_units(units, exclude=["*"])


def test_numeric_config_validation():
    units = normalize_units(Toy().continual_backprop_units())
    with pytest.raises(ValueError, match="replacement_rate"):
        ContinualBackprop(units, replacement_rate=-1.0)
    with pytest.raises(ValueError, match="maturity"):
        ContinualBackprop(units, maturity_threshold=-1)
    with pytest.raises(ValueError, match="utility_decay"):
        ContinualBackprop(units, utility_decay=1.0)


def test_build_cbp_disabled_returns_none_and_enabled_needs_hook():
    assert build_cbp(Toy(), None) is None
    assert build_cbp(Toy(), {"enabled": False}) is None
    with pytest.raises(ValueError, match="continual_backprop_units"):
        build_cbp(nn.Sequential(nn.Linear(2, 2)), {"enabled": True})
    with pytest.raises(ValueError, match="unknown keys"):
        build_cbp(Toy(), {"enabled": True, "bogus": 1})


# ------------------------------------------------------------- recycling
def _force_utility_and_age(cbp, values, age):
    for i, rec in enumerate(cbp.records):
        rec["utility"].copy_(torch.as_tensor(values[i], dtype=rec["utility"].dtype))
        rec["age"].fill_(age)


def test_no_replacement_before_maturity_or_budget():
    m, cbp = make(rate=1.0, maturity=10)
    x = torch.randn(2, 8)
    m(x).sum().backward()  # age 1 < 10
    assert cbp.step([]) == 0
    assert cbp.total_recycled == 0
    cbp.close()


def test_zero_rate_never_recycles():
    m, cbp = make(rate=0.0, maturity=0)
    x = torch.randn(2, 8)
    m(x).sum().backward()
    for _ in range(5):
        assert cbp.step([]) == 0
    cbp.close()


def test_fractional_budget_accumulates_across_steps():
    m, cbp = make(rate=0.5 / 16, maturity=0)  # 0.5 units/step per unit
    _force_utility_and_age(cbp, [[float(i) for i in range(16)]] * 3, age=3)
    assert cbp.step([]) == 0      # 0.5 accumulated
    assert cbp.step([]) == 3      # one per unit (a, b, g)
    assert cbp.records[0]["accum_frac"] == pytest.approx(0.0)
    cbp.close()


def test_recycles_lowest_utility_mature_units_only():
    torch.manual_seed(0)
    m, cbp = make(rate=2.0 / 16, maturity=1)  # 2 units per step
    x = torch.randn(2, 8)
    m(x).sum().backward()  # age -> 1 everywhere

    unit = cbp.records[0]["unit"]
    up_w, up_b = unit.in_modules[0].weight.clone(), unit.in_modules[0].bias.clone()
    down_w, down_b = unit.out_module.weight.clone(), unit.out_module.bias.clone()
    _force_utility_and_age(cbp, [[float(i) for i in range(16)]] * 3, age=5)

    n = cbp.step([])
    assert n == 6  # 2 per unit x 3 units
    dead = [0, 1]  # lowest utility in the forced values

    for idx in dead:
        assert not torch.allclose(unit.in_modules[0].weight[idx], up_w[idx])
        assert torch.all(unit.in_modules[0].bias[idx] == 0.0)
        assert torch.all(unit.out_module.weight[:, idx] == 0.0)
        assert cbp.records[0]["age"][idx] == 0
    keep = list(range(2, 16))
    assert torch.allclose(unit.in_modules[0].weight[keep], up_w[keep])
    assert torch.allclose(unit.in_modules[0].bias[keep], up_b[keep])
    assert torch.allclose(unit.out_module.weight[:, keep], down_w[:, keep])
    assert torch.allclose(unit.out_module.bias, down_b)  # outgoing bias untouched
    # utility re-seeded at the unit median; torch.median picks the lower
    # middle element for even d_ff (range(16) -> 7)
    assert torch.allclose(cbp.records[0]["utility"][dead],
                          torch.tensor([7.0, 7.0]))
    assert cbp.total_recycled == 6
    assert cbp.records[0]["total_recycled"] == 2
    cbp.close()


def test_gated_unit_recycles_all_incoming_projections():
    torch.manual_seed(0)
    m, cbp = make(rate=1.0 / 16, maturity=0)
    rec = cbp.records[2]  # g.ff: (up, gate, down)
    unit = rec["unit"]
    up_w = unit.in_modules[0].weight.clone()
    gate_w = unit.in_modules[1].weight.clone()
    down_w = unit.out_module.weight.clone()
    _force_utility_and_age(cbp, [[float(i) for i in range(16)]] * 3, age=3)
    assert cbp.step([]) == 3
    assert not torch.allclose(unit.in_modules[0].weight[0], up_w[0])
    assert not torch.allclose(unit.in_modules[1].weight[0], gate_w[0])
    assert torch.allclose(unit.in_modules[0].weight[1:], up_w[1:])
    assert torch.allclose(unit.in_modules[1].weight[1:], gate_w[1:])
    assert torch.all(unit.out_module.weight[:, 0] == 0.0)
    assert torch.allclose(unit.out_module.weight[:, 1:], down_w[:, 1:])
    cbp.close()


def test_maturity_gate_selects_only_mature_units():
    m, cbp = make(rate=1.0 / 16, maturity=5)
    rec = cbp.records[0]
    rec["utility"].copy_(torch.arange(16).float())
    rec["age"].fill_(5)
    rec["age"][0] = 2  # immature despite lowest utility
    cbp.step([])
    assert rec["age"][0] == 2                    # untouched
    assert cbp.records[0]["age"][1] == 0         # recycled instead
    cbp.close()


# ------------------------------------------------------ optimizer repair
def _adamw_with_state(m):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randn(4, 8)
    m(x).sum().backward()
    opt.step()
    m.zero_grad()
    return opt


def test_adamw_state_slices_reset_only_at_dead_indices():
    torch.manual_seed(0)
    m, cbp = make(rate=1.0 / 16, maturity=0)
    opt = _adamw_with_state(m)
    unit = cbp.records[0]["unit"]
    p = unit.in_modules[0].weight
    before = opt.state[p]["exp_avg"].clone()
    _force_utility_and_age(cbp, [[float(i) for i in range(16)]] * 3, age=3)
    cbp.step([opt])
    after = opt.state[p]["exp_avg"]
    assert torch.all(after[0] == 0.0)
    assert torch.allclose(after[1:], before[1:])
    assert int(opt.state[p]["step"]) > 0  # scalar step survives
    cbp.close()


def test_reset_optimizer_state_slices_preserves_scalars():
    torch.manual_seed(0)
    lin = nn.Linear(8, 16)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    lin(torch.randn(4, 8)).sum().backward()
    opt.step()
    step_before = int(opt.state[lin.weight]["step"])
    reset_optimizer_state_slices(opt, lin.weight, torch.tensor([0, 3]), dim=0)
    assert torch.all(opt.state[lin.weight]["exp_avg"][0] == 0.0)
    assert torch.all(opt.state[lin.weight]["exp_avg"][3] == 0.0)
    assert torch.all(opt.state[lin.weight]["exp_avg_sq"][0] == 0.0)
    assert int(opt.state[lin.weight]["step"]) == step_before


# ------------------------------------------------------------ state I/O
def test_state_dict_round_trip():
    torch.manual_seed(0)
    m, cbp = make(rate=0.5 / 16, maturity=1)
    x = torch.randn(2, 8)
    for _ in range(4):
        m(x).sum().backward()
        cbp.step([])
        m.zero_grad()
    sd = cbp.state_dict()
    torch.save(sd, "/tmp/_cbp_sd.pt")  # engine checkpoints go through torch.save
    loaded = torch.load("/tmp/_cbp_sd.pt", weights_only=True)
    m2, cbp2 = make(rate=0.5 / 16, maturity=1)
    cbp2.load_state_dict(loaded)
    for r1, r2 in zip(cbp.records, cbp2.records):
        assert torch.equal(r1["utility"], r2["utility"])
        assert torch.equal(r1["age"], r2["age"])
        assert r1["accum_frac"] == pytest.approx(r2["accum_frac"])
    assert cbp2.total_recycled == cbp.total_recycled
    cbp.close()
    cbp2.close()


def test_state_dict_rejects_config_or_unit_changes():
    units = normalize_units(Toy().continual_backprop_units())
    cbp = ContinualBackprop(units, replacement_rate=1e-4)
    sd = cbp.state_dict()
    other = ContinualBackprop(units, replacement_rate=2e-4)
    with pytest.raises(ValueError, match="config changed"):
        other.load_state_dict(sd)
    with pytest.raises(ValueError, match="version"):
        other.load_state_dict({"version": 999})
    raw = Toy().continual_backprop_units()
    raw[0]["name"] = "renamed.ff"
    changed = ContinualBackprop(normalize_units(raw))
    with pytest.raises(ValueError, match="unit set changed"):
        changed.load_state_dict(sd)
    cbp.close()
    other.close()
    changed.close()


# ------------------------------------------------------------- lifecycle
def test_close_removes_hooks_and_is_idempotent():
    m, cbp = make()
    assert len(cbp.handles) == 3
    cbp.close()
    assert cbp.handles == []
    cbp.close()  # idempotent
    assert cbp.handles == []


def test_stack_accepts_cbp_via_build_cbp_include_exclude():
    m = Toy().train()
    cbp = build_cbp(m, {"enabled": True, "include": ["a.ff"],
                        "replacement_rate": 1e-4, "maturity_threshold": 1})
    assert [u.name for u in cbp.units] == ["a.ff"]
    cbp.close()
