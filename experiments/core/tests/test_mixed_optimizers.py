"""P1: mixed-algorithm optimizer routing.

`train.param_groups` rules may select a per-group `optimizer`
(adam | adamw | sgd | holon) and, for holon, an `options` dict. Mixed\nselection builds an optimization.OptimizerStack behind the engine's\nexisting optimizer protocol; uniform/legacy configs keep the plain torch\noptimizer and its checkpoint schema. Everything runs on CPU with tiny\nmodels.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from conftest import run_mode  # noqa: E402

import optimization  # noqa: E402
import train  # noqa: E402
from optimization import OptimizerStack  # noqa: E402
from toy_models import MLP  # noqa: E402


def _named():
    # net.1.weight (8, 6): holon-eligible; net.3.weight (2, 8): min dim 2,
    # must stay on a torch optimizer.
    return list(MLP(seq_len=6, hidden=8).named_parameters())


def _tr(**over):
    base = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01}
    base.update(over)
    return base


def _mixed_tr(**over):
    return _tr(param_groups=[
        {"match": "net.1.weight", "optimizer": "holon", "lr_mult": 0.5},
        {"match": "*"},
    ], **over)


# ------------------------------------------------------- legacy fast path
def test_legacy_config_returns_raw_torch_optimizer():
    opt = train.make_optimizer(_named(), _tr())
    assert type(opt) is torch.optim.AdamW
    assert not isinstance(opt, OptimizerStack)
    assert "format" not in opt.state_dict()  # old checkpoint schema intact


def test_uniform_explicit_routing_stays_legacy():
    tr = _tr(param_groups=[
        {"match": "net.1.*", "optimizer": "adamw"},
        {"match": "*", "optimizer": "adamw"},
    ])
    opt = train.make_optimizer(_named(), tr)
    assert type(opt) is torch.optim.AdamW
    assert len(opt.param_groups) == 2


def test_uniform_with_options_is_mixed():
    tr = _tr(param_groups=[
        {"match": "net.1.*", "options": {"hypergrad_lr": 0.06}},  # holon implied? no:
        {"match": "*"},
    ])
    # options on a torch algorithm is an error (only holon accepts options)
    with pytest.raises(ValueError, match="only supported for holon"):
        train.make_optimizer(_named(), tr)


# ------------------------------------------------------------- construction
def test_mixed_routing_builds_stack_with_disjoint_ownership():
    named = _named()
    stack = train.make_optimizer(named, _mixed_tr())
    assert isinstance(stack, OptimizerStack)
    assert [r.name for r in stack.routes] == ["holon", "adamw"]
    owners = {}
    for route in stack.routes:
        for group in route.optimizer.param_groups:
            for p in group["params"]:
                assert id(p) not in owners, "parameter routed twice"
                owners[id(p)] = route.name
    assert len(owners) == len(named)  # every parameter covered exactly once
    by_name = dict(named)
    assert owners[id(by_name["net.1.weight"])] == "holon"
    assert owners[id(by_name["net.1.bias"])] == "adamw"
    stack.close()


def test_first_match_wins_in_mixed_mode():
    stack = train.make_optimizer(_named(), _tr(param_groups=[
        {"match": "net.1.weight", "optimizer": "holon"},
        {"match": "net.1.*", "optimizer": "sgd"},
        {"match": "*"},
    ]))
    holon_params = [p for g in stack.routes[0].optimizer.param_groups for p in g["params"]]
    sgd_params = [p for g in stack.routes[1].optimizer.param_groups for p in g["params"]]
    assert [tuple(p.shape) for p in holon_params] == [(8, 6)]
    assert len(sgd_params) == 1 and sgd_params[0].ndim == 1  # net.1.bias fell through
    stack.close()


def test_route_names_deduplicate_across_rules():
    stack = train.make_optimizer(_named(), _tr(optimizer="adam", param_groups=[
        {"match": "net.1.weight", "optimizer": "holon"},
        {"match": "net.1.bias", "optimizer": "adamw"},
        {"match": "net.3.weight", "optimizer": "adamw"},
        {"match": "*"},
    ]))
    assert [r.name for r in stack.routes] == ["holon", "adamw", "adamw_2", "adam"]
    stack.close()


def test_tied_parameter_routed_once():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(12, 8)
            self.head = nn.Linear(8, 12, bias=False)
            self.head.weight = self.emb.weight  # tied

    named = list(Tied().named_parameters())
    assert len(named) == 1  # named_parameters de-duplicates
    stack = train.make_optimizer(named, _tr(param_groups=[
        {"match": "*", "optimizer": "holon"},
    ]))
    assert len(stack.routes) == 1
    route_params = [p for g in stack.routes[0].optimizer.param_groups for p in g["params"]]
    assert len(route_params) == 1
    stack.close()


# ------------------------------------------------------------- validation
def test_mixed_uncovered_parameter_fails_loudly():
    tr = _mixed_tr()
    tr["param_groups"] = tr["param_groups"][:1]  # no catch-all
    with pytest.raises(ValueError, match="no 'match' rule covers"):
        train.make_optimizer(_named(), tr)


def test_mixed_empty_rule_fails_loudly():
    tr = _mixed_tr()
    tr["param_groups"][0]["match"] = "nothing-matches-this"
    with pytest.raises(ValueError, match="matched no parameters"):
        train.make_optimizer(_named(), tr)


def test_unknown_algorithm_fails_loudly():
    tr = _mixed_tr()
    tr["param_groups"][0]["optimizer"] = "muon"
    with pytest.raises(ValueError, match="unknown optimizer 'muon'"):
        train.make_optimizer(_named(), tr)


def test_unknown_rule_key_fails_loudly():
    tr = _mixed_tr()
    tr["param_groups"][0]["bogus"] = 1
    with pytest.raises(ValueError, match="unknown rule keys"):
        train.make_optimizer(_named(), tr)


def test_unknown_holon_option_fails_loudly():
    tr = _mixed_tr()
    tr["param_groups"][0]["options"] = {"hypergrad_lr": 0.06, "warp_drive": 1.0}
    with pytest.raises(ValueError, match="unknown holon options"):
        train.make_optimizer(_named(), tr)


@pytest.mark.parametrize("banned", ["lr", "weight_decay", "params"])
def test_banned_authority_options_fail_loudly(banned):
    tr = _mixed_tr()
    tr["param_groups"][0]["options"] = {banned: 0.1}
    with pytest.raises(ValueError, match="not allowed"):
        train.make_optimizer(_named(), tr)


def test_use_kfac_rejected_in_engine_routing():
    tr = _mixed_tr()
    tr["param_groups"][0]["options"] = {"use_kfac": True}
    with pytest.raises(ValueError, match="use_kfac is not supported"):
        train.make_optimizer(_named(), tr)


def test_holon_route_rejects_biases_and_small_matrices():
    tr = _tr(param_groups=[
        {"match": "net.3.*", "optimizer": "holon"},  # net.3.weight is (2, 8)
        {"match": "*"},
    ])
    with pytest.raises(ValueError, match="min dim >= 4"):
        train.make_optimizer(_named(), tr)
    tr = _tr(param_groups=[
        {"match": "*.bias", "optimizer": "holon"},  # 1-D
        {"match": "*"},
    ])
    with pytest.raises(ValueError, match="min dim >= 4"):
        train.make_optimizer(_named(), tr)


# --------------------------------------------------- scheduling & state
def test_scheduled_lr_applies_per_route():
    stack = train.make_optimizer(_named(), _mixed_tr())
    # the engine's loop: group["lr"] = lr_at(...) * group["lr_mult"]
    for group in stack.param_groups:
        group["lr"] = 0.01 * float(group.get("lr_mult", 1.0))
    assert stack.routes[0].optimizer.param_groups[0]["lr"] == pytest.approx(0.005)
    assert stack.routes[1].optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    assert stack.param_groups[0] is stack.routes[0].optimizer.param_groups[0]
    stack.close()


def test_mixed_state_dict_has_format_and_fingerprint():
    stack = train.make_optimizer(_named(), _mixed_tr())
    sd = stack.state_dict()
    assert sd["format"] == optimization.STACK_FORMAT
    assert [(r["name"], r["algorithm"]) for r in sd["routes"]] == [("holon", "holon"), ("adamw", "adamw")]
    assert all("n_params" in r and "state" in r for r in sd["routes"])
    stack.close()


def test_mixed_checkpoint_resumes_into_identical_routing():
    torch.manual_seed(0)
    m = MLP(seq_len=6, hidden=8)
    stack = train.make_optimizer(list(m.named_parameters()), _mixed_tr())
    x = torch.randn(4, 6, 1)
    for _ in range(2):
        stack.zero_grad()
        nn.functional.cross_entropy(m(x), torch.tensor([0, 1, 0, 1])).backward()
        stack.step()
    torch.save(stack.state_dict(), "/tmp/_mixed_sd.pt")
    loaded = torch.load("/tmp/_mixed_sd.pt", weights_only=True)

    torch.manual_seed(0)
    m2 = MLP(seq_len=6, hidden=8)
    m2.load_state_dict(m.state_dict())
    stack2 = train.make_optimizer(list(m2.named_parameters()), _mixed_tr())
    stack2.load_state_dict(loaded)
    torch.manual_seed(1)
    xb = torch.randn(4, 6, 1)
    stack.zero_grad()
    stack2.zero_grad()
    nn.functional.cross_entropy(m(xb), torch.tensor([0, 1, 0, 1])).backward()
    nn.functional.cross_entropy(m2(xb), torch.tensor([0, 1, 0, 1])).backward()
    stack.step()
    stack2.step()
    for p1, p2 in zip(m.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)
    stack.close()
    stack2.close()


# ------------------------------------------------------------ end to end
def test_mixed_stack_trains_end_to_end(tmp_path):
    rows = run_mode("pretrain", tmp_path / "mixed", {
        "train": {
            "lr": 0.01, "optimizer": "adamw",
            "param_groups": [
                {"match": "net.1.weight", "optimizer": "holon", "lr_mult": 0.5},
                {"match": "*"},
            ],
        },
    })
    assert rows, "run must log rows"
    losses = [float(r["train_loss"]) for r in rows]
    assert all(l == l and abs(l) < 1e6 for l in losses), losses
    # legacy 'lr' column reads param_groups[0] -> the holon route at 0.5x
    for row in rows:
        assert float(row["lr"]) == pytest.approx(0.005, rel=1e-6), row


def test_mixed_stack_trains_under_phases(tmp_path):
    rows = run_mode("pretrain", tmp_path / "mixed_phases", {
        "train": {
            "lr": 0.01, "optimizer": "adamw",
            "param_groups": [
                {"match": "net.1.weight", "optimizer": "holon", "lr_mult": 0.5},
                {"match": "*"},
            ],
            "phases": [
                {"name": "ntp", "steps": 2, "lr": 0.01},
                {"name": "nextlat", "lr": 0.004, "blocks": [[4, 2]]},
            ],
        },
    })
    assert [r["phase"] for r in rows] == ["ntp", "ntp", "nextlat", "nextlat"]
    # per-block lr schedule resets: block lr 0.004 * 0.5 (holon lr_mult)
    assert float(rows[2]["lr"]) == pytest.approx(0.002, rel=1e-6), rows[2]
