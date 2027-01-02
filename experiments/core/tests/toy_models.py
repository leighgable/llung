"""Test-only model plug-in: the harness itself knows no architecture.

Flattens a (B, T, 1) bit sequence and maps it to (B, n_classes) logits.
"""

import torch


class MLP(torch.nn.Module):
    def __init__(self, seq_len: int = 6, hidden: int = 8, n_classes: int = 2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(seq_len, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def broken(**_):
    """A factory that returns something that is not a module."""
    return object()


class ContextProbe(MLP):
    """Reports its last set_loop_context call through training_loss parts
    (P1 phase-curriculum tests). The engine re-imports plug-in files as
    fresh modules, so class-level registries would never see the run's
    instance -- parts land in metrics.csv instead, no registry needed."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ctx = dict(phase="?", k=-1, block=-1, block_steps=-1, fast_warm=False)
        self.aux_n = 0  # python-side state; must survive a resume round-trip

    def set_loop_context(self, phase, k, block, block_steps, fast_warm):
        self._ctx = dict(phase=phase, k=k, block=block,
                         block_steps=block_steps, fast_warm=fast_warm)

    def training_loss(self, x, y=None):
        import torch.nn.functional as F

        self.aux_n += 1  # advanced every train step; a resume must not reset it
        loss = F.cross_entropy(self(x), y.reshape(-1).long())
        c = self._ctx
        return loss, {"ctx_k": float(c["k"]), "ctx_block": float(c["block"]),
                      "ctx_steps": float(c["block_steps"]),
                      "ctx_fw": float(c["fast_warm"]),
                      "ctx_n": float(self.aux_n)}

    def save_aux(self):
        return {"aux_n": self.aux_n}

    def load_aux(self, state):
        self.aux_n = int(state["aux_n"])


class SmoothingProbe(MLP):
    """Detects whether the engine's label-smoothing patch is ACTIVE during
    its training_loss, and vets smoothing per phase (regression test: the
    gate must see THIS step's phase -- set_loop_context runs BEFORE the
    gate is read)."""

    _PROBE_LOGITS = ((2.0, 0.5, -1.0), (0.1, 1.2, 0.3))
    _PROBE_TARGET = (0, 2)

    def __init__(self, smooth_phases=("b",), **kwargs):
        super().__init__(**kwargs)
        self._smooth_phases = tuple(smooth_phases)
        self._live_phase = "ntp"

    def set_loop_context(self, phase, k=None, block=None, block_steps=None, fast_warm=False):
        self._live_phase = phase

    def label_smoothing_on(self):
        return self._live_phase in self._smooth_phases

    def training_loss(self, x, y=None):
        import torch.nn.functional as F

        logits = torch.tensor(self._PROBE_LOGITS)
        target = torch.tensor(self._PROBE_TARGET)
        raw = float(F.cross_entropy(logits, target, label_smoothing=0.0))
        got = float(F.cross_entropy(logits, target))  # patched when the gate is on
        loss = F.cross_entropy(self(x), y.reshape(-1).long())
        return loss, {"ls_active": float(abs(got - raw) > 1e-9)}


class TinyLM(torch.nn.Module):
    """ids (B, T) -> logits (B, T, vocab): embedding + MLP, no attention."""

    def __init__(self, vocab_size: int = 16, d: int = 8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, d)
        self.out = torch.nn.Linear(d, vocab_size)

    def forward(self, ids):
        return self.out(torch.tanh(self.emb(ids)))


class CBPProbe(MLP):
    """MLP that advertises its hidden layer as a continual-backprop
    unit (engine P2 integration tests): net.1 (seq_len->hidden) up,
    net.3 (hidden->n_classes) down, d_ff = hidden."""

    def continual_backprop_units(self):
        return [{"name": "net.1", "in": (self.net[1],), "out": self.net[3]}]


class GatedCBPProbe(torch.nn.Module):
    """Gated (up, gate, down) MLP advertising a CBP unit -- the engine is
    unit-shape-agnostic; this proves the gated protocol recycles through
    a real run too."""

    def __init__(self, seq_len: int = 6, hidden: int = 8, n_classes: int = 2):
        super().__init__()
        self.up = torch.nn.Linear(seq_len, hidden, bias=False)
        self.gate = torch.nn.Linear(seq_len, hidden, bias=False)
        self.down = torch.nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

    def continual_backprop_units(self):
        return [{"name": "gated", "in": (self.up, self.gate), "out": self.down}]
