"""Swappable residual-stream designs for LatentLM (transformer.py).

A design decides how every sublayer (attention, feed-forward) reads from
and writes to the residual stream. Select one in the config:

    model:
      residual: hyper                      # prenorm | scaled | sandwich | postnorm | hyper
      residual_opts: {n: 4, sinkhorn: true}

Interface (write a new design by subclassing these two):

    Residual              one per trunk; owns the stream's SHAPE
      begin(x [B,T,D]) -> state           embeddings / fed-back latents enter here
      end(state) -> [B,T,D]               before the final LayerNorm
      sublayer(index, d_model) -> Sub    index 0..2L-1 (even: attention, odd: ffn)

    Sub (nn.Module)       one per sublayer; owns that sublayer's residual params
      forward(state, fn, norm) -> state  fn: [B,T,D] -> [B,T,D] (the sublayer),
                                          norm: the block's LayerNorm (ln1 / ln2)

The block's LayerNorms stay in Block (keys blocks.i.ln1 / ln2), so the
GPT-2 warm start and old checkpoints load under every design.
"Warm-start safe" below means: at initialization the trunk computes
EXACTLY the pre-LN function (up to LayerNorm eps), so a pretrained
backbone keeps its behaviour and the design only diverges as it trains.

The stream state is per token (no state across positions), so the KV
cache and the latent loop work unchanged with every design: the fed-back
latent enters through begin() like any input embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Residual(nn.Module):
    """Base: a single [B, T, D] stream."""

    def begin(self, x: torch.Tensor):
        return x

    def end(self, state) -> torch.Tensor:
        return state

    def sublayer(self, index: int, d_model: int) -> nn.Module:
        raise NotImplementedError


# ---------------------------------------------------------------- one stream


class _PreNormSub(nn.Module):
    def forward(self, x, fn, norm):
        return x + fn(norm(x))


class PreNorm(Residual):
    """x + f(LN(x)) -- GPT-2 / the original LatentLM. No parameters."""

    def sublayer(self, index, d_model):
        return _PreNormSub()


class _PostNormSub(nn.Module):
    def forward(self, x, fn, norm):
        return norm(x + fn(x))


class PostNorm(Residual):
    """LN(x + f(x)) -- original Transformer. NOT warm-start safe with a
    pre-LN backbone (the sublayers see unnormalized inputs)."""

    def sublayer(self, index, d_model):
        return _PostNormSub()


class _ScaledSub(nn.Module):
    def __init__(self, d_model: int, init: float):
        super().__init__()
        self.gain = nn.Parameter(torch.full((d_model,), float(init)))

    def forward(self, x, fn, norm):
        return x + self.gain * fn(norm(x))


class Scaled(Residual):
    """x + g * f(LN(x)), g a learned per-channel gain (LayerScale).
    init=1.0: warm-start safe. init=0.0: ReZero-style (every block starts
    as the identity -- for training from scratch, it discards a backbone)."""

    def __init__(self, init: float = 1.0):
        super().__init__()
        self.init = init

    def sublayer(self, index, d_model):
        return _ScaledSub(d_model, self.init)


class _SandwichSub(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x, fn, norm):
        return x + self.out_norm(fn(norm(x)))


class Sandwich(Residual):
    """x + LN_out(f(LN(x))) -- "peri-LN" / sandwich norm: every write into
    the stream has a learned, bounded scale. NOT warm-start safe (the
    output norm rescales each sublayer's contribution)."""

    def sublayer(self, index, d_model):
        return _SandwichSub(d_model)


# ---------------------------------------------------------- n streams (HC)


def sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """exp(logits) -> doubly stochastic, in log space. The last step
    normalizes columns, so COLUMN sums are exact (what keeps hyper-
    connections pre-LN-equivalent at init); row sums converge with
    `iters` (measured worst case for logits 4I + N(0,1): 4e-2 at 10
    iterations, 2e-2 at 20, 8e-3 at 50)."""
    log_p = logits
    for _ in range(iters):
        log_p = log_p - log_p.logsumexp(-1, keepdim=True)
        log_p = log_p - log_p.logsumexp(-2, keepdim=True)
    return log_p.exp()


class _HyperSub(nn.Module):
    """One sublayer with n residual streams H [..., n, D]:

        read   h   = sum_i a_i H_i            (which streams feed the sublayer)
        write  H'_j = sum_i A_ij H_i + b_j f(LN(h))

    Initialized so that, while the n streams are identical copies (as
    begin() makes them), this is exactly pre-LN: h is a positive multiple
    of the stream (LN is scale-invariant), every column of A sums to 1,
    and b = 1.
    """

    def __init__(self, index: int, n: int, d_model: int, sinkhorn: bool, dynamic: bool, sinkhorn_iters: int = 20):
        super().__init__()
        self.n, self.sinkhorn, self.dynamic, self.sinkhorn_iters = n, sinkhorn, dynamic, sinkhorn_iters
        k = index % n
        if sinkhorn:  # mHC: a = sigmoid, b = 2 sigmoid, A = Sinkhorn(exp(logits))
            read = torch.full((n,), -2.0)
            read[k] = 2.0  # mostly stream k, breaking the symmetry between streams
            self.read = nn.Parameter(read)
            self.write = nn.Parameter(torch.zeros(n))  # 2 sigmoid(0) = 1
            self.mix = nn.Parameter(4.0 * torch.eye(n))  # near-identity, columns sum to 1
        else:  # HC (static): a = e_k, b = 1, A = I
            self.read = nn.Parameter(torch.eye(n)[k].clone())
            self.write = nn.Parameter(torch.ones(n))
            self.mix = nn.Parameter(torch.eye(n))
        if dynamic:  # DHC: input-dependent offsets, zero-initialized
            self.dyn_norm = nn.LayerNorm(d_model)
            self.dyn = nn.Linear(d_model, n + n + n * n, bias=False)
            nn.init.zeros_(self.dyn.weight)
            self.dyn_scale = nn.Parameter(torch.full((3,), 0.01))

    def weights(self, state):
        read, write, mix = self.read, self.write, self.mix
        if self.dynamic:
            n = self.n
            d = torch.tanh(self.dyn(self.dyn_norm(state))).mean(-2)  # [..., n + n + n*n]
            read = read + self.dyn_scale[0] * d[..., :n]
            write = write + self.dyn_scale[1] * d[..., n : 2 * n]
            mix = mix + self.dyn_scale[2] * d[..., 2 * n :].unflatten(-1, (n, n))
        if self.sinkhorn:
            read, write, mix = torch.sigmoid(read), 2 * torch.sigmoid(write), sinkhorn(mix, self.sinkhorn_iters)
        return read, write, mix

    def forward(self, state, fn, norm):  # state [B, T, n, D]
        read, write, mix = self.weights(state)
        h = torch.einsum("...n,...nd->...d", read.to(state.dtype), state)
        out = fn(norm(h))
        mixed = torch.einsum("...ij,...id->...jd", mix.to(state.dtype), state)
        return mixed + write.to(state.dtype).unsqueeze(-1) * out.unsqueeze(-2)


class Hyper(Residual):
    """Hyper-connections (Zhu et al. 2024): n parallel residual streams
    with learned read / write / mixing weights. sinkhorn=True is the
    manifold-constrained variant (mHC: A doubly stochastic, a and b
    non-negative), which keeps the stream norm bounded at depth.
    dynamic=True adds input-dependent offsets (DHC). sinkhorn_iters trades
    exactness of A's row sums for compute (see sinkhorn()). Warm-start safe.

    begin(): copy the input into all n streams; end(): sum them (the
    final LayerNorm makes the n-fold scale irrelevant).
    """

    def __init__(self, n: int = 4, sinkhorn: bool = False, dynamic: bool = False, sinkhorn_iters: int = 20):
        super().__init__()
        self.n, self.use_sinkhorn, self.dynamic = int(n), bool(sinkhorn), bool(dynamic)
        self.sinkhorn_iters = int(sinkhorn_iters)

    def begin(self, x):
        return x.unsqueeze(-2).expand(*x.shape[:-1], self.n, x.shape[-1])

    def end(self, state):
        return state.sum(-2)

    def sublayer(self, index, d_model):
        return _HyperSub(index, self.n, d_model, self.use_sinkhorn, self.dynamic, self.sinkhorn_iters)


# ------------------------------------------- n streams, permutation manifold (CMHC)


def _load_cmhc():
    """Import models/cmhc.py (the paper's code) from the flat sys.path layout.

    cmhc.py uses package-relative imports (``from .hres_capture import ...``)
    but the model files are imported flat (``from residual import ...``), so
    ``import cmhc`` raises ImportError. Register a synthetic package whose
    __path__ is this directory and import cmhc as a submodule of it; the
    relative imports then resolve to the sibling files. Cached in sys.modules.
    """
    import importlib
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    vendor = os.path.join(here, "_vendor")   # einops (cmhc.py dependency)
    if os.path.isdir(vendor) and vendor not in sys.path:
        sys.path.insert(0, vendor)

    pkg = "_llung_models"
    if pkg not in sys.modules:
        spec = importlib.util.spec_from_loader(pkg, loader=None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [here]
        sys.modules[pkg] = module
    return importlib.import_module(pkg + ".cmhc")


class _CMHCSub(nn.Module):
    """One sublayer backed by cmhc.CMHCLite ("Contraction for manifold
    hyper-connections", Appendix J / Alg. 2 of arXiv:2409.19606).

    Adapts the two layouts:
      residual.py state  [B, T, n, D]      (stream axis next to features)
      cmhc.py residuals  [(B n), T, D]     (streams folded into the batch)

    Per sublayer:
      width  h = sigmoid(alpha) . H                (read, manifold-constrained)
             H_mix = A H,  A = softmax(coeff) . perms(n)   (convex combination
                     of permutation matrices => doubly stochastic, i.e. the
                     stream mixing is a contraction: norms cannot grow)
      depth  H' = H_mix + 2 sigmoid(beta) * f(LN(h))       (write)

    ``gamma`` < 1 additionally blends every permutation towards the uniform
    matrix (more contraction); ``identity_num_hres`` pins some sublayers to
    A = I (cheaper: no n! coefficients).
    """

    def __init__(self, index: int, n: int, d_model: int, *,
                 num_fracs: int = 1, gamma: float = 1.0,
                 gamma_num_layers="all", gamma_scope: str = "all",
                 identity_num_hres: int = 0, identity_scope: str = "all",
                 init_permutation_index: int = 0, dropout: float = 0.0,
                 num_model_layers: int | None = None):
        super().__init__()
        cmhc = _load_cmhc()
        self.n = n
        n_hres = 2 * num_model_layers if num_model_layers is not None else None
        self.hc = cmhc.CMHCLite(
            n,
            dim=d_model,
            num_fracs=num_fracs,
            layer_index=index // 2,
            num_model_layers=num_model_layers,
            hres_index=index,
            num_hres=n_hres,
            hres_kind="attn" if index % 2 == 0 else "mlp",
            cmhc_gamma=gamma,
            cmhc_gamma_num_layers=gamma_num_layers,
            cmhc_gamma_scope=gamma_scope,
            cmhc_identity_num_hres=identity_num_hres,
            cmhc_identity_scope=identity_scope,
            mhc_init_permutation_indices=init_permutation_index,
            dropout=dropout,
        )

    # monitoring hooks (models/hres_capture.py) pass straight through
    def set_hres_capture(self, enabled: bool, name: str | None = None):
        self.hc.set_hres_capture(enabled, name=name)

    def consume_hres_capture_state(self):
        return self.hc.consume_hres_capture_state()

    def forward(self, state, fn, norm):  # state [..., n, D] -> [..., n, D]
        lead, d = state.shape[:-2], state.shape[-1]
        # [..., n, D] -> [(B n), ..., D]  (batch-major, then stream)
        x = state.movedim(-2, 1).reshape(-1, *lead[1:], d)
        h, residuals, kw = self.hc.width_connection(x)
        out = fn(norm(h))
        residuals = self.hc.depth_connection(out, residuals, **kw)
        return residuals.reshape(lead[0], self.n, *lead[1:], d).movedim(1, -2)


class CMHC(Residual):
    """Manifold hyper-connections with permutation-contraction mixing.

    Config:
        model:
          residual: cmhc
          residual_opts:
            n: 4                 # streams (n! permutation basis: keep n <= 5)
            gamma: 0.9           # contraction strength (1 = pure permutations)
            num_fracs: 1         # frac-connections (arXiv:2503.14125)
            identity_num_hres: 0 # pin this many sublayers to A = I
            num_model_layers: 12 # needed for the layer/attn/mlp scopes
            stream_embed: false  # learned per-stream offset at begin()
            reduce: sum          # sum | mean | attn  (end())

    Unlike ``hyper`` this is NOT warm-start safe: cmhc initializes the read /
    write gates at sigmoid(+-1) and RMS-normalizes the concatenated streams,
    so a pre-LN backbone changes behaviour at step 0. Train from scratch (or
    use ``hyper`` with sinkhorn=True for the warm-start-safe variant).

    The state is still per token, so the KV cache and the latent loop (the
    fed-back latent enters through begin()) work unchanged.
    """

    def __init__(self, n: int = 4, *, num_fracs: int = 1, gamma: float = 1.0,
                 gamma_num_layers="all", gamma_scope: str = "all",
                 identity_num_hres: int = 0, identity_scope: str = "all",
                 init_permutation_index: int = 0, dropout: float = 0.0,
                 num_model_layers: int | None = None,
                 stream_embed: bool = False, reduce: str = "sum",
                 stream_split: bool = False):
        super().__init__()
        self.n = int(n)
        if self.n < 1:
            raise ValueError("cmhc: n must be >= 1")
        if self.n > 5 and int(identity_num_hres) == 0:
            raise ValueError(f"cmhc: n={self.n} needs {self.n}! permutation matrices; "
                             "use n <= 5 or identity_num_hres to pin A = I")
        if reduce not in ("sum", "mean", "attn"):
            raise ValueError(f"cmhc: unknown reduce '{reduce}' (sum | mean | attn)")
        self.reduce_kind = reduce
        self.opts = dict(num_fracs=num_fracs, gamma=gamma,
                         gamma_num_layers=gamma_num_layers, gamma_scope=gamma_scope,
                         identity_num_hres=identity_num_hres, identity_scope=identity_scope,
                         init_permutation_index=init_permutation_index, dropout=dropout,
                         num_model_layers=num_model_layers)
        self.stream_embed = None
        self.pool = None
        self._d_model = None
        self._stream_embed, self._reduce = bool(stream_embed), reduce
        # v7: broadcasting z into every stream makes ALL permutations act
        # identically at loop entry (P [z,z,z,z] = [z,z,z,z]), so the router
        # has no incentive to leave perm 0.  stream_split gives each stream
        # its own orthogonal view of the latent instead.
        self._stream_split = bool(stream_split)
        self.split_proj = None

    def _lazy(self, d_model: int):
        if self._d_model == d_model:
            return
        cmhc = _load_cmhc()
        if self._stream_embed:
            self.stream_embed = nn.Parameter(torch.zeros(self.n, d_model))
        if self._stream_split:
            w = torch.empty(self.n * d_model, d_model)
            # n orthogonal blocks, each scaled so sum_s ||W_s z||^2 = ||z||^2
            for s in range(self.n):
                q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
                w[s * d_model:(s + 1) * d_model] = q.T / (self.n ** 0.5)
            self.split_proj = nn.Parameter(w)
        if self._reduce == "attn":
            self.pool = cmhc.AttentionPoolReduceStream(self.n, d_model)
        self._d_model = d_model

    def begin(self, x):
        self._lazy(x.shape[-1])
        if self.split_proj is not None:
            d = x.shape[-1]
            state = (x @ self.split_proj.T).unflatten(-1, (self.n, d))
        else:
            state = x.unsqueeze(-2).expand(*x.shape[:-1], self.n, x.shape[-1])
        if self.stream_embed is not None:
            state = state + self.stream_embed
        return state

    def end(self, state):
        if self.reduce_kind == "mean":
            return state.mean(-2)
        if self.reduce_kind == "attn":
            lead, d = state.shape[:-2], state.shape[-1]
            flat = state.movedim(-2, 1).reshape(-1, *lead[1:], d)
            out = self.pool(flat)
            return out.reshape(lead[0], *lead[1:], d)
        return state.sum(-2)

    def sublayer(self, index, d_model):
        self._lazy(d_model)
        return _CMHCSub(index, self.n, d_model, **self.opts)


def set_cmhc_loop_state(model: nn.Module, *, gamma: float | None = None,
                        router_tau: float | None = None):
    """Per-loop-step controls for every cmhc sublayer.

    gamma      contraction strength for THIS step (None = the configured one).
               gamma < 1 blends every permutation toward the uniform matrix,
               so streams mix geometrically even while the router is locked.
    router_tau softmax temperature of the permutation mixture (>1 = warmer,
               keeps the router out of the saturated one-hot regime).
    """
    for m in model.modules():
        if isinstance(m, _CMHCSub):
            m.hc.cmhc_gamma_override = gamma
            m.hc.router_tau = 1.0 if router_tau is None else float(router_tau)


def set_cmhc_capture(model: nn.Module, enabled: bool, name: str | None = None):
    """Turn hres monitoring on/off for every cmhc sublayer of a model."""
    for m in model.modules():
        if isinstance(m, _CMHCSub):
            m.set_hres_capture(enabled, name=name)


RESIDUALS = {
    "prenorm": PreNorm,
    "postnorm": PostNorm,
    "scaled": Scaled,
    "sandwich": Sandwich,
    "hyper": Hyper,
    "cmhc": CMHC,
}


def make_residual(name: str, **opts) -> Residual:
    if name not in RESIDUALS:
        raise ValueError(f"unknown residual '{name}' (one of: {', '.join(RESIDUALS)})")
    return RESIDUALS[name](**opts)
