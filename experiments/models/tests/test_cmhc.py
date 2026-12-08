"""cmhc residual seam: manifold hyper-connections (models/cmhc.py) wired
through residual.py into LatentLM / MuxLM. Tiny CPU models, eager attention."""

import sys
from pathlib import Path

import pytest
import torch

MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS))
sys.path.insert(0, str(MODELS.parent))

import transformer as T  # noqa: E402
import residual as R  # noqa: E402
import latent_lm  # noqa: E402
import codetok  # noqa: E402

TINY = dict(vocab_size=97, d_model=32, n_heads=4, d_ff=64, n_layers=3, n_latents=3,
            max_span=4, d_rel=8, rel_extent=16, attn_impl="eager", gamma=1.0)
OPTS = dict(n=3, gamma=0.9, num_model_layers=3)


def model(opts=None, seed=0, **kw):
    torch.manual_seed(seed)
    cfg = T.Cfg(**{**TINY, **kw}, residual="cmhc",
                residual_opts={**OPTS, **(opts or {})})
    return T.LatentLM(cfg, warm_start=True)


def batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(3, 97, (2, 5), generator=g)
    ans = torch.randint(3, 97, (2, 4), generator=g)
    return q, ans


@pytest.mark.parametrize("reduce", ["sum", "mean", "attn"])
@pytest.mark.parametrize("stream_embed", [False, True])
def test_stream_shapes(reduce, stream_embed):
    """begin() fans out to n streams, end() reduces back to [B, T, D]."""
    m = model({"reduce": reduce, "stream_embed": stream_embed})
    q, _ = batch()
    h = m.tok_emb(q)
    s = m.residual.begin(h)
    assert s.shape == (*h.shape[:-1], OPTS["n"], TINY["d_model"])
    assert m.residual.end(s).shape == h.shape
    assert m.trunk(h, 0).shape == h.shape


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_read_mixing_is_a_contraction(seed):
    """With a zero branch output the width connection only mixes streams:
    the permutation-contraction matrix must not expand the total norm."""
    m = model()
    sub = m.blocks[0].res_attn
    torch.manual_seed(seed)
    with torch.no_grad():
        sub.hc.static_alpha[OPTS["n"]:].normal_(0, 3)  # stress the mixing logits
        s = m.residual.begin(torch.randn(2, 5, TINY["d_model"]))
        n0 = s.norm(dim=-1).sum(-1)
        y = sub(s, lambda h: torch.zeros_like(h), m.blocks[0].ln1)
        n1 = y.norm(dim=-1).sum(-1)
    assert y.shape == s.shape
    assert (n1 / n0).max().item() <= 1.0 + 1e-5


def test_every_cmhc_parameter_gets_grad():
    m = model()
    q, ans = batch()
    lat, _, _ = m.forward_continuous(q, ans, n_latents=3)
    lat.float().pow(2).mean().backward()
    for name, p in m.blocks[0].res_attn.hc.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_mux_objective_end_to_end():
    """The harness entry point (MuxLM.training_loss) trains the cmhc gates."""
    kw = dict(vocab_size=codetok.VOCAB_SIZE, d_model=32, n_heads=4, d_ff=64,
              n_layers=2, max_len=64, attn_impl="eager", residual="cmhc",
              residual_opts=dict(OPTS, num_model_layers=2, stream_embed=True))
    torch.manual_seed(0)
    mux = latent_lm.MuxLM(eval_loops=[1, 2], objective="mux", **kw)
    V = codetok.VOCAB_SIZE
    x = dict(q=torch.randint(0, V, (2, 8)), trace=torch.randint(0, V, (2, 10)),
             answer=torch.randint(0, V, (2, 4)))
    loss, parts = mux.training_loss(x)
    assert torch.isfinite(loss)
    loss.backward()
    assert mux.blocks[0].res_attn.hc.static_alpha.grad is not None
    assert mux.blocks[0].res_attn.hc.static_beta.grad is not None
    assert "answer" in parts and "local" in parts


def test_hres_capture_toggle():
    m = model()
    q, ans = batch()
    R.set_cmhc_capture(m, True, name="blk0")
    with torch.no_grad():
        m.forward_continuous(q, ans, n_latents=3)
    st = m.blocks[0].res_attn.consume_hres_capture_state()
    assert st["capture_count"] > 0
    assert st["spectral_norm"] <= 1.0 + 1e-5
    assert st["matrix"].shape[-2:] == (OPTS["n"], OPTS["n"])
    R.set_cmhc_capture(m, False)
    assert m.blocks[0].res_attn.consume_hres_capture_state() is None


def test_bad_options_rejected():
    with pytest.raises(ValueError, match="permutation"):
        model({"n": 6})
    with pytest.raises(ValueError, match="unknown reduce"):
        model({"reduce": "nope"})
    with pytest.raises(ValueError, match="n must be"):
        model({"n": 0})
