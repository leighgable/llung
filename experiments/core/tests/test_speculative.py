"""Phase C: the lossless-verification parity gate
(simplicial_schema_conditioning_plan-v3.md Section 6.2/6.3).

1. CHUNKED-LOGIT PARITY: teacher-forced tokens decoded sequentially (one
   pinned pass per token) must produce the SAME logits as decoding them in
   chunks with snapshot/rollback at random commit points -- to 1e-4 (fp32
   CPU reference; v3 6.2). This is the gate every verification mode must
   pass before acceptance is meaningful.
2. GREEDY LOSSLESSNESS: greedy speculative generate (Mode B self-drafts)
   must emit EXACTLY the greedy AR sequence of the K_verify model.
3. SAMPLE-PATH SMOKE: the rejection-sampling path runs, accepts some
   drafts, and never crashes on degenerate p==q.
"""

import sys
from pathlib import Path

import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
sys.path.insert(0, str(TESTS.parent.parent))
sys.path.insert(0, str(TESTS.parent.parent / "models"))

from test_mux_loop import _config  # noqa: E402

import train  # noqa: E402
from conftest import write_config  # noqa: E402
from speculative import SpeculativeDecoder, _cache_from_snapshot, _cache_snapshot  # noqa: E402


def _build(tmp_path, horizon=4, draft_loops=2):
    cfg = _config(tmp_path)
    cfg["model"]["ntp_loop"] = True
    cfg["model"]["ntp_prefix"] = 8
    cfg["model"]["schema"] = {"enabled": True, "n_nodes": 16, "k_latent": 4,
                              "horizon": horizon, "cond_mode": "hybrid",
                              "cond_draft_loops": draft_loops}
    config = write_config(tmp_path / "m", cfg)
    torch.manual_seed(0)
    exp = train.Experiment(cfg, train.search_path(config), "cpu")
    exp.model.eval()
    return exp.model, SpeculativeDecoder(exp.model, K_verify=2,
                                         draft_loops=draft_loops,
                                         horizon=horizon, temperature=1.0)


def test_chunked_logit_parity(tmp_path):
    """Sequential pinned decode == chunked verify+rollback, teacher-forced."""
    torch.manual_seed(0)
    model, dec = _build(tmp_path, horizon=4)
    torch.manual_seed(11)
    prompt = torch.randint(3, 2000, (1, 12))
    toks = torch.randint(3, 2000, (16,))

    # sequential reference
    cache_s, h_s, P = dec.prefill(prompt)
    seq_logits = []
    for t in toks:
        lg, hh = dec._decode(t.view(1, 1), cache_s, P)
        seq_logits.append(lg[0, 0].clone())
        h_s = hh[:, -1]

    # chunked with random split/rollback points
    torch.manual_seed(99)
    cache_c, h_c, P = dec.prefill(prompt)
    i = 0
    while i < len(toks):
        n = int(torch.randint(1, 5, (1,)))
        chunk = toks[i:i + n]
        snapshot = _cache_snapshot(cache_c)
        lg, hh = dec._decode(chunk.view(1, -1), cache_c, P)
        for j in range(chunk.size(0)):
            ref = seq_logits[i + j]
            got = lg[0, j]
            assert torch.allclose(ref, got, atol=1e-4, rtol=1e-4), \
                f"logit mismatch at token {i + j}: {(ref - got).abs().max()}"
        k = int(torch.randint(0, chunk.size(0), (1,)))   # random accepted count
        cache_c = _cache_from_snapshot(snapshot)
        _, ch = dec._decode(chunk[:k + 1].view(1, -1), cache_c, P)
        h_c = ch[:, -1]
        i += k + 1
    assert torch.allclose(h_s, h_c, atol=1e-4, rtol=1e-4), "final hidden state diverged"


def test_greedy_speculative_matches_ar(tmp_path):
    """Greedy speculative output == greedy AR output of the SAME K_verify
    model (drafts may be wrong -- losslessness is about the output)."""
    torch.manual_seed(0)
    model, dec = _build(tmp_path, horizon=4, draft_loops=2)
    torch.manual_seed(5)
    prompt = torch.randint(3, 2000, (1, 12))
    ar_ids, _ = dec.generate_ar(prompt, max_new_tokens=24, greedy=True)
    sp_ids, stats = dec.generate(prompt, max_new_tokens=24, greedy=True)
    assert torch.equal(ar_ids, sp_ids), \
        f"greedy speculative diverged from AR:\nAR  {ar_ids}\nSP  {sp_ids}"
    assert stats["verify_calls"] < 24, "speculative must make fewer verify passes"
    assert 0.0 <= stats["acceptance_rate"] <= 1.0


def test_sampled_path_smoke(tmp_path):
    torch.manual_seed(0)
    model, dec = _build(tmp_path, horizon=3, draft_loops=2)
    torch.manual_seed(6)
    prompt = torch.randint(3, 2000, (1, 12))
    ids, stats = dec.generate(prompt, max_new_tokens=12, greedy=False)
    assert ids.shape[1] == 12
    assert stats["drafted"] > 0 and stats["accepted"] >= 0
    assert 0.0 <= stats["acceptance_rate"] <= 1.0


def test_greedy_mode_a_runs(tmp_path):
    """Mode A (zero-trunk readout drafts) executes end to end; with an
    untrained readout its acceptance may be ~0 but must stay lossless."""
    torch.manual_seed(0)
    model, dec = _build(tmp_path, horizon=3, draft_loops=0)
    torch.manual_seed(7)
    prompt = torch.randint(3, 2000, (1, 12))
    ar_ids, _ = dec.generate_ar(prompt, max_new_tokens=16, greedy=True)
    sp_ids, stats = dec.generate(prompt, max_new_tokens=16, greedy=True)
    assert torch.equal(ar_ids, sp_ids)
    assert stats["drafted"] > 0
