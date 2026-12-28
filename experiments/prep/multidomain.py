#!/usr/bin/env python3
"""prep/multidomain.py -- parameter-matched multi-domain corpus, tokenized offline.

Runs on the HOST (needs network; training sandboxes do not have it).
Streams a configurable token budget from each source, tokenizes with the
muxtok boundless tokenizer (Rust FastTokenizer, vocab 65,536 -> uint16
storage), and writes the `tokens` task layout (core/tasks.py:TokenStream)
per domain:

    <out>/codeparrot/train.bin     uint16 ids, docs joined by <|endoftext|>
    <out>/codeparrot/val.bin        held-out continuation of the same stream
    <out>/codeparrot/meta.json      dtype, vocab_size, eot id, source, counts
    <out>/fineweb-edu/...
    <out>/proof-pile-2/...
    <out>/meta.json                 run-level summary (budgets, tokenizer)

"Parameter-matched": each domain's share of the TOTAL train budget is set
by --mix (default 45% fineweb-edu / 30% codeparrot / 25% proof-pile-2).
Val is an additional --val-fraction of each domain's train budget, taken
from the continuation of each stream (train/val disjoint by construction).

    torch-python experiments/prep/multidomain.py \
        --out /run/media/leigh/mcc/tok_data/multidomain \
        --total-tokens 300_000_000

Sources:
  * codeparrot/codeparrot-clean   (datasets lib, `content` field)
  * HuggingFaceFW/fineweb-edu     (ungated mirror of the GATED
                                  HuggingFaceTB/fineweb-edu, config
                                  sample-10BT, `text` field; the TB repo
                                  401s without a token that accepted the
                                  terms)
  * EleutherAI/proof-pile-2       NOT datasets-lib loadable (script
                                  dataset, jsonl.zst shards). Streamed
                                  directly from HF resolve URLs with
                                  stdlib compression.zstd. Its three
                                  sub-corpora (arxiv 29B, open-web-math
                                  15B, algebraic-stack 11B = paper mix)
                                  are interleaved by weighted fair
                                  queuing on consumed characters.

Notes:
  * Docs are used in stream order for the datasets-lib domains; pass
    --shuffle-buffer N for a shuffled reservoir window (RAM: N rows).
  * --workers > 1 runs domains concurrently (Rust encode + HF IO both
    release the GIL).
  * The boundless model has PickyBPE deletions whose greedy path can hit
    a deleted token on rare strings ("TeX"); those docs are re-encoded
    word by word, bad words skipped, counts in each meta.json.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Iterator

import numpy as np
import typer

DEFAULT_TOKENIZER = Path(__file__).resolve().parents[1] / "muxtok" / "hf_boundless_64k" / "boundless.model"
EOT_ID = 65_280  # <|endoftext|> -- first special token (train_boundless.py layout)
VOCAB_SIZE = 65_536
DEFAULT_OUT = Path("/run/media/leigh/mcc/tok_data/multidomain")

HF = "https://huggingface.co"
PP2 = f"{HF}/datasets/EleutherAI/proof-pile-2"
# paper mix: arxiv 29B, open-web-math 15B, algebraic-stack 11B (of 55B)
PP2_MIX = {"arxiv": 29 / 55, "open-web-math": 15 / 55, "algebraic-stack": 11 / 55}

DEFAULT_MIX = {"fineweb-edu": 45, "codeparrot": 30, "proof-pile-2": 25}

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@dataclass
class DomainSpec:
    name: str
    repo: str | None          # datasets-lib repo
    config: str | None
    fields: list[str]         # row field(s) forming one document
    train_tokens: int
    val_tokens: int
    kind: str = "hf"          # "hf" (datasets lib) | "pp2" (jsonl.zst urls)


# name -> (datasets-lib repo or None, config, fields)
DOMAINS: dict[str, tuple[str | None, str | None, str]] = {
    "codeparrot": ("codeparrot/codeparrot-clean", None, "content"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    "proof-pile-2": (None, None, "text"),  # special-cased, kind="pp2"
}


def parse_domain(name: str, value: str) -> tuple[str | None, str | None]:
    """--dataset name=repo[:config]"""
    repo, _, config = value.partition(":")
    return repo or DOMAINS[name][0], config or DOMAINS[name][1]


def texts(rows: Iterator[dict], fields: list[str]) -> Iterator[str]:
    if len(fields) == 1:
        f = fields[0]
        for row in rows:
            t = row.get(f)
            if t:
                yield t
    else:  # multi-field join: one row -> one document
        for row in rows:
            doc = "\n".join(p for p in (row.get(f, "") for f in fields) if p)
            if doc:
                yield doc


# ---------------------------------------------------------------------------
# proof-pile-2: raw jsonl.zst shards over HTTP, three sub-corpora interleaved
# ---------------------------------------------------------------------------

def _http(url: str):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "llung-prep"}), timeout=120)


def pp2_shards(sub: str) -> list[str]:
    """Train-shard URLs for one proof-pile-2 sub-corpus, listed from the HF API."""
    with _http(f"{HF}/api/datasets/EleutherAI/proof-pile-2/tree/main/{sub}/train") as resp:
        names = [e["path"].rsplit("/", 1)[-1] for e in json.load(resp)
                 if e["path"].endswith(".jsonl.zst")]
    if not names:  # paginated tree API fallback
        with _http(f"{HF}/api/datasets/EleutherAI/proof-pile-2") as resp:
            names = [s["rfilename"].rsplit("/", 1)[1] for s in json.load(resp)["siblings"]
                     if s["rfilename"].startswith(f"{sub}/train/")]
    return [f"{PP2}/resolve/main/{sub}/train/{n}" for n in sorted(names)]


def pp2_docs(sub: str) -> Iterator[dict]:
    from compression import zstd

    for url in pp2_shards(sub):
        with _http(url) as resp, zstd.ZstdFile(resp) as f:
            for line in f:
                yield json.loads(line)


def pp2_stream(mix: dict[str, float]) -> Iterator[dict]:
    """Weighted fair interleave of the three sub-corpora, by consumed chars."""
    streams = {sub: texts(pp2_docs(sub), ["text"]) for sub in mix}
    spent = {sub: 0.0 for sub in mix}
    live = dict(streams)
    while live:
        # sub-corpus furthest below its mix share picks next
        sub = min(live, key=lambda s: spent[s] / mix[s])
        try:
            doc = next(live[sub])
        except StopIteration:
            del live[sub]
            continue
        spent[sub] += len(doc)
        yield {"text": doc}


# ---------------------------------------------------------------------------
# datasets-lib domains
# ---------------------------------------------------------------------------

def stream_rows(spec: DomainSpec, shuffle_buffer: int) -> Iterator[dict]:
    if spec.kind == "pp2":
        yield from pp2_stream(PP2_MIX)
        return
    from datasets import load_dataset

    ds = load_dataset(spec.repo, spec.config, split="train", streaming=True)
    if shuffle_buffer > 0:
        ds = ds.shuffle(buffer_size=shuffle_buffer, seed=1234)
    yield from ds


# ---------------------------------------------------------------------------
# tokenize + write
# ---------------------------------------------------------------------------

def encode_safe(tok, doc: str) -> tuple[list[int], int]:
    """(ids, n_skipped_words). Word-level encode, skipping undecodable words."""
    try:
        return tok.encode(doc, allowed_special="all"), 0
    except RuntimeError:
        ids: list[int] = []
        lost = 0
        for word in doc.split(" "):
            try:
                ids.extend(tok.encode(word, allowed_special="all"))
            except RuntimeError:
                lost += 1
        return ids, lost


def encode_batch_safe(tok, batch: list[str]) -> list[tuple[list[int], int]]:
    try:
        return [(ids, 0) for ids in tok.encode_batch(batch, allowed_special="all")]
    except RuntimeError:
        return [encode_safe(tok, doc) for doc in batch]


def write_split(rows: Iterator[dict], spec: DomainSpec,
                budget: int, dest: Path, tok) -> tuple[int, int]:
    """Tokenize `budget` tokens of `rows` into dest as uint16; docs EOT-joined.
    Returns (tokens_written, skipped_words)."""
    part = dest.with_suffix(".bin.part")
    n = n_docs = losses = 0
    t0 = time.time()
    with part.open("wb") as f:
        batch: list[str] = []
        for doc in texts(rows, spec.fields):
            batch.append(doc)
            if len(batch) < 256:
                continue
            out = encode_batch_safe(tok, batch)
            for ids, lost in out:
                arr = np.asarray(ids + [EOT_ID], dtype=np.uint16)
                f.write(arr.tobytes())
                n += len(arr)
                losses += lost
            n_docs += len(batch)
            batch = []
            typer.echo(f"  [{spec.name}] {dest.name}: {n:,} / {budget:,} tokens, "
                       f"{n_docs:,} docs, {losses} skipped words, "
                       f"{n / max(time.time() - t0, 1e-3):,.0f} tok/s")
            if n >= budget:
                break
        if batch and n < budget:
            for ids, lost in encode_batch_safe(tok, batch):
                arr = np.asarray(ids + [EOT_ID], dtype=np.uint16)
                f.write(arr.tobytes())
                n += len(arr)
                losses += lost
            n_docs += len(batch)
    part.rename(dest)
    typer.echo(f"  [{spec.name}] {dest.name}: done, {n:,} tokens, {n_docs:,} docs, "
               f"{losses} skipped words")
    return n, losses


def run_domain(spec: DomainSpec, out_dir: Path, model: Path,
               shuffle_buffer: int, force: bool) -> dict:
    from boundlessbpe import FastTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = FastTokenizer()
    tok.load(str(model))

    meta_path = out_dir / "meta.json"
    if (out_dir / "train.bin").exists() and not force:
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        typer.echo(f"[{spec.name}] have train.bin ({meta.get('train_tokens', '?')} tokens; --force to redo)")
        return {"name": spec.name, "skipped": True, **meta}

    rows = stream_rows(spec, shuffle_buffer)
    counts: dict[str, int] = {}
    losses: dict[str, int] = {}
    for split, budget in (("train", spec.train_tokens), ("val", spec.val_tokens)):
        dest = out_dir / f"{split}.bin"
        if dest.exists() and not force:
            counts[split] = dest.stat().st_size // 2
            losses[split] = 0
            typer.echo(f"[{spec.name}] have {dest.name} ({counts[split]:,} tokens)")
            continue
        counts[split], losses[split] = write_split(rows, spec, budget, dest, tok)

    meta = {
        "dtype": "uint16",
        "vocab_size": VOCAB_SIZE,
        "eot_id": EOT_ID,
        "tokenizer": str(model),
        "train_tokens": counts["train"],
        "val_tokens": counts["val"],
        "skipped_words": losses,
        "source": (spec.repo + (f" (config {spec.config})" if spec.config else ""))
                   if spec.repo else
                   "EleutherAI/proof-pile-2 (arxiv/open-web-math/"
                   "algebraic-stack interleaved, paper mix)",
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return {"name": spec.name, "skipped": False, **meta}


@app.command()
def main(
    out: Annotated[Path, typer.Option(help="Output directory (external drive).")] = DEFAULT_OUT,
    total_tokens: Annotated[int, typer.Option(help="Total train token budget across all domains.")] = 300_000_000,
    mix: Annotated[list[str], typer.Option(help="Domain share of total: name=pct. Repeatable; unset domains keep their default.")] = [],
    val_fraction: Annotated[float, typer.Option(help="Val tokens per domain, as a fraction of that domain's train budget.")] = 0.02,
    dataset: Annotated[list[str], typer.Option(help="Override a datasets-lib domain: name=repo[:config]. Repeatable.")] = [],
    shuffle_buffer: Annotated[int, typer.Option(help="Reservoir buffer for stream order; 0 = dataset order (proof-pile-2 always interleaves).")] = 10_000,
    workers: Annotated[int, typer.Option(help="Domains processed concurrently.")] = 1,
    tokenizer: Annotated[Path, typer.Option(help="FastTokenizer .model file.")] = DEFAULT_TOKENIZER,
    force: Annotated[bool, typer.Option(help="Re-tokenize even if train.bin exists.")] = False,
):
    """Stream a percentage-mixed corpus from each domain, tokenize with muxtok, write .bin files."""
    out = out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    model = tokenizer.expanduser()
    assert model.exists(), f"tokenizer not found: {model}"
    assert VOCAB_SIZE <= 65536, "uint16 storage needs vocab <= 65536"

    shares = dict(DEFAULT_MIX)
    for m in mix:
        name, _, pct = m.partition("=")
        if name not in DOMAINS:
            sys.exit(f"unknown domain {name!r}; known: {list(DOMAINS)}")
        shares[name] = float(pct)
    total_pct = sum(shares.values())
    if total_pct != 100:
        typer.echo(f"mix sums to {total_pct}%, normalizing to 100%")
        shares = {k: v * 100 / total_pct for k, v in shares.items()}

    overrides = {}
    for d in dataset:
        name, _, value = d.partition("=")
        if name not in DOMAINS:
            sys.exit(f"unknown domain {name!r}; known: {list(DOMAINS)}")
        overrides[name] = value

    specs = []
    for name, (repo, config, fields) in DOMAINS.items():
        if name in overrides:
            repo, config = parse_domain(name, overrides[name])
        train = round(total_tokens * shares[name] / 100)
        specs.append(DomainSpec(name, repo, config, fields.split("\n"),
                                train, round(train * val_fraction),
                                kind="pp2" if name == "proof-pile-2" else "hf"))
        typer.echo(f"[{name}] budget {train:,} train + {round(train * val_fraction):,} val "
                   f"({shares[name]:g}% of total)")

    t0 = time.time()
    results = []
    if workers > 1:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_domain, s, out / s.name, model,
                                shuffle_buffer, force): s for s in specs}
            for fut in cf.as_completed(futs):
                results.append(fut.result())
    else:
        for s in specs:
            results.append(run_domain(s, out / s.name, model, shuffle_buffer, force))

    summary = {
        "tokenizer": str(model),
        "eot_id": EOT_ID,
        "dtype": "uint16",
        "total_tokens_requested": total_tokens,
        "mix_percent": shares,
        "val_fraction": val_fraction,
        "shuffle_buffer": shuffle_buffer,
        "seconds": round(time.time() - t0, 1),
        "domains": {r.pop("name"): r for r in sorted(results, key=lambda r: r["name"])},
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2))
    typer.echo(f"\ndone in {summary['seconds']}s: {out}\n{json.dumps(summary, indent=2)}")
    typer.echo("next: point the tokens task at a domain dir, e.g. "
               f"path={out}/codeparrot  (or mix domains in the model's loader)")


if __name__ == "__main__":
    app()
