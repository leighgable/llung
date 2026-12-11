#!/usr/bin/env python3
"""prep/latex.py -- the unsloth LaTeX OCR dataset, rendered for saccade training.

Runs on the HOST. Reads the parquet shards of the unsloth LaTeX dataset
(1% of linxy/LaTeX_OCR: image + text columns) and writes the fixed-size
layout the saccadic active-vision phases (core/saccade_phases.py)
consume:

    <out>/train.images.bin   uint8  N * (H*W)     grayscale canvas, white bg
    <out>/train.tokens.bin   uint16 N * max_len   codetok ids of the LaTeX,
                                                  EOS-terminated, PAD-padded
    <out>/train.anchor.bin   float32 N * 2        reading anchor (x, y) in [-1, 1]
    <out>/val.*                                     same, from the test split
    <out>/meta.json          canvas, max_len, vocab, tokenizer sha256, counts

The images are formula renderings of varying sizes; each is scaled to
the fixed canvas keeping aspect (height first), pasted top-left on
white -- saccadic grid sampling wants one tensor shape per batch.

The anchor is the centroid of the ink in the leftmost 10% of the
formula's ink columns: where a reader's first fixation lands
(multimodal_training.md stage 1 warms the prompt-to-initial-focus head
on exactly this; stages 2-3 use it as the coverage target region).

    python experiments/prep/latex.py --src /path/to/datasets --out ~/.local/share/llung/data/latex

The parquet shards can also reach a sandbox via web_download (host-side,
operator-approved), then --src $LLUNG_RUNS_DIR/downloads/....

    next: /data add <out>   (in the tui)

A task plug-in loads the bins with np.memmap (see meta.json's "layout"):
images (N, H*W) uint8 -> float / 127.5 - 1 -> (N, 1, H, W); tokens
(N, max_len) uint16; anchors (N, 2) float32.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Annotated, Iterator

import numpy as np
import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/
import codetok  # noqa: E402

DEFAULT_OUT = Path.home() / ".local/share/llung/data/latex"
SPLITS = {"train": "train-*.parquet", "val": "test-*.parquet"}

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def rows(parquet: Path) -> Iterator[tuple[bytes, str]]:
    """(png_bytes, latex_text) batch by batch, memory bounded."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(parquet)
    for batch in f.iter_batches(batch_size=512, columns=["image", "text"]):
        for image, text in zip(batch.column("image").to_pylist(), batch.column("text").to_pylist()):
            yield image["bytes"], text


def render(png: bytes, height: int, width: int) -> np.ndarray:
    """One formula image -> (H, W) uint8 canvas: grayscale, aspect kept,
    top-left on white."""
    from PIL import Image

    im = Image.open(io.BytesIO(png))
    if im.mode in ("RGBA", "LA", "P"):  # flatten transparency onto white
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA"))
    im = im.convert("L")
    scale = min(height / im.height, width / im.width)
    w, h = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    im = im.resize((w, h), Image.BILINEAR)
    canvas = np.full((height, width), 255, dtype=np.uint8)
    canvas[:h, :w] = np.asarray(im)
    return canvas


def ink_anchor(canvas: np.ndarray, ink_threshold: int = 128, band_frac: float = 0.10) -> tuple[float, float]:
    """Centroid of the ink in the leftmost `band_frac` of ink columns, as
    (x, y) in [-1, 1]^2 -- the reading-order first fixation. Blank
    canvases anchor at the upper-left corner."""
    ink = canvas < ink_threshold
    cols = np.flatnonzero(ink.any(axis=0))
    if len(cols) == 0:
        return (-1.0, -1.0)
    band_end = cols[0] + max(1, round((cols[-1] - cols[0] + 1) * band_frac))
    ys, xs = np.nonzero(ink[:, cols[0] : band_end])
    h, w = canvas.shape
    cx = (xs.mean() + cols[0]) / max(w - 1, 1) * 2.0 - 1.0
    cy = ys.mean() / max(h - 1, 1) * 2.0 - 1.0
    return (float(np.clip(cx, -1, 1)), float(np.clip(cy, -1, 1)))


def prep_split(parquet: Path, out: Path, split: str, height: int, width: int,
               max_len: int, limit: int, force: bool) -> dict:
    images_p, tokens_p, anchors_p = (out / f"{split}.{kind}.bin" for kind in ("images", "tokens", "anchors"))
    if all(p.exists() for p in (images_p, tokens_p, anchors_p)) and not force:
        n = anchors_p.stat().st_size // 8
        typer.echo(f"have {split} ({n:,} rows; --force to redo)")
        return {"rows": n, "skipped_long": None, "blank": None}
    n = skipped = blank = 0
    t0 = time.time()
    parts = [p.with_suffix(p.suffix + ".part") for p in (images_p, tokens_p, anchors_p)]
    with parts[0].open("wb") as f_img, parts[1].open("wb") as f_tok, parts[2].open("wb") as f_xy:
        for png, text in rows(parquet):
            ids = codetok.encode(text) + [codetok.EOS]
            if len(ids) > max_len:
                skipped += 1
                continue
            canvas = render(png, height, width)
            anchor = ink_anchor(canvas)
            blank += int(canvas.min() >= 128)
            tok = np.full(max_len, codetok.PAD, dtype=np.uint16)
            tok[: len(ids)] = ids
            f_img.write(canvas.tobytes())
            f_tok.write(tok.tobytes())
            f_xy.write(np.asarray(anchor, dtype=np.float32).tobytes())
            n += 1
            if n % 2000 == 0:
                typer.echo(f"  {split}: {n:,} rows ({n / max(time.time() - t0, 1e-3):,.0f} rows/s)")
            if limit and n >= limit:
                break
    for part, done in zip(parts, (images_p, tokens_p, anchors_p)):
        part.rename(done)
    return {"rows": n, "skipped_long": skipped, "blank": blank}


@app.command()
def main(
    src: Annotated[Path, typer.Option(help="Dataset dir holding data/train-*.parquet + data/test-*.parquet.")] = ...,
    out: Annotated[Path, typer.Option(help="Output data directory.")] = DEFAULT_OUT,
    height: Annotated[int, typer.Option(help="Canvas height in px.")] = 64,
    width: Annotated[int, typer.Option(help="Canvas width in px.")] = 256,
    max_len: Annotated[int, typer.Option(help="Max tokens per formula; longer ones are skipped.")] = 256,
    limit_train: Annotated[int, typer.Option(help="Cap train rows (0 = all 68686).")] = 0,
    limit_val: Annotated[int, typer.Option(help="Cap val rows (0 = all 7632).")] = 0,
    force: Annotated[bool, typer.Option(help="Re-render even if the bins exist.")] = False,
):
    """Render + tokenize the unsloth LaTeX dataset for the saccade phases."""
    src, out = src.expanduser(), out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    assert codetok.VOCAB_SIZE <= 65536, "uint16 storage needs vocab <= 65536"
    tok_sha = codetok.sha256()
    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    if old and (old.get("tokenizer_sha256") != tok_sha or old.get("canvas") != [height, width]) and not force:
        sys.exit(f"{out} was prepped with a different tokenizer/canvas ({old.get('canvas')}): "
                 "rerun with --force")

    stats = {}
    for split, pattern in SPLITS.items():
        shards = sorted((src / "data").glob(pattern))
        if not shards:
            sys.exit(f"missing {src}/data/{pattern}\n  pass --src <dataset dir> "
                     "(or web_download the parquet into $LLUNG_RUNS_DIR/downloads first)")
        stats[split] = prep_split(shards[0], out, split, height, width, max_len,
                                  limit_val if split == "val" else limit_train, force)

    meta = {
        "layout": {
            "images": "<split>.images.bin  uint8   (N, H*W)  row-major; float = u8 / 127.5 - 1 -> (N, 1, H, W)",
            "tokens": "<split>.tokens.bin  uint16  (N, max_len)  codetok ids, EOS end, PAD pad",
            "anchors": "<split>.anchors.bin  float32 (N, 2)  reading anchor (x, y) in [-1, 1]",
        },
        "canvas": [height, width],
        "max_len": max_len,
        "vocab_size": codetok.VOCAB_SIZE,
        "eot_id": codetok.EOS,
        "pad_id": codetok.PAD,
        "tokenizer": "codetok",
        "tokenizer_sha256": tok_sha,
        "anchor": "centroid of ink in the leftmost 10% of ink columns",
        "source": "unsloth latex (1% of linxy/LaTeX_OCR), image+text parquet",
        **{f"{k}_{k2}": v2 for k, v in stats.items() for k2, v2 in v.items()},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    typer.echo(f"\ndone: {out}\n{json.dumps(meta, indent=2)}\n\nnext: /data add {out}   (in the tui)")


if __name__ == "__main__":
    app()
