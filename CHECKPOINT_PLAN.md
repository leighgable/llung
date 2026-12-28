```
The real problem is the engine's checkpoint layout, not free space:
Runner.checkpoint() writes two full copies per event — step_N.pt
and latest.pt — and keep_checkpoints: 0 (the default) means nothing is
ever deleted. The 12.5 M-param toy run is 158 MB per file → **316 MB per
checkpoint**; a 50 M-param model would be ~1.2 GB per event. On 50 G local
that's dead after ~40 checkpoints.
Proposed setup for the 250 M run:
  1. Checkpoints on the external drive — `train.checkpoint_dir:
   /run/media/leigh/mcc/codeparrot/llung-ckpt/<run>/`, with
   keep_checkpoints: 6 so the glob-pruning in Runner.checkpoint rotates
   them automatically (it already globs self.ckpt_dir, so this just works
   once the dir is configurable).
2. Local mirror of `latest.pt` only (≤1 GB) in
   run/checkpoints/latest.pt — resume reads that path (train.py:1488,
   cli.py:306), so the run survives an unplugged drive.
3. Write-then-rename for latest.pt (torch.save to .tmp,
   os.replace), so a crash mid-write can't corrupt the resume point — the
   current code has no atomicity there.
4. Set checkpoint_every to the chunk boundary (e.g. every 500–1000 steps,
   not every 25), keeping metrics.csv/TB events local (they're small:
   KB/row).
Zero-code alternative if you'd rather not touch core/train.py: `ln -s
/run/media/leigh/mcc/codeparrot/llung-ckpt/<run> run/checkpoints` before
launching, plus keep_checkpoints: 6. It works, but resume breaks if the
drive is absent, and pruning happens on the external.
```
