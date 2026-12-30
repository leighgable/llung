"""hrl/data.py -- bounded, resumable DAgger shard aggregation (plan 5.2).

Each Stage-B iteration appends ONE shard: the learner's own trajectories
with teacher labels at every visited state. Shards are never replaced by
fresh oracle trajectories -- that would recreate Stage A and defeat the
distribution correction.

Resumability: every shard is content-addressed (cheap structural hash +
the iteration index) and the manifest is written atomically; a rerun after
failure sees existing shards and refuses to duplicate them. Retention is
bounded: the newest `keep` shards plus shard 0 (early mistakes the
learner must not forget) survive compaction.

Shard payloads are flat tensor dicts: each per-step tensor is (T*B, ...),
plus "lengths" (B,) recording how many of the T steps each sequence kept
(the learner cuts episodes at termination; padding is dropped, not
masked -- shards store real visited states only). `initial_state` tensors
live under the "state/" prefix, flattened by AgentState.to_dict().
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import torch

from .adapters import AgentState


@dataclass
class ShardMeta:
    shard_id: str
    iteration: int
    parent_checkpoint: str      # which policy generated these states
    env_version: str
    teacher_version: str
    n_sequences: int
    n_steps: int
    created: str


class ShardStore:
    """A run-dir shard directory + manifest.json."""

    def __init__(self, root: Path, keep: int = 20):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep = max(1, int(keep))
        self._manifest_path = self.root / "manifest.json"
        self._meta: list[ShardMeta] = self._load_manifest()

    def _load_manifest(self) -> list[ShardMeta]:
        if not self._manifest_path.is_file():
            return []
        try:
            raw = json.loads(self._manifest_path.read_text())
            return [ShardMeta(**entry) for entry in raw.get("shards", [])]
        except (OSError, ValueError, TypeError):
            return []

    def _write_manifest(self) -> None:
        payload = {"shards": [asdict(m) for m in self._meta]}
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, self._manifest_path)

    @property
    def manifest(self) -> list[ShardMeta]:
        return list(self._meta)

    def has_iteration(self, iteration: int) -> bool:
        """Idempotent transitions: a rerun never re-adds an iteration."""
        return any(m.iteration == iteration for m in self._meta)

    def _shard_id(self, iteration: int, tensors: dict[str, torch.Tensor]) -> str:
        h = hashlib.sha1()
        h.update(str(iteration).encode())
        for key in sorted(tensors):
            t = tensors[key]
            h.update(key.encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(str(t.dtype).encode())
            flat = t.detach().reshape(-1).cpu() if t.numel() else t.reshape(-1).cpu()
            probe = flat[:8] if flat.numel() >= 8 else flat
            h.update(probe.numpy().tobytes())
        return f"iter{iteration:04d}-{h.hexdigest()[:8]}"

    @staticmethod
    def _flatten(batch) -> dict[str, torch.Tensor]:
        """SequenceBatch (T,B,...) -> flat {(T*B, ...)} with lengths (B,)."""
        T, B = batch.T, batch.B
        out: dict[str, torch.Tensor] = {}
        for name in ("observations", "actions", "rewards", "terminated", "truncated",
                     "reset_mask", "valid_mask", "teacher_actions", "teacher_gaze",
                     "old_log_prob", "old_values"):
            value = getattr(batch, name)
            if value is None:
                continue
            out[name] = value.reshape(T * B, *value.shape[2:]).contiguous()
        if batch.goals is not None:
            out["goals"] = batch.goals.reshape(T * B, *batch.goals.shape[2:]).contiguous()
        for key, value in batch.privileged.items():
            out[f"privileged/{key}"] = value.reshape(T * B, *value.shape[2:]).contiguous()
        if batch.initial_state is not None:
            state = batch.initial_state
            for key, value in state.to_dict().items():
                out[f"state/{key}"] = value.contiguous()
        out["lengths"] = torch.full((B,), T, dtype=torch.int64)
        return out

    def add(self, batch, *, iteration: int, parent_checkpoint: str,
            env_version: str, teacher_version: str) -> ShardMeta:
        """Store one iteration shard. Idempotent per iteration: if the
        iteration already exists (resume after a crash between the shard
        write and the controller checkpoint), the stored shard wins."""
        if self.has_iteration(iteration):
            return next(m for m in self._meta if m.iteration == iteration)
        tensors = self._flatten(batch)
        shard_id = self._shard_id(iteration, tensors)
        meta = ShardMeta(
            shard_id=shard_id, iteration=iteration,
            parent_checkpoint=str(parent_checkpoint),
            env_version=env_version, teacher_version=teacher_version,
            n_sequences=batch.B, n_steps=int(batch.valid_mask.sum()),
            created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        tmp = self.root / f"{shard_id}.pt.tmp"
        torch.save(tensors, tmp)
        os.replace(tmp, self.root / f"{shard_id}.pt")
        self._meta.append(meta)
        self._write_manifest()
        self.compact()
        return meta

    def _kept_metas(self) -> list[ShardMeta]:
        """Retention policy: shard 0 + the newest `keep` shards."""
        if len(self._meta) <= self.keep + 1:
            return list(self._meta)
        head = self._meta[:1]
        tail = self._meta[-self.keep:]
        return head + [m for m in tail if m.iteration != head[0].iteration]

    def compact(self) -> None:
        """Drop everything beyond shard 0 + the newest `keep`: shard files
        AND manifest entries (the manifest itself must stay bounded)."""
        kept = self._kept_metas()
        kept_ids = {m.shard_id for m in kept}
        for path in self.root.glob("*.pt"):
            if path.stem not in kept_ids:
                path.unlink(missing_ok=True)
        if len(self._meta) != len(kept):
            self._meta = kept
            self._write_manifest()

    def load(self, state_from_dict, device="cpu") -> list:
        """Load kept shards as SequenceBatches (one per shard, device-moved).

        `state_from_dict(tensors, B)` rebuilds the AgentState for one shard
        from its "state/" tensors; agents without state pass a no-op.
        """
        batches = []
        for meta in self._kept_metas():
            path = self.root / f"{meta.shard_id}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"shard {path} missing (corrupt store)")
            flat = torch.load(path, map_location=device, weights_only=True)
            lengths = flat.pop("lengths")
            B = int(lengths.shape[0])
            T = int(lengths[0])
            if not bool((lengths == T).all()):
                raise ValueError("ragged shards are not supported; store fixed-length shards")

            def unflatten(name):
                value = flat.pop(name)
                return value.reshape(T, B, *value.shape[1:])

            fields = {}
            for name in ("observations", "actions", "rewards", "terminated", "truncated",
                         "reset_mask", "valid_mask", "teacher_actions", "teacher_gaze",
                         "old_log_prob", "old_values"):
                if name in flat:
                    fields[name] = unflatten(name)
            fields["goals"] = unflatten("goals") if "goals" in flat else None
            priv = {}
            for key in [k for k in flat if k.startswith("privileged/")]:
                priv[key.split("/", 1)[1]] = unflatten(key)
            state_tensors = {k.split("/", 1)[1]: flat.pop(k) for k in [k for k in flat if k.startswith("state/")]}
            state = state_from_dict(state_tensors, B) if state_tensors else None
            from .batch import SequenceBatch  # local: avoid an import cycle

            batches.append(SequenceBatch(
                initial_state=state,
                privileged=priv,
                **fields,
            ))
        return batches
