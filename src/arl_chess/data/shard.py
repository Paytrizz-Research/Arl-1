"""Atomic compact binary shard writer/reader and JSON manifest helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..encoding.board import SAMPLE_DTYPE


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON via temporary file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_manifest(data_dir: str | Path) -> dict[str, Any]:
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_builder_state(data_dir: str | Path) -> dict[str, Any] | None:
    path = Path(data_dir) / "builder_state.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_shard(path: str | Path) -> np.memmap:
    """Open a binary shard as a read-only ``SAMPLE_DTYPE`` memmap."""
    p = Path(path)
    byte_size = p.stat().st_size
    if byte_size % SAMPLE_DTYPE.itemsize != 0:
        raise ValueError(
            f"Corrupt shard {p}: size {byte_size} is not a multiple of {SAMPLE_DTYPE.itemsize}"
        )
    count = byte_size // SAMPLE_DTYPE.itemsize
    return np.memmap(p, dtype=SAMPLE_DTYPE, mode="r", shape=(count,))


class ShardWriter:
    """Buffered, atomic writer for compact ``SAMPLE_DTYPE`` binary shards."""

    def __init__(
        self,
        output_dir: str | Path,
        split: str,
        shard_size: int = 100_000,
        start_shard_idx: int = 0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_size = int(shard_size)
        self.next_shard_idx = int(start_shard_idx)
        self._buffer = np.empty(self.shard_size, dtype=SAMPLE_DTYPE)
        self._pos = 0
        self.shards: list[dict[str, Any]] = []
        self.total_positions = 0

    def add(self, record: np.ndarray) -> None:
        """Append a length-1 ``SAMPLE_DTYPE`` array."""
        self._buffer[self._pos] = record[0]
        self._pos += 1
        if self._pos >= self.shard_size:
            self.flush()

    def add_batch(self, records: np.ndarray) -> None:
        """Append multiple ``SAMPLE_DTYPE`` records."""
        n = len(records)
        offset = 0
        while offset < n:
            space = self.shard_size - self._pos
            take = min(space, n - offset)
            self._buffer[self._pos : self._pos + take] = records[offset : offset + take]
            self._pos += take
            offset += take
            if self._pos >= self.shard_size:
                self.flush()

    def flush(self) -> dict[str, Any] | None:
        """Atomically flush the current buffer to a new ``.bin`` shard."""
        if self._pos == 0:
            return None
        filename = f"{self.split}_{self.next_shard_idx:05d}.bin"
        final_path = self.output_dir / filename
        tmp_path = self.output_dir / (filename + ".tmp")

        view = self._buffer[: self._pos]
        with tmp_path.open("wb") as f:
            view.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, final_path)

        meta = {
            "file": filename,
            "count": int(self._pos),
            "bytes": int(final_path.stat().st_size),
        }
        self.shards.append(meta)
        self.total_positions += int(self._pos)
        self.next_shard_idx += 1
        self._pos = 0
        return meta

    def close(self) -> None:
        self.flush()
