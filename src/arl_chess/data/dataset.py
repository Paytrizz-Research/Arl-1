"""Fast multi-directory PyTorch IterableDataset with background prefetch over 48B shards."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset

from ..encoding.board import unpack_batch_to_tensor
from .shard import load_manifest, read_shard


def _records_to_targets(
    records: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    move_target = torch.from_numpy(records["move_idx"].astype(np.int64))
    wdl = np.stack(
        [
            records["wdl_w"].astype(np.float32),
            records["wdl_d"].astype(np.float32),
            records["wdl_l"].astype(np.float32),
        ],
        axis=1,
    )
    sums = np.clip(wdl.sum(axis=1, keepdims=True), 1e-6, None)
    wdl = wdl / sums
    wdl_target = torch.from_numpy(wdl)
    mlh_target = torch.from_numpy(records["moves_left"].astype(np.float32) / 100.0)
    return move_target, wdl_target, mlh_target


def _records_to_tensors(
    records: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = unpack_batch_to_tensor(records)
    move_target, wdl_target, mlh_target = _records_to_targets(records)
    return x, move_target, wdl_target, mlh_target


class ChessShardDataset(IterableDataset):
    """Streams shuffled batches directly from one or more compact ``.bin`` shard dirs."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        split: str = "train",
        batch_size: int = 512,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False,
        *,
        data_dirs: list[str | Path] | None = None,
        return_raw: bool = False,
        prefetch_batches: int = 4,
    ) -> None:
        super().__init__()
        if data_dirs is not None:
            self.data_dirs = [Path(d) for d in data_dirs]
        elif data_dir is not None:
            self.data_dirs = [Path(data_dir)]
        else:
            raise ValueError("Either data_dir or data_dirs must be provided")

        self.split = split
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.return_raw = bool(return_raw)
        self.prefetch_batches = int(prefetch_batches)

        self.shard_files: list[Path] = []
        self.total_positions = 0
        key = "train_shards" if split == "train" else "val_shards"
        pos_key = "train_positions" if split == "train" else "val_positions"

        for d in self.data_dirs:
            manifest = load_manifest(d)
            for item in manifest[key]:
                self.shard_files.append(d / item["file"])
            self.total_positions += int(manifest[pos_key])

        self._epoch = 0
        self._start_shard_idx = 0

    def set_epoch(self, epoch: int, start_shard_idx: int = 0) -> None:
        self._epoch = int(epoch)
        self._start_shard_idx = int(start_shard_idx)

    def __len__(self) -> int:
        if self.drop_last:
            return self.total_positions // self.batch_size
        return (self.total_positions + self.batch_size - 1) // self.batch_size

    def _raw_iter(self) -> Iterator[tuple[int, np.ndarray]]:
        rng = np.random.default_rng(self.seed + self._epoch * 1009)
        order = np.arange(len(self.shard_files))
        if self.shuffle:
            rng.shuffle(order)

        for pos_idx in range(self._start_shard_idx, len(order)):
            shard_path = self.shard_files[int(order[pos_idx])]
            mm = read_shard(shard_path)
            n = len(mm)
            if n == 0:
                continue
            arr = np.array(mm, copy=True)
            if self.shuffle:
                perm = rng.permutation(n)
                arr = arr[perm]

            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                if end > n and self.drop_last:
                    break
                yield pos_idx, arr[start:end]

    def __iter__(self) -> Iterator[tuple[int, Any]]:
        if self.prefetch_batches <= 0:
            for pos_idx, batch in self._raw_iter():
                if self.return_raw:
                    yield pos_idx, (batch, *_records_to_targets(batch))
                else:
                    yield pos_idx, _records_to_tensors(batch)
            return

        sentinel = object()
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)
        stop_event = threading.Event()
        err_holder: list[BaseException] = []

        def _producer() -> None:
            try:
                for pos_idx, batch in self._raw_iter():
                    if stop_event.is_set():
                        break
                    if self.return_raw:
                        item = (pos_idx, (batch, *_records_to_targets(batch)))
                    else:
                        item = (pos_idx, _records_to_tensors(batch))
                    while not stop_event.is_set():
                        try:
                            q.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                while not stop_event.is_set():
                    try:
                        q.put(sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                yield item
            if err_holder:
                raise err_holder[0]
        finally:
            stop_event.set()
            worker.join(timeout=1.0)
