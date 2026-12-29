"""Compact binary shard I/O, Lichess streaming pipeline, and PyTorch dataset."""

from .dataset import ChessShardDataset
from .shard import ShardWriter, atomic_write_json, load_builder_state, load_manifest, read_shard
from .stream_lichess import build_dataset_from_pgn_zst

__all__ = [
    "ShardWriter",
    "atomic_write_json",
    "load_manifest",
    "load_builder_state",
    "read_shard",
    "build_dataset_from_pgn_zst",
    "ChessShardDataset",
]
