"""Streaming builder for Lichess Evaluations DB (``lichess_db_eval.jsonl.zst``).

Produces deduplicated, high-depth Stockfish teacher positions in Arl's 48-byte compact
shard format without downloading the raw 22.5 GB dump to disk.

Properties:
- Selects the highest ``(depth, knodes)`` evaluation per unique FEN
- Filters ``depth >= min_depth`` (default 22)
- Extracts Stockfish PV[0] first move (verified legal) as policy target
- Computes material-aware Stockfish WDL target
- Marks ``moves_left = 255`` (sentinel masked out of MLH loss) and ``elo_avg = 3500``
- Deterministic FEN-hash 95%/5% train/val split (zero leakage)
- Atomic shards, ``builder_state.json``, ``--resume``, and graceful ``SIGINT`` flush
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import signal
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import chess
import numpy as np
import zstandard as zstd

from ..encoding.board import SAMPLE_DTYPE, pack_position
from ..encoding.moves import encode_move
from ..encoding.wdl import compute_board_material, eval_to_wdl
from .shard import ShardWriter, atomic_write_json, load_builder_state

DEFAULT_EVAL_DB_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"


def _is_val_fen(fen: str, val_ratio: float) -> bool:
    digest = hashlib.blake2b(fen.encode("utf-8"), digest_size=4).digest()
    return (int.from_bytes(digest, "little") / 2**32) < val_ratio


class _CountingReader(io.RawIOBase):
    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read(size)
        if chunk:
            self.bytes_read += len(chunk)
        return chunk


def _iter_eval_lines(source: str, counter_holder: dict[str, _CountingReader]) -> Iterator[str]:
    is_url = source.startswith("http://") or source.startswith("https://")
    if is_url:
        req = urllib.request.Request(
            source,
            headers={"User-Agent": "Arl-Chess-EvalBuilder/0.1 (PayTrizz Research)"},
        )
        raw_cm = urllib.request.urlopen(req, timeout=60)
    else:
        raw_cm = open(source, "rb")

    with raw_cm as raw_stream:
        counting = _CountingReader(raw_stream)
        counter_holder["reader"] = counting
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(counting, read_size=1 << 18) as zstream:
            text_stream = io.TextIOWrapper(zstream, encoding="utf-8", errors="ignore")
            for line in text_stream:
                line = line.strip()
                if line:
                    yield line


def parse_eval_row(
    raw_line: str,
    *,
    min_depth: int = 22,
    decided_keep: float = 0.20,
    rng: random.Random | None = None,
) -> tuple[str, np.ndarray] | None:
    """Parse one JSONL row from ``lichess_db_eval`` into ``(fen, rec_48b)`` or None."""
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError:
        return None

    fen = obj.get("fen")
    evals = obj.get("evals")
    if not fen or not evals:
        return None

    # Choose the deepest (tie-break: highest knodes) Stockfish evaluation entry
    best_eval = max(evals, key=lambda e: (int(e.get("depth", 0)), int(e.get("knodes", 0))))
    depth = int(best_eval.get("depth", 0))
    if depth < min_depth:
        return None

    pvs = best_eval.get("pvs")
    if not pvs:
        return None
    pv0 = pvs[0]
    line = pv0.get("line", "")
    if not line:
        return None
    first_uci = line.split(" ", 1)[0]

    cp_w = pv0.get("cp")
    mate_w = pv0.get("mate")
    if cp_w is None and mate_w is None:
        return None

    try:
        board = chess.Board(fen + " 0 1")
        move = chess.Move.from_uci(first_uci)
    except ValueError:
        return None
    if move not in board.legal_moves:
        return None

    turn = board.turn
    if mate_w is not None:
        mate_stm = int(mate_w) if turn == chess.WHITE else -int(mate_w)
        cp_stm = None
        is_decided = True
    else:
        cp_stm = float(cp_w) if turn == chess.WHITE else -float(cp_w)
        mate_stm = None
        is_decided = abs(cp_stm) > 1000.0

    if is_decided and decided_keep < 1.0:
        r = rng.random() if rng is not None else random.random()
        if r > decided_keep:
            return None

    mat = compute_board_material(board)
    wdl = eval_to_wdl(cp_stm, mate_stm, material=mat)
    try:
        move_idx = encode_move(move, turn)
    except ValueError:
        return None

    # moves_left=255 acts as sentinel so MLH loss masks Eval DB rows cleanly
    rec = pack_position(
        board=board,
        move_idx=move_idx,
        wdl=wdl,
        moves_left=255,
        outcome=0,
        repetition=0,
        elo_avg=3500,
    )
    return fen, rec


def build_eval_db_dataset(
    source: str = DEFAULT_EVAL_DB_URL,
    out_dir: str | Path = "data/stage3_eval",
    *,
    max_positions: int = 2_500_000,
    min_depth: int = 22,
    decided_keep: float = 0.20,
    shard_size: int = 250_000,
    val_ratio: float = 0.05,
    seed: int = 42,
    resume: bool = False,
    log_every: int = 250_000,
) -> dict[str, Any]:
    """Stream ``lichess_db_eval.jsonl.zst`` into compact 48-byte shards with safe resume."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    state_path = out_path / "builder_state.json"
    manifest_path = out_path / "manifest.json"

    prev_state = load_builder_state(out_path) if resume else None
    if prev_state is not None:
        rows_scanned = int(prev_state["rows_scanned"])
        rows_accepted = int(prev_state["rows_accepted"])
        skip_rows = rows_scanned
        train_shards_existing = list(prev_state.get("train_shards", []))
        val_shards_existing = list(prev_state.get("val_shards", []))
        train_pos_existing = int(prev_state.get("train_positions", 0))
        val_pos_existing = int(prev_state.get("val_positions", 0))
        train_start_idx = len(train_shards_existing)
        val_start_idx = len(val_shards_existing)
        print(
            f"[Resume] Continuing Eval DB after {rows_scanned:,} scanned / {rows_accepted:,} accepted "
            f"({train_pos_existing:,} train, {val_pos_existing:,} val)."
        )
    else:
        rows_scanned = 0
        rows_accepted = 0
        skip_rows = 0
        train_shards_existing = []
        val_shards_existing = []
        train_pos_existing = 0
        val_pos_existing = 0
        train_start_idx = 0
        val_start_idx = 0

    train_writer = ShardWriter(out_path, "train", shard_size=shard_size, start_shard_idx=train_start_idx)
    val_writer = ShardWriter(out_path, "val", shard_size=shard_size, start_shard_idx=val_start_idx)

    rng = random.Random(seed + rows_scanned)
    stop_requested = False

    def _handle_sigint(_sig: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\n[Signal] SIGINT received — flushing shards and saving Eval DB resume state...")

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    counter_holder: dict[str, _CountingReader] = {}
    t0 = time.perf_counter()

    def _save_state(completed: bool) -> dict[str, Any]:
        train_shards = train_shards_existing + train_writer.shards
        val_shards = val_shards_existing + val_writer.shards
        train_pos = train_pos_existing + train_writer.total_positions
        val_pos = val_pos_existing + val_writer.total_positions
        total_bytes = sum(s["bytes"] for s in train_shards) + sum(s["bytes"] for s in val_shards)
        filters = {
            "source": source,
            "min_depth": min_depth,
            "decided_keep": decided_keep,
            "shard_size": shard_size,
            "val_ratio": val_ratio,
            "seed": seed,
        }
        state = {
            "completed": completed,
            "rows_scanned": rows_scanned,
            "rows_accepted": rows_accepted,
            "train_positions": train_pos,
            "val_positions": val_pos,
            "total_positions": train_pos + val_pos,
            "total_bytes": total_bytes,
            "train_shards": train_shards,
            "val_shards": val_shards,
            "filters": filters,
        }
        atomic_write_json(state_path, state)
        manifest = {
            "format": "arl_compact_48b_v1_evaldb",
            "bytes_per_sample": int(SAMPLE_DTYPE.itemsize),
            "completed": completed,
            "rows_scanned": rows_scanned,
            "rows_accepted": rows_accepted,
            "avg_elo": 3500.0,
            "train_positions": train_pos,
            "val_positions": val_pos,
            "total_positions": train_pos + val_pos,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "train_shards": train_shards,
            "val_shards": val_shards,
            "filters": filters,
        }
        atomic_write_json(manifest_path, manifest)
        return manifest

    completed = False
    try:
        for line in _iter_eval_lines(source, counter_holder):
            if stop_requested:
                break
            rows_scanned += 1
            if rows_scanned <= skip_rows:
                continue

            parsed = parse_eval_row(line, min_depth=min_depth, decided_keep=decided_keep, rng=rng)
            if parsed is None:
                continue
            fen, rec = parsed
            (val_writer if _is_val_fen(fen, val_ratio) else train_writer).add(rec)
            rows_accepted += 1

            if rows_accepted % log_every == 0:
                elapsed = max(0.001, time.perf_counter() - t0)
                reader = counter_holder.get("reader")
                mb_read = (reader.bytes_read / (1024 * 1024)) if reader else 0.0
                train_now = train_pos_existing + train_writer.total_positions + train_writer._pos
                val_now = val_pos_existing + val_writer.total_positions + val_writer._pos
                print(
                    f"[EvalDB] scanned={rows_scanned:,} accepted={rows_accepted:,} "
                    f"pos={train_now + val_now:,} (train={train_now:,}, val={val_now:,}) "
                    f"streamed={mb_read:.1f}MB ({mb_read/elapsed:.2f}MB/s) "
                    f"rate={rows_accepted/elapsed:.0f} pos/s elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if max_positions > 0 and rows_accepted >= max_positions:
                completed = True
                break
        else:
            completed = not stop_requested
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        train_writer.close()
        val_writer.close()
        manifest = _save_state(completed=completed)

    elapsed = time.perf_counter() - t0
    print(
        f"[EvalDB] {'COMPLETED' if completed else 'PAUSED'}: "
        f"pos={manifest['total_positions']:,} (train={manifest['train_positions']:,}, val={manifest['val_positions']:,}), "
        f"scanned={manifest['rows_scanned']:,}, size={manifest['total_mb']:.2f}MB, elapsed={elapsed:.1f}s"
    )
    return manifest
