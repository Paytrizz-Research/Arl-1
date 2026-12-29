"""Streaming Lichess ``.pgn.zst`` builder with 2026 data hygiene and safe resume.

Key quality controls:
- Fast text pre-filtering before touching ``python-chess``
- Required Stockfish ``[%eval ...]`` annotations
- ``Termination == "Normal"`` and ``TimeControl base >= min_base_seconds``
- Material-aware Stockfish WDL blended with actual game outcome
- Anti-blunder filter (drops moves losing > ``max_blunder_cp`` or throwing away forced mate)
- Opening transposition cap (limits duplicate opening positions at ``ply < 16``)
- Game-level train/val split (zero leakage across plies)
- Atomic shard writes, ``builder_state.json``, ``--resume``, and graceful ``SIGINT`` flush
"""

from __future__ import annotations

import hashlib
import io
import os
import random
import re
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
from ..encoding.wdl import blend_wdl, compute_board_material, eval_to_wdl, parse_eval_comment
from .shard import ShardWriter, atomic_write_json, load_builder_state

_HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
_MOVE_OR_COMMENT_RE = re.compile(
    r"\{([^}]*)\}|([PNBRQK]?[a-h]?[1-8]?x?[a-h][1-8](?:=[NBRQ])?[+#]?|O-O-O[+#]?|O-O[+#]?)"
)
_EVAL_TAG_RE = re.compile(r"\[%eval\s+([#+-]?[0-9.]+)\]")

_RESULT_MAP = {
    "1-0": 1,
    "0-1": -1,
    "1/2-1/2": 0,
}


def _parse_base_seconds(tc: str) -> int:
    if not tc or tc == "-":
        return 0
    parts = tc.split("+")
    try:
        return int(parts[0])
    except ValueError:
        return 0


def _is_val_game(game_key: str, val_ratio: float) -> bool:
    digest = hashlib.blake2b(game_key.encode("utf-8"), digest_size=4).digest()
    val = int.from_bytes(digest, "little") / 2**32
    return val < val_ratio


def _eval_to_stm_score(
    cp_white: float | None,
    mate_white: int | None,
    turn: chess.Color,
) -> tuple[float | None, int | None]:
    if mate_white is not None:
        m = mate_white if turn == chess.WHITE else -mate_white
        return None, m
    if cp_white is not None:
        cp = cp_white if turn == chess.WHITE else -cp_white
        return cp, None
    return None, None


def _is_blunder(
    cp_before_stm: float | None,
    mate_before_stm: int | None,
    cp_after_stm: float | None,
    mate_after_stm: int | None,
    max_blunder_cp: float,
) -> bool:
    """Return True if the played move dropped evaluation badly from mover's POV."""
    # Note: after the move, opponent is to move, so negate opponent's eval back to mover
    m_after = -mate_after_stm if mate_after_stm is not None else None
    c_after = -cp_after_stm if cp_after_stm is not None else None

    if mate_before_stm is not None and mate_before_stm > 0:
        # Threw away a forced mate
        if m_after is None or m_after < 0:
            if c_after is None or c_after < 400.0:
                return True
        return False

    if m_after is not None and m_after < 0:
        # Walked into forced mate
        if mate_before_stm is None or mate_before_stm >= 0:
            return True

    if cp_before_stm is not None and c_after is not None:
        return (cp_before_stm - c_after) > max_blunder_cp

    return False


class _CountingReader(io.RawIOBase):
    """Wraps a binary stream to track compressed bytes read."""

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


def _iter_raw_games(source: str, counter_holder: dict[str, _CountingReader]) -> Iterator[tuple[dict[str, str], str]]:
    """Stream PGN games as (headers_dict, movetext_str) from HTTP URL or local .pgn.zst."""
    is_url = source.startswith("http://") or source.startswith("https://")
    if is_url:
        req = urllib.request.Request(
            source,
            headers={"User-Agent": "Arl-Chess-DataBuilder/0.1 (PayTrizz Research)"},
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
            headers: dict[str, str] = {}
            movetext_lines: list[str] = []
            in_movetext = False

            for raw_line in text_stream:
                line = raw_line.strip()
                if not line:
                    if in_movetext and headers:
                        yield headers, " ".join(movetext_lines)
                        headers = {}
                        movetext_lines = []
                        in_movetext = False
                    elif headers:
                        in_movetext = True
                    continue

                if not in_movetext and line.startswith("["):
                    m = _HEADER_RE.match(line)
                    if m:
                        headers[m.group(1)] = m.group(2)
                    continue

                in_movetext = True
                movetext_lines.append(line)

            if headers and movetext_lines:
                yield headers, " ".join(movetext_lines)


def _passes_prefilter(
    headers: dict[str, str],
    movetext: str,
    min_elo: int,
    min_base_seconds: int,
    require_eval: bool,
) -> tuple[bool, int, int]:
    """Fast string pre-filter before calling python-chess."""
    result_str = headers.get("Result", "")
    if result_str not in _RESULT_MAP:
        return False, 0, 0
    if headers.get("Termination", "") != "Normal":
        return False, 0, 0
    if headers.get("Variant", "Standard") not in ("", "Standard"):
        return False, 0, 0
    try:
        w_elo = int(headers.get("WhiteElo", "0"))
        b_elo = int(headers.get("BlackElo", "0"))
    except ValueError:
        return False, 0, 0
    if w_elo < min_elo or b_elo < min_elo:
        return False, 0, 0
    if _parse_base_seconds(headers.get("TimeControl", "")) < min_base_seconds:
        return False, 0, 0
    if require_eval and "[%eval " not in movetext:
        return False, 0, 0
    return True, _RESULT_MAP[result_str], (w_elo + b_elo) // 2


def _extract_game_samples(
    movetext: str,
    result_white: int,
    elo_avg: int,
    *,
    rng: random.Random,
    opening_counts: dict[tuple[Any, ...], int],
    max_blunder_cp: float,
    max_opening_dup: int,
    sf_weight: float,
    early_ply_keep: float,
    decided_keep: float,
) -> list[np.ndarray]:
    """Parse one pre-filtered game and extract high-quality compact position records."""
    tokens: list[tuple[str, tuple[float | None, int | None] | None]] = []
    # Pairs of (san, eval_after_move)
    pending_san: str | None = None
    for m in _MOVE_OR_COMMENT_RE.finditer(movetext):
        comment, san = m.group(1), m.group(2)
        if san is not None:
            if pending_san is not None:
                tokens.append((pending_san, None))
            pending_san = san
        elif comment is not None and pending_san is not None:
            em = _EVAL_TAG_RE.search(comment)
            ev = parse_eval_comment(em.group(1)) if em else None
            tokens.append((pending_san, ev))
            pending_san = None
    if pending_san is not None:
        tokens.append((pending_san, None))

    total_plies = len(tokens)
    if total_plies < 12:
        return []

    board = chess.Board()
    rep_counts: dict[Any, int] = {board._transposition_key(): 1}

    # Initial position eval (standard slight White opening edge if not annotated)
    prev_cp_w: float | None = 20.0
    prev_mate_w: int | None = None

    records: list[np.ndarray] = []

    for ply, (san, ev_after) in enumerate(tokens):
        turn = board.turn
        mat_before = compute_board_material(board)
        tkey = board._transposition_key()
        rep_before = rep_counts.get(tkey, 1) - 1  # 0 = first occurrence

        try:
            move = board.parse_san(san)
        except ValueError:
            # Abort malformed movetext cleanly
            return records

        cp_before_stm, mate_before_stm = _eval_to_stm_score(prev_cp_w, prev_mate_w, turn)
        has_eval_after = ev_after is not None and (ev_after[0] is not None or ev_after[1] is not None)
        next_cp_w, next_mate_w = ev_after if has_eval_after else (None, None)

        keep = has_eval_after and (prev_cp_w is not None or prev_mate_w is not None)
        if keep and ply < 6 and rng.random() > early_ply_keep:
            keep = False

        if keep and ply < 16:
            seen = opening_counts.get(tkey, 0)
            if seen >= max_opening_dup:
                keep = False
            else:
                opening_counts[tkey] = seen + 1

        if keep and has_eval_after:
            # Check blunder from mover perspective (next_eval is from opponent turn = not turn)
            cp_after_opp, mate_after_opp = _eval_to_stm_score(next_cp_w, next_mate_w, not turn)
            if _is_blunder(cp_before_stm, mate_before_stm, cp_after_opp, mate_after_opp, max_blunder_cp):
                keep = False

        if keep:
            is_decided = (mate_before_stm is not None) or (
                cp_before_stm is not None and abs(cp_before_stm) > 1000.0
            )
            if is_decided and rng.random() > decided_keep:
                keep = False

        if keep:
            outcome_stm = result_white if turn == chess.WHITE else -result_white
            sf_wdl = eval_to_wdl(cp_before_stm, mate_before_stm, material=mat_before)
            target_wdl = blend_wdl(sf_wdl, outcome_stm, sf_weight=sf_weight)
            moves_left = max(0, total_plies - ply)
            move_idx = encode_move(move, turn)
            records.append(
                pack_position(
                    board=board,
                    move_idx=move_idx,
                    wdl=target_wdl,
                    moves_left=moves_left,
                    outcome=outcome_stm,
                    repetition=rep_before,
                    elo_avg=elo_avg,
                )
            )

        board.push(move)
        new_key = board._transposition_key()
        rep_counts[new_key] = rep_counts.get(new_key, 0) + 1
        prev_cp_w, prev_mate_w = next_cp_w, next_mate_w

    return records


def build_dataset_from_pgn_zst(
    source: str,
    out_dir: str | Path,
    *,
    max_games: int = 10_000,
    min_elo: int = 2000,
    min_base_seconds: int = 180,
    require_eval: bool = True,
    max_blunder_cp: float = 120.0,
    max_opening_dup: int = 5,
    sf_weight: float = 0.75,
    early_ply_keep: float = 0.15,
    decided_keep: float = 0.15,
    shard_size: int = 100_000,
    val_ratio: float = 0.05,
    seed: int = 42,
    resume: bool = False,
    log_every_games: int = 1000,
) -> dict[str, Any]:
    """Stream a Lichess ``.pgn.zst`` file/URL into compact 48-byte binary shards."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    state_path = out_path / "builder_state.json"
    manifest_path = out_path / "manifest.json"

    prev_state = load_builder_state(out_path) if resume else None
    if prev_state is not None:
        games_scanned = int(prev_state["games_scanned"])
        games_accepted = int(prev_state["games_accepted"])
        skip_scanned = games_scanned
        elo_sum = int(prev_state.get("elo_sum", 0))
        train_shards_existing = list(prev_state.get("train_shards", []))
        val_shards_existing = list(prev_state.get("val_shards", []))
        train_pos_existing = int(prev_state.get("train_positions", 0))
        val_pos_existing = int(prev_state.get("val_positions", 0))
        train_start_idx = len(train_shards_existing)
        val_start_idx = len(val_shards_existing)
        print(
            f"[Resume] Continuing after {games_scanned} scanned / {games_accepted} accepted games "
            f"({train_pos_existing} train, {val_pos_existing} val positions)."
        )
    else:
        games_scanned = 0
        games_accepted = 0
        skip_scanned = 0
        elo_sum = 0
        train_shards_existing = []
        val_shards_existing = []
        train_pos_existing = 0
        val_pos_existing = 0
        train_start_idx = 0
        val_start_idx = 0

    train_writer = ShardWriter(out_path, "train", shard_size=shard_size, start_shard_idx=train_start_idx)
    val_writer = ShardWriter(out_path, "val", shard_size=shard_size, start_shard_idx=val_start_idx)

    rng = random.Random(seed + games_scanned)
    opening_counts: dict[tuple[Any, ...], int] = {}
    stop_requested = False

    def _handle_sigint(_sig: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\n[Signal] SIGINT received — flushing shards and saving resume state...")

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    counter_holder: dict[str, _CountingReader] = {}
    t0 = time.perf_counter()

    def _save_state(completed: bool) -> dict[str, Any]:
        train_shards = train_shards_existing + train_writer.shards
        val_shards = val_shards_existing + val_writer.shards
        train_pos = train_pos_existing + train_writer.total_positions
        val_pos = val_pos_existing + val_writer.total_positions
        total_bytes = sum(s["bytes"] for s in train_shards) + sum(s["bytes"] for s in val_shards)
        avg_elo = round(elo_sum / games_accepted, 1) if games_accepted > 0 else 0.0

        filters = {
            "source": source,
            "min_elo": min_elo,
            "min_base_seconds": min_base_seconds,
            "require_eval": require_eval,
            "max_blunder_cp": max_blunder_cp,
            "max_opening_dup": max_opening_dup,
            "sf_weight": sf_weight,
            "early_ply_keep": early_ply_keep,
            "decided_keep": decided_keep,
            "val_ratio": val_ratio,
            "shard_size": shard_size,
            "seed": seed,
        }
        state = {
            "completed": completed,
            "games_scanned": games_scanned,
            "games_accepted": games_accepted,
            "elo_sum": elo_sum,
            "avg_elo": avg_elo,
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
            "format": "arl_compact_48b_v1",
            "bytes_per_sample": int(SAMPLE_DTYPE.itemsize),
            "completed": completed,
            "games_scanned": games_scanned,
            "games_accepted": games_accepted,
            "avg_elo": avg_elo,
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
        for headers, movetext in _iter_raw_games(source, counter_holder):
            if stop_requested:
                break

            games_scanned += 1
            if games_scanned <= skip_scanned:
                continue

            ok, result_white, elo_avg = _passes_prefilter(
                headers, movetext, min_elo, min_base_seconds, require_eval
            )
            if not ok:
                continue

            samples = _extract_game_samples(
                movetext=movetext,
                result_white=result_white,
                elo_avg=elo_avg,
                rng=rng,
                opening_counts=opening_counts,
                max_blunder_cp=max_blunder_cp,
                max_opening_dup=max_opening_dup,
                sf_weight=sf_weight,
                early_ply_keep=early_ply_keep,
                decided_keep=decided_keep,
            )
            if not samples:
                continue

            game_key = headers.get("Site") or f"game_{games_scanned}"
            is_val = _is_val_game(game_key, val_ratio)
            writer = val_writer if is_val else train_writer
            for rec in samples:
                writer.add(rec)

            games_accepted += 1
            elo_sum += elo_avg

            if games_accepted % log_every_games == 0:
                elapsed = max(0.001, time.perf_counter() - t0)
                reader = counter_holder.get("reader")
                mb_read = (reader.bytes_read / (1024 * 1024)) if reader else 0.0
                train_now = train_pos_existing + train_writer.total_positions + train_writer._pos
                val_now = val_pos_existing + val_writer.total_positions + val_writer._pos
                print(
                    f"[Data] scanned={games_scanned:,} accepted={games_accepted:,} "
                    f"pos={train_now + val_now:,} (train={train_now:,}, val={val_now:,}) "
                    f"streamed={mb_read:.1f}MB ({mb_read / elapsed:.2f}MB/s) "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if max_games > 0 and games_accepted >= max_games:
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
        f"[Data] {'COMPLETED' if completed else 'PAUSED'}: "
        f"games={manifest['games_accepted']:,} (scanned={manifest['games_scanned']:,}), "
        f"pos={manifest['total_positions']:,} (train={manifest['train_positions']:,}, val={manifest['val_positions']:,}), "
        f"avg_elo={manifest['avg_elo']}, size={manifest['total_mb']:.2f}MB, elapsed={elapsed:.1f}s"
    )
    return manifest
