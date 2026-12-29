"""CLI to stream Lichess .pgn.zst into compact 48-byte binary shards with safe resume."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.data.stream_lichess import build_dataset_from_pgn_zst  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Arl compact 48-byte training shards.")
    p.add_argument(
        "--source",
        type=str,
        default="https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst",
        help="HTTP(S) URL or local path to a Lichess .pgn.zst dump.",
    )
    p.add_argument("--out-dir", type=str, default="data/stage1")
    p.add_argument("--max-games", type=int, default=10_000, help="0 = unlimited")
    p.add_argument("--min-elo", type=int, default=2000)
    p.add_argument("--min-base-seconds", type=int, default=180)
    p.add_argument("--no-require-eval", action="store_true")
    p.add_argument("--max-blunder-cp", type=float, default=120.0)
    p.add_argument("--max-opening-dup", type=int, default=5)
    p.add_argument("--sf-weight", type=float, default=0.75)
    p.add_argument("--early-ply-keep", type=float, default=0.15)
    p.add_argument("--decided-keep", type=float, default=0.15)
    p.add_argument("--shard-size", type=int, default=100_000)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-every-games", type=int, default=1000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset_from_pgn_zst(
        source=args.source,
        out_dir=args.out_dir,
        max_games=args.max_games,
        min_elo=args.min_elo,
        min_base_seconds=args.min_base_seconds,
        require_eval=not args.no_require_eval,
        max_blunder_cp=args.max_blunder_cp,
        max_opening_dup=args.max_opening_dup,
        sf_weight=args.sf_weight,
        early_ply_keep=args.early_ply_keep,
        decided_keep=args.decided_keep,
        shard_size=args.shard_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        resume=args.resume,
        log_every_games=args.log_every_games,
    )


if __name__ == "__main__":
    main()
