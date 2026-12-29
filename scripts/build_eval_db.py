"""CLI to stream Lichess Evaluations DB into Arl compact 48-byte shards with safe resume."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.data.stream_eval_db import DEFAULT_EVAL_DB_URL, build_eval_db_dataset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Build Arl shards from Lichess Evaluations DB.")
    p.add_argument("--source", type=str, default=DEFAULT_EVAL_DB_URL)
    p.add_argument("--out-dir", type=str, default="data/stage3_eval")
    p.add_argument("--max-positions", type=int, default=2_500_000, help="0 = unlimited")
    p.add_argument("--min-depth", type=int, default=22)
    p.add_argument("--decided-keep", type=float, default=0.20)
    p.add_argument("--shard-size", type=int, default=250_000)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-every", type=int, default=250_000)
    args = p.parse_args()

    build_eval_db_dataset(
        source=args.source,
        out_dir=args.out_dir,
        max_positions=args.max_positions,
        min_depth=args.min_depth,
        decided_keep=args.decided_keep,
        shard_size=args.shard_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        resume=args.resume,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
