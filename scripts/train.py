"""CLI to train or resume Arl Chessformer on compact 48-byte binary shards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.train.trainer import ArlTrainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Arl Chessformer.")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to checkpoint (.pt) to resume from, or 'latest' to auto-pick latest.pt.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    trainer = ArlTrainer(cfg)
    resume_path = None
    if args.resume:
        if args.resume.lower() == "latest":
            resume_path = Path(cfg["train"]["checkpoint_dir"]) / "latest.pt"
        else:
            resume_path = Path(args.resume)

    result = trainer.fit(resume_path=resume_path)
    print("[Result]", result)


if __name__ == "__main__":
    main()
