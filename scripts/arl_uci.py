"""Run Arl-1 (Arl-1 Mini / Base / Pro) as a standard UCI chess engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.uci.engine import ArlUCIEngine  # noqa: E402


def _default_checkpoint() -> str:
    for candidate in (
        ROOT / "checkpoints" / "arl_stage4_pro" / "best.pt",
        ROOT / "checkpoints" / "arl_stage3_base" / "best.pt",
        ROOT / "checkpoints" / "arl_stage1_mini" / "best.pt",
    ):
        if candidate.exists():
            return str(candidate)
    return "checkpoints/arl_stage4_pro/best.pt"


def main() -> None:
    p = argparse.ArgumentParser(description="Arl-1 Chessformer UCI Engine")
    p.add_argument("--checkpoint", type=str, default=_default_checkpoint())
    p.add_argument("--backend", choices=["auto", "python", "rust"], default="auto")
    p.add_argument("--simulations", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpuct", type=float, default=1.75)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    eng = ArlUCIEngine(
        checkpoint_path=args.checkpoint,
        simulations=args.simulations,
        batch_size=args.batch_size,
        cpuct=args.cpuct,
        temperature=args.temperature,
        device=args.device,
        backend=args.backend,
    )
    eng.run()


if __name__ == "__main__":
    main()
