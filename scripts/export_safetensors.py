"""Export Arl-1 PyTorch checkpoint EMA weights into FP32 SafeTensors + JSON metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.search.evaluator import infer_model_name  # noqa: E402


def export_checkpoint(
    ckpt_path: Path,
    out_path: Path,
    *,
    model_name: str | None = None,
) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]

    clean_state = {
        k: v.detach().to(dtype=torch.float32, device="cpu").contiguous()
        for k, v in state.items()
    }
    params = sum(int(t.numel()) for t in clean_state.values())
    resolved_name = model_name or infer_model_name(config)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean_state, str(out_path))

    meta = {
        "model_name": resolved_name,
        "author": "PayTrizz Research",
        "url": "https://paytrizz.com",
        "license": "Apache-2.0",
        "architecture": "Chessformer (64-token Pre-RMSNorm, QK-Norm, SwiGLU, 2D RPE + SmolGen/GAB, Source-Dest Attention Policy, Square-Preserving WDL + MLH)",
        "params": params,
        "dtype": "float32",
        "weights_source": "ema_state_dict" if "ema_state_dict" in ckpt else "model_state_dict",
        "epoch": int(ckpt.get("epoch", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
        "best_val_loss": round(float(ckpt.get("best_val_loss", float("nan"))), 6),
        "config": config,
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Export] {resolved_name} ({params:,} params) -> {out_path} ({size_mb:.2f} MB) + {meta_path.name}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export Arl .pt checkpoint to SafeTensors.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--model-name", type=str, default=None)
    args = p.parse_args()
    export_checkpoint(Path(args.checkpoint), Path(args.out), model_name=args.model_name)


if __name__ == "__main__":
    main()
