"""Architecture-agnostic model factory driven by YAML config."""

from __future__ import annotations

from typing import Any

from .base import BaseChessModel
from .chessformer import Chessformer, ChessformerConfig


def create_model(model_cfg: dict[str, Any]) -> BaseChessModel:
    arch = str(model_cfg.get("arch", "chessformer")).strip().lower()
    if arch == "chessformer":
        kwargs = {k: v for k, v in model_cfg.items() if k != "arch"}
        return Chessformer(ChessformerConfig(**kwargs))
    raise ValueError(f"Unsupported architecture '{arch}'. Available: ['chessformer']")
