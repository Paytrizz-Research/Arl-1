"""Model interface contract for Arl (architecture-agnostic)."""

from .base import BaseChessModel, ChessModelOutput
from .chessformer import Chessformer, ChessformerConfig
from .factory import create_model

__all__ = [
    "ChessModelOutput",
    "BaseChessModel",
    "Chessformer",
    "ChessformerConfig",
    "create_model",
]
