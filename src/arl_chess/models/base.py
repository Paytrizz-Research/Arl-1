"""Abstract model contract shared by training, MCTS, and UCI."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ChessModelOutput:
    policy_logits: torch.Tensor  # (B, 1858)
    wdl_logits: torch.Tensor     # (B, 3) -> [Win, Draw, Loss]
    mlh: torch.Tensor            # (B, 1) -> remaining plies / 100.0


class BaseChessModel(nn.Module, ABC):
    """Every Arl architecture consumes ``(B, 20, 8, 8)`` and returns ``ChessModelOutput``."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> ChessModelOutput:
        ...

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
