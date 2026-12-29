"""Multi-task FP32 loss functions for Arl (Policy + WDL + Moves-Left)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.base import ChessModelOutput


def compute_losses(
    out: ChessModelOutput,
    move_target: torch.Tensor,
    wdl_target: torch.Tensor,
    mlh_target: torch.Tensor,
    *,
    w_policy: float = 1.0,
    w_wdl: float = 1.5,
    w_mlh: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute loss strictly in FP32 for numerical stability under BF16 autocast."""
    policy_logits = out.policy_logits.float()
    wdl_logits = out.wdl_logits.float()
    mlh_pred = out.mlh.float().squeeze(-1)

    policy_loss = F.cross_entropy(policy_logits, move_target)

    # Soft-target cross-entropy for WDL probability distribution
    log_wdl = F.log_softmax(wdl_logits, dim=-1)
    wdl_loss = -(wdl_target.float() * log_wdl).sum(dim=-1).mean()

    # Mask sentinel MLH targets (moves_left == 255 -> mlh_target == 2.55, e.g. Eval DB positions)
    mlh_t = mlh_target.float()
    mlh_valid = mlh_t < 2.5
    if bool(mlh_valid.any().item()):
        mlh_loss = F.huber_loss(mlh_pred[mlh_valid], mlh_t[mlh_valid], delta=0.5)
    else:
        mlh_loss = mlh_pred.sum() * 0.0

    total_loss = w_policy * policy_loss + w_wdl * wdl_loss + w_mlh * mlh_loss

    with torch.no_grad():
        top3 = torch.topk(policy_logits, k=3, dim=-1).indices
        top1_acc = (top3[:, 0] == move_target).float().mean().item()
        top3_acc = (top3 == move_target.unsqueeze(1)).any(dim=1).float().mean().item()

        wdl_probs = F.softmax(wdl_logits, dim=-1)
        exp_pred = wdl_probs[:, 0] + 0.5 * wdl_probs[:, 1]
        exp_tgt = wdl_target.float()[:, 0] + 0.5 * wdl_target.float()[:, 1]
        value_mse = F.mse_loss(exp_pred, exp_tgt).item()

    metrics = {
        "loss": float(total_loss.item()),
        "policy_loss": float(policy_loss.item()),
        "wdl_loss": float(wdl_loss.item()),
        "mlh_loss": float(mlh_loss.item()),
        "top1_acc": float(top1_acc),
        "top3_acc": float(top3_acc),
        "value_mse": float(value_mse),
    }
    return total_loss, metrics
