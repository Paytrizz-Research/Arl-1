"""Resumable BF16 trainer for Arl Chessformer with EMA and atomic checkpoints."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast

from ..data.dataset import ChessShardDataset
from ..encoding.board import unpack_batch_to_tensor_gpu
from ..models.factory import create_model
from .losses import compute_losses


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [t.cpu() for t in state["torch_cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def _build_optimizer(model: nn.Module, train_cfg: dict[str, Any]) -> torch.optim.AdamW:
    lr = float(train_cfg.get("lr", 6e-4))
    wd = float(train_cfg.get("weight_decay", 0.01))
    betas = tuple(train_cfg.get("betas", [0.9, 0.95]))

    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or "norm" in name.lower()
            or "bias" in name.lower()
            or "pos_emb" in name.lower()
            or "rpe_table" in name.lower()
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": wd},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def _lr_at_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return max_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class ArlTrainer:
    """Full-featured, crash-safe training loop for Arl Chessformer."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.train_cfg = cfg["train"]
        self.data_cfg = cfg["data"]
        self.model_cfg = cfg["model"]

        self.seed = int(self.train_cfg.get("seed", 42))
        _set_seed(self.seed)

        self.device = torch.device(
            self.train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.use_bf16 = bool(
            self.train_cfg.get("bf16", True)
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

        self.ckpt_dir = Path(self.train_cfg["checkpoint_dir"])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.ckpt_dir / "metrics.jsonl"

        self.model = create_model(self.model_cfg).to(self.device)
        self.ema_decay = float(self.train_cfg.get("ema_decay", 0.995))
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.optimizer = _build_optimizer(self.model, self.train_cfg)

        batch_size = int(self.train_cfg.get("batch_size", 512))
        self.batch_size = batch_size
        self.grad_accum = max(1, int(self.train_cfg.get("grad_accum", 1)))
        data_dirs = self.data_cfg.get("data_dirs")
        data_dir = self.data_cfg.get("data_dir")
        self.use_gpu_unpack = self.device.type == "cuda"
        self.train_ds = ChessShardDataset(
            data_dir=data_dir,
            data_dirs=data_dirs,
            split="train",
            batch_size=batch_size,
            shuffle=True,
            seed=self.seed,
            drop_last=False,
            return_raw=self.use_gpu_unpack,
            prefetch_batches=4,
        )
        self.val_ds = ChessShardDataset(
            data_dir=data_dir,
            data_dirs=data_dirs,
            split="val",
            batch_size=batch_size,
            shuffle=False,
            seed=self.seed,
            drop_last=False,
            return_raw=self.use_gpu_unpack,
            prefetch_batches=2,
        )

        self.epochs = int(self.train_cfg.get("epochs", 8))
        micro_batches_per_epoch = max(1, len(self.train_ds))
        self.steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / self.grad_accum))
        self.total_steps = self.epochs * self.steps_per_epoch
        self.warmup_steps = int(
            self.train_cfg.get("warmup_steps", min(250, max(10, self.total_steps // 10)))
        )
        self.max_lr = float(self.train_cfg.get("lr", 6e-4))
        self.min_lr = float(self.train_cfg.get("min_lr", self.max_lr * 0.05))
        self.grad_clip = float(self.train_cfg.get("grad_clip", 1.0))

        self.w_policy = float(self.train_cfg.get("w_policy", 1.0))
        self.w_wdl = float(self.train_cfg.get("w_wdl", 1.5))
        self.w_mlh = float(self.train_cfg.get("w_mlh", 0.2))

        self.save_every_steps = int(self.train_cfg.get("save_every_steps", 500))
        self.save_every_minutes = float(self.train_cfg.get("save_every_minutes", 10.0))
        self.log_every_steps = int(self.train_cfg.get("log_every_steps", 50))

        self.start_epoch = 0
        self.start_shard_idx = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

    @torch.no_grad()
    def _update_ema(self) -> None:
        d = self.ema_decay
        for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for ema_b, b in zip(self.ema_model.buffers(), self.model.buffers()):
            ema_b.copy_(b)

    def save_checkpoint(self, filename: str, epoch: int, shard_idx: int) -> Path:
        payload = {
            "model_state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": int(epoch),
            "shard_idx": int(shard_idx),
            "global_step": int(self.global_step),
            "best_val_loss": float(self.best_val_loss),
            "rng_state": _capture_rng_state(),
            "config": self.cfg,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        out_path = self.ckpt_dir / filename
        _atomic_torch_save(payload, out_path)
        return out_path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            self.ema_model.load_state_dict(ckpt["ema_state_dict"])
        else:
            self.ema_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.start_epoch = int(ckpt.get("epoch", 0))
        self.start_shard_idx = int(ckpt.get("shard_idx", 0))
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        _restore_rng_state(ckpt.get("rng_state"))
        print(
            f"[Resume] Loaded {ckpt_path} -> epoch={self.start_epoch}, "
            f"shard_idx={self.start_shard_idx}, global_step={self.global_step}, "
            f"best_val_loss={self.best_val_loss:.4f}"
        )

    @torch.no_grad()
    def evaluate(self, use_ema: bool = True) -> dict[str, float]:
        net = self.ema_model if use_ema else self.model
        net.eval()
        totals = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "wdl_loss": 0.0,
            "mlh_loss": 0.0,
            "top1_acc": 0.0,
            "top3_acc": 0.0,
            "value_mse": 0.0,
        }
        total_samples = 0
        self.val_ds.set_epoch(0, start_shard_idx=0)
        for _shard_idx, (x_or_raw, move_t, wdl_t, mlh_t) in self.val_ds:
            bsz = len(x_or_raw)
            if self.use_gpu_unpack:
                x = unpack_batch_to_tensor_gpu(x_or_raw, self.device)
            else:
                x = x_or_raw.to(self.device, non_blocking=True)
            move_t = move_t.to(self.device, non_blocking=True)
            wdl_t = wdl_t.to(self.device, non_blocking=True)
            mlh_t = mlh_t.to(self.device, non_blocking=True)

            with autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                out = net(x)
            _, m = compute_losses(
                out,
                move_t,
                wdl_t,
                mlh_t,
                w_policy=self.w_policy,
                w_wdl=self.w_wdl,
                w_mlh=self.w_mlh,
            )
            for k in totals:
                totals[k] += m[k] * bsz
            total_samples += bsz

        if total_samples == 0:
            return totals
        return {k: v / total_samples for k, v in totals.items()}

    def _log_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def fit(self, resume_path: str | Path | None = None) -> dict[str, Any]:
        if resume_path is not None:
            self.load_checkpoint(resume_path)

        params = self.model.count_parameters()
        print(
            f"[Arl] Model params={params:,} | device={self.device} | bf16={self.use_bf16} | "
            f"batch_size={self.batch_size} | grad_accum={self.grad_accum} | "
            f"eff_batch={self.batch_size * self.grad_accum} | "
            f"train_pos={self.train_ds.total_positions:,} | val_pos={self.val_ds.total_positions:,} | "
            f"epochs={self.epochs} | total_steps={self.total_steps}"
        )

        stop_requested = False

        def _handle_sigint(_sig: int, _frame: Any) -> None:
            nonlocal stop_requested
            if not stop_requested:
                stop_requested = True
                print("\n[Signal] SIGINT received — saving atomic latest.pt and exiting safely...")

        prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
        last_save_time = time.perf_counter()
        last_val: dict[str, float] = {}

        try:
            for epoch in range(self.start_epoch, self.epochs):
                self.model.train()
                s_idx = self.start_shard_idx if epoch == self.start_epoch else 0
                self.train_ds.set_epoch(epoch, start_shard_idx=s_idx)

                ep_t0 = time.perf_counter()
                ep_samples = 0
                ep_totals = {
                    "loss": 0.0,
                    "policy_loss": 0.0,
                    "wdl_loss": 0.0,
                    "mlh_loss": 0.0,
                    "top1_acc": 0.0,
                    "top3_acc": 0.0,
                    "value_mse": 0.0,
                }
                accum_totals = {k: 0.0 for k in ep_totals}
                accum_samples = 0
                accum_count = 0
                last_shard_idx = s_idx
                self.optimizer.zero_grad(set_to_none=True)

                for shard_idx, (x_or_raw, move_t, wdl_t, mlh_t) in self.train_ds:
                    last_shard_idx = shard_idx
                    bsz = len(x_or_raw)

                    if self.use_gpu_unpack:
                        x = unpack_batch_to_tensor_gpu(x_or_raw, self.device)
                    else:
                        x = x_or_raw.to(self.device, non_blocking=True)
                    move_t = move_t.to(self.device, non_blocking=True)
                    wdl_t = wdl_t.to(self.device, non_blocking=True)
                    mlh_t = mlh_t.to(self.device, non_blocking=True)

                    with autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                        out = self.model(x)
                    loss, m = compute_losses(
                        out,
                        move_t,
                        wdl_t,
                        mlh_t,
                        w_policy=self.w_policy,
                        w_wdl=self.w_wdl,
                        w_mlh=self.w_mlh,
                    )
                    (loss / self.grad_accum).backward()

                    ep_samples += bsz
                    accum_samples += bsz
                    accum_count += 1
                    for k in ep_totals:
                        val = m[k] * bsz
                        ep_totals[k] += val
                        accum_totals[k] += val

                    if accum_count == self.grad_accum:
                        lr = _lr_at_step(
                            self.global_step,
                            self.total_steps,
                            self.warmup_steps,
                            self.max_lr,
                            self.min_lr,
                        )
                        for pg in self.optimizer.param_groups:
                            pg["lr"] = lr
                        if self.grad_clip > 0:
                            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        self._update_ema()

                        self.global_step += 1

                        if self.log_every_steps > 0 and self.global_step % self.log_every_steps == 0:
                            elapsed = max(0.001, time.perf_counter() - ep_t0)
                            denom = max(1, accum_samples)
                            print(
                                f"  ep {epoch + 1}/{self.epochs} step {self.global_step}/{self.total_steps} "
                                f"lr={lr:.2e} loss={accum_totals['loss']/denom:.4f} "
                                f"pol={accum_totals['policy_loss']/denom:.4f} "
                                f"wdl={accum_totals['wdl_loss']/denom:.4f} "
                                f"top1={accum_totals['top1_acc']/denom*100:.1f}% "
                                f"top3={accum_totals['top3_acc']/denom*100:.1f}% "
                                f"({ep_samples/elapsed:.0f} pos/s)",
                                flush=True,
                            )

                        accum_count = 0
                        accum_samples = 0
                        accum_totals = {k: 0.0 for k in ep_totals}

                        now = time.perf_counter()
                        periodic_save = (
                            (self.save_every_steps > 0 and self.global_step % self.save_every_steps == 0)
                            or (now - last_save_time >= self.save_every_minutes * 60.0)
                        )
                        if periodic_save:
                            self.save_checkpoint("latest.pt", epoch=epoch, shard_idx=shard_idx)
                            last_save_time = now

                    if stop_requested:
                        self.optimizer.zero_grad(set_to_none=True)
                        self.save_checkpoint("latest.pt", epoch=epoch, shard_idx=shard_idx)
                        return {
                            "status": "paused",
                            "epoch": epoch,
                            "global_step": self.global_step,
                            "best_val_loss": self.best_val_loss,
                        }

                if accum_count > 0 and not stop_requested:
                    scale = self.grad_accum / float(accum_count)
                    for p in self.model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale)
                    lr = _lr_at_step(
                        self.global_step,
                        self.total_steps,
                        self.warmup_steps,
                        self.max_lr,
                        self.min_lr,
                    )
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = lr
                    if self.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self._update_ema()
                    self.global_step += 1

                ep_elapsed = max(0.001, time.perf_counter() - ep_t0)
                train_metrics = {
                    k: (v / ep_samples if ep_samples else 0.0) for k, v in ep_totals.items()
                }
                val_metrics = self.evaluate(use_ema=True)
                last_val = val_metrics

                is_best = val_metrics["loss"] < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_metrics["loss"]
                    self.save_checkpoint("best.pt", epoch=epoch + 1, shard_idx=0)

                self.save_checkpoint("latest.pt", epoch=epoch + 1, shard_idx=0)
                last_save_time = time.perf_counter()

                summary = {
                    "epoch": epoch + 1,
                    "global_step": self.global_step,
                    "train": train_metrics,
                    "val_ema": val_metrics,
                    "pos_per_sec": round(ep_samples / ep_elapsed, 1),
                    "elapsed_sec": round(ep_elapsed, 2),
                    "is_best": is_best,
                }
                self._log_metrics(summary)
                print(
                    f"[Epoch {epoch + 1}/{self.epochs}] "
                    f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
                    f"val_top1={val_metrics['top1_acc']*100:.2f}% val_top3={val_metrics['top3_acc']*100:.2f}% "
                    f"val_mse={val_metrics['value_mse']:.4f} "
                    f"speed={ep_samples/ep_elapsed:.0f} pos/s {'*BEST*' if is_best else ''}",
                    flush=True,
                )
        finally:
            signal.signal(signal.SIGINT, prev_handler)

        return {
            "status": "completed",
            "epochs": self.epochs,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "last_val": last_val,
        }
