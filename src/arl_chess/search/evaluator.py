"""Architecture-agnostic batched GPU evaluator with Zobrist LRU caching."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
from torch.amp import autocast

from ..encoding.board import pack_position, unpack_batch_to_tensor, unpack_raw36_to_tensor_gpu
from ..encoding.moves import decode_move, legal_move_mask
from ..models.factory import create_model


@dataclass
class EvalResult:
    """Neural evaluation from the perspective of the side to move."""

    priors: dict[chess.Move, float]
    value: float                  # W - L in [-1, 1] (side to move)
    wdl: tuple[float, float, float]  # (win, draw, loss) probabilities (side to move)
    mlh: float                    # estimated remaining plies


def infer_model_name(config: dict[str, Any]) -> str:
    """Return canonical Arl-1 tier label based on encoder depth."""
    num_layers = int(config.get("model", {}).get("num_layers", 6))
    if num_layers <= 6:
        return "Arl-1 Mini"
    if num_layers <= 10:
        return "Arl-1 Base"
    return "Arl-1 Pro"


class NeuralEvaluator:
    """Loads any Arl checkpoint (``.pt`` or ``.safetensors``) for BF16 CUDA/CPU inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
        use_bf16: bool = True,
        cache_capacity: int = 100_000,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_bf16 = bool(
            use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.cache_capacity = int(cache_capacity)

        if self.checkpoint_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            meta_path = self.checkpoint_path.with_suffix(".json")
            if not meta_path.exists():
                meta_path = self.checkpoint_path.parent / "config.json"
            if not meta_path.exists():
                raise FileNotFoundError(
                    f"Metadata JSON not found next to {self.checkpoint_path}"
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.config: dict[str, Any] = meta["config"]
            self.model = create_model(self.config["model"]).to(self.device)
            state = load_file(str(self.checkpoint_path), device=str(self.device))
            self.model.load_state_dict(state)
            self.model.eval()
            self.checkpoint_epoch = int(meta.get("epoch", 0))
            self.checkpoint_step = int(meta.get("global_step", 0))
            self.best_val_loss = float(meta.get("best_val_loss", float("nan")))
            self.model_name = str(meta.get("model_name") or infer_model_name(self.config))
        else:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            self.config = ckpt["config"]
            self.model = create_model(self.config["model"]).to(self.device)

            state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
            self.model.load_state_dict(state)
            self.model.eval()

            self.checkpoint_epoch = int(ckpt.get("epoch", 0))
            self.checkpoint_step = int(ckpt.get("global_step", 0))
            self.best_val_loss = float(ckpt.get("best_val_loss", float("nan")))
            self.model_name = infer_model_name(self.config)

        self.params = self.model.count_parameters()
        self.gpu_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )

        self._cache: OrderedDict[tuple[Any, int], EvalResult] = OrderedDict()
        self.gpu_batches = 0
        self.gpu_evals = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def clear_cache(self) -> None:
        self._cache.clear()

    def reset_stats(self) -> None:
        self.gpu_batches = 0
        self.gpu_evals = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def _cache_get(self, key: tuple[Any, int]) -> EvalResult | None:
        res = self._cache.get(key)
        if res is not None:
            self._cache.move_to_end(key)
        return res

    def _cache_put(self, key: tuple[Any, int], val: EvalResult) -> None:
        if self.cache_capacity <= 0:
            return
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = val
            return
        if len(self._cache) >= self.cache_capacity:
            self._cache.popitem(last=False)
        self._cache[key] = val

    def warmup(self, batch_size: int = 16) -> None:
        board = chess.Board()
        rec = pack_position(board, 0, (0.0, 1.0, 0.0), 0, 0, 0, 0)
        batch = np.repeat(rec, batch_size, axis=0)
        x = unpack_batch_to_tensor(batch).to(self.device)
        with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def evaluate_batch(self, items: list[tuple[chess.Board, int]]) -> list[EvalResult]:
        """Evaluate a list of ``(board, repetition_count)`` pairs using cache + batched GPU."""
        n = len(items)
        if n == 0:
            return []

        results: list[EvalResult | None] = [None] * n
        miss_indices: list[int] = []
        miss_keys: list[tuple[Any, int]] = []
        miss_recs: list[np.ndarray] = []
        miss_masks: list[np.ndarray] = []
        unique_miss_map: dict[tuple[Any, int], int] = {}
        dup_links: list[tuple[int, int]] = []

        for i, (board, rep) in enumerate(items):
            rep_clamped = min(2, max(0, int(rep)))
            key = (board._transposition_key(), rep_clamped)
            cached = self._cache_get(key)
            if cached is not None:
                results[i] = cached
                self.cache_hits += 1
                continue

            self.cache_misses += 1
            if key in unique_miss_map:
                dup_links.append((i, unique_miss_map[key]))
                continue

            unique_miss_map[key] = i
            miss_indices.append(i)
            miss_keys.append(key)
            miss_recs.append(
                pack_position(board, 0, (0.0, 1.0, 0.0), 0, 0, rep_clamped, 0)
            )
            miss_masks.append(legal_move_mask(board))

        if miss_recs:
            arr = np.concatenate(miss_recs, axis=0)
            x = unpack_batch_to_tensor(arr).to(self.device, non_blocking=True)
            with autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                out = self.model(x)

            policy_logits = out.policy_logits.float().cpu().numpy()
            wdl_probs = torch.softmax(out.wdl_logits.float(), dim=-1).cpu().numpy()
            mlh_vals = (out.mlh.float().squeeze(-1) * 100.0).cpu().numpy()

            self.gpu_batches += 1
            self.gpu_evals += len(miss_recs)

            for j, orig_idx in enumerate(miss_indices):
                board, _ = items[orig_idx]
                mask = miss_masks[j]
                logits = policy_logits[j]
                masked = np.where(mask, logits, -1e9)
                legal_indices = np.nonzero(mask)[0]

                if len(legal_indices) == 0:
                    priors: dict[chess.Move, float] = {}
                else:
                    vals = masked[legal_indices]
                    vals = vals - vals.max()
                    exps = np.exp(vals)
                    probs = exps / np.clip(exps.sum(), 1e-12, None)
                    priors = {}
                    for move_idx, prob in zip(legal_indices.tolist(), probs.tolist()):
                        mv = decode_move(move_idx, board.turn, board=board)
                        priors[mv] = float(prob)

                w, d, l = float(wdl_probs[j, 0]), float(wdl_probs[j, 1]), float(wdl_probs[j, 2])
                res = EvalResult(
                    priors=priors,
                    value=w - l,
                    wdl=(w, d, l),
                    mlh=float(mlh_vals[j]),
                )
                results[orig_idx] = res
                self._cache_put(miss_keys[j], res)

            for dup_idx, src_idx in dup_links:
                results[dup_idx] = results[src_idx]

        return [r for r in results if r is not None]

    @torch.inference_mode()
    def evaluate_raw36_batch(self, raw36: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Direct GPU inference path for native Rust MCTS ``(B, 36)`` uint8 arrays."""
        x = unpack_raw36_to_tensor_gpu(raw36, self.device)
        with autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            out = self.model(x)
        policy_logits = np.ascontiguousarray(out.policy_logits.float().cpu().numpy(), dtype=np.float32)
        wdl_probs = np.ascontiguousarray(
            torch.softmax(out.wdl_logits.float(), dim=-1).cpu().numpy(), dtype=np.float32
        )
        self.gpu_batches += 1
        self.gpu_evals += int(raw36.shape[0])
        return policy_logits, wdl_probs
