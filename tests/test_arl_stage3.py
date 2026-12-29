"""Unit tests for Arl Stage 3: GPU bitwise unpack, MLH masking, Eval DB parser, multi-dir dataset."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.data.dataset import ChessShardDataset  # noqa: E402
from arl_chess.data.shard import ShardWriter, atomic_write_json  # noqa: E402
from arl_chess.data.stream_eval_db import parse_eval_row  # noqa: E402
from arl_chess.encoding.board import (  # noqa: E402
    pack_position,
    unpack_batch_to_tensor,
    unpack_batch_to_tensor_gpu,
)
from arl_chess.encoding.moves import encode_move  # noqa: E402
from arl_chess.models.base import ChessModelOutput  # noqa: E402
from arl_chess.train.losses import compute_losses  # noqa: E402
from arl_chess.train.trainer import ArlTrainer  # noqa: E402


def test_gpu_unpack_matches_cpu() -> None:
    b1 = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 4 3")
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3 12 2")
    b3 = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    recs = np.concatenate(
        [
            pack_position(b1, 1, (0.5, 0.3, 0.2), 40, 1, 0, 2200),
            pack_position(b2, 2, (0.2, 0.5, 0.3), 255, 0, 1, 3500),
            pack_position(b3, 3, (0.4, 0.4, 0.2), 60, -1, 2, 2100),
        ],
        axis=0,
    )
    cpu_t = unpack_batch_to_tensor(recs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_t = unpack_batch_to_tensor_gpu(recs, device).cpu()
    assert torch.allclose(cpu_t, gpu_t, atol=0.0), "GPU bitwise unpack mismatch vs CPU!"
    print(f"[PASS] test_gpu_unpack_matches_cpu (device={device}, max_diff={(cpu_t-gpu_t).abs().max().item():.1f})")


def test_mlh_masking() -> None:
    out_all_masked = ChessModelOutput(
        policy_logits=torch.zeros(2, 1858, requires_grad=True),
        wdl_logits=torch.zeros(2, 3, requires_grad=True),
        mlh=torch.tensor([[10.0], [20.0]], requires_grad=True),
    )
    mv = torch.tensor([0, 1], dtype=torch.long)
    wdl = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.6, 0.2]], dtype=torch.float32)
    mlh_masked = torch.tensor([2.55, 2.55], dtype=torch.float32)
    loss, m = compute_losses(out_all_masked, mv, wdl, mlh_masked)
    assert m["mlh_loss"] == 0.0
    loss.backward()
    assert out_all_masked.mlh.grad is not None and float(out_all_masked.mlh.grad.abs().sum().item()) == 0.0

    # Mixed batch: only index 0 should receive MLH gradient
    out_mixed = ChessModelOutput(
        policy_logits=torch.zeros(2, 1858, requires_grad=True),
        wdl_logits=torch.zeros(2, 3, requires_grad=True),
        mlh=torch.tensor([[0.5], [99.0]], requires_grad=True),
    )
    mlh_mixed = torch.tensor([0.3, 2.55], dtype=torch.float32)
    loss2, m2 = compute_losses(out_mixed, mv, wdl, mlh_mixed)
    assert m2["mlh_loss"] > 0.0
    loss2.backward()
    assert out_mixed.mlh.grad is not None
    assert abs(float(out_mixed.mlh.grad[0, 0].item())) > 0.0
    assert float(out_mixed.mlh.grad[1, 0].item()) == 0.0
    print("[PASS] test_mlh_masking (sentinel moves_left=255 cleanly zero-masked)")


def test_eval_db_parser_and_multidir_dataset() -> None:
    sample_row = json.dumps(
        {
            "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
            "evals": [
                {"depth": 18, "knodes": 1000, "pvs": [{"cp": 50, "line": "f1c4"}]},
                {"depth": 32, "knodes": 50000, "pvs": [{"cp": 25, "line": "f1b5 g8f6"}]},
            ],
        }
    )
    parsed = parse_eval_row(sample_row, min_depth=22, decided_keep=1.0)
    assert parsed is not None
    _fen, rec = parsed
    assert int(rec["moves_left"][0]) == 255
    assert int(rec["elo_avg"][0]) == 3500
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1")
    # Should pick depth 32 move (Bb5) over depth 18 move (Bc4)
    assert int(rec["move_idx"][0]) == encode_move(chess.Move.from_uci("f1b5"), b.turn)
    assert parse_eval_row(sample_row, min_depth=40) is None

    # Multi-directory dataset test
    with tempfile.TemporaryDirectory() as tmp:
        d1 = Path(tmp) / "d1"
        d2 = Path(tmp) / "d2"
        for d, n in ((d1, 20), (d2, 30)):
            w = ShardWriter(d, "train", shard_size=100)
            for i in range(n):
                w.add(rec)
            w.close()
            atomic_write_json(
                d / "manifest.json",
                {
                    "train_shards": w.shards,
                    "val_shards": [],
                    "train_positions": w.total_positions,
                    "val_positions": 0,
                },
            )
        ds = ChessShardDataset(data_dirs=[d1, d2], split="train", batch_size=16, return_raw=True, prefetch_batches=2)
        assert ds.total_positions == 50
        seen = sum(len(raw) for _s, (raw, _mv, _wdl, _mlh) in ds)
        assert seen == 50
    print("[PASS] test_eval_db_parser_and_multidir_dataset (depth tiebreak + prefetch + 50 rows)")


def test_trainer_grad_accum_and_resume() -> None:
    b = chess.Board()
    rec = pack_position(b, 0, (0.5, 0.3, 0.2), 40, 1, 0, 2200)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "data"
        ckpt_dir = Path(tmp) / "ckpt"
        w_tr = ShardWriter(d, "train", shard_size=100)
        for _ in range(40):
            w_tr.add(rec)
        w_tr.close()
        w_va = ShardWriter(d, "val", shard_size=100)
        for _ in range(8):
            w_va.add(rec)
        w_va.close()
        atomic_write_json(
            d / "manifest.json",
            {
                "train_shards": w_tr.shards,
                "val_shards": w_va.shards,
                "train_positions": w_tr.total_positions,
                "val_positions": w_va.total_positions,
            },
        )
        cfg = {
            "model": {
                "arch": "chessformer",
                "in_channels": 20,
                "d_model": 32,
                "num_layers": 1,
                "num_heads": 4,
                "d_ff": 64,
                "dropout": 0.0,
                "smolgen_compress_dim": 8,
                "smolgen_hidden_dim": 32,
                "smolgen_gen_dim": 16,
                "policy_dim": 16,
                "value_channels": 8,
                "value_hidden": 16,
                "mlh_channels": 4,
                "mlh_hidden": 16,
            },
            "data": {"data_dir": str(d)},
            "train": {
                "checkpoint_dir": str(ckpt_dir),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "bf16": torch.cuda.is_available(),
                "seed": 42,
                "batch_size": 8,
                "grad_accum": 2,
                "epochs": 1,
                "lr": 1e-3,
                "min_lr": 1e-4,
                "warmup_steps": 1,
                "log_every_steps": 0,
                "save_every_steps": 0,
                "save_every_minutes": 999,
            },
        }
        trainer = ArlTrainer(cfg)
        res = trainer.fit()
        expected_steps = math.ceil(math.ceil(40 / 8) / 2)
        assert res["status"] == "completed"
        assert res["global_step"] == expected_steps, f"{res['global_step']} != {expected_steps}"
        assert (ckpt_dir / "best.pt").exists()
        assert (ckpt_dir / "latest.pt").exists()

        # Verify load_checkpoint restores global_step cleanly
        trainer2 = ArlTrainer(cfg)
        trainer2.load_checkpoint(ckpt_dir / "latest.pt")
        assert trainer2.global_step == expected_steps
    print(f"[PASS] test_trainer_grad_accum_and_resume (global_step={expected_steps}, tail accum handled)")


if __name__ == "__main__":
    test_gpu_unpack_matches_cpu()
    test_mlh_masking()
    test_eval_db_parser_and_multidir_dataset()
    test_trainer_grad_accum_and_resume()
    print("\nALL ARL STAGE 3 UNIT TESTS PASSED!")
