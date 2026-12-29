"""Comprehensive verification suite for Arl Stage 1 (Chessformer + 48B shards + resume)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch
from torch.amp import autocast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.data.shard import ShardWriter, atomic_write_json  # noqa: E402
from arl_chess.encoding import (  # noqa: E402
    IDX_TO_MOVE,
    MOVE_FROM_SQUARES,
    MOVE_TO_SQUARES,
    NUM_INPUT_CHANNELS,
    NUM_MOVES,
    SAMPLE_DTYPE,
    UNDERPROMO_FILE_INDICES,
    UNDERPROMO_MOVE_INDICES,
    UNDERPROMO_TYPE_INDICES,
    blend_wdl,
    compute_board_material,
    decode_move,
    encode_board_tensor,
    encode_move,
    eval_to_wdl,
    legal_move_mask,
    pack_position,
    parse_eval_comment,
    unpack_batch_to_tensor,
)
from arl_chess.models import create_model  # noqa: E402
from arl_chess.train.losses import compute_losses  # noqa: E402
from arl_chess.train.trainer import ArlTrainer  # noqa: E402


def test_move_encoding() -> None:
    assert NUM_MOVES == 1858
    assert len(IDX_TO_MOVE) == 1858
    assert len(MOVE_FROM_SQUARES) == 1858
    assert len(MOVE_TO_SQUARES) == 1858
    assert len(UNDERPROMO_MOVE_INDICES) == 66
    assert len(UNDERPROMO_FILE_INDICES) == 66
    assert len(UNDERPROMO_TYPE_INDICES) == 66

    # Verify underpromo metadata matches IDX_TO_MOVE exactly
    piece_map = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
    for m_idx, f_idx, t_idx in zip(
        UNDERPROMO_MOVE_INDICES, UNDERPROMO_FILE_INDICES, UNDERPROMO_TYPE_INDICES
    ):
        fsq, tsq, promo = IDX_TO_MOVE[int(m_idx)]
        assert (fsq >> 3) == 6 and (tsq >> 3) == 7
        assert (tsq & 7) == int(f_idx)
        assert piece_map[promo] == int(t_idx)

    # Round-trip on startpos, castling, en passant, white & black promotions
    fens = [
        chess.STARTING_FEN,
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",          # castling W
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",          # castling B
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",# en passant W
        "rnbqkbnr/ppp1p1pp/8/8/3pPp2/8/PPPP2PP/RNBQKBNR b KQkq e3 0 3",# en passant B
        "2r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",                           # promotions W (incl capture)
        "4k3/8/8/8/8/8/6p1/5R1K b - - 0 1",                            # promotions B (incl capture)
    ]
    for fen in fens:
        b = chess.Board(fen)
        mask = legal_move_mask(b)
        assert mask.sum() >= len(list(b.legal_moves)) - 3
        for mv in b.legal_moves:
            idx = encode_move(mv, b.turn)
            assert 0 <= idx < NUM_MOVES
            assert mask[idx]
            rt = decode_move(idx, b.turn, board=b)
            assert rt == mv, f"Round-trip mismatch in {fen}: {mv.uci()} -> {idx} -> {rt.uci()}"
    print("[PASS] test_move_encoding (1,858 moves + castling + ep + W/B promos)")


def test_wdl_conversion() -> None:
    assert parse_eval_comment("0.35") == (35.0, None)
    assert parse_eval_comment("-1.42") == (-142.0, None)
    assert parse_eval_comment("#3") == (None, 3)
    assert parse_eval_comment("#-2") == (None, -2)

    w0, d0, l0 = eval_to_wdl(0.0, None, material=78)
    assert abs(w0 - l0) < 1e-6 and abs(w0 + d0 + l0 - 1.0) < 1e-6

    # Symmetry check
    wp, dp, lp = eval_to_wdl(180.0, None, material=40)
    wn, dn, ln = eval_to_wdl(-180.0, None, material=40)
    assert abs(wp - ln) < 1e-6 and abs(lp - wn) < 1e-6 and abs(dp - dn) < 1e-6

    # Material awareness: same +100 cp should have higher win prob in endgame than full board
    w_open, d_open, _ = eval_to_wdl(100.0, None, material=78)
    w_end, d_end, _ = eval_to_wdl(100.0, None, material=20)
    assert w_end > w_open and d_open > d_end

    # Mate & blend
    assert eval_to_wdl(None, 4) == (1.0, 0.0, 0.0)
    assert eval_to_wdl(None, -3) == (0.0, 0.0, 1.0)
    bw = blend_wdl((0.6, 0.3, 0.1), 1, sf_weight=0.75)
    assert abs(sum(bw) - 1.0) < 1e-6 and bw[0] > 0.6

    assert compute_board_material(chess.Board()) == 78
    print("[PASS] test_wdl_conversion (material-aware + symmetry + mate + blend)")


def test_board_packing_roundtrip() -> None:
    assert SAMPLE_DTYPE.itemsize == 48
    b_white = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 4 3")
    b_black = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 2")

    t_w = encode_board_tensor(b_white, repetition=1)
    assert t_w.shape == (1, NUM_INPUT_CHANNELS, 8, 8)
    # White EP square d6 -> file 3, rank 5
    assert t_w[0, 16, 5, 3].item() == 1.0
    assert abs(t_w[0, 17, 0, 0].item() - 0.04) < 1e-5
    assert abs(t_w[0, 18, 0, 0].item() - 0.5) < 1e-5
    assert t_w[0, 19, 4, 4].item() == 1.0
    # Own pawn on e5 -> file 4, rank 4
    assert t_w[0, 0, 4, 4].item() == 1.0

    # Black EP square d3 mirrored vertically -> rank 5, file 3
    t_b = encode_board_tensor(b_black, repetition=0)
    assert t_b[0, 16, 5, 3].item() == 1.0
    # Black's own king on e8 mirrored -> canonical e1 (row 0, col 4), plane 5 (own K)
    assert t_b[0, 5, 0, 4].item() == 1.0
    # White's opp king on e1 mirrored -> canonical e8 (row 7, col 4), plane 11 (opp k)
    assert t_b[0, 11, 7, 4].item() == 1.0

    # Verify batch unpack matches single pack
    r1 = pack_position(b_white, 10, (0.5, 0.3, 0.2), 40, 1, 1, 2200)
    r2 = pack_position(b_black, 20, (0.2, 0.4, 0.4), 50, -1, 0, 2150)
    batch = np.concatenate([r1, r2], axis=0)
    tb = unpack_batch_to_tensor(batch)
    assert torch.allclose(tb[0:1], t_w)
    assert torch.allclose(tb[1:2], t_b)
    print("[PASS] test_board_packing_roundtrip (48 bytes exact + W/B canonical flip)")


def test_chessformer_presets_and_overfit() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    presets = {
        "Arl-Mini (6L x 256d)": dict(
            arch="chessformer", d_model=256, num_layers=6, num_heads=8, d_ff=512,
            smolgen_compress_dim=16, smolgen_hidden_dim=128, smolgen_gen_dim=64,
            policy_dim=128, value_channels=32, value_hidden=128,
        ),
        "Arl-Base (10L x 320d)": dict(
            arch="chessformer", d_model=320, num_layers=10, num_heads=8, d_ff=640,
            smolgen_compress_dim=16, smolgen_hidden_dim=192, smolgen_gen_dim=64,
            policy_dim=160, value_channels=32, value_hidden=128,
        ),
        "Arl-Pro (12L x 384d)": dict(
            arch="chessformer", d_model=384, num_layers=12, num_heads=12, d_ff=768,
            smolgen_compress_dim=24, smolgen_hidden_dim=256, smolgen_gen_dim=64,
            policy_dim=192, value_channels=32, value_hidden=160,
        ),
    }

    for name, cfg in presets.items():
        m = create_model(cfg).to(device)
        params = m.count_parameters()
        x = torch.randn(8, NUM_INPUT_CHANNELS, 8, 8, device=device)
        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = m(x)
        assert out.policy_logits.shape == (8, NUM_MOVES)
        assert out.wdl_logits.shape == (8, 3)
        assert out.mlh.shape == (8, 1)
        print(f"  Preset {name}: {params:,} params ({params/1e6:.2f}M) -> CUDA BF16 OK")

    # Overfit test 1 batch (32 positions) on Arl-Mini
    torch.manual_seed(0)
    m = create_model(presets["Arl-Mini (6L x 256d)"]).to(device)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.0)

    b = chess.Board()
    rng_moves = []
    recs = []
    for _ in range(32):
        mv = next(iter(b.legal_moves))
        recs.append(pack_position(b, encode_move(mv, b.turn), (0.6, 0.25, 0.15), 30, 1, 0, 2200))
        b.push(mv)
        if b.is_game_over():
            b.reset()
        rng_moves.append(recs[-1]["move_idx"][0])

    arr = np.concatenate(recs, axis=0)
    x_b = unpack_batch_to_tensor(arr).to(device)
    mv_b = torch.from_numpy(arr["move_idx"].astype(np.int64)).to(device)
    wdl_b = torch.tensor([[0.6, 0.25, 0.15]], device=device).repeat(32, 1)
    mlh_b = torch.full((32,), 0.30, device=device)

    first_loss = None
    last_metrics = None
    for step in range(120):
        opt.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = m(x_b)
        loss, metrics = compute_losses(out, mv_b, wdl_b, mlh_b)
        if first_loss is None:
            first_loss = metrics["loss"]
        last_metrics = metrics
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    assert last_metrics is not None and first_loss is not None
    assert last_metrics["top1_acc"] >= 0.95, f"Overfit failed: top1={last_metrics['top1_acc']}"
    assert last_metrics["policy_loss"] < 0.05, (
        f"Policy loss did not converge: {last_metrics['policy_loss']:.4f}"
    )
    # Soft WDL target (0.6, 0.25, 0.15) has irreducible Shannon entropy ~0.9378 (x1.5 = 1.4067)
    entropy_floor = 1.5 * float(-(wdl_b[0] * torch.log(wdl_b[0])).sum().item())
    assert last_metrics["loss"] < entropy_floor + 0.05, (
        f"Loss did not approach entropy floor ({entropy_floor:.4f}): "
        f"{first_loss:.4f} -> {last_metrics['loss']:.4f}"
    )
    print(
        f"[PASS] test_chessformer_presets_and_overfit "
        f"(loss {first_loss:.4f} -> {last_metrics['loss']:.4f} [floor={entropy_floor:.4f}], "
        f"pol={last_metrics['policy_loss']:.4f}, top1={last_metrics['top1_acc']*100:.1f}%)"
    )


def test_atomic_checkpoint_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        ckpt_dir = tmp_path / "ckpt"

        tw = ShardWriter(data_dir, "train", shard_size=100)
        vw = ShardWriter(data_dir, "val", shard_size=100)
        b = chess.Board()
        for i in range(64):
            mv = list(b.legal_moves)[i % b.legal_moves.count()]
            rec = pack_position(b, encode_move(mv, b.turn), (0.5, 0.3, 0.2), 40, 0, 0, 2100)
            (vw if i < 16 else tw).add(rec)
            b.push(mv)
            if b.is_game_over():
                b.reset()
        tw.close()
        vw.close()

        atomic_write_json(
            data_dir / "manifest.json",
            {
                "train_shards": tw.shards,
                "val_shards": vw.shards,
                "train_positions": tw.total_positions,
                "val_positions": vw.total_positions,
            },
        )

        cfg = {
            "model": dict(
                arch="chessformer", d_model=64, num_layers=2, num_heads=4, d_ff=128,
                smolgen_compress_dim=8, smolgen_hidden_dim=32, smolgen_gen_dim=16,
                policy_dim=32, value_channels=8, value_hidden=32, mlh_channels=4, mlh_hidden=16,
            ),
            "data": {"data_dir": str(data_dir)},
            "train": {
                "checkpoint_dir": str(ckpt_dir),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "bf16": True,
                "batch_size": 16,
                "epochs": 2,
                "lr": 1e-3,
                "warmup_steps": 2,
                "log_every_steps": 0,
                "save_every_steps": 100,
                "save_every_minutes": 99,
            },
        }
        t1 = ArlTrainer(cfg)
        res1 = t1.fit()
        assert res1["status"] == "completed"
        step_after_2 = t1.global_step
        assert (ckpt_dir / "latest.pt").exists()
        assert (ckpt_dir / "best.pt").exists()
        assert (ckpt_dir / "metrics.jsonl").exists()

        # Resume for 1 additional epoch (epochs: 3)
        cfg["train"]["epochs"] = 3
        t2 = ArlTrainer(cfg)
        res2 = t2.fit(resume_path=ckpt_dir / "latest.pt")
        assert res2["status"] == "completed"
        assert t2.start_epoch == 2
        assert t2.global_step > step_after_2
    print("[PASS] test_atomic_checkpoint_and_resume (2 ep -> latest.pt -> resume ep 3 OK)")


if __name__ == "__main__":
    test_move_encoding()
    test_wdl_conversion()
    test_board_packing_roundtrip()
    test_chessformer_presets_and_overfit()
    test_atomic_checkpoint_and_resume()
    print("\nALL ARL STAGE 1 TESTS PASSED!")
