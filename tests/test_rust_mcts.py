"""Parity, tactics, and Python-vs-Rust NPS benchmark tests for ``arl_mcts_rs``."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_mcts_rs import pack_fen_debug  # noqa: E402
from arl_chess.encoding.board import (  # noqa: E402
    pack_position,
    unpack_batch_to_tensor,
    unpack_raw36_to_tensor_gpu,
)
from arl_chess.encoding.moves import encode_move  # noqa: E402
from arl_chess.search import BatchedMCTS, MCTSConfig, NeuralEvaluator, RustBatchedMCTS  # noqa: E402

PARITY_FENS = [
    (chess.STARTING_FEN, 0),
    ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", 0),
    ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", 1),
    ("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 2", 2),
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", 0),  # W castling both sides
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", 0),  # B castling both sides
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w Kq - 12 10", 1),   # Mixed castling rights + rule50
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b Qk - 50 25", 0),
    ("r3k2r/1pp2ppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP2PPP/R2QK2R w KQkq - 2 8", 0),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", 0),  # White straight promotion
    ("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", 0),  # Black straight promotion
    ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", 0),  # White capture promotion
    ("4k3/8/8/8/8/8/p7/1N2K3 b - - 0 1", 0),  # Black capture promotion
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 0),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 0),
    ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", 0),
]


def test_bit_exact_encoding_and_moves_parity() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fen, rep in PARITY_FENS:
        board = chess.Board(fen)
        raw_rs_list, legals_rs = pack_fen_debug(fen, rep)
        raw_rs = np.frombuffer(raw_rs_list, dtype=np.uint8).copy()
        assert raw_rs.shape == (36,), f"Bad shape for {fen}: {raw_rs.shape}"

        rec = pack_position(board, 0, (0.0, 1.0, 0.0), 0, 0, rep, 0)
        py_raw = np.concatenate(
            [
                rec["squares"][0],
                np.array(
                    [
                        rec["castling"][0],
                        rec["ep_square"][0],
                        rec["rule50"][0],
                        rec["repetition"][0],
                    ],
                    dtype=np.uint8,
                ),
            ]
        )
        assert np.array_equal(raw_rs, py_raw), (
            f"RAW36 mismatch on FEN={fen} rep={rep}\n"
            f"  rust={raw_rs.tolist()}\n  py  ={py_raw.tolist()}"
        )

        # Tensor unpack parity (exact 0.0 max diff)
        t_py = unpack_batch_to_tensor(rec)
        t_rs = unpack_raw36_to_tensor_gpu(raw_rs[None, :], device).cpu()
        max_diff = float((t_py - t_rs).abs().max().item())
        assert max_diff == 0.0, f"Tensor unpack diff {max_diff} on {fen}"

        # Legal move set & canonical indices parity
        py_map = {mv.uci(): encode_move(mv, board.turn) for mv in board.legal_moves}
        rs_map = {uci: int(idx) for uci, idx in legals_rs}
        assert py_map == rs_map, (
            f"Move index mismatch on FEN={fen}\n"
            f"  only_py={set(py_map.items()) - set(rs_map.items())}\n"
            f"  only_rs={set(rs_map.items()) - set(py_map.items())}"
        )

    print(f"[PASS] test_bit_exact_encoding_and_moves_parity ({len(PARITY_FENS)} FENs, max_diff=0.0)")


def test_tactics_and_cache() -> None:
    ckpt = ROOT / "checkpoints" / "arl_stage4_pro" / "best.pt"
    ev = NeuralEvaluator(ckpt)
    ev.warmup(32)
    mcts = RustBatchedMCTS(ev, MCTSConfig(simulations=200, batch_size=32, temperature=0.0))

    # 1) White Mate-in-1 (Qxf7#)
    b_w = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    r_w = mcts.search(b_w, simulations=200, temperature=0.0)
    assert r_w.best_move == chess.Move.from_uci("h5f7"), f"Expected h5f7#, got {r_w.best_move}"
    assert r_w.root_q_stm == 1.0, f"Expected root_q_stm=1.0, got {r_w.root_q_stm}"

    # 2) Black Fool's Mate-in-1 (Qh4#)
    b_b = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    r_b = mcts.search(b_b, simulations=200, temperature=0.0)
    assert r_b.best_move == chess.Move.from_uci("d8h4"), f"Expected d8h4#, got {r_b.best_move}"
    assert r_b.root_q_stm == 1.0, f"Expected root_q_stm=1.0, got {r_b.root_q_stm}"

    # 3) Hanging Queen capture (Nxe4)
    b_q = chess.Board("r1b1kbnr/pppp1ppp/8/8/4q3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 5")
    r_q = mcts.search(b_q, simulations=200, temperature=0.0)
    assert r_q.best_move == chess.Move.from_uci("c3e4"), f"Expected c3e4, got {r_q.best_move}"

    # 4) Verify cache hits on repeat search
    b0 = chess.Board()
    mcts.clear_cache()
    r1 = mcts.search(b0, simulations=400, temperature=0.0)
    r2 = mcts.search(b0, simulations=400, temperature=0.0)
    assert r2.cache_hits > 0 and r2.nps > r1.nps * 2.0, (
        f"Expected strong cache speedup: r1={r1.nps} nps, r2={r2.nps} nps (hits={r2.cache_hits})"
    )
    print(
        f"[PASS] test_tactics_and_cache (Mate-in-1 W/B, Nxe4, cache {r1.nps:.0f} -> {r2.nps:.0f} nps)"
    )


def benchmark_python_vs_rust() -> None:
    models = [
        ("Arl-Mini (5.84M)", ROOT / "checkpoints" / "arl_stage1_mini" / "best.pt"),
        ("Arl-Base (14.00M)", ROOT / "checkpoints" / "arl_stage3_base" / "best.pt"),
        ("Arl-1 Pro (25.78M)", ROOT / "checkpoints" / "arl_stage4_pro" / "best.pt"),
    ]
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 4 5")

    print("\n=== Python vs Rust Batched MCTS Cold-Cache Speedup (RTX 4060, batch_size=32) ===")
    print(f"{'Model':<20} {'Sims':>5} | {'Py ms':>7} {'Py NPS':>8} | {'Rs ms':>7} {'Rs NPS':>8} | {'Speedup':>7}")
    print("-" * 80)

    for label, ckpt in models:
        if not ckpt.exists():
            continue
        ev = NeuralEvaluator(ckpt)
        ev.warmup(32)
        cfg = MCTSConfig(simulations=400, batch_size=32, temperature=0.0)
        py_mcts = BatchedMCTS(ev, cfg)
        rs_mcts = RustBatchedMCTS(ev, cfg)

        for sims in (400, 1600):
            ev.clear_cache()
            py_res = py_mcts.search(board.copy(), simulations=sims, temperature=0.0)

            rs_mcts.clear_cache()
            rs_res = rs_mcts.search(board.copy(), simulations=sims, temperature=0.0)

            spd = rs_res.nps / max(py_res.nps, 1e-6)
            print(
                f"{label:<20} {sims:>5} | {py_res.elapsed_ms:>7.1f} {py_res.nps:>8.1f} | "
                f"{rs_res.elapsed_ms:>7.1f} {rs_res.nps:>8.1f} | {spd:>6.2f}x"
            )
        del ev
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    test_bit_exact_encoding_and_moves_parity()
    test_tactics_and_cache()
    benchmark_python_vs_rust()
    print("\nALL RUST MCTS TESTS PASSED!")
