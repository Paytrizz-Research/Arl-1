"""Verification suite for Arl Stage 2: Batched GPU MCTS, LRU cache, UCI, and Web Studio API."""

from __future__ import annotations

import sys
from pathlib import Path

import chess
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.search import BatchedMCTS, MCTSConfig, NeuralEvaluator  # noqa: E402
from arl_chess.uci.engine import ArlUCIEngine  # noqa: E402
from arl_chess.web.app import app  # noqa: E402

CKPT = ROOT / "checkpoints" / "arl_stage1_mini" / "best.pt"


def test_mcts_tactics_and_cache() -> None:
    evaluator = NeuralEvaluator(CKPT)
    evaluator.warmup(batch_size=16)
    mcts = BatchedMCTS(evaluator, MCTSConfig(simulations=200, batch_size=24, cpuct=1.75))

    # 1. Mate in 1 (White): Qxf7# (Scholar's mate setup)
    b_m1_w = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    res_w = mcts.search(b_m1_w, simulations=160)
    assert res_w.best_move is not None
    assert res_w.best_move.uci() == "h5f7", f"Expected h5f7#, got {res_w.best_move.uci()}"
    print(f"[PASS] Mate-in-1 (White): {res_w.best_move_san} | q_stm={res_w.root_q_stm} | {res_w.nps:.0f} nps")

    # 2. Mate in 1 (Black): Qh4# / Fool's mate
    b_m1_b = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    res_b = mcts.search(b_m1_b, simulations=160)
    assert res_b.best_move is not None
    assert res_b.best_move.uci() == "d8h4", f"Expected d8h4#, got {res_b.best_move.uci()}"
    print(f"[PASS] Mate-in-1 (Black): {res_b.best_move_san} | q_stm={res_b.root_q_stm} | {res_b.nps:.0f} nps")

    # 3. Capture hanging queen (Black Queen hanging on e4 -> White Qxe4 wins Queen cleanly)
    b_q = chess.Board("4k3/8/8/8/4q3/2N5/8/4K2Q w - - 0 1")
    res_q = mcts.search(b_q, simulations=200)
    assert res_q.best_move is not None
    assert res_q.best_move.uci() in ("h1e4", "c3e4"), f"Expected queen capture on e4, got {res_q.best_move.uci()}"
    print(f"[PASS] Hanging queen capture: {res_q.best_move_san} | q_stm={res_q.root_q_stm} | {res_q.nps:.0f} nps")

    # 4. Cache hit test (repeat same startpos search)
    evaluator.reset_stats()
    b0 = chess.Board()
    r1 = mcts.search(b0, simulations=200)
    hits_before = evaluator.cache_hits
    r2 = mcts.search(b0, simulations=200)
    assert evaluator.cache_hits > hits_before, "Expected LRU cache hits on repeated search"
    print(
        f"[PASS] LRU cache + batching: r1={r1.elapsed_ms:.1f}ms ({r1.nps:.0f} nps, batches={r1.gpu_batches}), "
        f"r2={r2.elapsed_ms:.1f}ms ({r2.nps:.0f} nps, cache_hits={r2.cache_hits})"
    )


def test_uci_protocol() -> None:
    eng = ArlUCIEngine(CKPT, simulations=64, batch_size=16)
    resp_uci = eng.handle_command("uci")
    assert "uciok" in resp_uci and any("Arl-1" in line for line in resp_uci)
    assert eng.handle_command("isready") == ["readyok"]
    eng.handle_command("position startpos moves e2e4 e7e5")
    resp_go = eng.handle_command("go nodes 64")
    assert len(resp_go) == 2
    assert resp_go[0].startswith("info depth ")
    assert resp_go[1].startswith("bestmove ")
    best_uci = resp_go[1].split()[1]
    b = chess.Board()
    b.push_uci("e2e4")
    b.push_uci("e7e5")
    assert chess.Move.from_uci(best_uci) in b.legal_moves
    print(f"[PASS] UCI protocol: {resp_go[0]} | {resp_go[1]}")


def test_web_api() -> None:
    with TestClient(app) as client:
        r = client.get("/api/status")
        assert r.status_code == 200
        st = r.json()
        assert st["ready"] is True and st["cuda_available"] is True

        r = client.get("/")
        assert r.status_code == 200 and "Arl Chess Studio" in r.text

        # 0-search analyze
        r = client.post("/api/analyze", json={"moves": [], "simulations": 0, "temperature": 0.0})
        assert r.status_code == 200
        a0 = r.json()
        assert a0["simulations"] == 1 and len(a0["top_moves"]) == 5

        # Batched MCTS analyze (64 sims)
        r = client.post("/api/analyze", json={"moves": ["e2e4"], "simulations": 64, "temperature": 0.0})
        assert r.status_code == 200
        a64 = r.json()
        assert a64["simulations"] >= 64
        wdl = a64["wdl_white"]
        assert wdl["win"] + wdl["draw"] + wdl["loss"] == 1000
        assert len(a64["pv_san"]) >= 1

        # AI move
        r = client.post("/api/ai-move", json={"moves": ["e2e4"], "simulations": 64, "temperature": 0.0})
        assert r.status_code == 200
        mv_res = r.json()
        assert mv_res["chosen_move"] is not None
        assert mv_res["state"]["turn"] == "white"
        assert len(mv_res["state"]["moves"]) == 2
        print(
            f"[PASS] Web API: status={st['model_name']}, ai_move={mv_res['chosen_move']['san']}, "
            f"pv={a64['pv_san']}, nps={mv_res['nps']:.0f}"
        )


if __name__ == "__main__":
    test_mcts_tactics_and_cache()
    test_uci_protocol()
    test_web_api()
    print("\nALL ARL STAGE 2 TESTS PASSED!")
