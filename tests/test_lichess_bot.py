"""Unit tests for dynamic UCI time management and Lichess bot helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.uci.engine import ArlUCIEngine, compute_time_managed_sims  # noqa: E402


def _load_lichess_bot_module():
    path = ROOT / "scripts" / "lichess_bot.py"
    spec = importlib.util.spec_from_file_location("lichess_bot", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_time_management() -> None:
    board = chess.Board()

    # Rapid 10+0 -> high sims
    rapid = compute_time_managed_sims(board, wtime_ms=600_000, btime_ms=600_000, max_sims=1600)
    assert rapid == 1600, f"Expected 1600 for rapid 10+0, got {rapid}"

    # Blitz 3+2 -> strong healthy sims
    blitz = compute_time_managed_sims(board, wtime_ms=180_000, btime_ms=180_000, winc_ms=2000, binc_ms=2000, max_sims=1600)
    assert 800 <= blitz <= 1600, f"Unexpected blitz sims: {blitz}"

    # Time scramble (<10s) -> reduced sims
    scramble = compute_time_managed_sims(board, wtime_ms=7_500, btime_ms=60_000, winc_ms=0, max_sims=1600)
    assert 1 <= scramble <= 250, f"Expected reduced scramble sims, got {scramble}"

    # Emergency (<4s) -> 1 sim (0-search policy)
    emergency = compute_time_managed_sims(board, wtime_ms=2_500, btime_ms=60_000, max_sims=1600)
    assert emergency == 1, f"Expected 1 sim in emergency, got {emergency}"

    # movetime budget
    mt = compute_time_managed_sims(board, movetime_ms=1_350, move_overhead_ms=350, sims_per_sec=1000.0, max_sims=1600)
    assert 950 <= mt <= 1050, f"Expected ~1000 sims for 1s movetime, got {mt}"

    # Single legal move -> 1 sim immediately (only escape is Kh8)
    forced_board = chess.Board("6k1/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert forced_board.legal_moves.count() == 1
    assert compute_time_managed_sims(forced_board, wtime_ms=600_000, btime_ms=600_000) == 1
    print("[PASS] test_time_management:", {"rapid": rapid, "blitz": blitz, "scramble": scramble, "emergency": emergency, "movetime": mt})


def test_uci_forced_move_and_clock() -> None:
    ckpt = ROOT / "checkpoints" / "arl_stage1_mini" / "best.pt"
    if not ckpt.exists():
        print("[SKIP] Mini checkpoint not found for UCI clock test")
        return

    eng = ArlUCIEngine(ckpt, simulations=16, batch_size=8, backend="auto", min_simulations=4, max_simulations=12)
    uci_lines = eng.handle_command("uci")
    assert any("MaxSimulations" in ln for ln in uci_lines)
    assert any("MoveOverhead" in ln for ln in uci_lines)

    # Single legal move fast-path must NOT even require loading GPU weights!
    eng_fast = ArlUCIEngine(ckpt, simulations=400, backend="auto")
    eng_fast.handle_command("position fen 6k1/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    resp = eng_fast.handle_command("go wtime 60000 btime 60000")
    assert resp[-1] == "bestmove g8h8", f"Unexpected forced move response: {resp}"
    assert eng_fast.mcts is None, "Forced move fast-path should not trigger model load!"

    # Clocked go command uses dynamic time management (emergency <4s -> 1 node)
    eng.handle_command("position startpos")
    resp_em = eng.handle_command("go wtime 2000 btime 60000")
    assert resp_em[-1].startswith("bestmove ")
    assert "nodes 1 " in resp_em[0], f"Expected nodes 1 in emergency mode, got: {resp_em[0]}"
    print("[PASS] test_uci_forced_move_and_clock")


def test_lichess_challenge_filters() -> None:
    mod = _load_lichess_bot_module()
    base = {
        "id": "abc123",
        "variant": {"key": "standard"},
        "speed": "blitz",
        "rated": True,
        "challenger": {"id": "alice", "name": "Alice", "title": ""},
    }
    ok, reason = mod.should_accept_challenge(base, allowed_speeds={"blitz", "rapid"}, bot_id="paytrizz")
    assert ok and reason is None

    # Reject self
    ch_self = {**base, "challenger": {"id": "paytrizz"}}
    ok, _ = mod.should_accept_challenge(ch_self, allowed_speeds={"blitz"}, bot_id="paytrizz")
    assert not ok

    # Reject non-standard variant
    ch_960 = {**base, "variant": {"key": "chess960"}}
    ok, reason = mod.should_accept_challenge(ch_960, allowed_speeds={"blitz"})
    assert not ok and reason == "variant"

    # Reject disallowed speed
    ch_ultra = {**base, "speed": "ultrabullet"}
    ok, reason = mod.should_accept_challenge(ch_ultra, allowed_speeds={"blitz", "rapid"})
    assert not ok and reason == "timeControl"

    # Reject when busy
    ok, reason = mod.should_accept_challenge(base, allowed_speeds={"blitz"}, active_games=1, max_games=1)
    assert not ok and reason == "later"

    # Reject rated if disabled
    ok, reason = mod.should_accept_challenge(base, allowed_speeds={"blitz"}, accept_rated=False)
    assert not ok and reason == "casual"

    # Reject bots if disabled
    ch_bot = {**base, "challenger": {"id": "sf", "title": "BOT"}}
    ok, reason = mod.should_accept_challenge(ch_bot, allowed_speeds={"blitz"}, accept_bots=False)
    assert not ok and reason == "noBot"

    # Verify board rebuild keeps repetition history
    b = mod.rebuild_board("startpos", "e2e4 e7e5 g1f3 b8c6")
    assert len(b.move_stack) == 4
    print("[PASS] test_lichess_challenge_filters")


def test_select_matchmaking_candidates() -> None:
    mod = _load_lichess_bot_module()
    bots = [
        {"id": "paytrizz", "username": "Paytrizz", "perfs": {"blitz": {"rating": 2500}}},
        {"id": "coolbot", "username": "CoolBot", "perfs": {"blitz": {"rating": 2450}}},
        {"id": "provbot", "username": "ProvBot", "perfs": {"blitz": {"rating": 2600, "prov": True}}},
        {"id": "lowbot", "username": "LowBot", "perfs": {"blitz": {"rating": 1600}}},
        {"id": "highbot", "username": "HighBot", "perfs": {"blitz": {"rating": 3300}}},
        {"id": "bannedbot", "username": "BannedBot", "tosViolation": True, "perfs": {"blitz": {"rating": 2500}}},
        {"id": "disabled_bot", "username": "DisabledBot", "disabled": True, "perfs": {"blitz": {"rating": 2500}}},
        {"id": "noblitz", "username": "NoBlitz", "perfs": {"rapid": {"rating": 2500}}},
        {"id": "cd_bot", "username": "CDBot", "perfs": {"blitz": {"rating": 2500}}},
    ]
    cands = mod.select_matchmaking_candidates(
        bots,
        speed="blitz",
        min_elo=2100,
        max_elo=3000,
        bot_id="paytrizz",
        cooldown_ids={"cd_bot"},
    )
    names = [name for name, _ in cands]
    assert names == ["CoolBot", "ProvBot"], f"Expected ['CoolBot', 'ProvBot'] (established first), got {names}"
    print("[PASS] test_select_matchmaking_candidates:", cands)


def main() -> None:
    test_time_management()
    test_uci_forced_move_and_clock()
    test_lichess_challenge_filters()
    test_select_matchmaking_candidates()
    print("ALL LICHESS BOT TESTS PASSED!")


if __name__ == "__main__":
    main()
