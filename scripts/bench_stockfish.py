"""Paired opening-suite benchmark matching Arl BatchedMCTS vs Stockfish 19 (or Maia3)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.search import BatchedMCTS, MCTSConfig, NeuralEvaluator, RustBatchedMCTS  # noqa: E402

OPENING_SUITE: list[tuple[str, list[str]]] = [
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
    ("RuyLopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]),
    ("SicilianOpen", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"]),
    ("French", ["e2e4", "e7e6", "d2d4", "d7d5"]),
    ("CaroKann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("Slav", ["d2d4", "d7d5", "c2c4", "c7c6"]),
    ("KID", ["d2d4", "g8f6", "c2c4", "g7g6"]),
    ("English", ["c2c4", "e7e5", "b1c3", "g8f6"]),
    ("London", ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4"]),
]


def _find_stockfish() -> Path:
    base = ROOT / "tools" / "stockfish"
    hits = sorted(base.rglob("stockfish*.exe"))
    if not hits:
        raise FileNotFoundError(f"Stockfish binary not found under {base}")
    return hits[0]


def _elo_diff_from_score(score: float) -> float | None:
    if score <= 0.001:
        return -800.0
    if score >= 0.999:
        return 800.0
    return round(-400.0 * math.log10(1.0 / score - 1.0), 1)


def _open_opponent(args: argparse.Namespace) -> tuple[chess.engine.SimpleEngine, str]:
    if args.opponent == "stockfish":
        sf_path = Path(args.stockfish_path) if args.stockfish_path else _find_stockfish()
        eng = chess.engine.SimpleEngine.popen_uci(str(sf_path))
        eng.configure({"UCI_LimitStrength": True, "UCI_Elo": int(args.sf_elo), "Threads": 1})
        return eng, f"Stockfish19_Elo{args.sf_elo}"

    cmd = [
        sys.executable,
        "-m",
        "maia3.uci",
        "--model",
        args.maia_model,
        "--use-uci-history",
        "--elo",
        str(args.maia_elo),
        "--temperature",
        str(args.maia_temp),
    ]
    eng = chess.engine.SimpleEngine.popen_uci(cmd)
    return eng, f"Maia3_{args.maia_model}_Elo{args.maia_elo}_T{args.maia_temp}"


def _infer_arl_name(evaluator: NeuralEvaluator, override: str | None) -> str:
    if override:
        return override
    return evaluator.model_name


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluator = NeuralEvaluator(args.checkpoint)
    arl_name = _infer_arl_name(evaluator, args.arl_name)
    evaluator.warmup(min(32, args.batch_size))
    mcts_cfg = MCTSConfig(
        simulations=args.simulations,
        batch_size=args.batch_size,
        cpuct=args.cpuct,
        temperature=args.temperature,
    )
    if args.backend == "rust":
        mcts: Any = RustBatchedMCTS(evaluator, mcts_cfg)
    else:
        mcts = BatchedMCTS(evaluator, mcts_cfg)

    opp, opp_label = _open_opponent(args)
    openings = OPENING_SUITE[: max(1, min(len(OPENING_SUITE), args.pairs))]

    wins = 0
    draws = 0
    losses = 0
    arl_moves = 0
    arl_total_ms = 0.0
    arl_total_nps = 0.0
    pgn_games: list[str] = []
    t_start = time.perf_counter()

    try:
        game_num = 0
        for op_name, op_moves in openings:
            for arl_color in (chess.WHITE, chess.BLACK):
                game_num += 1
                board = chess.Board()
                game = chess.pgn.Game()
                game.headers["Event"] = f"{arl_name} Bench vs {opp_label}"
                game.headers["Opening"] = op_name
                game.headers["White"] = arl_name if arl_color == chess.WHITE else opp_label
                game.headers["Black"] = opp_label if arl_color == chess.WHITE else arl_name
                node = game

                for uci in op_moves:
                    mv = chess.Move.from_uci(uci)
                    board.push(mv)
                    node = node.add_variation(mv)

                history_counts: dict[Any, int] = {}
                tmp = board.copy(stack=True)
                history_counts[tmp._transposition_key()] = 1
                while tmp.move_stack:
                    tmp.pop()
                    k = tmp._transposition_key()
                    history_counts[k] = history_counts.get(k, 0) + 1

                max_plies = args.max_plies
                while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
                    if board.turn == arl_color:
                        res = mcts.search(
                            board,
                            history_counts=history_counts,
                            simulations=args.simulations,
                            temperature=args.temperature,
                        )
                        mv = res.best_move
                        arl_moves += 1
                        arl_total_ms += res.elapsed_ms
                        arl_total_nps += res.nps
                    else:
                        if args.opponent == "stockfish":
                            limit = chess.engine.Limit(time=args.sf_movetime)
                        else:
                            limit = chess.engine.Limit(nodes=1)
                        mv = opp.play(board, limit).move

                    if mv is None or mv not in board.legal_moves:
                        break
                    board.push(mv)
                    k = board._transposition_key()
                    history_counts[k] = history_counts.get(k, 0) + 1
                    node = node.add_variation(mv)

                if board.is_game_over(claim_draw=True):
                    result = board.result(claim_draw=True)
                else:
                    result = "1/2-1/2"
                game.headers["Result"] = result
                pgn_games.append(str(game))

                if result == "1-0":
                    if arl_color == chess.WHITE:
                        wins += 1
                    else:
                        losses += 1
                elif result == "0-1":
                    if arl_color == chess.BLACK:
                        wins += 1
                    else:
                        losses += 1
                else:
                    draws += 1

                print(
                    f"[Game {game_num:2d}/{len(openings)*2}] {op_name:<12} "
                    f"Arl={'W' if arl_color else 'B'} -> {result} "
                    f"(plies={len(board.move_stack)}) | W={wins} D={draws} L={losses}",
                    flush=True,
                )
    finally:
        opp.quit()

    total_games = max(1, wins + draws + losses)
    score = (wins + 0.5 * draws) / total_games
    elo_diff = _elo_diff_from_score(score)
    elapsed_sec = time.perf_counter() - t_start

    summary: dict[str, Any] = {
        "arl_name": arl_name,
        "backend": args.backend,
        "checkpoint": str(args.checkpoint),
        "opponent": opp_label,
        "simulations": args.simulations,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score * 100.0, 1),
        "estimated_elo_diff": elo_diff,
        "estimated_arl_elo": (
            round(args.sf_elo + elo_diff, 1)
            if args.opponent == "stockfish" and elo_diff is not None
            else None
        ),
        "avg_arl_move_ms": round(arl_total_ms / max(1, arl_moves), 1),
        "avg_arl_nps": round(arl_total_nps / max(1, arl_moves), 1),
        "elapsed_sec": round(elapsed_sec, 1),
    }

    tag = args.tag or f"{opp_label}_s{args.simulations}"
    json_path = out_dir / f"{tag}.json"
    pgn_path = out_dir / f"{tag}.pgn"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pgn_path.write_text("\n\n".join(pgn_games) + "\n", encoding="utf-8")
    print("[Summary]", json.dumps(summary, indent=2))
    print(f"Saved: {json_path} & {pgn_path}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Arl vs Stockfish 19 or Maia3-79M")
    p.add_argument("--checkpoint", type=str, default="checkpoints/arl_stage1_mini/best.pt")
    p.add_argument("--arl-name", type=str, default=None, help="Override PGN model label (auto-detected if omitted)")
    p.add_argument("--opponent", choices=["stockfish", "maia3"], default="stockfish")
    p.add_argument("--stockfish-path", type=str, default=None)
    p.add_argument("--sf-elo", type=int, default=1320)
    p.add_argument("--sf-movetime", type=float, default=0.1)
    p.add_argument("--maia-model", type=str, default="maia3-79m")
    p.add_argument("--maia-elo", type=int, default=1500)
    p.add_argument("--maia-temp", type=float, default=0.0)
    p.add_argument("--backend", choices=["python", "rust"], default="python", help="MCTS backend engine")
    p.add_argument("--simulations", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--cpuct", type=float, default=1.75)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--pairs", type=int, default=10, help="Number of opening pairs (2 games each)")
    p.add_argument("--max-plies", type=int, default=180)
    p.add_argument("--out-dir", type=str, default="benchmarks")
    p.add_argument("--tag", type=str, default=None)
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
