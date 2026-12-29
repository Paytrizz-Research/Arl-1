"""Drop-in Python wrapper around the native Rust Batched MCTS extension (``arl_mcts_rs``)."""

from __future__ import annotations

from typing import Any

import chess

from .evaluator import NeuralEvaluator
from .mcts import BatchedMCTS, MCTSConfig, SearchResult, _cp_from_q, _invert_wdl, _wdl_to_permille

try:
    from arl_mcts_rs import RustMCTSEngine  # type: ignore[import-not-found]

    RUST_MCTS_AVAILABLE = True
except ImportError:
    RustMCTSEngine = None  # type: ignore[assignment,misc]
    RUST_MCTS_AVAILABLE = False


def _history_fens(board: chess.Board, max_plies: int = 120) -> list[str]:
    fens: list[str] = [board.fen()]
    tmp = board.copy(stack=True)
    popped = 0
    while tmp.move_stack and popped < max_plies:
        tmp.pop()
        popped += 1
        fens.append(tmp.fen())
    return fens


class RustBatchedMCTS:
    """High-speed native Rust Batched PUCT MCTS matching ``BatchedMCTS`` API 1:1."""

    def __init__(
        self,
        evaluator: NeuralEvaluator,
        cfg: MCTSConfig | None = None,
        cache_capacity: int = 200_000,
    ) -> None:
        if not RUST_MCTS_AVAILABLE or RustMCTSEngine is None:
            raise ImportError(
                "Rust extension 'arl_mcts_rs' is not installed. Build it with "
                "`cd rust_mcts && maturin develop --release`."
            )
        self.evaluator = evaluator
        self.cfg = cfg or MCTSConfig()
        self._engine = RustMCTSEngine(cache_capacity=int(cache_capacity))
        self._py_fallback = BatchedMCTS(evaluator, self.cfg)

    def clear_cache(self) -> None:
        self._engine.clear_cache()

    def search(
        self,
        board: chess.Board,
        history_counts: dict[Any, int] | None = None,
        simulations: int | None = None,
        temperature: float | None = None,
        top_k: int = 5,
    ) -> SearchResult:
        sims = int(self.cfg.simulations if simulations is None else simulations)
        temp = float(self.cfg.temperature if temperature is None else temperature)

        # Keep exact fast-path parity for 0-search / 1-sim
        if sims <= 1:
            return self._py_fallback.search(
                board,
                history_counts=history_counts,
                simulations=sims,
                temperature=temp,
                top_k=top_k,
            )

        raw = self._engine.search(
            board.fen(),
            _history_fens(board),
            self.evaluator.evaluate_raw36_batch,
            simulations=sims,
            batch_size=max(1, int(self.cfg.batch_size)),
            cpuct=float(self.cfg.cpuct),
            fpu_reduction=float(self.cfg.fpu_reduction),
            virtual_loss=float(self.cfg.virtual_loss),
            temperature=temp,
            top_k=int(top_k),
        )

        best_uci: str | None = raw["best_move_uci"]
        best_move = chess.Move.from_uci(best_uci) if best_uci else None
        best_san = board.san(best_move) if best_move else None

        root_wdl_stm = tuple(float(x) for x in raw["root_wdl_stm"])
        root_q_stm = float(raw["root_q_stm"])
        if any(bool(item["terminal_win"]) for item in raw["top_moves"]):
            root_wdl_w = (1.0, 0.0, 0.0) if board.turn == chess.WHITE else (0.0, 0.0, 1.0)
        else:
            root_wdl_w = root_wdl_stm if board.turn == chess.WHITE else _invert_wdl(root_wdl_stm)
        wp, dp, lp = _wdl_to_permille(root_wdl_w)
        q_white = root_q_stm if board.turn == chess.WHITE else -root_q_stm

        pv_uci: list[str] = list(raw["pv_uci"])
        pv_san: list[str] = []
        tmp = board.copy(stack=False)
        for u in pv_uci:
            mv = chess.Move.from_uci(u)
            if mv not in tmp.legal_moves:
                break
            pv_san.append(tmp.san(mv))
            tmp.push(mv)

        top_moves: list[dict[str, Any]] = []
        for item in raw["top_moves"]:
            mv = chess.Move.from_uci(item["uci"])
            q_stm_c = float(item["q_stm"])
            wdl_stm_c = tuple(float(x) for x in item["wdl_stm"])
            wdl_w_c = wdl_stm_c if board.turn == chess.WHITE else _invert_wdl(wdl_stm_c)
            cwp, cdp, clp = _wdl_to_permille(wdl_w_c)
            q_w_c = q_stm_c if board.turn == chess.WHITE else -q_stm_c
            top_moves.append(
                {
                    "uci": item["uci"],
                    "san": board.san(mv),
                    "from": chess.square_name(mv.from_square),
                    "to": chess.square_name(mv.to_square),
                    "promotion": chess.piece_symbol(mv.promotion) if mv.promotion else None,
                    "visits": int(item["visits"]),
                    "visit_share": round(float(item["visit_share"]), 4),
                    "prior": round(float(item["prior"]), 4),
                    "prob": round(float(item["visit_share"]), 4),
                    "q_white": round(q_w_c, 4),
                    "wdl_white": {"win": cwp, "draw": cdp, "loss": clp},
                    "cp_white": _cp_from_q(q_w_c),
                }
            )

        return SearchResult(
            best_move=best_move,
            best_move_san=best_san,
            root_q_stm=round(root_q_stm, 4),
            wdl_white={"win": wp, "draw": dp, "loss": lp},
            cp_white=_cp_from_q(q_white),
            pv_uci=pv_uci,
            pv_san=pv_san,
            top_moves=top_moves,
            simulations=int(raw["simulations"]),
            elapsed_ms=round(float(raw["elapsed_ms"]), 1),
            nps=round(float(raw["nps"]), 1),
            cache_hits=int(raw["cache_hits"]),
            gpu_batches=int(raw["gpu_batches"]),
        )
