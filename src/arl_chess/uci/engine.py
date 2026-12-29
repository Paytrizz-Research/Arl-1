"""Standard UCI protocol wrapper around Arl BatchedMCTS with dynamic time management."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import chess

from ..search.evaluator import NeuralEvaluator
from ..search.mcts import BatchedMCTS, MCTSConfig
from ..search.rust_mcts import RUST_MCTS_AVAILABLE, RustBatchedMCTS


def compute_time_managed_sims(
    board: chess.Board,
    *,
    wtime_ms: int | None = None,
    btime_ms: int | None = None,
    winc_ms: int = 0,
    binc_ms: int = 0,
    movetime_ms: int | None = None,
    movestogo: int | None = None,
    sims_per_sec: float = 1100.0,
    min_sims: int = 32,
    max_sims: int = 1600,
    move_overhead_ms: int = 350,
    max_move_time_ms: int = 12_000,
) -> int:
    """Compute simulation count dynamically from remaining clock and legal moves."""
    if board.legal_moves.count() <= 1:
        return 1

    sps = max(50.0, float(sims_per_sec))
    max_s = max(1, int(max_sims))
    min_s = max(1, min(int(min_sims), max_s))

    if movetime_ms is not None:
        budget_ms = max(40.0, float(movetime_ms) - float(move_overhead_ms))
        return max(1, min(max_s, int((budget_ms / 1000.0) * sps)))

    rem_ms = wtime_ms if board.turn == chess.WHITE else btime_ms
    inc_ms = winc_ms if board.turn == chess.WHITE else binc_ms
    if rem_ms is None:
        return max_s

    if rem_ms < 4000:
        return 1

    if rem_ms < 10_000:
        budget_ms = min(250.0, (float(rem_ms) / 25.0) + float(inc_ms) * 0.5)
        cap = min(250, max_s)
        return max(1, min(cap, int((budget_ms / 1000.0) * sps)))

    moves_left = movestogo if (movestogo is not None and movestogo > 0) else max(14, 42 - board.fullmove_number // 2)
    usable_ms = max(0.0, float(rem_ms) - float(move_overhead_ms))
    budget_ms = (usable_ms / float(moves_left)) + float(inc_ms) * 0.72
    budget_ms = min(budget_ms, float(max_move_time_ms), float(rem_ms) * 0.14)
    budget_ms = max(40.0, budget_ms)

    sims = int((budget_ms / 1000.0) * sps)
    return max(min_s, min(max_s, sims))


class ArlUCIEngine:
    def __init__(
        self,
        checkpoint_path: str | Path,
        simulations: int = 200,
        batch_size: int = 24,
        cpuct: float = 1.75,
        temperature: float = 0.0,
        device: str | None = None,
        backend: str = "auto",
        min_simulations: int = 32,
        max_simulations: int = 1600,
        move_overhead_ms: int = 350,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.simulations = int(simulations)
        self.min_simulations = int(min_simulations)
        self.max_simulations = int(max_simulations)
        self.move_overhead_ms = int(move_overhead_ms)
        self.batch_size = int(batch_size)
        self.cpuct = float(cpuct)
        self.temperature = float(temperature)
        self.device = device
        self.backend = backend.lower()

        self.evaluator: NeuralEvaluator | None = None
        self.mcts: Any = None
        self.active_backend: str = "python"
        self._sims_per_sec: float = 1100.0 if (self.backend == "rust" or (self.backend == "auto" and RUST_MCTS_AVAILABLE)) else 550.0
        self.board = chess.Board()

    def ensure_loaded(self) -> None:
        if self.mcts is not None:
            return
        self.evaluator = NeuralEvaluator(self.checkpoint_path, device=self.device)
        self.evaluator.warmup(min(32, self.batch_size))
        cfg = MCTSConfig(
            simulations=self.simulations,
            batch_size=self.batch_size,
            cpuct=self.cpuct,
            temperature=self.temperature,
        )
        use_rust = (self.backend == "rust") or (self.backend == "auto" and RUST_MCTS_AVAILABLE)
        if use_rust:
            self.mcts = RustBatchedMCTS(self.evaluator, cfg)
            self.active_backend = "rust"
            self._sims_per_sec = 1100.0
        else:
            self.mcts = BatchedMCTS(self.evaluator, cfg)
            self.active_backend = "python"
            self._sims_per_sec = 550.0

    def _sync_cfg(self) -> None:
        if self.mcts is None:
            return
        self.mcts.cfg.simulations = self.simulations
        self.mcts.cfg.batch_size = self.batch_size
        self.mcts.cfg.cpuct = self.cpuct
        self.mcts.cfg.temperature = self.temperature

    def handle_command(self, line: str) -> list[str]:
        """Handle one UCI command line and return stdout response lines."""
        line = line.strip()
        if not line:
            return []
        parts = line.split()
        cmd = parts[0]

        if cmd == "uci":
            model_label = self.evaluator.model_name if self.evaluator is not None else "Arl-1"
            return [
                f"id name {model_label} (PayTrizz Research)",
                "id author PayTrizz Research (https://paytrizz.com)",
                f"option name Simulations type spin default {self.simulations} min 1 max 50000",
                f"option name MinSimulations type spin default {self.min_simulations} min 1 max 50000",
                f"option name MaxSimulations type spin default {self.max_simulations} min 1 max 50000",
                f"option name MoveOverhead type spin default {self.move_overhead_ms} min 0 max 5000",
                f"option name BatchSize type spin default {self.batch_size} min 1 max 256",
                f"option name Cpuct type string default {self.cpuct}",
                f"option name Temperature type string default {self.temperature}",
                "uciok",
            ]

        if cmd == "isready":
            self.ensure_loaded()
            return ["readyok"]

        if cmd == "ucinewgame":
            self.board = chess.Board()
            if self.evaluator is not None:
                self.evaluator.clear_cache()
            if self.mcts is not None and hasattr(self.mcts, "clear_cache"):
                self.mcts.clear_cache()
            return []

        if cmd == "setoption":
            try:
                after_name = line.split("name", 1)[1].strip()
                name, _, value = after_name.partition("value")
                name = name.strip().lower()
                value = value.strip()
                if name == "simulations":
                    self.simulations = max(1, int(value))
                elif name == "minsimulations":
                    self.min_simulations = max(1, int(value))
                elif name == "maxsimulations":
                    self.max_simulations = max(1, int(value))
                elif name == "moveoverhead":
                    self.move_overhead_ms = max(0, int(value))
                elif name == "batchsize":
                    self.batch_size = max(1, int(value))
                elif name == "cpuct":
                    self.cpuct = float(value)
                elif name == "temperature":
                    self.temperature = max(0.0, float(value))
                self._sync_cfg()
            except (IndexError, ValueError):
                pass
            return []

        if cmd == "position":
            i = 1
            if i >= len(parts):
                return []
            if parts[i] == "startpos":
                board = chess.Board()
                i += 1
            elif parts[i] == "fen":
                if len(parts) < i + 7:
                    return []
                fen = " ".join(parts[i + 1 : i + 7])
                try:
                    board = chess.Board(fen)
                except ValueError:
                    return []
                i += 7
            else:
                return []

            if i < len(parts) and parts[i] == "moves":
                for uci in parts[i + 1 :]:
                    try:
                        mv = chess.Move.from_uci(uci)
                    except ValueError:
                        return []
                    if mv not in board.legal_moves:
                        return []
                    board.push(mv)
            self.board = board
            return []

        if cmd == "go":
            legal_moves = list(self.board.legal_moves)
            if not legal_moves:
                return ["bestmove 0000"]
            if len(legal_moves) == 1:
                only = legal_moves[0].uci()
                return [
                    f"info depth 1 nodes 1 nps 1000 time 0 score cp 0 pv {only}",
                    f"bestmove {only}",
                ]

            self.ensure_loaded()
            assert self.mcts is not None

            explicit_nodes: int | None = None
            movetime_ms: int | None = None
            wtime_ms: int | None = None
            btime_ms: int | None = None
            winc_ms = 0
            binc_ms = 0
            movestogo: int | None = None

            idx = 1
            while idx < len(parts):
                tok = parts[idx]
                if idx + 1 < len(parts):
                    try:
                        if tok == "nodes":
                            explicit_nodes = max(1, int(parts[idx + 1]))
                            idx += 2
                            continue
                        if tok == "movetime":
                            movetime_ms = max(1, int(parts[idx + 1]))
                            idx += 2
                            continue
                        if tok == "wtime":
                            wtime_ms = max(0, int(parts[idx + 1]))
                            idx += 2
                            continue
                        if tok == "btime":
                            btime_ms = max(0, int(parts[idx + 1]))
                            idx += 2
                            continue
                        if tok == "winc":
                            winc_ms = max(0, int(parts[idx + 1]))
                            idx += 2
                            continue
                        if tok == "binc":
                            binc_ms = max(0, int(parts[idx + 1]))
                            idx += 2
                            continue
                        if tok == "movestogo":
                            movestogo = max(1, int(parts[idx + 1]))
                            idx += 2
                            continue
                    except ValueError:
                        pass
                idx += 1

            if explicit_nodes is not None:
                sims = explicit_nodes
            elif movetime_ms is not None or wtime_ms is not None or btime_ms is not None:
                sims = compute_time_managed_sims(
                    self.board,
                    wtime_ms=wtime_ms,
                    btime_ms=btime_ms,
                    winc_ms=winc_ms,
                    binc_ms=binc_ms,
                    movetime_ms=movetime_ms,
                    movestogo=movestogo,
                    sims_per_sec=self._sims_per_sec,
                    min_sims=self.min_simulations,
                    max_sims=self.max_simulations,
                    move_overhead_ms=self.move_overhead_ms,
                )
            else:
                sims = self.simulations

            self._sync_cfg()
            res = self.mcts.search(self.board, simulations=sims, temperature=self.temperature)
            if res.simulations >= 64 and res.elapsed_ms > 5.0:
                inst_sps = (float(res.simulations) / float(res.elapsed_ms)) * 1000.0
                if 50.0 <= inst_sps <= 50_000.0:
                    self._sims_per_sec = 0.75 * self._sims_per_sec + 0.25 * inst_sps

            depth = max(1, len(res.pv_uci))
            cp_stm = res.cp_white if self.board.turn == chess.WHITE else -res.cp_white
            wdl_w = res.wdl_white
            if self.board.turn == chess.WHITE:
                w, d, l = wdl_w["win"], wdl_w["draw"], wdl_w["loss"]
            else:
                w, d, l = wdl_w["loss"], wdl_w["draw"], wdl_w["win"]
            pv_str = " ".join(res.pv_uci)
            info = (
                f"info depth {depth} nodes {res.simulations} nps {int(res.nps)} "
                f"time {int(round(res.elapsed_ms))} score cp {cp_stm} wdl {w} {d} {l}"
            )
            if pv_str:
                info += f" pv {pv_str}"
            best = res.best_move.uci() if res.best_move is not None else "0000"
            return [info, f"bestmove {best}"]

        if cmd == "stop":
            return []

        if cmd == "quit":
            return []

        return []

    def run(self) -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            responses = self.handle_command(line)
            for resp in responses:
                print(resp, flush=True)
            if line.split()[0] == "quit":
                return
