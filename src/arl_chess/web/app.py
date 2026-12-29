"""FastAPI backend for Arl Chess Studio (Batched GPU MCTS + WDL + PV + Policy Arrows)."""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..search.evaluator import NeuralEvaluator
from ..search.mcts import BatchedMCTS, MCTSConfig
from ..search.rust_mcts import RUST_MCTS_AVAILABLE, RustBatchedMCTS

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
ROOT_DIR = WEB_DIR.parent.parent.parent


def _resolve_default_ckpt() -> Path:
    env_ckpt = os.environ.get("ARL_CHECKPOINT")
    if env_ckpt:
        return Path(env_ckpt)
    for candidate in (
        ROOT_DIR / "checkpoints" / "arl_stage4_pro" / "best.pt",
        ROOT_DIR / "checkpoints" / "arl_stage3_base" / "best.pt",
        ROOT_DIR / "checkpoints" / "arl_stage1_mini" / "best.pt",
    ):
        if candidate.exists():
            return candidate
    return ROOT_DIR / "checkpoints" / "arl_stage1_mini" / "best.pt"


DEFAULT_CKPT = _resolve_default_ckpt()
DEFAULT_BACKEND = os.environ.get("ARL_BACKEND", "auto").lower()

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
STARTING_COUNTS = {
    chess.PAWN: 8,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 2,
    chess.QUEEN: 1,
}
PIECE_SYMBOLS_LOWER = {
    chess.PAWN: "p",
    chess.KNIGHT: "n",
    chess.BISHOP: "b",
    chess.ROOK: "r",
    chess.QUEEN: "q",
}


def compute_captured(board: chess.Board) -> dict[str, Any]:
    white_captured: list[str] = []
    black_captured: list[str] = []
    white_mat = 0
    black_mat = 0
    for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
        wc = len(board.pieces(pt, chess.WHITE))
        bc = len(board.pieces(pt, chess.BLACK))
        white_mat += wc * PIECE_VALUES[pt]
        black_mat += bc * PIECE_VALUES[pt]
        sym = PIECE_SYMBOLS_LOWER[pt]
        white_captured.extend([sym] * max(0, STARTING_COUNTS[pt] - bc))
        black_captured.extend([sym] * max(0, STARTING_COUNTS[pt] - wc))
    return {"white": white_captured, "black": black_captured, "material_diff": white_mat - black_mat}


def detect_termination(board: chess.Board) -> tuple[bool, str | None, str | None]:
    if board.is_checkmate():
        return True, board.result(claim_draw=False), "checkmate"
    if board.is_stalemate():
        return True, "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return True, "1/2-1/2", "insufficient_material"
    if board.is_fivefold_repetition():
        return True, "1/2-1/2", "fivefold_repetition"
    if board.is_seventyfive_moves():
        return True, "1/2-1/2", "seventyfive_moves"
    if board.can_claim_threefold_repetition():
        return True, "1/2-1/2", "threefold_repetition"
    if board.can_claim_fifty_moves():
        return True, "1/2-1/2", "fifty_moves"
    return False, None, None


def build_board_state(moves_uci: list[str] | None = None) -> tuple[dict[str, Any], chess.Board, dict[Any, int]]:
    moves_uci = list(moves_uci or [])
    board = chess.Board()
    san_moves: list[str] = []
    valid_uci: list[str] = []
    history_counts: dict[Any, int] = {board._transposition_key(): 1}

    game = chess.pgn.Game()
    node = game

    for mv in moves_uci:
        try:
            move = chess.Move.from_uci(mv)
        except ValueError as exc:
            raise ValueError(f"Format langkah UCI tidak valid: {mv}") from exc
        if move not in board.legal_moves:
            raise ValueError(f"Langkah ilegal: {mv}")
        san_moves.append(board.san(move))
        board.push(move)
        valid_uci.append(move.uci())
        node = node.add_variation(move)
        k = board._transposition_key()
        history_counts[k] = history_counts.get(k, 0) + 1

    legal_moves: dict[str, list[dict[str, Any]]] = {}
    for move in board.legal_moves:
        fsq = chess.square_name(move.from_square)
        tsq = chess.square_name(move.to_square)
        promo = chess.piece_symbol(move.promotion) if move.promotion else None
        legal_moves.setdefault(fsq, []).append(
            {"to": tsq, "uci": move.uci(), "promotion": promo, "san": board.san(move)}
        )

    in_check = board.is_check()
    check_sq = None
    if in_check:
        ksq = board.king(board.turn)
        if ksq is not None:
            check_sq = chess.square_name(ksq)

    is_over, result, termination = detect_termination(board)
    last_move = None
    if valid_uci:
        lm = chess.Move.from_uci(valid_uci[-1])
        last_move = {"uci": valid_uci[-1], "from": chess.square_name(lm.from_square), "to": chess.square_name(lm.to_square)}

    exporter = chess.pgn.StringExporter(headers=False, variations=False, comments=False)
    pgn_body = game.accept(exporter).strip()

    state = {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "moves": valid_uci,
        "san_moves": san_moves,
        "pgn": pgn_body,
        "last_move": last_move,
        "legal_moves": legal_moves,
        "in_check": in_check,
        "check_square": check_sq,
        "is_game_over": is_over,
        "result": result,
        "termination": termination,
        "captured": compute_captured(board),
        "fullmove_number": board.fullmove_number,
        "halfmove_clock": board.halfmove_clock,
    }
    return state, board, history_counts


class _EngineService:
    def __init__(self, ckpt_path: Path, backend: str = "auto") -> None:
        self.ckpt_path = ckpt_path
        self.backend = backend.lower()
        self.active_backend = "python"
        self.evaluator: NeuralEvaluator | None = None
        self.mcts: Any = None
        self._lock = threading.Lock()
        self.ready = False

    def load(self) -> None:
        with self._lock:
            if self.ready:
                return
            self.evaluator = NeuralEvaluator(self.ckpt_path)
            self.evaluator.warmup(batch_size=16)
            cfg = MCTSConfig(simulations=400, batch_size=32, cpuct=1.75, temperature=0.0)
            use_rust = (self.backend == "rust") or (self.backend == "auto" and RUST_MCTS_AVAILABLE)
            if use_rust:
                self.mcts = RustBatchedMCTS(self.evaluator, cfg)
                self.active_backend = "rust"
            else:
                self.mcts = BatchedMCTS(self.evaluator, cfg)
                self.active_backend = "python"
            self.ready = True

    def status(self) -> dict[str, Any]:
        if not self.ready or self.evaluator is None:
            return {"ready": False, "model_name": "Arl-1", "cuda_available": False}
        mcfg = self.evaluator.config["model"]
        return {
            "ready": True,
            "model_name": self.evaluator.model_name,
            "arch": mcfg.get("arch", "chessformer"),
            "backend": self.active_backend,
            "params": self.evaluator.params,
            "device": str(self.evaluator.device),
            "gpu_name": self.evaluator.gpu_name,
            "cuda_available": self.evaluator.device.type == "cuda",
            "checkpoint": self.ckpt_path.name,
            "epoch": self.evaluator.checkpoint_epoch,
            "best_val_loss": round(self.evaluator.best_val_loss, 4),
            "stockfish_available": sf_runner.available(),
        }

    def analyze(self, moves: list[str], simulations: int, temperature: float) -> dict[str, Any]:
        _state, board, hist = build_board_state(moves)
        with self._lock:
            if not self.ready or self.mcts is None:
                raise RuntimeError("Model Arl belum siap.")
            res = self.mcts.search(
                board,
                history_counts=hist,
                simulations=max(0, min(5000, simulations)),
                temperature=max(0.0, min(2.0, temperature)),
                top_k=5,
            )
        chosen = None
        if res.best_move is not None:
            chosen = {
                "uci": res.best_move.uci(),
                "san": res.best_move_san,
                "from": chess.square_name(res.best_move.from_square),
                "to": chess.square_name(res.best_move.to_square),
                "promotion": chess.piece_symbol(res.best_move.promotion) if res.best_move.promotion else None,
            }
        return {
            "turn": "white" if board.turn == chess.WHITE else "black",
            "wdl_white": res.wdl_white,
            "cp_white": res.cp_white,
            "chosen_move": chosen,
            "top_moves": res.top_moves,
            "pv_san": res.pv_san,
            "pv_uci": res.pv_uci,
            "simulations": res.simulations,
            "elapsed_ms": res.elapsed_ms,
            "nps": res.nps,
            "cache_hits": res.cache_hits,
            "gpu_batches": res.gpu_batches,
        }

    def play_move(self, moves: list[str], simulations: int, temperature: float) -> dict[str, Any]:
        state_before, board, hist = build_board_state(moves)
        if state_before["is_game_over"]:
            return {"chosen_move": None, "state": state_before, "analysis_after": None, "move_ms": 0.0, "nps": 0.0}

        with self._lock:
            if not self.ready or self.mcts is None:
                raise RuntimeError("Model Arl belum siap.")
            move_res = self.mcts.search(
                board,
                history_counts=hist,
                simulations=max(0, min(5000, simulations)),
                temperature=max(0.0, min(2.0, temperature)),
                top_k=5,
            )
            if move_res.best_move is None:
                return {"chosen_move": None, "state": state_before, "analysis_after": None, "move_ms": move_res.elapsed_ms, "nps": move_res.nps}

            chosen = {
                "uci": move_res.best_move.uci(),
                "san": move_res.best_move_san,
                "from": chess.square_name(move_res.best_move.from_square),
                "to": chess.square_name(move_res.best_move.to_square),
                "promotion": chess.piece_symbol(move_res.best_move.promotion) if move_res.best_move.promotion else None,
            }
            new_moves = [*moves, chosen["uci"]]
            state_after, board_after, hist_after = build_board_state(new_moves)

            # Fast post-move analysis (keep responsive with up to min(simulations, 120))
            after_sims = max(1, min(120, simulations)) if simulations > 1 else 1
            after_res = self.mcts.search(
                board_after,
                history_counts=hist_after,
                simulations=after_sims,
                temperature=0.0,
                top_k=5,
            )

        return {
            "chosen_move": chosen,
            "state": state_after,
            "move_ms": move_res.elapsed_ms,
            "nps": move_res.nps,
            "analysis_after": {
                "turn": "white" if board_after.turn == chess.WHITE else "black",
                "wdl_white": after_res.wdl_white,
                "cp_white": after_res.cp_white,
                "top_moves": after_res.top_moves,
                "pv_san": after_res.pv_san,
                "pv_uci": after_res.pv_uci,
                "simulations": after_res.simulations,
                "elapsed_ms": after_res.elapsed_ms,
                "nps": after_res.nps,
                "cache_hits": after_res.cache_hits,
                "gpu_batches": after_res.gpu_batches,
            },
        }


class _StockfishRunner:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self._engine: chess.engine.SimpleEngine | None = None
        self._lock = threading.Lock()
        self._configured_elo: int | None = None

    def find_binary(self) -> Path | None:
        base = self.root_dir / "tools" / "stockfish"
        if not base.exists():
            return None
        hits = sorted(base.rglob("stockfish*.exe"))
        return hits[0] if hits else None

    def available(self) -> bool:
        return self.find_binary() is not None

    def _ensure_unlocked(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            exe = self.find_binary()
            if exe is None:
                raise RuntimeError("Binary Stockfish 19 belum tersedia di tools/stockfish/.")
            self._engine = chess.engine.SimpleEngine.popen_uci(str(exe))
            self._configured_elo = None
        return self._engine

    def play_move(self, moves: list[str], sf_elo: int = 1320, movetime: float = 0.1) -> dict[str, Any]:
        state_before, board, _hist = build_board_state(moves)
        if state_before["is_game_over"]:
            return {"chosen_move": None, "state": state_before, "move_ms": 0.0}

        sf_elo = max(1320, min(3190, int(sf_elo)))
        movetime = max(0.02, min(2.0, float(movetime)))

        t0 = time.perf_counter()
        with self._lock:
            eng = self._ensure_unlocked()
            if self._configured_elo != sf_elo:
                eng.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo, "Threads": 1})
                self._configured_elo = sf_elo
            res = eng.play(board, chess.engine.Limit(time=movetime))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        mv = res.move
        if mv is None or mv not in board.legal_moves:
            return {"chosen_move": None, "state": state_before, "move_ms": elapsed_ms}

        chosen = {
            "uci": mv.uci(),
            "san": board.san(mv),
            "from": chess.square_name(mv.from_square),
            "to": chess.square_name(mv.to_square),
            "promotion": chess.piece_symbol(mv.promotion) if mv.promotion else None,
        }
        state_after, _, _ = build_board_state([*moves, mv.uci()])
        return {"chosen_move": chosen, "state": state_after, "move_ms": elapsed_ms}

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.quit()
                except Exception:
                    pass
                self._engine = None


class _Maia3Runner:
    """Lazy-loaded Maia3-79M opponent for Live Arena head-to-head comparison."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._lock = threading.Lock()

    def _ensure_unlocked(self) -> Any:
        if self._engine is None:
            from maia3.uci import Maia3UCIEngine, parse_args

            cfg = parse_args(
                [
                    "--model",
                    "maia3-79m",
                    "--use-uci-history",
                    "--elo",
                    "1400",
                    "--multipv",
                    "1",
                ]
            )
            eng = Maia3UCIEngine(cfg)
            eng.ensure_model_loaded()
            self._engine = eng
        return self._engine

    def play_move(self, moves: list[str], maia_elo: int = 1400, temperature: float = 0.0) -> dict[str, Any]:
        state_before, board, _hist = build_board_state(moves)
        if state_before["is_game_over"]:
            return {"chosen_move": None, "state": state_before, "move_ms": 0.0}

        maia_elo = max(600, min(2600, int(maia_elo)))
        temperature = max(0.0, min(2.0, float(temperature)))

        t0 = time.perf_counter()
        with self._lock:
            eng = self._ensure_unlocked()
            eng.self_elo = maia_elo
            eng.oppo_elo = maia_elo
            eng.temperature = temperature
            eng.top_p = 1.0
            eng.multipv = 1
            if moves:
                eng.cmd_position("position startpos moves " + " ".join(moves))
            else:
                eng.cmd_position("position startpos")
            mv, _top = eng.score_moves()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if mv is None or mv not in board.legal_moves:
            return {"chosen_move": None, "state": state_before, "move_ms": elapsed_ms}

        chosen = {
            "uci": mv.uci(),
            "san": board.san(mv),
            "from": chess.square_name(mv.from_square),
            "to": chess.square_name(mv.to_square),
            "promotion": chess.piece_symbol(mv.promotion) if mv.promotion else None,
        }
        state_after, _, _ = build_board_state([*moves, mv.uci()])
        return {"chosen_move": chosen, "state": state_after, "move_ms": elapsed_ms}


service = _EngineService(DEFAULT_CKPT, backend=DEFAULT_BACKEND)
sf_runner = _StockfishRunner(ROOT_DIR)
maia_runner = _Maia3Runner()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield
    sf_runner.close()


app = FastAPI(title="Arl Chess Studio", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class StateRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)


class EngineRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)
    simulations: int = Field(default=200, ge=0, le=5000)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class StockfishRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)
    sf_elo: int = Field(default=1320, ge=1320, le=3190)
    movetime: float = Field(default=0.1, ge=0.02, le=2.0)


class MaiaRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)
    maia_elo: int = Field(default=1400, ge=600, le=2600)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    return service.status()


@app.post("/api/state")
def post_state(req: StateRequest) -> dict[str, Any]:
    try:
        state, _, _ = build_board_state(req.moves)
        return state
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze")
def post_analyze(req: EngineRequest) -> dict[str, Any]:
    try:
        return service.analyze(req.moves, req.simulations, req.temperature)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/ai-move")
def post_ai_move(req: EngineRequest) -> dict[str, Any]:
    try:
        return service.play_move(req.moves, req.simulations, req.temperature)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/sf-move")
def post_sf_move(req: StockfishRequest) -> dict[str, Any]:
    try:
        return sf_runner.play_move(req.moves, req.sf_elo, req.movetime)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/maia-move")
def post_maia_move(req: MaiaRequest) -> dict[str, Any]:
    try:
        return maia_runner.play_move(req.moves, req.maia_elo, req.temperature)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
