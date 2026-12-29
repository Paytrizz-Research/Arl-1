"""Material-aware Stockfish WDL conversion and PGN evaluation parsing."""

from __future__ import annotations

import math
import re

import chess

_EVAL_MATE_RE = re.compile(r"^#([+-]?\d+)$")


def parse_eval_comment(eval_str: str) -> tuple[float | None, int | None]:
    """Parse a Lichess ``[%eval ...]`` value (always White perspective).

    Returns ``(cp_white, mate_white)``.
    Examples:
        "0.35"  -> (35.0, None)
        "-1.42" -> (-142.0, None)
        "#3"    -> (None, 3)
        "#-2"   -> (None, -2)
    """
    s = eval_str.strip()
    if not s:
        return None, None
    m = _EVAL_MATE_RE.match(s)
    if m:
        return None, int(m.group(1))
    try:
        pawns = float(s)
    except ValueError:
        return None, None
    return pawns * 100.0, None


def compute_board_material(board: chess.Board) -> int:
    """Compute total non-king material (p=1, n=3, b=3, r=5, q=9), clamped to [17, 78]."""
    material = (
        len(board.pieces(chess.PAWN, chess.WHITE))
        + len(board.pieces(chess.PAWN, chess.BLACK))
        + 3 * (
            len(board.pieces(chess.KNIGHT, chess.WHITE))
            + len(board.pieces(chess.KNIGHT, chess.BLACK))
            + len(board.pieces(chess.BISHOP, chess.WHITE))
            + len(board.pieces(chess.BISHOP, chess.BLACK))
        )
        + 5 * (
            len(board.pieces(chess.ROOK, chess.WHITE))
            + len(board.pieces(chess.ROOK, chess.BLACK))
        )
        + 9 * (
            len(board.pieces(chess.QUEEN, chess.WHITE))
            + len(board.pieces(chess.QUEEN, chess.BLACK))
        )
    )
    return max(17, min(78, material))


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def eval_to_wdl(
    cp_stm: float | None,
    mate_stm: int | None,
    material: int = 58,
) -> tuple[float, float, float]:
    """Convert side-to-move evaluation to normalized ``(W, D, L)`` probabilities.

    Uses a material-aware logistic model calibrated to Stockfish WDL behavior:
    with more material on the board, small centipawn advantages carry higher draw rates
    and require larger leads to convert cleanly.
    """
    if mate_stm is not None:
        if mate_stm > 0:
            return (1.0, 0.0, 0.0)
        if mate_stm < 0:
            return (0.0, 0.0, 1.0)
        return (0.0, 0.0, 1.0)

    if cp_stm is None:
        return (0.0, 1.0, 0.0)

    m = max(17, min(78, int(material)))
    t = (m - 17.0) / 61.0
    a_cp = 85.0 + 30.0 * t
    b_cp = 45.0 + 20.0 * t

    w = _sigmoid((cp_stm - a_cp) / b_cp)
    l = _sigmoid((-cp_stm - a_cp) / b_cp)
    d = max(0.0, 1.0 - w - l)
    total = w + d + l
    if total <= 0.0:
        return (0.0, 1.0, 0.0)
    return (w / total, d / total, l / total)


def blend_wdl(
    sf_wdl: tuple[float, float, float],
    outcome_stm: int,
    sf_weight: float = 0.75,
) -> tuple[float, float, float]:
    """Blend Stockfish WDL with actual game outcome from side-to-move perspective."""
    if outcome_stm > 0:
        out = (1.0, 0.0, 0.0)
    elif outcome_stm < 0:
        out = (0.0, 0.0, 1.0)
    else:
        out = (0.0, 1.0, 0.0)

    ow = 1.0 - sf_weight
    w = sf_weight * sf_wdl[0] + ow * out[0]
    d = sf_weight * sf_wdl[1] + ow * out[1]
    l = sf_weight * sf_wdl[2] + ow * out[2]
    total = w + d + l
    return (w / total, d / total, l / total)
