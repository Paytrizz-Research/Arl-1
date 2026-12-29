"""Board, move (1858 canonical), and material-aware Stockfish WDL encoding."""

from .board import (
    NUM_INPUT_CHANNELS,
    SAMPLE_DTYPE,
    encode_board_tensor,
    pack_position,
    unpack_batch_to_tensor,
)
from .moves import (
    IDX_TO_MOVE,
    MOVE_FROM_SQUARES,
    MOVE_TO_SQUARES,
    MOVE_TO_IDX,
    NUM_MOVES,
    UNDERPROMO_FILE_INDICES,
    UNDERPROMO_MOVE_INDICES,
    UNDERPROMO_TYPE_INDICES,
    decode_move,
    encode_move,
    legal_move_mask,
    mirror_square,
)
from .wdl import blend_wdl, compute_board_material, eval_to_wdl, parse_eval_comment

__all__ = [
    "NUM_INPUT_CHANNELS",
    "NUM_MOVES",
    "SAMPLE_DTYPE",
    "IDX_TO_MOVE",
    "MOVE_TO_IDX",
    "MOVE_FROM_SQUARES",
    "MOVE_TO_SQUARES",
    "UNDERPROMO_MOVE_INDICES",
    "UNDERPROMO_FILE_INDICES",
    "UNDERPROMO_TYPE_INDICES",
    "mirror_square",
    "encode_move",
    "decode_move",
    "legal_move_mask",
    "parse_eval_comment",
    "compute_board_material",
    "eval_to_wdl",
    "blend_wdl",
    "pack_position",
    "unpack_batch_to_tensor",
    "encode_board_tensor",
]
