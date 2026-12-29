"""Compact 48-byte binary position format and vectorized 20-channel board encoder."""

from __future__ import annotations

import chess
import numpy as np
import torch

from .moves import mirror_square

NUM_INPUT_CHANNELS = 20

# Exactly 48 bytes per training sample:
#   32 + 1 + 1 + 1 + 1 + 2 + 2 + 2 + 2 + 1 + 1 + 2 = 48 bytes
SAMPLE_DTYPE = np.dtype(
    [
        ("squares", np.uint8, (32,)),
        ("castling", np.uint8),
        ("ep_square", np.uint8),
        ("rule50", np.uint8),
        ("repetition", np.uint8),
        ("move_idx", np.uint16),
        ("wdl_w", np.float16),
        ("wdl_d", np.float16),
        ("wdl_l", np.float16),
        ("moves_left", np.uint8),
        ("outcome", np.int8),
        ("elo_avg", np.uint16),
    ]
)
assert SAMPLE_DTYPE.itemsize == 48, f"Expected 48 bytes, got {SAMPLE_DTYPE.itemsize}"

_SQ_RANGE = np.arange(64, dtype=np.int64)
_ROWS = (_SQ_RANGE >> 3)
_COLS = (_SQ_RANGE & 7)


def _castling_bits(board: chess.Board) -> int:
    turn = board.turn
    opp = not turn
    bits = 0
    if board.has_kingside_castling_rights(turn):
        bits |= 1
    if board.has_queenside_castling_rights(turn):
        bits |= 2
    if board.has_kingside_castling_rights(opp):
        bits |= 4
    if board.has_queenside_castling_rights(opp):
        bits |= 8
    return bits


def _pack_squares(board: chess.Board) -> np.ndarray:
    """Pack 64 canonical squares into 32 bytes (2 × 4-bit nibbles per byte).

    Nibble codes:
        0 = empty
        1..6 = own  (P, N, B, R, Q, K)
        7..12 = opp (p, n, b, r, q, k)
    """
    turn = board.turn
    flip = turn == chess.BLACK
    nibbles = np.zeros(64, dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        csq = mirror_square(sq) if flip else sq
        code = piece.piece_type  # 1..6
        if piece.color != turn:
            code += 6  # 7..12
        nibbles[csq] = code
    return nibbles[0::2] | (nibbles[1::2] << 4)


def pack_position(
    board: chess.Board,
    move_idx: int,
    wdl: tuple[float, float, float],
    moves_left: int,
    outcome: int,
    repetition: int = 0,
    elo_avg: int = 0,
) -> np.ndarray:
    """Pack a single position into a length-1 ``SAMPLE_DTYPE`` array."""
    rec = np.zeros(1, dtype=SAMPLE_DTYPE)
    rec["squares"][0] = _pack_squares(board)
    rec["castling"][0] = _castling_bits(board)
    if board.ep_square is not None:
        ep = mirror_square(board.ep_square) if board.turn == chess.BLACK else board.ep_square
        rec["ep_square"][0] = ep
    else:
        rec["ep_square"][0] = 255
    rec["rule50"][0] = min(100, int(board.halfmove_clock))
    rec["repetition"][0] = min(2, max(0, int(repetition)))
    rec["move_idx"][0] = int(move_idx)
    rec["wdl_w"][0] = np.float16(wdl[0])
    rec["wdl_d"][0] = np.float16(wdl[1])
    rec["wdl_l"][0] = np.float16(wdl[2])
    rec["moves_left"][0] = min(255, max(0, int(moves_left)))
    rec["outcome"][0] = int(outcome)
    rec["elo_avg"][0] = min(65535, max(0, int(elo_avg)))
    return rec


def unpack_batch_to_tensor(records: np.ndarray) -> torch.Tensor:
    """Vectorized unpack of ``(B,)`` ``SAMPLE_DTYPE`` records into ``(B, 20, 8, 8)`` float32."""
    bsz = len(records)
    out = np.zeros((bsz, NUM_INPUT_CHANNELS, 64), dtype=np.float32)

    # Decode 4-bit nibbles -> (B, 64) values in 0..12
    sq_bytes = records["squares"]  # (B, 32)
    nibbles = np.empty((bsz, 64), dtype=np.uint8)
    nibbles[:, 0::2] = sq_bytes & 0x0F
    nibbles[:, 1::2] = (sq_bytes >> 4) & 0x0F

    # Piece planes 0..11
    for code in range(1, 13):
        out[:, code - 1, :] = (nibbles == code)

    # Castling planes 12..15
    castling = records["castling"]  # (B,)
    for bit in range(4):
        has_right = ((castling >> bit) & 1).astype(np.float32)
        out[:, 12 + bit, :] = has_right[:, None]

    # En passant plane 16
    ep = records["ep_square"]  # (B,)
    valid_ep = ep < 64
    if np.any(valid_ep):
        b_idx = np.nonzero(valid_ep)[0]
        out[b_idx, 16, ep[b_idx]] = 1.0

    # Rule50 plane 17
    out[:, 17, :] = (records["rule50"].astype(np.float32) / 100.0)[:, None]

    # Repetition plane 18 (0.0, 0.5, 1.0)
    out[:, 18, :] = (np.minimum(records["repetition"], 2).astype(np.float32) / 2.0)[:, None]

    # Constant ones plane 19
    out[:, 19, :] = 1.0

    return torch.from_numpy(out.reshape(bsz, NUM_INPUT_CHANNELS, 8, 8))


def unpack_batch_to_tensor_gpu(
    records: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Fast GPU bitwise unpack of ``SAMPLE_DTYPE`` records into ``(B, 20, 8, 8)`` float32.

    Transfers only raw bytes (36 bytes/position instead of 5,120 bytes/position float32)
    over PCIe, then expands all 20 planes directly on CUDA.
    """
    bsz = len(records)
    sq_bytes = torch.from_numpy(np.ascontiguousarray(records["squares"])).to(device, non_blocking=True)
    castling = torch.from_numpy(np.ascontiguousarray(records["castling"])).to(device, non_blocking=True)
    ep = torch.from_numpy(np.ascontiguousarray(records["ep_square"])).to(device, non_blocking=True)
    rule50 = torch.from_numpy(np.ascontiguousarray(records["rule50"])).to(device, non_blocking=True)
    rep = torch.from_numpy(np.ascontiguousarray(records["repetition"])).to(device, non_blocking=True)

    # Expand 32 bytes -> 64 4-bit nibbles (B, 64)
    nibbles = torch.empty((bsz, 64), dtype=torch.uint8, device=device)
    nibbles[:, 0::2] = sq_bytes & 0x0F
    nibbles[:, 1::2] = (sq_bytes >> 4) & 0x0F

    out = torch.zeros((bsz, NUM_INPUT_CHANNELS, 64), dtype=torch.float32, device=device)

    # Planes 0..11: piece codes 1..12
    codes = torch.arange(1, 13, dtype=torch.uint8, device=device).view(1, 12, 1)
    out[:, :12, :] = (nibbles.unsqueeze(1) == codes).to(torch.float32)

    # Planes 12..15: castling bits 0..3
    bits = torch.arange(4, dtype=torch.uint8, device=device).view(1, 4)
    out[:, 12:16, :] = (((castling.unsqueeze(1) >> bits) & 1).to(torch.float32)).unsqueeze(-1)

    # Plane 16: en passant target square
    valid_ep = ep < 64
    if bool(valid_ep.any().item()):
        b_idx = torch.nonzero(valid_ep, as_tuple=False).squeeze(-1)
        out[b_idx, 16, ep[b_idx].long()] = 1.0

    # Plane 17: rule50 / 100.0
    out[:, 17, :] = (rule50.to(torch.float32) / 100.0).unsqueeze(-1)

    # Plane 18: min(rep, 2) / 2.0
    out[:, 18, :] = (torch.clamp(rep, max=2).to(torch.float32) / 2.0).unsqueeze(-1)

    # Plane 19: constant ones
    out[:, 19, :] = 1.0

    return out.view(bsz, NUM_INPUT_CHANNELS, 8, 8)


def unpack_raw36_to_tensor_gpu(
    raw36: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Fast bitwise unpack of contiguous ``(B, 36)`` uint8 array directly on CUDA/CPU.

    Column layout matches ``rust_mcts``:
    ``0..32`` packed square nibbles, ``32`` castling, ``33`` ep_square,
    ``34`` rule50, ``35`` repetition.
    """
    arr = torch.from_numpy(np.ascontiguousarray(raw36, dtype=np.uint8)).to(device, non_blocking=True)
    bsz = arr.shape[0]
    sq_bytes = arr[:, :32]
    castling = arr[:, 32]
    ep = arr[:, 33]
    rule50 = arr[:, 34]
    rep = arr[:, 35]

    nibbles = torch.empty((bsz, 64), dtype=torch.uint8, device=device)
    nibbles[:, 0::2] = sq_bytes & 0x0F
    nibbles[:, 1::2] = (sq_bytes >> 4) & 0x0F

    out = torch.zeros((bsz, NUM_INPUT_CHANNELS, 64), dtype=torch.float32, device=device)
    codes = torch.arange(1, 13, dtype=torch.uint8, device=device).view(1, 12, 1)
    out[:, :12, :] = (nibbles.unsqueeze(1) == codes).to(torch.float32)

    bits = torch.arange(4, dtype=torch.uint8, device=device).view(1, 4)
    out[:, 12:16, :] = (((castling.unsqueeze(1) >> bits) & 1).to(torch.float32)).unsqueeze(-1)

    valid_ep = ep < 64
    if bool(valid_ep.any().item()):
        b_idx = torch.nonzero(valid_ep, as_tuple=False).squeeze(-1)
        out[b_idx, 16, ep[b_idx].long()] = 1.0

    out[:, 17, :] = (rule50.to(torch.float32) / 100.0).unsqueeze(-1)
    out[:, 18, :] = (torch.clamp(rep, max=2).to(torch.float32) / 2.0).unsqueeze(-1)
    out[:, 19, :] = 1.0
    return out.view(bsz, NUM_INPUT_CHANNELS, 8, 8)


def encode_board_tensor(board: chess.Board, repetition: int = 0) -> torch.Tensor:
    """Encode a single ``chess.Board`` directly into ``(1, 20, 8, 8)`` float32 for inference."""
    rec = pack_position(
        board=board,
        move_idx=0,
        wdl=(0.0, 1.0, 0.0),
        moves_left=0,
        outcome=0,
        repetition=repetition,
        elo_avg=0,
    )
    return unpack_batch_to_tensor(rec)
