//! Bit-exact 36-byte position encoder matching ``src/arl_chess/encoding/board.py``.

use shakmaty::{Chess, Color, EnPassantMode, Position, Role};

use crate::moves::mirror_square;

pub const RAW_BYTES_PER_POS: usize = 36;

/// Pack ``pos`` into 36 canonical bytes:
/// ``squares[0..32]`` (4-bit nibbles), ``castling[32]``, ``ep_square[33]``,
/// ``rule50[34]``, ``repetition[35]``.
#[inline]
pub fn pack_position_raw36(pos: &Chess, repetition: u8, out: &mut [u8]) {
    debug_assert!(out.len() >= RAW_BYTES_PER_POS);
    let turn = pos.turn();
    let flip = turn == Color::Black;
    let board = pos.board();

    let mut nibbles = [0u8; 64];
    for (sq, piece) in board.iter() {
        let mut csq = sq as usize;
        if flip {
            csq = mirror_square(csq);
        }
        let mut code = match piece.role {
            Role::Pawn => 1u8,
            Role::Knight => 2u8,
            Role::Bishop => 3u8,
            Role::Rook => 4u8,
            Role::Queen => 5u8,
            Role::King => 6u8,
        };
        if piece.color != turn {
            code += 6;
        }
        nibbles[csq] = code;
    }

    for i in 0..32 {
        out[i] = nibbles[i * 2] | (nibbles[i * 2 + 1] << 4);
    }

    let rights = pos.castles().castling_rights();
    let opp = turn.other();
    let mut castling = 0u8;
    // Match python-chess has_kingside/queenside_castling_rights for standard chess
    let (own_k, own_q, opp_k, opp_q) = if turn == Color::White {
        (
            shakmaty::Square::H1,
            shakmaty::Square::A1,
            shakmaty::Square::H8,
            shakmaty::Square::A8,
        )
    } else {
        (
            shakmaty::Square::H8,
            shakmaty::Square::A8,
            shakmaty::Square::H1,
            shakmaty::Square::A1,
        )
    };
    if rights.contains(own_k) {
        castling |= 1;
    }
    if rights.contains(own_q) {
        castling |= 2;
    }
    if rights.contains(opp_k) {
        castling |= 4;
    }
    if rights.contains(opp_q) {
        castling |= 8;
    }
    let _ = opp;
    out[32] = castling;

    out[33] = match pos.ep_square(EnPassantMode::Always) {
        Some(ep_sq) => {
            let mut idx = ep_sq as usize;
            if flip {
                idx = mirror_square(idx);
            }
            idx as u8
        }
        None => 255,
    };

    out[34] = pos.halfmoves().min(100) as u8;
    out[35] = repetition.min(2);
}
