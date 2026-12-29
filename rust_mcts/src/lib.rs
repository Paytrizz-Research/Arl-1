mod encoding;
mod mcts;
mod moves;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Position};

use encoding::{pack_position_raw36, RAW_BYTES_PER_POS};
use mcts::RustMCTSEngine;
use moves::encode_move_canonical;

/// Debug helper to verify bit-exact encoding and move-index parity vs Python.
#[pyfunction]
#[pyo3(signature = (fen, repetition=0))]
fn pack_fen_debug(fen: &str, repetition: u8) -> PyResult<(Vec<u8>, Vec<(String, u16)>)> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| PyValueError::new_err(format!("Invalid FEN: {e}")))?;
    let pos: Chess = parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(format!("Illegal FEN: {e}")))?;
    let mut raw = vec![0u8; RAW_BYTES_PER_POS];
    pack_position_raw36(&pos, repetition, &mut raw);

    let turn = pos.turn();
    let mut legal_encoded: Vec<(String, u16)> = Vec::new();
    for mv in pos.legal_moves() {
        let uci = mv.to_uci(CastlingMode::Standard).to_string();
        let idx = encode_move_canonical(&mv, turn) as u16;
        legal_encoded.push((uci, idx));
    }
    Ok((raw, legal_encoded))
}

#[pymodule]
fn arl_mcts_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustMCTSEngine>()?;
    m.add_function(wrap_pyfunction!(pack_fen_debug, m)?)?;
    Ok(())
}
