//! Native arena-allocated Batched PUCT MCTS engine with Zobrist LRU-style cache.

use std::time::Instant;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustc_hash::FxHashMap;
use shakmaty::fen::Fen;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Position};

use crate::encoding::{pack_position_raw36, RAW_BYTES_PER_POS};
use crate::moves::{encode_move_canonical, NUM_MOVES};

#[derive(Clone)]
struct CachedEval {
    /// Legal move priors aligned with ``pos.legal_moves()`` order (normalized sum=1)
    priors: Vec<(Move, u16, f32)>,
    value_stm: f32,
    wdl_stm: [f32; 3],
}

#[derive(Clone)]
struct Node {
    mv: Option<Move>,
    prior: f32,
    visits: u32,
    value_sum: f64,
    virtual_loss: f32,
    children_start: u32,
    children_len: u16,
    expanded: bool,
    terminal_value_parent: f32, // NaN if non-terminal, else [-1, 1] from parent POV
    wdl_stm: [f32; 3],
}

impl Node {
    #[inline]
    fn new(mv: Option<Move>, prior: f32) -> Self {
        Self {
            mv,
            prior,
            visits: 0,
            value_sum: 0.0,
            virtual_loss: 0.0,
            children_start: 0,
            children_len: 0,
            expanded: false,
            terminal_value_parent: f32::NAN,
            wdl_stm: [0.0, 1.0, 0.0],
        }
    }

    #[inline]
    fn q(&self) -> f64 {
        let denom = self.visits as f64 + self.virtual_loss as f64;
        if denom <= 0.0 {
            0.0
        } else {
            (self.value_sum - self.virtual_loss as f64) / denom
        }
    }

    #[inline]
    fn is_terminal(&self) -> bool {
        !self.terminal_value_parent.is_nan()
    }
}

#[inline]
fn zobrist_key(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

fn parse_fen(fen: &str) -> PyResult<Chess> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| PyValueError::new_err(format!("Invalid FEN '{fen}': {e}")))?;
    parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(format!("Illegal position '{fen}': {e}")))
}

/// Deterministic tiny Xorshift64 RNG for temperature sampling (zero extra crate dep).
struct XorShift64(u64);
impl XorShift64 {
    #[inline]
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn build_eval_from_logits(pos: &Chess, logits: &[f32], wdl: &[f32]) -> CachedEval {
    let turn = pos.turn();
    let legals = pos.legal_moves();
    let mut max_logit = f32::NEG_INFINITY;
    let mut entries: Vec<(Move, u16, f32)> = Vec::with_capacity(legals.len());

    for mv in legals {
        let idx = encode_move_canonical(&mv, turn);
        let l = logits[idx];
        if l > max_logit {
            max_logit = l;
        }
        entries.push((mv, idx as u16, l));
    }

    if !entries.is_empty() {
        let mut sum = 0.0f32;
        for item in &mut entries {
            let e = (item.2 - max_logit).exp();
            item.2 = e;
            sum += e;
        }
        let inv = if sum > 1e-12 { 1.0 / sum } else { 1.0 / entries.len() as f32 };
        for item in &mut entries {
            item.2 = if sum > 1e-12 { item.2 * inv } else { inv };
        }
    }

    let w = wdl[0];
    let d = wdl[1];
    let l = wdl[2];
    CachedEval {
        priors: entries,
        value_stm: w - l,
        wdl_stm: [w, d, l],
    }
}

#[pyclass]
pub struct RustMCTSEngine {
    cache: FxHashMap<(u64, u8), CachedEval>,
    cache_capacity: usize,
    total_hits: u64,
    total_gpu_batches: u64,
}

impl RustMCTSEngine {
    #[inline]
    fn cache_put(&mut self, key: (u64, u8), val: CachedEval) {
        if self.cache_capacity == 0 {
            return;
        }
        if self.cache.len() >= self.cache_capacity {
            // Cheap half-flush avoids unbounded memory without LinkedList overhead
            let to_remove = self.cache.len() / 2;
            let keys: Vec<(u64, u8)> = self.cache.keys().take(to_remove).copied().collect();
            for k in keys {
                self.cache.remove(&k);
            }
        }
        self.cache.insert(key, val);
    }

    fn eval_positions_batched(
        &mut self,
        py: Python<'_>,
        eval_fn: &PyObject,
        items: &[(Chess, u8)],
    ) -> PyResult<Vec<CachedEval>> {
        let mut out: Vec<Option<CachedEval>> = vec![None; items.len()];
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_keys: Vec<(u64, u8)> = Vec::new();
        let mut unique_map: FxHashMap<(u64, u8), usize> = FxHashMap::default();
        let mut dup_links: Vec<(usize, usize)> = Vec::new();
        let mut raw_buf: Vec<u8> = Vec::new();

        for (i, (pos, rep)) in items.iter().enumerate() {
            let r = (*rep).min(2);
            let key = (zobrist_key(pos), r);
            if let Some(hit) = self.cache.get(&key) {
                out[i] = Some(hit.clone());
                self.total_hits += 1;
                continue;
            }
            if let Some(&first_i) = unique_map.get(&key) {
                dup_links.push((i, first_i));
                continue;
            }
            unique_map.insert(key, i);
            let start = raw_buf.len();
            raw_buf.resize(start + RAW_BYTES_PER_POS, 0);
            pack_position_raw36(pos, r, &mut raw_buf[start..start + RAW_BYTES_PER_POS]);
            miss_indices.push(i);
            miss_keys.push(key);
        }

        if !miss_indices.is_empty() {
            let bsz = miss_indices.len();
            let arr = PyArray1::from_vec(py, raw_buf)
                .reshape((bsz, RAW_BYTES_PER_POS))
                .map_err(|e| PyValueError::new_err(format!("reshape failed: {e}")))?;

            let res = eval_fn.call1(py, (arr,))?;
            let (logits_arr, wdl_arr): (PyReadonlyArray2<f32>, PyReadonlyArray2<f32>) =
                res.extract(py)?;
            if logits_arr.shape() != [bsz, NUM_MOVES] {
                return Err(PyValueError::new_err(format!(
                    "Expected logits shape [{bsz}, {NUM_MOVES}], got {:?}",
                    logits_arr.shape()
                )));
            }
            if wdl_arr.shape() != [bsz, 3] {
                return Err(PyValueError::new_err(format!(
                    "Expected wdl shape [{bsz}, 3], got {:?}",
                    wdl_arr.shape()
                )));
            }

            let logits_slice = logits_arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("logits array must be contiguous float32"))?;
            let wdl_slice = wdl_arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("wdl array must be contiguous float32"))?;

            self.total_gpu_batches += 1;

            for (j, &orig_i) in miss_indices.iter().enumerate() {
                let l_row = &logits_slice[j * NUM_MOVES..(j + 1) * NUM_MOVES];
                let w_row = &wdl_slice[j * 3..(j + 1) * 3];
                let ev = build_eval_from_logits(&items[orig_i].0, l_row, w_row);
                self.cache_put(miss_keys[j], ev.clone());
                out[orig_i] = Some(ev);
            }
        }

        for (dup_i, first_i) in dup_links {
            out[dup_i] = out[first_i].clone();
        }

        Ok(out.into_iter().map(|x| x.unwrap()).collect())
    }

    #[inline]
    fn select_child(nodes: &[Node], parent_idx: usize, cpuct: f64, fpu_reduction: f64) -> usize {
        let parent = &nodes[parent_idx];
        let parent_visits = parent.visits as f64 + parent.virtual_loss as f64;
        let parent_q_mover = if parent_visits > 0.0 {
            -parent.q()
        } else {
            0.0
        };
        let fpu_value = parent_q_mover - fpu_reduction;

        let start = parent.children_start as usize;
        let end = start + parent.children_len as usize;
        let mut total_n = 0.0f64;
        for c in &nodes[start..end] {
            total_n += c.visits as f64 + c.virtual_loss as f64;
        }
        let sqrt_total = total_n.max(1.0).sqrt();

        let mut best_score = f64::NEG_INFINITY;
        let mut best_idx = start;
        for ci in start..end {
            let c = &nodes[ci];
            let n_eff = c.visits as f64 + c.virtual_loss as f64;
            let q_val = if n_eff > 0.0 { c.q() } else { fpu_value };
            let u_val = cpuct * (c.prior as f64) * sqrt_total / (1.0 + n_eff);
            let score = q_val + u_val;
            if score > best_score {
                best_score = score;
                best_idx = ci;
            }
        }
        best_idx
    }

    #[inline]
    fn expand_node(nodes: &mut Vec<Node>, node_idx: usize, ev: &CachedEval) {
        if nodes[node_idx].expanded {
            return;
        }
        let start = nodes.len() as u32;
        let len = ev.priors.len() as u16;
        nodes.reserve(ev.priors.len());
        for (mv, _m_idx, p) in &ev.priors {
            nodes.push(Node::new(Some(mv.clone()), *p));
        }
        let n = &mut nodes[node_idx];
        n.children_start = start;
        n.children_len = len;
        n.wdl_stm = ev.wdl_stm;
        n.expanded = true;
    }

    #[inline]
    fn apply_vl(nodes: &mut [Node], path: &[usize], vl: f32) {
        for &ni in &path[1..] {
            nodes[ni].virtual_loss += vl;
        }
    }

    #[inline]
    fn revert_vl(nodes: &mut [Node], path: &[usize], vl: f32) {
        for &ni in &path[1..] {
            nodes[ni].virtual_loss -= vl;
        }
    }

    #[inline]
    fn backup(nodes: &mut [Node], path: &[usize], leaf_value_stm: f64) {
        let mut val = -leaf_value_stm;
        for &ni in path.iter().rev() {
            let n = &mut nodes[ni];
            n.visits += 1;
            n.value_sum += val;
            val = -val;
        }
    }

    #[inline]
    fn check_terminal(pos: &Chess, counts: &FxHashMap<u64, u8>, depth: usize) -> Option<f64> {
        if pos.is_checkmate() {
            return Some(-1.0);
        }
        if pos.is_stalemate() || pos.is_insufficient_material() {
            return Some(0.0);
        }
        if pos.halfmoves() >= 100 {
            return Some(0.0);
        }
        if depth > 0 {
            let k = zobrist_key(pos);
            if counts.get(&k).copied().unwrap_or(0) >= 2 {
                return Some(0.0);
            }
        }
        None
    }
}

#[pymethods]
impl RustMCTSEngine {
    #[new]
    #[pyo3(signature = (cache_capacity=200_000))]
    pub fn new(cache_capacity: usize) -> Self {
        Self {
            cache: FxHashMap::default(),
            cache_capacity,
            total_hits: 0,
            total_gpu_batches: 0,
        }
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    #[pyo3(signature = (
        fen,
        history_fens,
        eval_fn,
        simulations=400,
        batch_size=32,
        cpuct=1.75,
        fpu_reduction=0.25,
        virtual_loss=1.0,
        temperature=0.0,
        top_k=5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &mut self,
        py: Python<'_>,
        fen: &str,
        history_fens: Vec<String>,
        eval_fn: PyObject,
        simulations: usize,
        batch_size: usize,
        cpuct: f64,
        fpu_reduction: f64,
        virtual_loss: f32,
        temperature: f64,
        top_k: usize,
    ) -> PyResult<Py<PyDict>> {
        let t0 = Instant::now();
        let hits_before = self.total_hits;
        let batches_before = self.total_gpu_batches;

        let root_pos = parse_fen(fen)?;
        let mut base_history: FxHashMap<u64, u8> = FxHashMap::default();
        for hf in &history_fens {
            if let Ok(p) = parse_fen(hf) {
                let k = zobrist_key(&p);
                let c = base_history.entry(k).or_insert(0);
                *c = c.saturating_add(1);
            }
        }
        let root_key = zobrist_key(&root_pos);
        if !base_history.contains_key(&root_key) {
            base_history.insert(root_key, 1);
        }

        // Terminal root guard
        if root_pos.is_game_over() {
            let (q_stm, wdl_stm) = if root_pos.is_checkmate() {
                (-1.0f64, [0.0f32, 0.0f32, 1.0f32])
            } else {
                (0.0f64, [0.0f32, 1.0f32, 0.0f32])
            };
            let out = PyDict::new(py);
            out.set_item("best_move_uci", py.None())?;
            out.set_item("root_q_stm", q_stm)?;
            out.set_item("root_wdl_stm", (wdl_stm[0], wdl_stm[1], wdl_stm[2]))?;
            out.set_item("pv_uci", PyList::empty(py))?;
            out.set_item("top_moves", PyList::empty(py))?;
            out.set_item("simulations", 0usize)?;
            out.set_item("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0)?;
            out.set_item("nps", 0.0f64)?;
            out.set_item("cache_hits", 0u64)?;
            out.set_item("gpu_batches", 0u64)?;
            return Ok(out.into());
        }

        let root_rep = base_history.get(&root_key).copied().unwrap_or(1).saturating_sub(1);
        let root_eval = self.eval_positions_batched(py, &eval_fn, &[(root_pos.clone(), root_rep)])?.pop().unwrap();

        let mut nodes: Vec<Node> = Vec::with_capacity((simulations * 24).min(1_000_000));
        nodes.push(Node::new(None, 1.0));
        Self::expand_node(&mut nodes, 0, &root_eval);
        Self::backup(&mut nodes, &[0], root_eval.value_stm as f64);

        let bsz_cfg = batch_size.max(1);
        let mut done_sims = 1usize;

        while done_sims < simulations {
            let cur_batch = (simulations - done_sims).min(bsz_cfg);
            let mut pending_paths: Vec<Vec<usize>> = Vec::with_capacity(cur_batch);
            let mut pending_items: Vec<(Chess, u8)> = Vec::with_capacity(cur_batch);
            let mut terminal_items: Vec<(Vec<usize>, f64)> = Vec::new();

            for _ in 0..cur_batch {
                let mut pos = root_pos.clone();
                let mut node_idx = 0usize;
                let mut path: Vec<usize> = Vec::with_capacity(24);
                path.push(0);
                let mut depth = 0usize;
                let mut local_counts = base_history.clone();
                let mut term_val_stm: Option<f64> = None;

                while nodes[node_idx].expanded && nodes[node_idx].children_len > 0 {
                    let child_idx = Self::select_child(&nodes, node_idx, cpuct, fpu_reduction);
                    let mv = nodes[child_idx].mv.clone().unwrap();
                    pos.play_unchecked(&mv);
                    depth += 1;
                    path.push(child_idx);
                    let k = zobrist_key(&pos);
                    let cnt = local_counts.entry(k).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    node_idx = child_idx;

                    if nodes[node_idx].is_terminal() {
                        term_val_stm = Some(-(nodes[node_idx].terminal_value_parent as f64));
                        break;
                    }
                    if !nodes[node_idx].expanded {
                        if let Some(tv) = Self::check_terminal(&pos, &local_counts, depth) {
                            nodes[node_idx].terminal_value_parent = (-tv) as f32;
                            nodes[node_idx].expanded = true;
                            term_val_stm = Some(tv);
                        }
                        break;
                    }
                }

                Self::apply_vl(&mut nodes, &path, virtual_loss);
                if let Some(tv) = term_val_stm {
                    terminal_items.push((path, tv));
                } else {
                    let k = zobrist_key(&pos);
                    let leaf_rep = local_counts.get(&k).copied().unwrap_or(1).saturating_sub(1);
                    pending_paths.push(path);
                    pending_items.push((pos, leaf_rep));
                }
            }

            if !pending_items.is_empty() {
                let evals = self.eval_positions_batched(py, &eval_fn, &pending_items)?;
                for (path, ev) in pending_paths.into_iter().zip(evals.into_iter()) {
                    Self::revert_vl(&mut nodes, &path, virtual_loss);
                    let leaf_idx = *path.last().unwrap();
                    if !nodes[leaf_idx].expanded {
                        Self::expand_node(&mut nodes, leaf_idx, &ev);
                    }
                    Self::backup(&mut nodes, &path, ev.value_stm as f64);
                    done_sims += 1;
                }
            }

            for (path, tv) in terminal_items {
                Self::revert_vl(&mut nodes, &path, virtual_loss);
                Self::backup(&mut nodes, &path, tv);
                done_sims += 1;
            }
        }

        // Choose move (forced mate-in-1 override matches mcts.py)
        let r_start = nodes[0].children_start as usize;
        let r_end = r_start + nodes[0].children_len as usize;
        let mut has_forced_mate = false;
        let mut forced_win_idx = None;
        for ci in r_start..r_end {
            if nodes[ci].is_terminal() && (nodes[ci].terminal_value_parent - 1.0).abs() < 1e-6 {
                has_forced_mate = true;
                forced_win_idx = Some(ci);
                break;
            }
        }

        let chosen_idx = if r_start == r_end {
            None
        } else if temperature <= 1e-6 {
            if let Some(fi) = forced_win_idx {
                Some(fi)
            } else {
                let mut best = r_start;
                for ci in (r_start + 1)..r_end {
                    let a = &nodes[ci];
                    let b = &nodes[best];
                    let ord = a
                        .visits
                        .cmp(&b.visits)
                        .then_with(|| a.prior.partial_cmp(&b.prior).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| a.q().partial_cmp(&b.q()).unwrap_or(std::cmp::Ordering::Equal));
                    if ord == std::cmp::Ordering::Greater {
                        best = ci;
                    }
                }
                Some(best)
            }
        } else {
            let mut sum_v = 0.0f64;
            let mut weights: Vec<f64> = Vec::with_capacity(r_end - r_start);
            for ci in r_start..r_end {
                let w = (nodes[ci].visits as f64).max(1e-12).powf(1.0 / temperature);
                weights.push(w);
                sum_v += w;
            }
            let seed = t0.elapsed().as_nanos() as u64 ^ root_key ^ (done_sims as u64);
            let mut rng = XorShift64(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed });
            let r = rng.next_f64() * sum_v;
            let mut acc = 0.0;
            let mut pick = r_start;
            for (offset, w) in weights.iter().enumerate() {
                acc += *w;
                if acc >= r {
                    pick = r_start + offset;
                    break;
                }
            }
            Some(pick)
        };

        let best_move_uci = chosen_idx
            .and_then(|ci| nodes[ci].mv.as_ref())
            .map(|m| m.to_uci(CastlingMode::Standard).to_string());

        // Build sorted top_k moves
        let mut child_indices: Vec<usize> = (r_start..r_end).collect();
        child_indices.sort_by(|&i, &j| {
            let a = &nodes[i];
            let b = &nodes[j];
            b.visits
                .cmp(&a.visits)
                .then_with(|| b.q().partial_cmp(&a.q()).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.prior.partial_cmp(&a.prior).unwrap_or(std::cmp::Ordering::Equal))
        });

        let top_list = PyList::empty(py);
        let total_child_visits: u32 = child_indices.iter().map(|&ci| nodes[ci].visits).sum::<u32>().max(1);
        for &ci in child_indices.iter().take(top_k) {
            let ch = &nodes[ci];
            let d = PyDict::new(py);
            let uci = ch.mv.as_ref().unwrap().to_uci(CastlingMode::Standard).to_string();
            let q_stm = if ch.visits > 0 { ch.q() } else { -nodes[0].q() };
            let wdl_stm = if ch.visits > 0 && ch.expanded && !ch.is_terminal() {
                [ch.wdl_stm[2], ch.wdl_stm[1], ch.wdl_stm[0]] // invert child STM -> root STM
            } else {
                let win_p = (0.5 * (q_stm + 1.0)).clamp(0.0, 1.0);
                let draw_p = (0.45 * (1.0 - q_stm.abs())).max(0.0);
                let w = (win_p - 0.5 * draw_p).max(0.0);
                let l = ((1.0 - win_p) - 0.5 * draw_p).max(0.0);
                let s = (w + draw_p + l).max(1e-6);
                [(w / s) as f32, (draw_p / s) as f32, (l / s) as f32]
            };
            d.set_item("uci", uci)?;
            d.set_item("visits", ch.visits)?;
            d.set_item("visit_share", (ch.visits as f64) / (total_child_visits as f64))?;
            d.set_item("prior", ch.prior)?;
            d.set_item("q_stm", q_stm)?;
            d.set_item("wdl_stm", (wdl_stm[0], wdl_stm[1], wdl_stm[2]))?;
            d.set_item(
                "terminal_win",
                ch.is_terminal() && (ch.terminal_value_parent - 1.0).abs() < 1e-6,
            )?;
            top_list.append(d)?;
        }

        // Extract PV up to 8 plies
        let pv_list = PyList::empty(py);
        let mut cur = 0usize;
        for _ in 0..8 {
            let cs = nodes[cur].children_start as usize;
            let ce = cs + nodes[cur].children_len as usize;
            if cs == ce {
                break;
            }
            let mut best_pv: Option<usize> = None;
            for ci in cs..ce {
                if nodes[ci].visits == 0 {
                    continue;
                }
                if nodes[ci].is_terminal() && (nodes[ci].terminal_value_parent - 1.0).abs() < 1e-6 {
                    best_pv = Some(ci);
                    break;
                }
                best_pv = Some(match best_pv {
                    None => ci,
                    Some(prev) => {
                        let a = &nodes[ci];
                        let b = &nodes[prev];
                        let ord = a
                            .visits
                            .cmp(&b.visits)
                            .then_with(|| a.q().partial_cmp(&b.q()).unwrap_or(std::cmp::Ordering::Equal));
                        if ord == std::cmp::Ordering::Greater { ci } else { prev }
                    }
                });
            }
            let Some(next_idx) = best_pv else { break; };
            let uci = nodes[next_idx]
                .mv
                .as_ref()
                .unwrap()
                .to_uci(CastlingMode::Standard)
                .to_string();
            pv_list.append(uci)?;
            cur = next_idx;
        }

        let root_q_stm = if has_forced_mate {
            1.0
        } else {
            -nodes[0].q()
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let nps = (done_sims as f64) * 1000.0 / elapsed_ms.max(0.1);

        let out = PyDict::new(py);
        out.set_item("best_move_uci", best_move_uci)?;
        out.set_item("root_q_stm", root_q_stm)?;
        out.set_item(
            "root_wdl_stm",
            (root_eval.wdl_stm[0], root_eval.wdl_stm[1], root_eval.wdl_stm[2]),
        )?;
        out.set_item("pv_uci", pv_list)?;
        out.set_item("top_moves", top_list)?;
        out.set_item("simulations", done_sims)?;
        out.set_item("elapsed_ms", elapsed_ms)?;
        out.set_item("nps", nps)?;
        out.set_item("cache_hits", self.total_hits - hits_before)?;
        out.set_item("gpu_batches", self.total_gpu_batches - batches_before)?;
        Ok(out.into())
    }
}
