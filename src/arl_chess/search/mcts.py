"""Batched GPU Monte Carlo Tree Search (PUCT + FPU + Virtual Loss + repetition check)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import chess
import numpy as np

from .evaluator import EvalResult, NeuralEvaluator


@dataclass
class MCTSConfig:
    simulations: int = 200
    batch_size: int = 24
    cpuct: float = 1.75
    fpu_reduction: float = 0.25
    virtual_loss: float = 1.0
    temperature: float = 0.0
    root_dirichlet_alpha: float = 0.3
    root_noise_weight: float = 0.0


@dataclass
class SearchResult:
    best_move: chess.Move | None
    best_move_san: str | None
    root_q_stm: float
    wdl_white: dict[str, int]
    cp_white: int
    pv_uci: list[str]
    pv_san: list[str]
    top_moves: list[dict[str, Any]]
    simulations: int
    elapsed_ms: float
    nps: float
    cache_hits: int
    gpu_batches: int


class MCTSNode:
    """Tree node storing statistics from its PARENT's perspective.

    When the parent chooses child ``c``, the parent wants to MAXIMIZE ``c.q``.
    ``c.wdl_stm`` stores the raw neural WDL from the perspective of the player
    to move AT node ``c`` (i.e., opponent of parent).
    """

    __slots__ = (
        "parent",
        "move",
        "prior",
        "visits",
        "value_sum",
        "virtual_loss",
        "children",
        "expanded",
        "terminal_value_parent",
        "wdl_stm",
    )

    def __init__(
        self,
        parent: MCTSNode | None,
        move: chess.Move | None,
        prior: float,
    ) -> None:
        self.parent = parent
        self.move = move
        self.prior = float(prior)
        self.visits = 0
        self.value_sum = 0.0
        self.virtual_loss = 0.0
        self.children: list[MCTSNode] = []
        self.expanded = False
        # Value in [-1, 1] from PARENT perspective if this node is terminal
        self.terminal_value_parent: float | None = None
        self.wdl_stm: tuple[float, float, float] = (0.0, 1.0, 0.0)

    def q(self) -> float:
        denom = self.visits + self.virtual_loss
        if denom <= 0.0:
            return 0.0
        return (self.value_sum - self.virtual_loss) / denom


def _wdl_to_permille(wdl: tuple[float, float, float]) -> tuple[int, int, int]:
    scaled = [max(0.0, float(x)) * 1000.0 for x in wdl]
    ints = [int(v) for v in scaled]
    rem = 1000 - sum(ints)
    order = sorted(range(3), key=lambda i: scaled[i] - ints[i], reverse=True)
    for i in order[: max(0, rem)]:
        ints[i] += 1
    return ints[0], ints[1], ints[2]


def _value_to_approx_wdl(q: float) -> tuple[float, float, float]:
    """Convert scalar Q in [-1, 1] into a smooth WDL probability tuple."""
    q = max(-1.0, min(1.0, float(q)))
    win_prob = 0.5 * (q + 1.0)
    # Mild draw peak near equality
    draw_prob = max(0.0, 0.45 * (1.0 - abs(q)))
    w = max(0.0, win_prob - 0.5 * draw_prob)
    l = max(0.0, (1.0 - win_prob) - 0.5 * draw_prob)
    s = w + draw_prob + l
    return (w / s, draw_prob / s, l / s)


def _invert_wdl(wdl: tuple[float, float, float]) -> tuple[float, float, float]:
    return (wdl[2], wdl[1], wdl[0])


def _cp_from_q(q_white: float) -> int:
    """Map expected White score advantage Q in [-1, 1] to approximate centipawns."""
    q = max(-0.995, min(0.995, float(q_white)))
    return int(round(290.0 * math.tan(1.5637 * q / 1.0))) if abs(q) < 0.99 else (32000 if q > 0 else -32000)


def _build_history_counts(board: chess.Board, history_counts: dict[Any, int] | None) -> dict[Any, int]:
    if history_counts is not None:
        return dict(history_counts)
    counts: dict[Any, int] = {}
    tmp = board.copy(stack=True)
    counts[tmp._transposition_key()] = 1
    popped = 0
    while tmp.move_stack:
        tmp.pop()
        popped += 1
        key = tmp._transposition_key()
        counts[key] = counts.get(key, 0) + 1
        if popped > 120:
            break
    return counts


class BatchedMCTS:
    """PUCT Batched GPU MCTS supporting variable simulation budgets and 0-search."""

    def __init__(self, evaluator: NeuralEvaluator, cfg: MCTSConfig | None = None) -> None:
        self.evaluator = evaluator
        self.cfg = cfg or MCTSConfig()

    def _select_child(self, node: MCTSNode, cpuct: float, fpu_reduction: float) -> MCTSNode:
        # Parent's own mean Q from parent's perspective (for FPU on unvisited children)
        parent_visits = node.visits + node.virtual_loss
        if parent_visits > 0:
            # node.value_sum is from GRANDPARENT POV, so invert for current mover (parent of children)
            parent_q_mover = -node.q()
        else:
            parent_q_mover = 0.0
        fpu_value = parent_q_mover - fpu_reduction

        sqrt_total = math.sqrt(max(1.0, float(sum(c.visits + c.virtual_loss for c in node.children))))
        best_score = -1e18
        best_child = node.children[0]

        for child in node.children:
            n_eff = child.visits + child.virtual_loss
            q_val = child.q() if n_eff > 0.0 else fpu_value
            u_val = cpuct * child.prior * sqrt_total / (1.0 + n_eff)
            score = q_val + u_val
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def _apply_virtual_loss(self, path: list[MCTSNode], vl: float) -> None:
        for node in path[1:]:
            node.virtual_loss += vl

    def _revert_virtual_loss(self, path: list[MCTSNode], vl: float) -> None:
        for node in path[1:]:
            node.virtual_loss -= vl

    def _backup(self, path: list[MCTSNode], leaf_value_stm: float) -> None:
        """Backup ``leaf_value_stm`` (from POV of player to move at leaf) up the path."""
        # At node ``leaf``, ``value_sum`` is from ``leaf.parent`` POV = -leaf_value_stm
        val = -leaf_value_stm
        for node in reversed(path):
            node.visits += 1
            node.value_sum += val
            val = -val

    def _expand_node(
        self,
        node: MCTSNode,
        eval_res: EvalResult,
        is_root: bool = False,
    ) -> None:
        if node.expanded:
            return
        priors = eval_res.priors
        if not priors:
            node.expanded = True
            return

        moves = list(priors.keys())
        probs = np.array([priors[m] for m in moves], dtype=np.float64)
        p_sum = probs.sum()
        if p_sum > 0:
            probs /= p_sum
        else:
            probs[:] = 1.0 / len(moves)

        if is_root and self.cfg.root_noise_weight > 0.0 and len(moves) > 1:
            noise = np.random.dirichlet([self.cfg.root_dirichlet_alpha] * len(moves))
            w = self.cfg.root_noise_weight
            probs = (1.0 - w) * probs + w * noise

        node.children = [MCTSNode(node, mv, float(p)) for mv, p in zip(moves, probs)]
        node.wdl_stm = eval_res.wdl
        node.expanded = True

    def _check_terminal(
        self,
        board: chess.Board,
        path_counts: dict[Any, int],
        depth: int,
    ) -> float | None:
        """Return terminal value from LEAF STM POV if terminal, else None."""
        if board.is_checkmate():
            return -1.0  # Side to move is checkmated -> loses
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0
        if board.halfmove_clock >= 100:
            return 0.0
        if depth > 0:
            key = board._transposition_key()
            if path_counts.get(key, 0) >= 2:
                return 0.0  # Repetition draw inside search tree
        return None

    def _extract_pv(self, root: MCTSNode, board: chess.Board, max_len: int = 8) -> tuple[list[str], list[str]]:
        pv_uci: list[str] = []
        pv_san: list[str] = []
        tmp = board.copy(stack=False)
        node = root
        for _ in range(max_len):
            if not node.children:
                break
            visited = [c for c in node.children if c.visits > 0]
            if not visited:
                break
            forced_win = [c for c in visited if c.terminal_value_parent == 1.0]
            best = forced_win[0] if forced_win else max(visited, key=lambda c: (c.visits, c.q()))
            if best.move is None or best.move not in tmp.legal_moves:
                break
            pv_uci.append(best.move.uci())
            pv_san.append(tmp.san(best.move))
            tmp.push(best.move)
            node = best
        return pv_uci, pv_san

    def _choose_move(self, root: MCTSNode, temperature: float) -> chess.Move | None:
        if not root.children:
            return None
        if temperature <= 1e-6:
            forced_win = [c for c in root.children if c.terminal_value_parent == 1.0]
            if forced_win:
                return forced_win[0].move
            best = max(root.children, key=lambda c: (c.visits, c.prior, c.q()))
            return best.move

        visits = np.array([c.visits for c in root.children], dtype=np.float64)
        if visits.sum() <= 0:
            best = max(root.children, key=lambda c: c.prior)
            return best.move
        scaled = np.power(np.maximum(visits, 1e-12), 1.0 / temperature)
        probs = scaled / scaled.sum()
        idx = int(np.random.choice(len(root.children), p=probs))
        return root.children[idx].move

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
        batch_size = max(1, int(self.cfg.batch_size))
        cpuct = float(self.cfg.cpuct)
        fpu_red = float(self.cfg.fpu_reduction)
        vl = float(self.cfg.virtual_loss)

        t0 = time.perf_counter()
        hits_before = self.evaluator.cache_hits
        batches_before = self.evaluator.gpu_batches

        # Terminal root guard
        if board.is_game_over():
            if board.is_checkmate():
                wdl_stm = (0.0, 0.0, 1.0)
                q_stm = -1.0
            else:
                wdl_stm = (0.0, 1.0, 0.0)
                q_stm = 0.0
            wdl_w = wdl_stm if board.turn == chess.WHITE else _invert_wdl(wdl_stm)
            wp, dp, lp = _wdl_to_permille(wdl_w)
            return SearchResult(
                best_move=None,
                best_move_san=None,
                root_q_stm=q_stm,
                wdl_white={"win": wp, "draw": dp, "loss": lp},
                cp_white=_cp_from_q(wdl_w[0] - wdl_w[2]),
                pv_uci=[],
                pv_san=[],
                top_moves=[],
                simulations=0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                nps=0.0,
                cache_hits=0,
                gpu_batches=0,
            )

        base_history = _build_history_counts(board, history_counts)
        root_rep = max(0, base_history.get(board._transposition_key(), 1) - 1)
        root_eval = self.evaluator.evaluate_batch([(board, root_rep)])[0]

        root = MCTSNode(parent=None, move=None, prior=1.0)
        self._expand_node(root, root_eval, is_root=True)
        # Seed root visit with its own neural evaluation
        self._backup([root], root_eval.value)

        # 0-search / 1-sim fast path (pure policy + value intuition)
        if sims <= 1:
            sorted_children = sorted(root.children, key=lambda c: c.prior, reverse=True)
            if temp <= 1e-6:
                chosen = sorted_children[0].move
            else:
                probs = np.array([c.prior for c in sorted_children], dtype=np.float64)
                logits = np.log(np.clip(probs, 1e-12, 1.0)) / temp
                logits -= logits.max()
                p_s = np.exp(logits)
                p_s /= p_s.sum()
                chosen = sorted_children[int(np.random.choice(len(sorted_children), p=p_s))].move

            # Batch-evaluate top_k child positions so UI gets per-move WDL even in 0-search
            head_children = sorted_children[:top_k]
            child_items: list[tuple[chess.Board, int]] = []
            for ch in head_children:
                assert ch.move is not None
                b_copy = board.copy(stack=False)
                b_copy.push(ch.move)
                rep_c = base_history.get(b_copy._transposition_key(), 0)
                child_items.append((b_copy, rep_c))
            child_evals = self.evaluator.evaluate_batch(child_items)

            top_moves: list[dict[str, Any]] = []
            for ch, (b_c, _), cev in zip(head_children, child_items, child_evals):
                assert ch.move is not None
                if b_c.is_checkmate():
                    cwdl_stm = (1.0, 0.0, 0.0)
                elif b_c.is_stalemate() or b_c.is_insufficient_material():
                    cwdl_stm = (0.0, 1.0, 0.0)
                else:
                    cwdl_stm = _invert_wdl(cev.wdl)
                cwdl_w = cwdl_stm if board.turn == chess.WHITE else _invert_wdl(cwdl_stm)
                cwp, cdp, clp = _wdl_to_permille(cwdl_w)
                top_moves.append(
                    {
                        "uci": ch.move.uci(),
                        "san": board.san(ch.move),
                        "from": chess.square_name(ch.move.from_square),
                        "to": chess.square_name(ch.move.to_square),
                        "promotion": chess.piece_symbol(ch.move.promotion) if ch.move.promotion else None,
                        "visits": 1 if ch.move == chosen else 0,
                        "visit_share": round(ch.prior, 4),
                        "prior": round(ch.prior, 4),
                        "prob": round(ch.prior, 4),
                        "q_white": round(cwdl_w[0] - cwdl_w[2], 4),
                        "wdl_white": {"win": cwp, "draw": cdp, "loss": clp},
                        "cp_white": _cp_from_q(cwdl_w[0] - cwdl_w[2]),
                    }
                )

            wdl_w = root_eval.wdl if board.turn == chess.WHITE else _invert_wdl(root_eval.wdl)
            wp, dp, lp = _wdl_to_permille(wdl_w)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            chosen_san = board.san(chosen) if chosen else None
            return SearchResult(
                best_move=chosen,
                best_move_san=chosen_san,
                root_q_stm=root_eval.value,
                wdl_white={"win": wp, "draw": dp, "loss": lp},
                cp_white=_cp_from_q(wdl_w[0] - wdl_w[2]),
                pv_uci=[chosen.uci()] if chosen else [],
                pv_san=[chosen_san] if chosen_san else [],
                top_moves=top_moves,
                simulations=1,
                elapsed_ms=round(elapsed_ms, 1),
                nps=round(1000.0 / max(elapsed_ms, 0.1), 1),
                cache_hits=self.evaluator.cache_hits - hits_before,
                gpu_batches=self.evaluator.gpu_batches - batches_before,
            )

        # Main batched MCTS loop
        done_sims = 1
        while done_sims < sims:
            cur_batch = min(batch_size, sims - done_sims)
            pending_paths: list[list[MCTSNode]] = []
            pending_boards: list[tuple[chess.Board, int]] = []
            terminal_items: list[tuple[list[MCTSNode], float]] = []

            for _ in range(cur_batch):
                node = root
                path = [root]
                pushed = 0
                local_counts = dict(base_history)
                term_val_stm: float | None = None

                while node.expanded and node.children:
                    child = self._select_child(node, cpuct=cpuct, fpu_reduction=fpu_red)
                    assert child.move is not None
                    board.push(child.move)
                    pushed += 1
                    path.append(child)
                    key = board._transposition_key()
                    local_counts[key] = local_counts.get(key, 0) + 1
                    node = child

                    if node.terminal_value_parent is not None:
                        # Convert stored parent POV terminal value -> leaf STM POV
                        term_val_stm = -node.terminal_value_parent
                        break

                    if not node.expanded:
                        term_val_stm = self._check_terminal(board, local_counts, pushed)
                        if term_val_stm is not None:
                            node.terminal_value_parent = -term_val_stm
                            node.expanded = True
                        break

                if term_val_stm is not None:
                    self._apply_virtual_loss(path, vl)
                    terminal_items.append((path, term_val_stm))
                else:
                    self._apply_virtual_loss(path, vl)
                    leaf_rep = max(0, local_counts.get(board._transposition_key(), 1) - 1)
                    pending_paths.append(path)
                    pending_boards.append((board.copy(stack=False), leaf_rep))

                for _p in range(pushed):
                    board.pop()

            # Evaluate non-terminal leaves in one GPU batch
            if pending_boards:
                evals = self.evaluator.evaluate_batch(pending_boards)
                for path, ev in zip(pending_paths, evals):
                    self._revert_virtual_loss(path, vl)
                    leaf = path[-1]
                    if not leaf.expanded:
                        self._expand_node(leaf, ev, is_root=False)
                    self._backup(path, ev.value)
                    done_sims += 1

            for path, tval in terminal_items:
                self._revert_virtual_loss(path, vl)
                self._backup(path, tval)
                done_sims += 1

        chosen = self._choose_move(root, temperature=temp)
        chosen_san = board.san(chosen) if chosen else None

        total_child_visits = max(1, sum(c.visits for c in root.children))
        sorted_children = sorted(
            root.children, key=lambda c: (c.visits, c.q(), c.prior), reverse=True
        )
        top_moves = []
        for ch in sorted_children[:top_k]:
            assert ch.move is not None
            if ch.visits > 0:
                q_stm = ch.q()
                wdl_stm_c = (
                    _invert_wdl(ch.wdl_stm)
                    if ch.expanded and ch.terminal_value_parent is None
                    else _value_to_approx_wdl(q_stm)
                )
            else:
                q_stm = -root.q()
                wdl_stm_c = _value_to_approx_wdl(q_stm)
            wdl_w_c = wdl_stm_c if board.turn == chess.WHITE else _invert_wdl(wdl_stm_c)
            cwp, cdp, clp = _wdl_to_permille(wdl_w_c)
            v_share = ch.visits / total_child_visits
            top_moves.append(
                {
                    "uci": ch.move.uci(),
                    "san": board.san(ch.move),
                    "from": chess.square_name(ch.move.from_square),
                    "to": chess.square_name(ch.move.to_square),
                    "promotion": chess.piece_symbol(ch.move.promotion) if ch.move.promotion else None,
                    "visits": int(ch.visits),
                    "visit_share": round(v_share, 4),
                    "prior": round(ch.prior, 4),
                    "prob": round(v_share, 4),
                    "q_white": round(q_stm if board.turn == chess.WHITE else -q_stm, 4),
                    "wdl_white": {"win": cwp, "draw": cdp, "loss": clp},
                    "cp_white": _cp_from_q(q_stm if board.turn == chess.WHITE else -q_stm),
                }
            )

        # Root Q from root STM perspective: if a direct winning mate was found, report +1.0
        has_forced_mate = any(c.terminal_value_parent == 1.0 for c in root.children)
        if has_forced_mate:
            root_q_stm = 1.0
            root_wdl_stm = (1.0, 0.0, 0.0)
        else:
            root_q_stm = -root.q()
            root_wdl_stm = _value_to_approx_wdl(root_q_stm)
            # Blend lightly with root neural WDL for better draw calibration early in search
            if done_sims < 50:
                root_wdl_stm = tuple(0.5 * a + 0.5 * b for a, b in zip(root_wdl_stm, root_eval.wdl))  # type: ignore[assignment]
        wdl_w = root_wdl_stm if board.turn == chess.WHITE else _invert_wdl(root_wdl_stm)
        wp, dp, lp = _wdl_to_permille(wdl_w)
        q_white = root_q_stm if board.turn == chess.WHITE else -root_q_stm
        pv_uci, pv_san = self._extract_pv(root, board, max_len=8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        nps = done_sims * 1000.0 / max(elapsed_ms, 0.1)

        return SearchResult(
            best_move=chosen,
            best_move_san=chosen_san,
            root_q_stm=round(root_q_stm, 4),
            wdl_white={"win": wp, "draw": dp, "loss": lp},
            cp_white=_cp_from_q(q_white),
            pv_uci=pv_uci,
            pv_san=pv_san,
            top_moves=top_moves,
            simulations=done_sims,
            elapsed_ms=round(elapsed_ms, 1),
            nps=round(nps, 1),
            cache_hits=self.evaluator.cache_hits - hits_before,
            gpu_batches=self.evaluator.gpu_batches - batches_before,
        )
