"""Native Lichess Bot runner for Arl-1 (PayTrizz Research) powered by Rust Batched MCTS.

Connects directly to Lichess Bot Streaming API using ``httpx`` and keeps the GPU model
loaded in memory across games for minimal latency.

Quick start:
    1. Create a fresh Lichess account (0 games played).
    2. Generate an OAuth token with `bot:play` at https://lichess.org/account/oauth/token/create
    3. Save token into `.lichess_token` (gitignored) or set `$env:LICHESS_BOT_TOKEN`.
    4. Upgrade once:
       python scripts/lichess_bot.py --upgrade-to-bot
    5. Start the bot with native Rust MCTS:
       python scripts/lichess_bot.py --backend rust --max-sims 4500
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess
import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arl_chess.search.evaluator import NeuralEvaluator  # noqa: E402
from arl_chess.search.mcts import BatchedMCTS, MCTSConfig  # noqa: E402
from arl_chess.search.rust_mcts import RUST_MCTS_AVAILABLE, RustBatchedMCTS  # noqa: E402
from arl_chess.uci.engine import compute_time_managed_sims  # noqa: E402

LICHESS_API = "https://lichess.org"
TOKEN_FILE = ROOT / ".lichess_token"


def _default_checkpoint() -> str:
    for candidate in (
        ROOT / "checkpoints" / "arl_stage4_pro" / "best.pt",
        ROOT / "hf_release" / "arl-1" / "arl-1-pro.safetensors",
        ROOT / "checkpoints" / "arl_stage3_base" / "best.pt",
        ROOT / "checkpoints" / "arl_stage1_mini" / "best.pt",
    ):
        if candidate.exists():
            return str(candidate)
    return "checkpoints/arl_stage4_pro/best.pt"


def resolve_token(cli_token: str | None) -> str:
    if cli_token and cli_token.strip():
        return cli_token.strip()
    env_tok = os.environ.get("LICHESS_BOT_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if TOKEN_FILE.exists():
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise SystemExit(
        "Missing Lichess API token! Provide --token, set LICHESS_BOT_TOKEN, "
        f"or save your lip_... token to {TOKEN_FILE}"
    )


def should_accept_challenge(
    challenge: dict[str, Any],
    *,
    allowed_speeds: set[str],
    accept_bots: bool = True,
    accept_rated: bool = True,
    active_games: int = 0,
    max_games: int = 1,
    bot_id: str | None = None,
) -> tuple[bool, str | None]:
    """Return (accept, decline_reason) for an incoming Lichess challenge payload."""
    challenger = challenge.get("challenger") or {}
    challenger_id = str(challenger.get("id") or "").lower()
    if bot_id and challenger_id == bot_id.lower():
        return False, "generic"

    if active_games >= max_games:
        return False, "later"

    variant_key = str((challenge.get("variant") or {}).get("key") or "").lower()
    if variant_key != "standard":
        return False, "variant"

    speed = str(challenge.get("speed") or "").lower()
    if speed not in allowed_speeds:
        return False, "timeControl"

    is_rated = bool(challenge.get("rated", False))
    if is_rated and not accept_rated:
        return False, "casual"

    challenger_title = str(challenger.get("title") or "").upper()
    if challenger_title == "BOT" and not accept_bots:
        return False, "noBot"

    return True, None


def select_matchmaking_candidates(
    bots: list[dict[str, Any]],
    *,
    speed: str,
    min_elo: int,
    max_elo: int,
    bot_id: str,
    cooldown_ids: set[str],
) -> list[tuple[str, int]]:
    """Filter online Lichess BOTs into shuffled (username, rating) candidates."""
    sp = speed.lower()
    me = bot_id.lower()
    cd = {c.lower() for c in cooldown_ids}
    established: list[tuple[str, int]] = []
    provisional: list[tuple[str, int]] = []
    for b in bots:
        bid = str(b.get("id") or b.get("username") or "").lower()
        uname = str(b.get("username") or b.get("id") or "")
        if not bid or not uname or bid == me or bid in cd:
            continue
        if b.get("disabled") or b.get("tosViolation"):
            continue
        perf = (b.get("perfs") or {}).get(sp) or {}
        rating = perf.get("rating")
        if not isinstance(rating, int) or isinstance(rating, bool):
            continue
        if not (min_elo <= rating <= max_elo):
            continue
        if perf.get("prov"):
            provisional.append((uname, rating))
        else:
            established.append((uname, rating))
    random.shuffle(established)
    random.shuffle(provisional)
    return established + provisional


def _default_clock_for_speed(speed: str) -> tuple[int, int]:
    sp = speed.lower()
    if sp == "rapid":
        return 600, 0
    if sp == "bullet":
        return 60, 1
    return 180, 2


def rebuild_board(initial_fen: str, moves_str: str) -> chess.Board:
    """Rebuild chess.Board preserving move stack for repetition detection."""
    if not initial_fen or initial_fen == "startpos":
        board = chess.Board()
    else:
        board = chess.Board(initial_fen)
    if moves_str.strip():
        for uci in moves_str.strip().split():
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                raise ValueError(f"Illegal move in stream: {uci} on FEN {board.fen()}")
            board.push(mv)
    return board


class LichessBotRunner:
    def __init__(
        self,
        *,
        token: str,
        checkpoint_path: str | Path,
        backend: str = "rust",
        max_sims: int = 4500,
        min_sims: int = 64,
        batch_size: int = 32,
        cpuct: float = 1.75,
        temperature: float = 0.0,
        move_overhead_ms: int = 600,
        max_move_time_ms: int = 7000,
        allowed_speeds: set[str] | None = None,
        accept_bots: bool = True,
        accept_rated: bool = True,
        max_games: int = 1,
        device: str | None = None,
        auto_match: bool = False,
        target_min_elo: int = 1900,
        target_max_elo: int = 2700,
        match_speed: str = "blitz",
        match_interval: int = 6,
        match_limit: int = 0,
        match_clock_limit: int | None = None,
        match_clock_increment: int | None = None,
        match_rated: bool = False,
    ) -> None:
        self.token = token
        self.checkpoint_path = Path(checkpoint_path)
        self.backend = backend.lower()
        self.max_sims = int(max_sims)
        self.min_sims = int(min_sims)
        self.batch_size = int(batch_size)
        self.cpuct = float(cpuct)
        self.temperature = float(temperature)
        self.move_overhead_ms = int(move_overhead_ms)
        self.max_move_time_ms = int(max_move_time_ms)
        self.allowed_speeds = allowed_speeds or {"bullet", "blitz", "rapid", "classical"}
        self.accept_bots = bool(accept_bots)
        self.accept_rated = bool(accept_rated)
        self.max_games = max(1, int(max_games))
        self.device = device
        self.auto_match = bool(auto_match)
        self.target_min_elo = int(target_min_elo)
        self.target_max_elo = int(target_max_elo)
        self.match_speed = match_speed.lower()
        self.match_interval = max(3, int(match_interval))
        self.match_limit = max(0, int(match_limit))
        def_lim, def_inc = _default_clock_for_speed(self.match_speed)
        self.match_clock_limit = def_lim if match_clock_limit is None else int(match_clock_limit)
        self.match_clock_increment = def_inc if match_clock_increment is None else int(match_clock_increment)
        self.match_rated = bool(match_rated)

        self._headers = {"Authorization": f"Bearer {self.token}"}
        self._client = httpx.Client(base_url=LICHESS_API, headers=self._headers, timeout=15.0)
        self._stop_event = threading.Event()
        self._engine_lock = threading.Lock()
        self._games_lock = threading.Lock()
        self._active_games: set[str] = set()
        self._pending_lock = threading.Lock()
        self._pending_challenge_id: str | None = None
        self._pending_challenge_done = threading.Event()
        self._no_bot_blacklist: set[str] = set()
        self._games_completed = 0

        self.bot_id = ""
        self.bot_username = ""
        self.evaluator: NeuralEvaluator | None = None
        self.mcts: Any = None
        self.active_backend = "python"
        self._sims_per_sec = 1100.0

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._client.close()
        except Exception:
            pass

    def get_account(self) -> dict[str, Any]:
        resp = self._client.get("/api/account")
        resp.raise_for_status()
        return resp.json()

    def upgrade_to_bot(self) -> dict[str, Any]:
        resp = self._client.post("/api/bot/account/upgrade")
        if resp.status_code >= 400:
            raise RuntimeError(f"Upgrade failed ({resp.status_code}): {resp.text}")
        return resp.json() if resp.content else {"ok": True}

    def send_challenge(
        self,
        username: str,
        *,
        clock_limit: int = 300,
        clock_increment: int = 3,
        rated: bool = False,
        color: str = "random",
    ) -> dict[str, Any]:
        data = {
            "rated": "true" if rated else "false",
            "clock.limit": str(int(clock_limit)),
            "clock.increment": str(int(clock_increment)),
            "color": color,
            "variant": "standard",
        }
        resp = self._client.post(f"/api/challenge/{username}", data=data)
        if resp.status_code == 429:
            raise RuntimeError("HTTP 429 Rate limited by Lichess")
        if resp.status_code >= 400:
            raise RuntimeError(f"Challenge failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def fetch_online_bots(self, limit: int | None = None) -> list[dict[str, Any]]:
        bots: list[dict[str, Any]] = []
        url = f"/api/bot/online?nb={int(limit)}" if (limit is not None and limit > 0) else "/api/bot/online"
        with self._client.stream("GET", url, timeout=25.0) as resp:
            if resp.status_code == 429:
                raise RuntimeError("HTTP 429 Rate limited by Lichess")
            if resp.status_code >= 400:
                raise RuntimeError(f"Online bots fetch failed ({resp.status_code})")
            for raw in resp.iter_lines():
                line = raw.strip()
                if not line:
                    continue
                try:
                    bots.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return bots

    def cancel_challenge(self, challenge_id: str) -> None:
        try:
            self._client.post(f"/api/challenge/{challenge_id}/cancel")
        except Exception:
            pass

    def _auto_match_loop(self) -> None:
        cooldown: dict[str, float] = {}
        cooldown_sec = 600.0
        print(
            f"[AutoMatch] Enabled! speed={self.match_speed} "
            f"clock={self.match_clock_limit}+{self.match_clock_increment} "
            f"mode={'rated' if self.match_rated else 'casual'} "
            f"elo=[{self.target_min_elo}, {self.target_max_elo}] "
            f"limit={self.match_limit or 'unlimited'}",
            flush=True,
        )
        while not self._stop_event.is_set():
            if self.match_limit > 0 and self._games_completed >= self.match_limit:
                print(f"[AutoMatch] Reached match limit ({self.match_limit} games). Pausing matchmaking.", flush=True)
                return

            with self._games_lock:
                busy = len(self._active_games) >= self.max_games
            if busy:
                self._stop_event.wait(1.0)
                continue

            now = time.monotonic()
            expired = [k for k, ts in cooldown.items() if now - ts >= cooldown_sec]
            for k in expired:
                cooldown.pop(k, None)

            try:
                bots = self.fetch_online_bots(None)
                candidates = select_matchmaking_candidates(
                    bots,
                    speed=self.match_speed,
                    min_elo=self.target_min_elo,
                    max_elo=self.target_max_elo,
                    bot_id=self.bot_id,
                    cooldown_ids=set(cooldown.keys()) | self._no_bot_blacklist,
                )
                if not candidates:
                    wait_s = max(30.0, float(self.match_interval))
                    print(
                        f"[AutoMatch] No fresh online bots in [{self.target_min_elo}, {self.target_max_elo}] "
                        f"({self.match_speed}, scanned={len(bots)}, blacklisted={len(self._no_bot_blacklist)}). "
                        f"Retrying in {int(wait_s)}s...",
                        flush=True,
                    )
                    self._stop_event.wait(wait_s)
                    continue

                target_name, target_rating = candidates[0]
                cooldown[target_name.lower()] = time.monotonic()
                print(
                    f"[AutoMatch] Challenging BOT {target_name} ({self.match_speed} {target_rating}) "
                    f"[{self.match_clock_limit}+{self.match_clock_increment} {'rated' if self.match_rated else 'casual'}] "
                    f"(pool={len(candidates)}/{len(bots)})...",
                    flush=True,
                )
                with self._pending_lock:
                    self._pending_challenge_done.clear()
                    self._pending_challenge_id = None
                try:
                    ch = self.send_challenge(
                        target_name,
                        clock_limit=self.match_clock_limit,
                        clock_increment=self.match_clock_increment,
                        rated=self.match_rated,
                    )
                except Exception as ch_exc:
                    ch_msg = str(ch_exc)
                    if "100 games" in ch_msg or "bot.vsBot.day" in ch_msg:
                        self._no_bot_blacklist.add(target_name.lower())
                        print(f"[AutoMatch] {target_name} hit daily bot-vs-bot limit (blacklisted for session).", flush=True)
                        continue
                    raise
                cid = str(ch.get("id") or "")
                with self._pending_lock:
                    self._pending_challenge_id = cid or None

                if cid:
                    done = self._pending_challenge_done.wait(12.0)
                    with self._pending_lock:
                        still_pending = self._pending_challenge_id == cid
                        if still_pending:
                            self._pending_challenge_id = None
                    if not done and still_pending and not self._stop_event.is_set():
                        print(f"[AutoMatch] {target_name} did not respond in 12s, cancelling {cid}.", flush=True)
                        self.cancel_challenge(cid)

            except Exception as exc:
                msg = str(exc)
                if "429" in msg:
                    print("[AutoMatch] Rate limited (HTTP 429). Backing off 60s...", flush=True)
                    self._stop_event.wait(60.0)
                    continue
                print(f"[AutoMatch] Error: {msg}", flush=True)

            if not self._stop_event.is_set():
                with self._games_lock:
                    in_game = len(self._active_games) >= self.max_games
                if not in_game:
                    self._stop_event.wait(float(self.match_interval))

    def load_engine(self) -> None:
        if self.mcts is not None:
            return
        print(f"[Arl-Bot] Loading checkpoint: {self.checkpoint_path}", flush=True)
        self.evaluator = NeuralEvaluator(self.checkpoint_path, device=self.device)
        self.evaluator.warmup(min(32, self.batch_size))
        cfg = MCTSConfig(
            simulations=self.max_sims,
            batch_size=self.batch_size,
            cpuct=self.cpuct,
            temperature=self.temperature,
        )
        if self.backend == "rust":
            if not RUST_MCTS_AVAILABLE:
                raise RuntimeError(
                    "Native Rust MCTS ('arl_mcts_rs') is not available. Build it with "
                    "`cd rust_mcts && maturin develop --release` or pass --backend auto."
                )
            self.mcts = RustBatchedMCTS(self.evaluator, cfg)
            self.active_backend = "rust (arl_mcts_rs)"
            self._sims_per_sec = 1100.0
        elif self.backend == "auto" and RUST_MCTS_AVAILABLE:
            self.mcts = RustBatchedMCTS(self.evaluator, cfg)
            self.active_backend = "rust (arl_mcts_rs)"
            self._sims_per_sec = 1100.0
        else:
            self.mcts = BatchedMCTS(self.evaluator, cfg)
            self.active_backend = "python"
            self._sims_per_sec = 550.0

        print(
            f"[Arl-Bot] Ready! Model={self.evaluator.model_name} | "
            f"Backend={self.active_backend} | Device={self.evaluator.device} | "
            f"max_sims={self.max_sims} | batch={self.batch_size}",
            flush=True,
        )

    def _post_chat(self, game_id: str, text: str) -> None:
        try:
            self._client.post(
                f"/api/bot/game/{game_id}/chat",
                data={"room": "player", "text": text},
            )
        except Exception as exc:
            print(f"[Game {game_id}] Chat error (ignored): {exc}", flush=True)

    def _make_move(self, game_id: str, move_uci: str) -> bool:
        for attempt in range(3):
            try:
                resp = self._client.post(f"/api/bot/game/{game_id}/move/{move_uci}")
                if resp.status_code == 200:
                    return True
                if resp.status_code == 400:
                    print(f"[Game {game_id}] Move {move_uci} rejected (400): {resp.text}", flush=True)
                    return False
                print(
                    f"[Game {game_id}] Move {move_uci} HTTP {resp.status_code} (attempt {attempt + 1}/3): {resp.text}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[Game {game_id}] Move {move_uci} error (attempt {attempt + 1}/3): {exc}",
                    flush=True,
                )
            time.sleep(0.25 * (attempt + 1))
        return False

    def _choose_and_play(self, game_id: str, initial_fen: str, state: dict[str, Any], our_color: chess.Color) -> None:
        status = str(state.get("status") or "started")
        if status != "started":
            return

        moves_str = str(state.get("moves") or "")
        try:
            board = rebuild_board(initial_fen, moves_str)
        except ValueError as exc:
            print(f"[Game {game_id}] Board sync error: {exc}", flush=True)
            return

        if board.is_game_over() or board.turn != our_color:
            return

        wtime = int(state.get("wtime", 60_000))
        btime = int(state.get("btime", 60_000))
        winc = int(state.get("winc", 0))
        binc = int(state.get("binc", 0))
        our_clock_s = (wtime if our_color == chess.WHITE else btime) / 1000.0

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return

        if len(legal_moves) == 1:
            mv = legal_moves[0]
            san = board.san(mv)
            print(
                f"[Game {game_id}] #{board.fullmove_number} Forced move {san} ({mv.uci()}) | clock={our_clock_s:.1f}s",
                flush=True,
            )
            self._make_move(game_id, mv.uci())
            return

        with self._engine_lock:
            sims = compute_time_managed_sims(
                board,
                wtime_ms=wtime,
                btime_ms=btime,
                winc_ms=winc,
                binc_ms=binc,
                sims_per_sec=self._sims_per_sec,
                min_sims=self.min_sims,
                max_sims=self.max_sims,
                move_overhead_ms=self.move_overhead_ms,
                max_move_time_ms=self.max_move_time_ms,
            )
            res = self.mcts.search(board, simulations=sims, temperature=self.temperature)
            if res.simulations >= 64 and res.elapsed_ms > 5.0:
                inst_sps = (float(res.simulations) / float(res.elapsed_ms)) * 1000.0
                if 50.0 <= inst_sps <= 50_000.0:
                    self._sims_per_sec = 0.75 * self._sims_per_sec + 0.25 * inst_sps

        if res.best_move is None:
            return

        uci = res.best_move.uci()
        san = res.best_move_san or uci
        cp_stm = res.cp_white if our_color == chess.WHITE else -res.cp_white
        wdl = res.wdl_white
        if our_color == chess.WHITE:
            w, d, l = wdl["win"], wdl["draw"], wdl["loss"]
        else:
            w, d, l = wdl["loss"], wdl["draw"], wdl["win"]
        print(
            f"[Game {game_id}] #{board.fullmove_number} {san} ({uci}) | "
            f"sims={res.simulations} | nps={int(res.nps)} | time={res.elapsed_ms:.0f}ms | "
            f"cp={cp_stm:+d} | WDL={w}/{d}/{l} | clock={our_clock_s:.1f}s",
            flush=True,
        )
        self._make_move(game_id, uci)

    def _play_game(self, game_id: str) -> None:
        initial_fen = "startpos"
        our_color: chess.Color | None = None
        model_label = self.evaluator.model_name if self.evaluator else "Arl-1 Pro"
        greeted = False
        print(f"[Game {game_id}] Starting game stream...", flush=True)

        try:
            stream_timeout = httpx.Timeout(connect=10.0, read=None, write=15.0, pool=15.0)
            with self._client.stream("GET", f"/api/bot/game/stream/{game_id}", timeout=stream_timeout) as resp:
                if resp.status_code >= 400:
                    print(f"[Game {game_id}] Stream failed ({resp.status_code})", flush=True)
                    return
                for raw_line in resp.iter_lines():
                    if self._stop_event.is_set():
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    etype = event.get("type")
                    if etype == "gameFull":
                        initial_fen = str(event.get("initialFen") or "startpos")
                        white_id = str((event.get("white") or {}).get("id") or "").lower()
                        black_id = str((event.get("black") or {}).get("id") or "").lower()
                        if white_id == self.bot_id:
                            our_color = chess.WHITE
                        elif black_id == self.bot_id:
                            our_color = chess.BLACK
                        else:
                            print(f"[Game {game_id}] Bot not found in game participants.", flush=True)
                            return

                        color_name = "White" if our_color == chess.WHITE else "Black"
                        print(f"[Game {game_id}] Playing as {color_name} (vs {'black' if our_color == chess.WHITE else 'white'}).", flush=True)
                        if not greeted:
                            self._post_chat(
                                game_id,
                                f"GLHF! I am {model_label} (25.78M Chessformer + Native Rust MCTS) by PayTrizz Research (paytrizz.com).",
                            )
                            greeted = True

                        state = event.get("state") or {}
                        self._choose_and_play(game_id, initial_fen, state, our_color)
                        if str(state.get("status") or "started") != "started":
                            break

                    elif etype == "gameState":
                        if our_color is None:
                            continue
                        status = str(event.get("status") or "started")
                        if status != "started":
                            winner = event.get("winner")
                            print(f"[Game {game_id}] Finished: status={status} winner={winner}", flush=True)
                            self._post_chat(
                                game_id,
                                f"GG! Thanks for playing against {model_label} (PayTrizz Research).",
                            )
                            break
                        self._choose_and_play(game_id, initial_fen, event, our_color)
        except Exception as exc:
            print(f"[Game {game_id}] Stream exception: {exc}", flush=True)
        finally:
            with self._games_lock:
                self._active_games.discard(game_id)
            with self._engine_lock:
                if self.evaluator is not None:
                    self.evaluator.clear_cache()
                if self.mcts is not None and hasattr(self.mcts, "clear_cache"):
                    self.mcts.clear_cache()
            print(f"[Game {game_id}] Closed.", flush=True)

    def _spawn_game(self, game_id: str) -> None:
        with self._games_lock:
            if game_id in self._active_games:
                return
            self._active_games.add(game_id)
        t = threading.Thread(target=self._play_game, args=(game_id,), daemon=True, name=f"lichess-{game_id}")
        t.start()

    def run_forever(self) -> None:
        acct = self.get_account()
        self.bot_username = str(acct.get("username") or "")
        self.bot_id = str(acct.get("id") or self.bot_username).lower()
        title = str(acct.get("title") or "").upper()
        print(f"[Arl-Bot] Authenticated as: {self.bot_username} (title={title or 'none'})", flush=True)
        if title != "BOT":
            raise SystemExit(
                f"Account '{self.bot_username}' is not a BOT account yet! "
                "Make sure it has 0 games played, then run:\n"
                "  python scripts/lichess_bot.py --upgrade-to-bot"
            )

        self.load_engine()
        print(
            f"[Arl-Bot] Listening for challenges at https://lichess.org/@/{self.bot_username} "
            f"(TV: https://lichess.org/@/{self.bot_username}/tv | "
            f"speeds={','.join(sorted(self.allowed_speeds))}, max_games={self.max_games})...",
            flush=True,
        )
        if self.auto_match:
            t_mm = threading.Thread(target=self._auto_match_loop, daemon=True, name="lichess-automatch")
            t_mm.start()

        backoff = 2.0
        stream_timeout = httpx.Timeout(connect=10.0, read=None, write=15.0, pool=15.0)
        while not self._stop_event.is_set():
            try:
                with self._client.stream("GET", "/api/stream/event", timeout=stream_timeout) as resp:
                    if resp.status_code == 401:
                        raise SystemExit("HTTP 401 Unauthorized: check your Lichess API token (needs bot:play scope).")
                    if resp.status_code >= 400:
                        raise RuntimeError(f"Event stream HTTP {resp.status_code}: {resp.text}")
                    backoff = 2.0
                    for raw_line in resp.iter_lines():
                        if self._stop_event.is_set():
                            break
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        etype = event.get("type")
                        if etype == "challenge":
                            ch = event.get("challenge") or {}
                            cid = str(ch.get("id") or "")
                            challenger_obj = ch.get("challenger") or {}
                            challenger_id = str(challenger_obj.get("id") or "").lower()
                            # Ignore echo of our own outbound challenge so we never decline it
                            if challenger_id and challenger_id == self.bot_id:
                                continue
                            challenger = str(challenger_obj.get("name") or "unknown")
                            with self._games_lock:
                                n_active = len(self._active_games)
                            accept, reason = should_accept_challenge(
                                ch,
                                allowed_speeds=self.allowed_speeds,
                                accept_bots=self.accept_bots,
                                accept_rated=self.accept_rated,
                                active_games=n_active,
                                max_games=self.max_games,
                                bot_id=self.bot_id,
                            )
                            if accept:
                                print(f"[Event] Accepting challenge {cid} from {challenger} ({ch.get('speed')})!", flush=True)
                                self._client.post(f"/api/challenge/{cid}/accept")
                            else:
                                print(f"[Event] Declining challenge {cid} from {challenger} (reason={reason}).", flush=True)
                                self._client.post(f"/api/challenge/{cid}/decline", data={"reason": reason or "generic"})

                        elif etype == "challengeDeclined":
                            ch = event.get("challenge") or {}
                            cid = str(ch.get("id") or "")
                            dest_obj = ch.get("destUser") or {}
                            dest = str(dest_obj.get("name") or "opponent")
                            dest_id = str(dest_obj.get("id") or dest).lower()
                            d_reason = str((ch.get("declineReason") or ch.get("declineReasonKey") or "declined"))
                            reason_low = d_reason.lower()
                            if ("bot" in reason_low or reason_low == "nobot") and dest_id:
                                self._no_bot_blacklist.add(dest_id)
                                print(f"[Event] challengeDeclined: {cid} by {dest} ({d_reason}; blacklisted for session)", flush=True)
                            else:
                                print(f"[Event] challengeDeclined: {cid} by {dest} ({d_reason})", flush=True)
                            with self._pending_lock:
                                if cid and cid == self._pending_challenge_id:
                                    self._pending_challenge_id = None
                                    self._pending_challenge_done.set()

                        elif etype == "gameStart":
                            g = event.get("game") or {}
                            gid = str(g.get("gameId") or g.get("id") or "")
                            with self._pending_lock:
                                self._pending_challenge_id = None
                                self._pending_challenge_done.set()
                            if gid:
                                print(
                                    f"[Game {gid}] Watch live: https://lichess.org/{gid} | "
                                    f"TV: https://lichess.org/@/{self.bot_username}/tv",
                                    flush=True,
                                )
                                self._spawn_game(gid)

                        elif etype == "gameFinish":
                            g = event.get("game") or {}
                            gid = str(g.get("gameId") or g.get("id") or "")
                            self._games_completed += 1
                            print(f"[Event] gameFinish: {gid} (completed={self._games_completed})", flush=True)

            except SystemExit:
                raise
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                print(f"[Arl-Bot] Event stream error: {exc}. Reconnecting in {backoff:.1f}s...", flush=True)
                time.sleep(backoff)
                backoff = min(30.0, backoff * 1.5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PayTrizz Research Arl-1 Lichess Bot (Native Rust MCTS)")
    p.add_argument("--token", type=str, default=None, help="Lichess OAuth token (bot:play). Or set LICHESS_BOT_TOKEN / .lichess_token.")
    p.add_argument("--upgrade-to-bot", action="store_true", help="Upgrade the fresh account to a permanent Lichess BOT and exit.")
    p.add_argument("--checkpoint", type=str, default=_default_checkpoint())
    p.add_argument("--backend", choices=["rust", "auto", "python"], default="rust")
    p.add_argument("--max-sims", type=int, default=4500)
    p.add_argument("--min-sims", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpuct", type=float, default=1.75)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--move-overhead-ms", type=int, default=600)
    p.add_argument("--max-move-time-ms", type=int, default=7000)
    p.add_argument("--speeds", type=str, default="bullet,blitz,rapid,classical")
    p.add_argument("--accept-bots", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--accept-rated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-games", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--challenge", type=str, default=None, help="Optionally send a challenge to a username/bot and play.")
    p.add_argument("--auto-match", action="store_true", help="Automatically find and challenge online Lichess BOTs.")
    p.add_argument("--target-min-elo", type=int, default=1900, help="Minimum opponent Elo for --auto-match (default 1900).")
    p.add_argument("--target-max-elo", type=int, default=2700, help="Maximum opponent Elo for --auto-match (default 2700).")
    p.add_argument("--match-speed", choices=["blitz", "rapid", "bullet"], default="blitz", help="Game speed for --auto-match.")
    p.add_argument("--match-interval", type=int, default=6, help="Seconds to wait between outgoing --auto-match attempts.")
    p.add_argument("--match-limit", type=int, default=0, help="Stop auto-matching after N completed games (0 = unlimited).")
    p.add_argument("--clock-limit", type=int, default=None, help="Clock base seconds (default: blitz=180, rapid=600, bullet=60).")
    p.add_argument("--clock-increment", type=int, default=None, help="Clock increment seconds (default: blitz=2, rapid=0, bullet=1).")
    p.add_argument("--rated", action="store_true", help="Play rated games when using --challenge or --auto-match.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    token = resolve_token(args.token)
    speeds = {s.strip().lower() for s in args.speeds.split(",") if s.strip()}
    def_lim, def_inc = _default_clock_for_speed(args.match_speed)
    clock_limit = def_lim if args.clock_limit is None else args.clock_limit
    clock_inc = def_inc if args.clock_increment is None else args.clock_increment

    runner = LichessBotRunner(
        token=token,
        checkpoint_path=args.checkpoint,
        backend=args.backend,
        max_sims=args.max_sims,
        min_sims=args.min_sims,
        batch_size=args.batch_size,
        cpuct=args.cpuct,
        temperature=args.temperature,
        move_overhead_ms=args.move_overhead_ms,
        max_move_time_ms=args.max_move_time_ms,
        allowed_speeds=speeds,
        accept_bots=args.accept_bots,
        accept_rated=args.accept_rated,
        max_games=args.max_games,
        device=args.device,
        auto_match=args.auto_match,
        target_min_elo=args.target_min_elo,
        target_max_elo=args.target_max_elo,
        match_speed=args.match_speed,
        match_interval=args.match_interval,
        match_limit=args.match_limit,
        match_clock_limit=clock_limit,
        match_clock_increment=clock_inc,
        match_rated=args.rated,
    )

    def _handle_sigint(_sig: int, _frame: Any) -> None:
        print("\n[Arl-Bot] Shutting down gracefully...", flush=True)
        runner.close()

    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        if args.upgrade_to_bot:
            acct = runner.get_account()
            uname = acct.get("username", "?")
            if str(acct.get("title") or "").upper() == "BOT":
                print(f"[Arl-Bot] '{uname}' is already a BOT account!")
                return
            print(f"[Arl-Bot] Upgrading '{uname}' to a permanent Lichess BOT account...", flush=True)
            runner.upgrade_to_bot()
            print(
                f"[Arl-Bot] Success! '{uname}' now has the purple BOT badge!\n"
                f"Start playing with:\n"
                f"  python scripts/lichess_bot.py --backend rust --max-sims 1600",
                flush=True,
            )
            return

        if args.challenge:
            runner.load_engine()
            print(
                f"[Arl-Bot] Sending {'rated' if args.rated else 'casual'} {clock_limit}+{clock_inc} "
                f"challenge to '{args.challenge}'...",
                flush=True,
            )
            ch = runner.send_challenge(
                args.challenge,
                clock_limit=clock_limit,
                clock_increment=clock_inc,
                rated=args.rated,
            )
            print(f"[Arl-Bot] Challenge created: {ch.get('url') or ch.get('id')}", flush=True)

        runner.run_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
