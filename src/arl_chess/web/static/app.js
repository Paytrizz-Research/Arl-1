(() => {
  "use strict";

  const PIECE_SVGS = {
    wp: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#fffdf8" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round"/></svg>`,
    wn: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="none" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="#fffdf8"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3" fill="#fffdf8"/><path d="M9.5 25.5a.5.5 0 1 1-1 0 .5.5 0 1 1 1 0z" fill="#1e293b"/><path d="M14.933 15.75a.5 1.5 30 1 1-.866-.5.5 1.5 30 1 1 .866.5z" fill="#1e293b"/></g></svg>`,
    wb: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="#fffdf8" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><path d="M25 8a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0z"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none"/></g></svg>`,
    wr: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="#fffdf8" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/><path d="M11 14h23" fill="none"/></g></svg>`,
    wq: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="#fffdf8" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2"/><circle cx="14" cy="9" r="2"/><circle cx="22.5" cy="8" r="2"/><circle cx="31" cy="9" r="2"/><circle cx="39" cy="12" r="2"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2-12-7 11V11l-5.5 13.5-3-15-3 15-5.5-14V25L7 14l2 12z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none"/></g></svg>`,
    wk: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="none" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5" fill="#fffdf8"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z" fill="#fffdf8"/><path d="M11.5 30c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0"/></g></svg>`,
    bp: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#18181b" stroke="#0b0f17" stroke-width="1.5" stroke-linecap="round"/></svg>`,
    bn: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="none" stroke="#0b0f17" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="#18181b"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3" fill="#18181b"/><path d="M9.5 25.5a.5.5 0 1 1-1 0 .5.5 0 1 1 1 0z" fill="#f1f5f9" stroke="#f1f5f9"/><path d="M14.933 15.75a.5 1.5 30 1 1-.866-.5.5 1.5 30 1 1 .866.5z" fill="#f1f5f9" stroke="#f1f5f9"/><path d="M24.55 10.4l-.45 1.45.5.15c3.15 1 5.65 2.49 7.9 6.75S35.75 29.06 35.25 39l-.05.5h2.25l.05-.5c.5-10.06-.88-16.85-3.25-21.34-2.37-4.49-5.79-6.64-9.19-7.16l-.51-.1z" fill="#e2e8f0" stroke="none"/></g></svg>`,
    bb: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="#18181b" stroke="#0b0f17" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><path d="M25 8a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0z"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none" stroke="#e2e8f0"/></g></svg>`,
    br: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="#18181b" stroke="#0b0f17" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z"/><path d="M14 29.5v-13h17v13H14z"/><path d="M14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z"/><path d="M12 35.5h21M13 31.5h19M14 29.5h17M14 16.5h17M11 14h23" fill="none" stroke="#e2e8f0" stroke-width="1.1"/></g></svg>`,
    bq: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="#18181b" stroke="#0b0f17" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2"/><circle cx="14" cy="9" r="2"/><circle cx="22.5" cy="8" r="2"/><circle cx="31" cy="9" r="2"/><circle cx="39" cy="12" r="2"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11 38.5a35 35 1 0 0 23 0" fill="none"/><path d="M11 29a35 35 1 0 1 23 0M12.5 31.5h20M11.5 34.5a35 35 1 0 0 22 0M10.5 37.5a35 35 1 0 0 24 0" fill="none" stroke="#e2e8f0" stroke-width="1.1"/></g></svg>`,
    bk: `<svg viewBox="0 0 45 45" xmlns="http://www.w3.org/2000/svg"><g fill="none" stroke="#0b0f17" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6" stroke="#18181b"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5" fill="#18181b"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z" fill="#18181b"/><path d="M20 8h5" stroke="#18181b"/><path d="M32 29.5s8.5-4 6.03-9.65C34.15 14 25 18 22.5 24.5l.01 2.1-.01-2.1C20 18 9.906 14 6.997 19.85c-2.497 5.65 4.853 9 4.853 9" stroke="#e2e8f0" stroke-width="1.1"/><path d="M11.5 30c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0m-21 3.5c5.5-3 15.5-3 21 0" stroke="#e2e8f0" stroke-width="1.1"/></g></svg>`,
  };

  const UNICODE_CAPTURED = { p: "♟", n: "♞", b: "♝", r: "♜", q: "♛" };
  const TERMINATION_LABELS = {
    checkmate: "Skakmat!",
    stalemate: "Pat (Stalemate)",
    insufficient_material: "Materi tidak cukup untuk menang",
    threefold_repetition: "Pengulangan posisi 3 kali",
    fivefold_repetition: "Pengulangan posisi 5 kali",
    fifty_moves: "Aturan 50 langkah",
    seventyfive_moves: "Aturan 75 langkah",
  };

  const appState = {
    boardState: null,
    analysis: null,
    playerSide: "white",
    flipped: false,
    simulations: 200,
    temperature: 0.0,
    showArrows: true,
    selectedSquare: null,
    aiBusy: false,
    drag: null,
    lastResultShown: null,
    modelLabel: "Arl-Mini",
    arenaRunning: false,
    arenaRunId: 0,
    arenaOpponent: "stockfish",
    arenaArlColor: "white",
    arenaSfElo: 1320,
    arenaScore: { w: 0, d: 0, l: 0 },
  };

  const el = {
    modelBadge: document.getElementById("model-badge"),
    npsBadge: document.getElementById("nps-badge"),
    latencyBadge: document.getElementById("latency-badge"),
    board: document.getElementById("board"),
    arrowLayer: document.getElementById("arrow-layer"),
    thinkingPill: document.getElementById("thinking-pill"),
    evalScore: document.getElementById("eval-score"),
    evalBar: document.getElementById("eval-bar"),
    evalBlack: document.getElementById("eval-black"),
    evalDraw: document.getElementById("eval-draw"),
    evalWhite: document.getElementById("eval-white"),
    evalWdl: document.getElementById("eval-wdl"),
    topAvatar: document.getElementById("top-avatar"),
    topName: document.getElementById("top-name"),
    topMeta: document.getElementById("top-meta"),
    topCaptured: document.getElementById("top-captured"),
    bottomAvatar: document.getElementById("bottom-avatar"),
    bottomName: document.getElementById("bottom-name"),
    bottomMeta: document.getElementById("bottom-meta"),
    bottomCaptured: document.getElementById("bottom-captured"),
    turnPill: document.getElementById("turn-pill"),
    simsSlider: document.getElementById("sims-slider"),
    simsValue: document.getElementById("sims-value"),
    tempSlider: document.getElementById("temp-slider"),
    tempValue: document.getElementById("temp-value"),
    toggleArrows: document.getElementById("toggle-arrows"),
    pvLine: document.getElementById("pv-line"),
    searchMeta: document.getElementById("search-meta"),
    candidatesList: document.getElementById("candidates-list"),
    movesList: document.getElementById("moves-list"),
    btnNewGame: document.getElementById("btn-new-game"),
    btnUndo: document.getElementById("btn-undo"),
    btnFlip: document.getElementById("btn-flip"),
    btnHint: document.getElementById("btn-hint"),
    btnAiMove: document.getElementById("btn-ai-move"),
    btnCopyPgn: document.getElementById("btn-copy-pgn"),
    btnCopyFen: document.getElementById("btn-copy-fen"),
    sideWhite: document.getElementById("side-white"),
    sideBlack: document.getElementById("side-black"),
    sideBoth: document.getElementById("side-both"),
    sideArena: document.getElementById("side-arena"),
    arenaControls: document.getElementById("arena-controls"),
    arenaTitle: document.getElementById("arena-title"),
    arenaScore: document.getElementById("arena-score"),
    arenaOppSelect: document.getElementById("arena-opp-select"),
    sfEloSelect: document.getElementById("sf-elo-select"),
    arenaColorSelect: document.getElementById("arena-color-select"),
    btnArenaToggle: document.getElementById("btn-arena-toggle"),
    toast: document.getElementById("toast"),
    promoDialog: document.getElementById("promotion-dialog"),
    gameoverDialog: document.getElementById("gameover-dialog"),
    gameoverResult: document.getElementById("gameover-result"),
    gameoverReason: document.getElementById("gameover-reason"),
  };

  let toastTimer = null;
  function showToast(msg, duration = 2000) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.hidden = true; }, duration);
  }

  function parseFenPieces(fen) {
    const map = {};
    const rows = fen.split(" ")[0].split("/");
    for (let r = 0; r < 8; r++) {
      let c = 0;
      for (const ch of rows[r]) {
        if (ch >= "1" && ch <= "8") c += Number(ch);
        else {
          map["abcdefgh"[c] + String(8 - r)] = (ch === ch.toUpperCase() ? "w" : "b") + ch.toLowerCase();
          c += 1;
        }
      }
    }
    return map;
  }

  function squareToCoords(sq) {
    const fileIdx = "abcdefgh".indexOf(sq[0]);
    const rankIdx = Number(sq[1]) - 1;
    return { col: appState.flipped ? 7 - fileIdx : fileIdx, row: appState.flipped ? rankIdx : 7 - rankIdx };
  }

  function squareCenterSvg(sq) {
    const { col, row } = squareToCoords(sq);
    return { x: col * 100 + 50, y: row * 100 + 50 };
  }

  function formatEvalCp(cp) {
    if (Math.abs(cp) >= 10000) return cp > 0 ? "+M" : "-M";
    const pawns = cp / 100;
    if (Math.abs(pawns) < 0.05) return "0.0";
    return (pawns > 0 ? "+" : "") + pawns.toFixed(1);
  }

  async function apiPost(path, payload) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Permintaan gagal");
    }
    return res.json();
  }

  function setBusy(busy) {
    appState.aiBusy = busy;
    el.thinkingPill.hidden = !busy;
    const bs = appState.boardState;
    el.btnUndo.disabled = busy || !bs || bs.moves.length === 0;
    el.btnHint.disabled = busy || !bs || bs.is_game_over;
    el.btnAiMove.disabled = busy || !bs || bs.is_game_over;
  }

  function renderPlayers() {
    const bottomColor = appState.flipped ? "black" : "white";
    const topColor = bottomColor === "white" ? "black" : "white";
    const bs = appState.boardState;

    const describe = (color) => {
      const isBoth = appState.playerSide === "both";
      const isArena = appState.playerSide === "arena";
      const isTurn = bs && bs.turn === color && !bs.is_game_over;
      if (isArena) {
        const isArl = color === appState.arenaArlColor;
        const isMaia = appState.arenaOpponent === "maia3";
        const oppName = isMaia ? "Maia3-79M" : "Stockfish 19";
        return {
          isUser: false,
          avatar: isArl ? "AR" : (isMaia ? "M3" : "SF"),
          name: isArl
            ? `${appState.modelLabel} (${color === "white" ? "Putih" : "Hitam"})`
            : `${oppName} (${color === "white" ? "Putih" : "Hitam"})`,
          meta: isArl
            ? `${appState.simulations <= 1 ? "0-search" : `${appState.simulations} sims`} · ${isTurn ? "Mencari…" : "Siap"}`
            : `Elo ${appState.arenaSfElo} · ${isTurn ? "Berpikir…" : "Siap"}`,
          captured: bs ? bs.captured[color] : [],
          diff: bs ? (color === "white" ? bs.captured.material_diff : -bs.captured.material_diff) : 0,
        };
      }
      const isUser = isBoth || color === appState.playerSide;
      if (isBoth) {
        return {
          isUser: true,
          avatar: color === "white" ? "PT" : "HT",
          name: `${color === "white" ? "Putih" : "Hitam"} (Kamu)`,
          meta: isTurn ? "Giliran jalan" : "Menunggu…",
          captured: bs ? bs.captured[color] : [],
          diff: bs ? (color === "white" ? bs.captured.material_diff : -bs.captured.material_diff) : 0,
        };
      }
      return {
        isUser,
        avatar: isUser ? "KM" : "AR",
        name: isUser
          ? `Kamu (${color === "white" ? "Putih" : "Hitam"})`
          : `${appState.modelLabel} (${color === "white" ? "Putih" : "Hitam"})`,
        meta: isUser
          ? (isTurn ? "Giliran kamu" : "Menunggu…")
          : `${appState.simulations <= 1 ? "0-search" : `${appState.simulations} sims`} · ${isTurn ? "Mencari…" : "Siap"}`,
        captured: bs ? bs.captured[color] : [],
        diff: bs ? (color === "white" ? bs.captured.material_diff : -bs.captured.material_diff) : 0,
      };
    };

    const top = describe(topColor);
    const bot = describe(bottomColor);
    el.topAvatar.textContent = top.avatar;
    el.topAvatar.classList.toggle("avatar-user", top.isUser);
    el.topName.textContent = top.name;
    el.topMeta.textContent = top.meta;
    renderCaptured(el.topCaptured, top.captured, top.diff);

    el.bottomAvatar.textContent = bot.avatar;
    el.bottomAvatar.classList.toggle("avatar-user", bot.isUser);
    el.bottomName.textContent = bot.name;
    el.bottomMeta.textContent = bot.meta;
    renderCaptured(el.bottomCaptured, bot.captured, bot.diff);
  }

  function renderCaptured(container, pieces, diff) {
    container.innerHTML = "";
    for (const p of pieces) {
      const span = document.createElement("span");
      span.textContent = UNICODE_CAPTURED[p] || p;
      container.appendChild(span);
    }
    if (diff > 0) {
      const badge = document.createElement("span");
      badge.className = "material-badge";
      badge.textContent = `+${diff}`;
      container.appendChild(badge);
    }
  }

  function renderEval() {
    el.evalBar.classList.toggle("is-flipped", appState.flipped);
    const a = appState.analysis;
    if (!a || !a.wdl_white) {
      el.evalBlack.style.flexGrow = "500";
      el.evalDraw.style.flexGrow = "0";
      el.evalWhite.style.flexGrow = "500";
      el.evalScore.textContent = "0.0";
      el.evalWdl.textContent = "W50\nD0\nL50";
      return;
    }
    const { win, draw, loss } = a.wdl_white;
    el.evalWhite.style.flexGrow = String(Math.max(0, win));
    el.evalDraw.style.flexGrow = String(Math.max(0, draw));
    el.evalBlack.style.flexGrow = String(Math.max(0, loss));

    const wp = Math.round(win / 10);
    const dp = Math.round(draw / 10);
    const lp = Math.round(loss / 10);
    el.evalScore.textContent = formatEvalCp(a.cp_white ?? 0);
    el.evalWdl.textContent = `W${wp}\nD${dp}\nL${lp}`;
    el.evalBar.setAttribute("aria-label", `Evaluasi Putih: Menang ${wp}%, Remis ${dp}%, Kalah ${lp}%`);
  }

  function renderArrows() {
    const defs = el.arrowLayer.querySelector("defs");
    el.arrowLayer.innerHTML = "";
    if (defs) el.arrowLayer.appendChild(defs);
    if (!appState.showArrows || !appState.analysis || !appState.analysis.top_moves) return;
    if (!appState.boardState || appState.boardState.is_game_over) return;

    const palette = [
      { color: "#f5c400", marker: "url(#arrowhead-1)" },
      { color: "#38bdf8", marker: "url(#arrowhead-2)" },
      { color: "#22c55e", marker: "url(#arrowhead-3)" },
    ];
    const top3 = appState.analysis.top_moves.slice(0, 3);
    for (let i = top3.length - 1; i >= 0; i--) {
      const m = top3[i];
      const p1 = squareCenterSvg(m.from);
      const p2 = squareCenterSvg(m.to);
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const len = Math.hypot(dx, dy);
      if (len < 1) continue;
      const ux = dx / len, uy = dy / len;
      const share = m.visit_share ?? m.prob ?? 0.2;
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", String(p1.x + ux * 16));
      line.setAttribute("y1", String(p1.y + uy * 16));
      line.setAttribute("x2", String(p2.x - ux * 24));
      line.setAttribute("y2", String(p2.y - uy * 24));
      line.setAttribute("stroke", palette[i].color);
      line.setAttribute("stroke-width", String(Math.max(8, Math.min(20, 8 + share * 18))));
      line.setAttribute("stroke-linecap", "round");
      line.setAttribute("stroke-opacity", String(Math.max(0.45, Math.min(0.88, 0.42 + share * 0.6))));
      line.setAttribute("marker-end", palette[i].marker);
      el.arrowLayer.appendChild(line);
    }
  }

  function renderPV() {
    const a = appState.analysis;
    if (!a || !a.pv_san || a.pv_san.length === 0) {
      el.pvLine.textContent = "Belum ada garis analisis.";
      el.searchMeta.textContent = "—";
      return;
    }
    el.pvLine.textContent = a.pv_san.join(" ");
    el.searchMeta.textContent = `${a.simulations} sims · cache ${a.cache_hits ?? 0}`;
  }

  function renderCandidates() {
    const a = appState.analysis;
    if (!a || !a.top_moves || a.top_moves.length === 0) {
      el.candidatesList.innerHTML = `<p class="empty-note">Belum ada kandidat langkah.</p>`;
      return;
    }
    el.candidatesList.innerHTML = "";
    const clickable = isUserTurn();
    a.top_moves.slice(0, 5).forEach((item, idx) => {
      const share = item.visit_share ?? item.prob ?? 0;
      const pct = (share * 100).toFixed(1);
      const wp = Math.round(item.wdl_white.win / 10);
      const dp = Math.round(item.wdl_white.draw / 10);
      const lp = Math.round(item.wdl_white.loss / 10);

      const row = document.createElement("div");
      row.className = `cand-item rank-${idx + 1}` + (clickable ? " is-clickable" : "");
      if (clickable) {
        row.title = `Klik untuk memainkan ${item.san}`;
        row.setAttribute("role", "button");
        row.tabIndex = 0;
        const play = () => {
          if (!isUserTurn()) return;
          if (item.promotion) applyExactUciMove(item.uci);
          else tryUserMove(item.from, item.to);
        };
        row.addEventListener("click", play);
        row.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); play(); }
        });
      }
      row.innerHTML = `
        <div class="cand-bar" style="width:${Math.min(100, share * 100)}%"></div>
        <span class="cand-rank">#${idx + 1}</span>
        <span class="cand-move">${item.san}</span>
        <span class="cand-visits">${item.visits ?? 0}v</span>
        <span class="cand-wdl">W${wp} D${dp} L${lp}</span>
        <span class="cand-prob">${pct}%</span>
      `;
      el.candidatesList.appendChild(row);
    });
  }

  function renderMoves() {
    const bs = appState.boardState;
    if (!bs || bs.san_moves.length === 0) {
      el.movesList.innerHTML = `<p class="empty-note">Belum ada langkah.</p>`;
      return;
    }
    el.movesList.innerHTML = "";
    for (let i = 0; i < bs.san_moves.length; i += 2) {
      const row = document.createElement("div");
      row.className = "move-row";
      const num = document.createElement("span");
      num.className = "move-num";
      num.textContent = `${Math.floor(i / 2) + 1}.`;
      const wm = document.createElement("span");
      wm.className = "move-san" + (i === bs.san_moves.length - 1 ? " is-latest" : "");
      wm.textContent = bs.san_moves[i];
      const bm = document.createElement("span");
      bm.className = "move-san" + (i + 1 === bs.san_moves.length - 1 ? " is-latest" : "");
      bm.textContent = i + 1 < bs.san_moves.length ? bs.san_moves[i + 1] : "";
      row.append(num, wm, bm);
      el.movesList.appendChild(row);
    }
    el.movesList.scrollTop = el.movesList.scrollHeight;
  }

  function renderBoard() {
    const bs = appState.boardState;
    if (!bs) return;
    const pieces = parseFenPieces(bs.fen);
    const legalFromSelected = appState.selectedSquare && bs.legal_moves[appState.selectedSquare] ? bs.legal_moves[appState.selectedSquare] : [];
    const legalTargets = new Map();
    for (const lm of legalFromSelected) legalTargets.set(lm.to, lm);

    el.board.innerHTML = "";
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const fileIdx = appState.flipped ? 7 - c : c;
        const rankIdx = appState.flipped ? r : 7 - r;
        const file = "abcdefgh"[fileIdx];
        const rank = String(rankIdx + 1);
        const sq = file + rank;
        const isLight = (fileIdx + rankIdx) % 2 === 1;

        const sqEl = document.createElement("div");
        sqEl.className = `square ${isLight ? "light" : "dark"}`;
        sqEl.dataset.square = sq;
        sqEl.setAttribute("role", "gridcell");
        sqEl.setAttribute("aria-label", sq);
        if (bs.last_move && (bs.last_move.from === sq || bs.last_move.to === sq)) sqEl.classList.add("last-move");
        if (appState.selectedSquare === sq) sqEl.classList.add("selected");
        if (bs.check_square === sq) sqEl.classList.add("in-check");
        if (c === 0) {
          const rl = document.createElement("span"); rl.className = "coord-rank"; rl.textContent = rank; sqEl.appendChild(rl);
        }
        if (r === 7) {
          const fl = document.createElement("span"); fl.className = "coord-file"; fl.textContent = file; sqEl.appendChild(fl);
        }
        const p = pieces[sq];
        if (p) {
          const pw = document.createElement("div");
          pw.className = "piece";
          pw.innerHTML = PIECE_SVGS[p] || "";
          if (appState.drag && appState.drag.from === sq) pw.style.opacity = "0.28";
          sqEl.appendChild(pw);
        }
        if (legalTargets.has(sq)) {
          const ind = document.createElement("div");
          ind.className = p ? "legal-ring" : "legal-dot";
          sqEl.appendChild(ind);
        }
        el.board.appendChild(sqEl);
      }
    }

    el.turnPill.textContent = bs.is_game_over ? "Selesai" : bs.turn === "white" ? "Giliran Putih" : "Giliran Hitam";
    el.btnUndo.disabled = appState.aiBusy || bs.moves.length === 0;
    el.btnHint.disabled = appState.aiBusy || bs.is_game_over;
    el.btnAiMove.disabled = appState.aiBusy || bs.is_game_over;

    renderArrows();
    renderPlayers();
    renderEval();
    renderPV();
    renderCandidates();
    renderMoves();
  }

  function isUserTurn() {
    const bs = appState.boardState;
    if (!bs || bs.is_game_over || appState.aiBusy || appState.playerSide === "arena") return false;
    return appState.playerSide === "both" || bs.turn === appState.playerSide;
  }

  function stopArena() {
    appState.arenaRunning = false;
    appState.arenaRunId += 1;
    el.btnArenaToggle.textContent = "Mulai Live";
    el.thinkingPill.hidden = true;
  }

  function updateArenaScoreBadge() {
    const { w, d, l } = appState.arenaScore;
    const tag = appState.arenaOpponent === "maia3" ? "M3" : "SF";
    el.arenaScore.textContent = `Arl ${w} - ${d} - ${l} ${tag}`;
  }

  function syncArenaOpponentUi() {
    const isMaia = appState.arenaOpponent === "maia3";
    el.arenaTitle.textContent = isMaia ? "Arl vs Maia3-79M" : "Arl vs Stockfish 19";
    const opts = isMaia ? [1100, 1400, 1600, 1900, 2200, 2400] : [1320, 1500, 1700, 2000];
    el.sfEloSelect.innerHTML = "";
    for (const v of opts) {
      const o = document.createElement("option");
      o.value = String(v);
      o.textContent = String(v);
      el.sfEloSelect.appendChild(o);
    }
    const def = isMaia ? 1400 : 1320;
    appState.arenaSfElo = opts.includes(appState.arenaSfElo) ? appState.arenaSfElo : def;
    el.sfEloSelect.value = String(appState.arenaSfElo);
    updateArenaScoreBadge();
  }

  async function sleepMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  async function runArenaLoop() {
    if (appState.arenaRunning) return;
    appState.arenaRunning = true;
    const myRunId = ++appState.arenaRunId;
    el.btnArenaToggle.textContent = "Pause";

    if (!appState.boardState || appState.boardState.is_game_over) {
      appState.boardState = await apiPost("/api/state", { moves: [] });
      appState.analysis = null;
      appState.lastResultShown = null;
      renderBoard();
    }

    try {
      while (appState.arenaRunning && appState.arenaRunId === myRunId && appState.playerSide === "arena") {
        const bs = appState.boardState;
        if (!bs || bs.is_game_over) break;

        const isArlTurn = bs.turn === appState.arenaArlColor;
        const isMaia = appState.arenaOpponent === "maia3";
        const oppName = isMaia ? "Maia3-79M" : "Stockfish 19";
        el.thinkingPill.textContent = isArlTurn
          ? `${appState.modelLabel} (${appState.simulations} sims) sedang mencari…`
          : `${oppName} (Elo ${appState.arenaSfElo}) sedang berpikir…`;
        el.thinkingPill.hidden = false;
        renderPlayers();

        if (isArlTurn) {
          const res = await apiPost("/api/ai-move", {
            moves: bs.moves,
            simulations: appState.simulations,
            temperature: appState.temperature,
          });
          if (appState.arenaRunId !== myRunId) return;
          appState.boardState = res.state;
          appState.analysis = res.analysis_after;
          updateSearchBadges(res.move_ms ?? 0, res.nps ?? 0);
        } else if (isMaia) {
          const res = await apiPost("/api/maia-move", {
            moves: bs.moves,
            maia_elo: appState.arenaSfElo,
            temperature: 0.0,
          });
          if (appState.arenaRunId !== myRunId) return;
          appState.boardState = res.state;
          el.latencyBadge.textContent = `M3 ${res.move_ms ?? 0} ms`;
        } else {
          const res = await apiPost("/api/sf-move", {
            moves: bs.moves,
            sf_elo: appState.arenaSfElo,
            movetime: 0.1,
          });
          if (appState.arenaRunId !== myRunId) return;
          appState.boardState = res.state;
          el.latencyBadge.textContent = `SF ${res.move_ms ?? 0} ms`;
        }

        renderBoard();

        if (appState.boardState.is_game_over) {
          const r = appState.boardState.result;
          if (r === "1-0") {
            if (appState.arenaArlColor === "white") appState.arenaScore.w += 1;
            else appState.arenaScore.l += 1;
          } else if (r === "0-1") {
            if (appState.arenaArlColor === "black") appState.arenaScore.w += 1;
            else appState.arenaScore.l += 1;
          } else {
            appState.arenaScore.d += 1;
          }
          updateArenaScoreBadge();
          showToast(`Selesai: ${r} (${TERMINATION_LABELS[appState.boardState.termination] || "Game over"})`, 4000);
          break;
        }

        await sleepMs(320);
      }
    } catch (err) {
      showToast(`Live Arena error: ${err.message}`, 4000);
    } finally {
      if (appState.arenaRunId === myRunId) {
        appState.arenaRunning = false;
        el.btnArenaToggle.textContent = "Mulai Live";
        el.thinkingPill.textContent = "Arl sedang mencari langkah…";
        el.thinkingPill.hidden = true;
        renderPlayers();
      }
    }
  }

  function maybeShowGameOver() {
    const bs = appState.boardState;
    if (!bs || !bs.is_game_over) { appState.lastResultShown = null; return; }
    const key = bs.fen + "|" + bs.result;
    if (appState.lastResultShown === key) return;
    appState.lastResultShown = key;
    el.gameoverResult.textContent = bs.result || "1/2-1/2";
    const reasonText = TERMINATION_LABELS[bs.termination] || "Permainan berakhir";
    let winner = "";
    if (appState.playerSide === "both") {
      if (bs.result === "1-0") winner = "Putih menang!";
      else if (bs.result === "0-1") winner = "Hitam menang!";
    } else if (bs.result === "1-0") {
      winner = appState.playerSide === "white" ? "Kamu menang!" : `${appState.modelLabel} menang!`;
    } else if (bs.result === "0-1") {
      winner = appState.playerSide === "black" ? "Kamu menang!" : `${appState.modelLabel} menang!`;
    }
    el.gameoverReason.textContent = winner ? `${reasonText} ${winner}` : reasonText;
    el.gameoverDialog.showModal();
  }

  async function requestPromotionPiece(color) {
    const prefix = color === "white" ? "w" : "b";
    el.promoDialog.querySelectorAll(".promo-icon").forEach((n) => {
      n.innerHTML = PIECE_SVGS[prefix + n.dataset.piece] || "";
    });
    return new Promise((resolve) => {
      const onClose = () => {
        el.promoDialog.removeEventListener("close", onClose);
        const val = el.promoDialog.returnValue;
        el.promoDialog.returnValue = "";
        resolve(val && val !== "cancel" ? val : null);
      };
      el.promoDialog.addEventListener("close", onClose);
      el.promoDialog.showModal();
    });
  }

  async function applyExactUciMove(uci) {
    if (!isUserTurn()) return false;
    const bs = appState.boardState;
    appState.selectedSquare = null;
    const newMoves = [...bs.moves, uci];
    try {
      const newState = await apiPost("/api/state", { moves: newMoves });
      appState.boardState = newState;
      renderBoard();
      if (newState.is_game_over) {
        const fin = await apiPost("/api/analyze", { moves: newMoves, simulations: 0, temperature: 0.0 });
        appState.analysis = fin;
        renderBoard();
        maybeShowGameOver();
        return true;
      }
      if (appState.playerSide === "both") await refreshAnalysis();
      else await triggerAiMove(newMoves);
      return true;
    } catch (err) {
      showToast(`Error: ${err.message}`, 3500);
      return false;
    }
  }

  async function tryUserMove(fromSq, toSq) {
    if (!isUserTurn()) return false;
    const bs = appState.boardState;
    const cands = (bs.legal_moves[fromSq] || []).filter((m) => m.to === toSq);
    if (cands.length === 0) return false;
    let chosen = cands[0];
    if (cands.some((m) => m.promotion)) {
      const promo = await requestPromotionPiece(bs.turn);
      if (!promo) return false;
      chosen = cands.find((m) => m.promotion === promo) || cands[0];
    }
    return applyExactUciMove(chosen.uci);
  }

  function updateSearchBadges(ms, nps) {
    el.latencyBadge.textContent = `${ms} ms`;
    el.npsBadge.textContent = `${Math.round(nps)} nps`;
  }

  async function triggerAiMove(moves) {
    setBusy(true);
    try {
      const res = await apiPost("/api/ai-move", {
        moves,
        simulations: appState.simulations,
        temperature: appState.temperature,
      });
      appState.boardState = res.state;
      appState.analysis = res.analysis_after;
      updateSearchBadges(res.move_ms ?? 0, res.nps ?? 0);
      renderBoard();
      maybeShowGameOver();
    } catch (err) {
      showToast(`AI gagal melangkah: ${err.message}`, 3500);
    } finally {
      setBusy(false);
      renderBoard();
    }
  }

  async function refreshAnalysis() {
    if (!appState.boardState) return;
    setBusy(true);
    try {
      const res = await apiPost("/api/analyze", {
        moves: appState.boardState.moves,
        simulations: appState.simulations,
        temperature: appState.temperature,
      });
      appState.analysis = res;
      updateSearchBadges(res.elapsed_ms ?? 0, res.nps ?? 0);
    } catch (err) {
      showToast(`Analisis gagal: ${err.message}`, 3500);
    } finally {
      setBusy(false);
      renderBoard();
    }
  }

  function updateSideButtons(mode) {
    el.sideWhite.classList.toggle("is-active", mode === "white");
    el.sideBlack.classList.toggle("is-active", mode === "black");
    el.sideBoth.classList.toggle("is-active", mode === "both");
    el.sideArena.classList.toggle("is-active", mode === "arena");
    el.arenaControls.hidden = mode !== "arena";
  }

  async function setMode(mode) {
    stopArena();
    if (appState.aiBusy) return;
    appState.playerSide = mode;
    appState.selectedSquare = null;
    updateSideButtons(mode);
    if (mode === "white") appState.flipped = false;
    else if (mode === "black") appState.flipped = true;
    else if (mode === "arena") appState.flipped = appState.arenaArlColor === "black";
    if (!appState.boardState) { await startNewGame(mode); return; }
    renderBoard();
    if (mode === "both" || mode === "arena") await refreshAnalysis();
    else if (!appState.boardState.is_game_over && appState.boardState.turn !== mode) await triggerAiMove(appState.boardState.moves);
    else await refreshAnalysis();
  }

  async function startNewGame(side = appState.playerSide) {
    stopArena();
    appState.playerSide = side;
    if (side === "white") appState.flipped = false;
    else if (side === "black") appState.flipped = true;
    else if (side === "arena") appState.flipped = appState.arenaArlColor === "black";
    appState.selectedSquare = null;
    appState.lastResultShown = null;
    updateSideButtons(side);
    try {
      appState.boardState = await apiPost("/api/state", { moves: [] });
      appState.analysis = null;
      renderBoard();
      if (side === "black") await triggerAiMove([]);
      else if (side !== "arena") await refreshAnalysis();
    } catch (err) {
      showToast(`Gagal memulai game: ${err.message}`, 3500);
    }
  }

  async function undoMove() {
    if (appState.aiBusy || !appState.boardState) return;
    const moves = [...appState.boardState.moves];
    if (moves.length === 0) return;
    if (appState.playerSide === "both") moves.pop();
    else if (appState.boardState.turn === appState.playerSide && moves.length >= 2) moves.splice(moves.length - 2, 2);
    else moves.pop();
    appState.selectedSquare = null;
    appState.lastResultShown = null;
    try {
      appState.boardState = await apiPost("/api/state", { moves });
      renderBoard();
      await refreshAnalysis();
    } catch (err) {
      showToast(`Gagal undo: ${err.message}`, 3500);
    }
  }

  function onBoardPointerDown(e) {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const sqEl = e.target.closest(".square");
    if (!sqEl || !appState.boardState || !isUserTurn()) return;
    const sq = sqEl.dataset.square;
    const pieces = parseFenPieces(appState.boardState.fen);
    const pieceCode = pieces[sq];
    const activeColor = appState.playerSide === "both" ? appState.boardState.turn : appState.playerSide;
    const myPrefix = activeColor === "white" ? "w" : "b";

    if (appState.selectedSquare && appState.selectedSquare !== sq) {
      const legal = (appState.boardState.legal_moves[appState.selectedSquare] || []).some((m) => m.to === sq);
      if (legal) { tryUserMove(appState.selectedSquare, sq); return; }
    }
    if (pieceCode && pieceCode.startsWith(myPrefix)) {
      appState.selectedSquare = sq;
      const rect = sqEl.getBoundingClientRect();
      const ghost = document.createElement("div");
      ghost.className = "drag-ghost";
      ghost.style.width = `${rect.width * 0.95}px`;
      ghost.style.height = `${rect.height * 0.95}px`;
      ghost.style.left = `${e.clientX}px`;
      ghost.style.top = `${e.clientY}px`;
      ghost.innerHTML = PIECE_SVGS[pieceCode];
      ghost.style.display = "none";
      document.body.appendChild(ghost);
      appState.drag = { from: sq, startX: e.clientX, startY: e.clientY, moved: false, ghost, hoverSq: null };
      renderBoard();
      e.preventDefault();
    } else {
      appState.selectedSquare = null;
      renderBoard();
    }
  }

  function onWindowPointerMove(e) {
    const drag = appState.drag;
    if (!drag) return;
    if (!drag.moved && Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) > 6) {
      drag.moved = true; drag.ghost.style.display = "block";
    }
    if (drag.moved) {
      drag.ghost.style.left = `${e.clientX}px`;
      drag.ghost.style.top = `${e.clientY}px`;
      const under = document.elementFromPoint(e.clientX, e.clientY);
      const sqEl = under ? under.closest(".square") : null;
      if (drag.hoverSq && drag.hoverSq !== sqEl) drag.hoverSq.classList.remove("drag-over");
      drag.hoverSq = sqEl;
      if (sqEl) sqEl.classList.add("drag-over");
    }
  }

  function onWindowPointerUp(e) {
    const drag = appState.drag;
    if (!drag) return;
    if (drag.hoverSq) drag.hoverSq.classList.remove("drag-over");
    drag.ghost.remove();
    const fromSq = drag.from, wasMoved = drag.moved;
    appState.drag = null;
    if (wasMoved) {
      const under = document.elementFromPoint(e.clientX, e.clientY);
      const sqEl = under ? under.closest(".square") : null;
      const toSq = sqEl ? sqEl.dataset.square : null;
      if (toSq && toSq !== fromSq) {
        tryUserMove(fromSq, toSq).then((ok) => { if (!ok) renderBoard(); });
        return;
      }
      renderBoard();
    }
  }

  function bindEvents() {
    el.board.addEventListener("pointerdown", onBoardPointerDown);
    window.addEventListener("pointermove", onWindowPointerMove);
    window.addEventListener("pointerup", onWindowPointerUp);

    el.btnNewGame.addEventListener("click", () => startNewGame(appState.playerSide));
    el.btnUndo.addEventListener("click", undoMove);
    el.btnFlip.addEventListener("click", () => { appState.flipped = !appState.flipped; renderBoard(); });
    el.btnHint.addEventListener("click", refreshAnalysis);
    el.btnAiMove.addEventListener("click", () => {
      if (appState.aiBusy || !appState.boardState || appState.boardState.is_game_over) return;
      triggerAiMove(appState.boardState.moves);
    });

    el.sideWhite.addEventListener("click", () => { if (appState.playerSide !== "white") setMode("white"); });
    el.sideBlack.addEventListener("click", () => { if (appState.playerSide !== "black") setMode("black"); });
    el.sideBoth.addEventListener("click", () => { if (appState.playerSide !== "both") setMode("both"); });
    el.sideArena.addEventListener("click", () => { if (appState.playerSide !== "arena") setMode("arena"); });

    el.arenaOppSelect.addEventListener("change", () => {
      stopArena();
      appState.arenaOpponent = el.arenaOppSelect.value;
      appState.arenaScore = { w: 0, d: 0, l: 0 };
      syncArenaOpponentUi();
      renderPlayers();
    });
    el.sfEloSelect.addEventListener("change", () => {
      appState.arenaSfElo = Number(el.sfEloSelect.value);
      renderPlayers();
    });
    el.arenaColorSelect.addEventListener("change", () => {
      appState.arenaArlColor = el.arenaColorSelect.value;
      appState.flipped = appState.arenaArlColor === "black";
      renderBoard();
    });
    el.btnArenaToggle.addEventListener("click", () => {
      if (appState.arenaRunning) stopArena();
      else runArenaLoop();
    });

    el.simsSlider.addEventListener("input", () => {
      appState.simulations = Number(el.simsSlider.value);
      el.simsValue.textContent = appState.simulations === 0 ? "0-search" : `${appState.simulations} sims`;
      document.querySelectorAll(".chip[data-sims]").forEach((b) => {
        b.classList.toggle("is-active", Number(b.dataset.sims) === appState.simulations);
      });
      renderPlayers();
    });

    document.querySelectorAll(".chip[data-sims]").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.simulations = Number(btn.dataset.sims);
        el.simsSlider.value = String(appState.simulations);
        el.simsValue.textContent = appState.simulations === 0 ? "0-search" : `${appState.simulations} sims`;
        document.querySelectorAll(".chip[data-sims]").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderPlayers();
        refreshAnalysis();
      });
    });

    el.tempSlider.addEventListener("input", () => {
      appState.temperature = Number(el.tempSlider.value);
      el.tempValue.textContent = appState.temperature.toFixed(2);
    });

    el.toggleArrows.addEventListener("change", () => {
      appState.showArrows = el.toggleArrows.checked;
      renderArrows();
    });

    el.btnCopyPgn.addEventListener("click", async () => {
      const pgn = appState.boardState?.pgn || "";
      if (!pgn) return showToast("Belum ada PGN untuk disalin.");
      await navigator.clipboard.writeText(pgn);
      showToast("PGN berhasil disalin!");
    });

    el.btnCopyFen.addEventListener("click", async () => {
      const fen = appState.boardState?.fen || "";
      if (!fen) return;
      await navigator.clipboard.writeText(fen);
      showToast("FEN berhasil disalin!");
    });

    el.gameoverDialog.addEventListener("close", () => {
      const val = el.gameoverDialog.returnValue;
      el.gameoverDialog.returnValue = "";
      if (val === "new") startNewGame(appState.playerSide);
    });
  }

  async function init() {
    bindEvents();
    try {
      const res = await fetch("/api/status");
      const status = await res.json();
      if (status.ready) {
        appState.modelLabel = status.model_name;
        const gpuLabel = status.cuda_available
          ? `CUDA · ${(status.gpu_name || "GPU").replace("NVIDIA GeForce ", "")}`
          : "CPU";
        const mParams = status.params ? `${(status.params / 1e6).toFixed(2)}M` : "";
        el.modelBadge.textContent = `${status.model_name} (${mParams}) • ${gpuLabel}`;
        el.modelBadge.className = "badge badge-ready";
      } else {
        el.modelBadge.textContent = "Model belum siap";
        el.modelBadge.className = "badge badge-error";
      }
    } catch {
      el.modelBadge.textContent = "Gagal konek backend";
      el.modelBadge.className = "badge badge-error";
    }
    await startNewGame("white");
  }

  init();
})();
