"""Generate PayTrizz Research visual proof assets for Arl-1 GitHub & Hugging Face release.

Produces:
- assets/arl1_banner.png              (1280x420 hero banner)
- assets/arl1_benchmarks.png          (1440x620 2-panel dark-theme benchmark chart)
- assets/arl1_pro_vs_sf3000_win.gif   (Animated replay: Arl-1 Pro 1-0 Stockfish 19 Elo 3000, 87. Qd7#)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import chess
import chess.pgn
import chess.svg
import fitz  # PyMuPDF
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
BENCH = ROOT / "benchmarks"
PREVIEW_PNG = Path(r"C:\Users\syhrl\AppData\Local\Temp\sf3000_checkmate_preview.png")

BG = "#0B1120"
PANEL = "#111827"
CARD = "#162033"
BORDER = "#24324B"
GOLD = "#D4AF37"
GOLD_SOFT = "#F3D977"
CYAN = "#38BDF8"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def generate_banner() -> Path:
    W, H = 1280, 420
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle diagonal chessboard motif on the right side
    sq = 52
    start_x = 810
    start_y = 0
    for r in range(9):
        for c in range(10):
            x0 = start_x + c * sq
            y0 = start_y + r * sq
            if (r + c) % 2 == 0:
                alpha = max(6, min(32, int(6 + (c * 2.8))))
                draw.rectangle([x0, y0, x0 + sq, y0 + sq], fill=(212, 175, 55, alpha))
            else:
                alpha = max(10, min(40, int(10 + (c * 2.2))))
                draw.rectangle([x0, y0, x0 + sq, y0 + sq], fill=(56, 189, 248, alpha // 3))

    # Left fade gradient overlay for sharp text legibility
    for x in range(740, 1080):
        t = max(0.0, min(1.0, (1080 - x) / 340.0))
        draw.line([(x, 0), (x, H)], fill=(11, 17, 32, int(255 * t)))
    draw.rectangle([0, 0, 740, H], fill=(11, 17, 32, 255))

    # Accent gold top bar + subtle bottom rule
    draw.rectangle([0, 0, W, 5], fill=GOLD)
    draw.rectangle([0, H - 2, W, H], fill=BORDER)

    # Eyebrow pill
    f_eyebrow = _load_font(15, bold=True)
    eyebrow = "PAYTRIZZ RESEARCH  |  OPEN WEIGHTS  |  APACHE-2.0"
    ew = draw.textlength(eyebrow, font=f_eyebrow)
    draw.rounded_rectangle([64, 48, 64 + ew + 34, 82], radius=17, fill=(212, 175, 55, 30), outline=GOLD, width=1)
    draw.text((81, 56), eyebrow, font=f_eyebrow, fill=GOLD_SOFT)

    # Title + subtitle
    f_title = _load_font(78, bold=True)
    f_sub = _load_font(25, bold=False)
    f_meta = _load_font(18, bold=False)
    draw.text((64, 104), "Arl-1", font=f_title, fill=TEXT)
    draw.text((272, 140), "Chessformer", font=_load_font(34, bold=True), fill=GOLD)
    draw.text(
        (64, 204),
        "From-Scratch Neural Chess Engine  (Zero ResNet / CNN)",
        font=f_sub,
        fill="#E2E8F0",
    )
    draw.text(
        (64, 244),
        "Arl-1 Mini (5.84M)   |   Arl-1 Base (14.00M)   |   Arl-1 Pro (25.78M)   |   Python & Rust MCTS",
        font=f_meta,
        fill=MUTED,
    )

    # 4 stat cards
    cards = [
        ("~2,938 Elo", "Rust MCTS (1,200 sims)", GOLD),
        ("95% (9-1-0)", "vs Maia3-79M Elo 2600", CYAN),
        ("40% (1-6-3)", "vs Stockfish 19 Elo 3000", GREEN),
        ("350 Games", "Open JSON + PGN Proof", "#A78BFA"),
    ]
    cw, ch, gap = 270, 82, 22
    cx0, cy0 = 64, 298
    f_val = _load_font(28, bold=True)
    f_lbl = _load_font(15, bold=False)
    for i, (val, lbl, accent) in enumerate(cards):
        x0 = cx0 + i * (cw + gap)
        draw.rounded_rectangle([x0, cy0, x0 + cw, cy0 + ch], radius=12, fill=CARD, outline=BORDER, width=1)
        draw.rounded_rectangle([x0, cy0, x0 + 5, cy0 + ch], radius=3, fill=accent)
        draw.text((x0 + 20, cy0 + 14), val, font=f_val, fill=TEXT)
        draw.text((x0 + 20, cy0 + 52), lbl, font=f_lbl, fill=MUTED)

    # Subtle bottom-right domain tag
    draw.text((W - 196, H - 28), "paytrizz.com/models", font=_load_font(14, bold=True), fill=GOLD_SOFT)

    out = ASSETS / "arl1_banner.png"
    img.save(out, format="PNG", optimize=True)
    print(f"[Asset] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def generate_benchmark_chart() -> Path:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.02, 1.15]})
    fig.patch.set_facecolor(BG)

    # --- Panel 1: Elo Progression (0-Search vs Python MCTS vs Rust MCTS) ---
    labels = ["Arl-1 Mini\n(5.84M · 0.54M pos)", "Arl-1 Base\n(14.00M · 3.04M pos)", "Arl-1 Pro\n(25.78M · 20.54M pos)"]
    x = np.arange(len(labels))
    w = 0.25

    elo_0s = [1392.5, 1731.0, 2009.0]
    elo_py = [1740.8, 2581.7, 2868.1]
    elo_rs = [0.0, 0.0, 2938.4]

    b1 = ax1.bar(x - w, elo_0s, width=w, color="#475569", edgecolor="#64748B", linewidth=0.8, label="0-Search (Pure Neural Net)")
    b2 = ax1.bar(x, elo_py, width=w, color=CYAN, edgecolor="#7DD3FC", linewidth=0.8, label="Python MCTS (400 sims)")
    b3 = ax1.bar(x[2] + w, [elo_rs[2]], width=w, color=GOLD, edgecolor=GOLD_SOFT, linewidth=0.8, label="Rust MCTS (1,200 sims)")

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 28, f"{int(round(h)):,}", ha="center", va="bottom", fontsize=9.3, color="#CBD5E1", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 28, f"{int(round(h)):,}", ha="center", va="bottom", fontsize=9.3, color="#E0F2FE", fontweight="bold")
    ax1.text(b3[0].get_x() + b3[0].get_width() / 2, elo_rs[2] + 28, "2,938", ha="center", va="bottom", fontsize=9.6, color=GOLD_SOFT, fontweight="bold")

    ax1.axhline(2695, color="#A78BFA", linestyle="--", linewidth=1.2, alpha=0.9)
    ax1.text(-0.42, 2716, "chess-transformer-9m (400 sims): 2,695", fontsize=8.3, color="#C4B5FD", fontweight="bold")
    ax1.axhline(2882, color="#F472B6", linestyle=":", linewidth=1.3, alpha=0.95)
    ax1.text(-0.42, 2902, "Magnus Carlsen Peak FIDE: 2,882", fontsize=8.3, color="#F9A8D4", fontweight="bold")

    ax1.set_title("Arl-1 Elo Scaling vs Stockfish 19", fontsize=13.5, fontweight="bold", color=TEXT, pad=14)
    ax1.set_ylabel("Estimated Elo (Paired 10-Opening Suite)", fontsize=10.5, color=MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2, color=TEXT)
    ax1.set_ylim(1000, 3190)
    ax1.grid(axis="y", color=BORDER, linewidth=0.7, alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=False,
        fontsize=8.6,
    )

    # --- Panel 2: Arl-1 Pro Official W/D/L Match Results ---
    match_specs = [
        ("SF 19 · Elo 3000 (Rust 1,200)", "arl_pro_ep1_rust_vs_sf3000_s1200.json"),
        ("SF 19 · Elo 2800 (Py 400)", "arl_pro_ep1_vs_sf2800_s400.json"),
        ("SF 19 · Elo 2800 (Rust 1,200)", "arl_pro_ep1_rust_vs_sf2800_s1200.json"),
        ("SF 19 · Elo 2600 (Py 400)", "arl_pro_ep1_vs_sf2600_s400.json"),
        ("Maia3-79M · Elo 2400 (Py 400)", "arl_pro_ep1_vs_maia3_2400_s400.json"),
        ("Maia3-79M · Elo 2600 (Py 400)", "arl_pro_ep1_vs_maia3_2600_s400.json"),
        ("SF 19 · Elo 2400 (Py 400)", "arl_pro_ep1_vs_sf2400_s400.json"),
        ("SF 19 · Elo 2200 (Py 400)", "arl_pro_ep1_vs_sf2200_s400.json"),
    ]
    m_labels, wins_pct, draws_pct, losses_pct, score_texts = [], [], [], [], []
    for lbl, fname in match_specs:
        d = json.loads((BENCH / fname).read_text(encoding="utf-8"))
        n = d["games"]
        m_labels.append(lbl)
        wins_pct.append(100.0 * d["wins"] / n)
        draws_pct.append(100.0 * d["draws"] / n)
        losses_pct.append(100.0 * d["losses"] / n)
        score_texts.append(f"{d['score_pct']:.0f}%  ({d['wins']}W-{d['draws']}D-{d['losses']}L)")

    y = np.arange(len(m_labels))
    wp = np.array(wins_pct)
    dp = np.array(draws_pct)
    lp = np.array(losses_pct)

    ax2.barh(y, wp, color=GREEN, edgecolor=PANEL, height=0.62, label="Win")
    ax2.barh(y, dp, left=wp, color=AMBER, edgecolor=PANEL, height=0.62, label="Draw")
    ax2.barh(y, lp, left=wp + dp, color=RED, edgecolor=PANEL, height=0.62, label="Loss")

    for i, st in enumerate(score_texts):
        ax2.text(102.0, y[i], st, va="center", ha="left", fontsize=8.8, fontweight="bold", color=TEXT)

    ax2.set_title("Arl-1 Pro (25.78M) Official Match Scores", fontsize=13.5, fontweight="bold", color=TEXT, pad=14)
    ax2.set_xlabel("Percentage of 10-Game Paired Matches", fontsize=10.5, color=MUTED)
    ax2.set_yticks(y)
    ax2.set_yticklabels(m_labels, fontsize=9.1, color=TEXT)
    ax2.set_xlim(0, 134)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.grid(axis="x", color=BORDER, linewidth=0.7, alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        handles=[Patch(color=GREEN, label="Win"), Patch(color=AMBER, label="Draw"), Patch(color=RED, label="Loss")],
        loc="lower center",
        bbox_to_anchor=(0.38, -0.19),
        ncol=3,
        frameon=False,
        fontsize=9.0,
    )

    fig.suptitle(
        "PayTrizz Research  |  Arl-1 Chessformer Benchmarks (350 Official Games, temp=0.0)",
        fontsize=15.5,
        fontweight="bold",
        color=GOLD_SOFT,
        y=0.965,
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.84, bottom=0.22, wspace=0.40)

    out = ASSETS / "arl1_benchmarks.png"
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"[Asset] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def _render_svg_to_pil(svg_text: str, size_px: int) -> Image.Image:
    doc = fitz.open(stream=svg_text.encode("utf-8"), filetype="svg")
    page = doc[0]
    scale = size_px / page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def generate_sf3000_win_gif() -> Path:
    pgn_path = BENCH / "arl_pro_ep1_rust_vs_sf3000_s1200.pgn"
    with pgn_path.open("r", encoding="utf-8") as f:
        game = chess.pgn.read_game(f)
    assert game is not None, "Could not read Game 1 from SF-3000 PGN"

    moves = list(game.mainline_moves())
    board = game.board()
    board_px = 420
    W, H = 480, 566

    f_hdr = _load_font(16, bold=True)
    f_sub = _load_font(12, bold=False)
    f_mv = _load_font(16, bold=True)
    f_tag = _load_font(12, bold=True)

    frames: list[Image.Image] = []
    durations: list[int] = []

    def make_frame(b: chess.Board, last_mv: chess.Move | None, label: str, sub_lbl: str, is_mate: bool = False) -> Image.Image:
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, 4], fill=GOLD)

        # Header
        d.text((22, 16), "Arl-1 Pro  vs  Stockfish 19 (Elo 3000)", font=f_hdr, fill=TEXT)
        d.text((22, 40), "Rust MCTS 1,200 sims  |  Italian Game  |  Result: 1-0", font=f_sub, fill=GOLD_SOFT)

        # Board SVG -> PIL
        check_sq = b.king(b.turn) if b.is_check() else None
        fill_map = {check_sq: "#DC2626"} if check_sq is not None else {}
        svg = chess.svg.board(
            b,
            size=board_px,
            lastmove=last_mv,
            fill=fill_map,
            coordinates=True,
            colors={
                "square light": "#E6D8B8",
                "square dark": "#5D7A68",
                "square light lastmove": "#E5D36A",
                "square dark lastmove": "#A5A83A",
            },
        )
        b_img = _render_svg_to_pil(svg, board_px)
        bx = (W - board_px) // 2
        by = 68
        d.rectangle([bx - 2, by - 2, bx + board_px + 2, by + board_px + 2], outline=GOLD if is_mate else BORDER, width=2)
        canvas.paste(b_img, (bx, by))

        # Footer
        fy = by + board_px + 14
        badge_bg = "#14532D" if is_mate else CARD
        badge_bd = GREEN if is_mate else BORDER
        d.rounded_rectangle([22, fy, W - 22, fy + 48], radius=8, fill=badge_bg, outline=badge_bd, width=1)
        d.text((38, fy + 13), label, font=f_mv, fill=TEXT if not is_mate else "#BBF7D0")
        sw = d.textlength(sub_lbl, font=f_tag)
        d.text((W - 38 - sw, fy + 16), sub_lbl, font=f_tag, fill=GOLD_SOFT if not is_mate else "#86EFAC")
        return canvas

    # Initial frame
    frames.append(make_frame(board, None, "Start Position", "paytrizz.com"))
    durations.append(700)

    # Render every move up to checkmate
    total = len(moves)
    for i, mv in enumerate(moves):
        ply = i + 1
        mnum = (i // 2) + 1
        san = board.san(mv)
        is_white = board.turn == chess.WHITE
        board.push(mv)
        is_mate = board.is_checkmate()
        mv_txt = f"{mnum}. {san}" if is_white else f"{mnum}... {san}"
        if is_mate:
            lbl = f"{mv_txt}  CHECKMATE!"
            sub = "Arl-1 Pro Wins (1-0)"
            dur = 2800
        else:
            lbl = f"Move {mv_txt}"
            sub = "White: Arl-1 Pro" if is_white else "Black: SF19-3000"
            # Hold slightly longer on opening/tactical climax
            dur = 260 if i >= total - 10 else 140
        frames.append(make_frame(board, mv, lbl, sub, is_mate=is_mate))
        durations.append(dur)

    # Save crisp preview PNG of final checkmate frame
    frames[-1].save(PREVIEW_PNG, format="PNG")

    # Shared quantized palette keeps GIF ultra-crisp & tiny
    palette_src = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q_frames = [fr.quantize(palette=palette_src, dither=Image.Dither.NONE) for fr in frames]

    out = ASSETS / "arl1_pro_vs_sf3000_win.gif"
    q_frames[0].save(
        out,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"[Asset] Saved {out} ({out.stat().st_size / (1024*1024):.2f} MB, {len(q_frames)} frames)")
    return out


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    generate_banner()
    generate_benchmark_chart()
    generate_sf3000_win_gif()


if __name__ == "__main__":
    main()
