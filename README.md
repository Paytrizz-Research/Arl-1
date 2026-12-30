<div align="center">

![Arl-1: From-Scratch Chessformer Neural Chess Engine by PayTrizz Research](assets/arl1_banner.png)

# Arl-1: From-Scratch Chessformer Neural Chess Engine

**Open-weight 2026 Chessformer neural chess engine (`Arl-1 Mini`, `Arl-1 Base`, `Arl-1 Pro`) with Batched GPU MCTS in Python and native Rust.**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-PaytrizzResearch%2FArl--1-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/PaytrizzResearch/Arl-1)
[![Lichess BOT](https://img.shields.io/badge/Lichess%20BOT-Paytrizz%20(2378%20Blitz%20%7C%20Top%200.9%25)-22C55E?style=flat-square&logo=lichess&logoColor=white)](https://lichess.org/@/Paytrizz)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Peak Elo](https://img.shields.io/badge/Rust%20MCTS%20Elo-~2%2C938-D4AF37?style=flat-square)](#verified-3-tier-benchmarks-350-official-games)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%20%2B%20SDPA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Rust MCTS](https://img.shields.io/badge/Rust%20MCTS-PyO3%20%2B%20shakmaty-000000?style=flat-square&logo=rust)](rust_mcts/)
[![Games](https://img.shields.io/badge/Benchmarks-350%20Open%20PGNs-22C55E?style=flat-square)](benchmarks/)
[![Website](https://img.shields.io/badge/PayTrizz%20Research-paytrizz.com-D4AF37?style=flat-square)](https://paytrizz.com/models/arl-1)

</div>

**Arl-1** is a family of compact, *from-scratch* neural chess engines built by **[PayTrizz Research](https://paytrizz.com)** (founded by Syahril Haryono) using a 2026 **Chessformer** architecture (Lc0 BT4 / ICLR 2026 style, **zero ResNet/CNN**), trained on high-depth Lichess/Stockfish evaluations and verified across **350 official paired-opening games** against **Stockfish 19** and **Maia3-79M**.

- **Open Weights:** [`PaytrizzResearch/Arl-1`](https://huggingface.co/PaytrizzResearch/Arl-1) (FP32 SafeTensors: `22 MB`, `53 MB`, `98 MB`)
- **Model Card & Research Report:** [paytrizz.com/models/arl-1](https://paytrizz.com/models/arl-1) | [Technical Report](https://paytrizz.com/research/arl-1-training-a-super-gm-chessformer-neural-engine-from-scratch-with-native-rust-mcts)
- **Live Lichess BOT:** [`BOT Paytrizz`](https://lichess.org/@/Paytrizz) (Official non-provisional Blitz **`2,378`**, peak **`2,466`**, **Top 0.9% / `99.1%` percentile**, **`16W-9D-9L`** across 34 rated games, 0 disconnects, zero book & zero tablebase)
- **Best Verified Strength:** **`~2,938 Elo`** vs Stockfish 19 (Rust MCTS 1,200 sims: `70%` unbeaten vs SF 2800, `40%` vs SF 3000), **`~2,868 Elo`** (Python MCTS 400 sims), and **`95%`** (`9W-1D-0L`) vs `Maia3-79M` at max Elo 2600
- **License:** **Apache-2.0** (commercial use permitted with attribution via [`NOTICE`](NOTICE))

---

## Gameplay Proof: `Arl-1 Pro` Defeating Stockfish 19 (Elo 3000)

<div align="center">

![Arl-1 Pro defeating Stockfish 19 Elo 3000 in 87 moves checkmate Qd7#](assets/arl1_pro_vs_sf3000_win.gif)

*Game 1 of our official paired match: `Arl-1 Pro (25.78M, Rust MCTS 1,200 sims)` vs `Stockfish 19 (UCI_Elo=3000)`, Italian Game, **1-0 (`87. Qd7#`)**.*

</div>

<details>
<summary><strong>Click to inspect the complete verified PGN (1-0, 87 moves)</strong></summary>

```pgn
[Event "Arl-Pro Bench vs Stockfish19_Elo3000"]
[Site "?"]
[Date "????.??.??"]
[Round "?"]
[White "Arl-Pro"]
[Black "Stockfish19_Elo3000"]
[Result "1-0"]
[Opening "Italian"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. e5 d5 7. Bb5 Nd7 8. cxd4 Bb4+ 9. Nc3 Nb6 10. Bg5 f6 11. exf6 gxf6 12. Bh4 O-O 13. O-O Bg4 14. h3 Bd7 15. Bd3 Be8 16. Ne5 Qe7 17. Nxc6 bxc6 18. Re1 Qg7 19. Bg3 Kh8 20. Qf3 Bd6 21. Ne2 Nc4 22. Bxc4 dxc4 23. Bxd6 cxd6 24. Nf4 Rg8 25. b3 cxb3 26. axb3 a6 27. Re3 a5 28. Rae1 Qf8 29. Ne6 Qh6 30. d5 Bh5 31. Qf5 c5 32. Nf4 Bf7 33. Re7 Rg7 34. Ne6 Bxe6 35. Qxe6 Rxe7 36. Qxe7 f5 37. Re6 Qc1+ 38. Kh2 Qf4+ 39. Kh1 Kg8 40. Re3 Qh6 41. Qd7 Rf8 42. Kh2 Kh8 43. Kg1 Rf6 44. Qd8+ Rf8 45. Qxa5 Qg7 46. Qa4 Rg8 47. g3 Qg5 48. Rf3 Qf6 49. Qf4 Re8 50. Qxf5 Re1+ 51. Kg2 Qxf5 52. Rxf5 Kg7 53. g4 Re4 54. Kg3 Rd4 55. h4 Rd3+ 56. Rf3 Rxd5 57. Re3 Kf7 58. h5 Rd1 59. g5 Rc1 60. Rf3+ Ke7 61. Rf6 d5 62. Rh6 d4 63. Rxh7+ Ke8 64. Kf4 c4 65. bxc4 Rxc4 66. h6 d3+ 67. Ke3 Rg4 68. Rg7 Kf8 69. Kxd3 Rb4 70. Ke3 Ra4 71. f4 Ra1 72. Ke4 Rh1 73. Kf5 Rb1 74. Kg6 Rb8 75. Kh7 Rd8 76. g6 Ke8 77. Rf7 Rd2 78. f5 Rf2 79. Kg7 Rxf5 80. Rxf5 Kd8 81. h7 Kc7 82. h8=Q Kc6 83. Qc8+ Kb6 84. Qb8+ Kc6 85. Qb5+ Kc7 86. Rf7+ Kd8 87. Qd7# 1-0
```

Source: [`benchmarks/arl_pro_ep1_rust_vs_sf3000_s1200.pgn`](benchmarks/arl_pro_ep1_rust_vs_sf3000_s1200.pgn)

</details>

---

## Visual Benchmark Summary

![Arl-1 Elo Scaling and Stockfish 19 / Maia3-79M Official Match Benchmarks](assets/arl1_benchmarks.png)

---

## Model Family

| Model | Layers × `d_model` × Heads | Params | Training Data | `val_loss` | Top-1 / Top-3 | Value MSE | Weights (FP32 SafeTensors) |
|---|---:|---:|---|---:|---:|---:|---|
| **`Arl-1 Mini`** | `6L × 256d × 8H` | `5.84M` | `0.54M` pos (Lichess PGN `Elo≥2000`, 8 ep) | `2.8479` | `50.26%` / `78.18%` | `0.0397` | `arl-1-mini.safetensors` (`22.29 MB`) |
| **`Arl-1 Base`** | `10L × 320d × 8H` | `14.00M` | `3.04M` pos (`stage1 + 2.5M` SF `depth≥22`, 3 ep) | `2.7063` | `48.41%` / `77.94%` | `0.0214` | `arl-1-base.safetensors` (`53.43 MB`) |
| **`Arl-1 Pro`** | `12L × 384d × 12H` | `25.78M` | `20.54M` pos (`stage1 + 20M` SF `depth≥22`, 1 ep) | **`2.4761`** | **`51.58%` / `81.31%`** | **`0.0174`** | `arl-1-pro.safetensors` (`98.37 MB`) |

Download weights from Hugging Face: **[`PaytrizzResearch/Arl-1`](https://huggingface.co/PaytrizzResearch/Arl-1)**.

---

## Architecture (Zero ResNet, 2026 Chessformer)

- **Canonical Input (`20 × 8 × 8` → `64` square tokens):** vertically mirrored when Black to move (`sq ^ 56`), 12 piece planes + 4 castling planes + en passant + `rule50/100` + `repetition` + constant ones.
- **Trunk:** Pre-RMSNorm Transformer blocks with **QK-Norm**, **SwiGLU FFN** (`d_ff = 2 * d_model`), **2D Relative Position Bias** (`15×15`), and **Compact SmolGen / Geometric Attention Bias (GAB)** with 1 shared projection.
- **Multi-Task Heads:**
  - **Source-Destination Attention Policy Head** (`1,858` canonical moves, including all 66 underpromotions `N/B/R`).
  - **Square-Preserving WDL Value Head** (`[Win, Draw, Loss]`, no mean pooling).
  - **Moves-Left Head (MLH)** predicting remaining plies.
- **Compact Data Format:** Custom **48 bytes/position** binary shard format streamed directly from `.pgn.zst` and `lichess_db_eval.jsonl.zst` with atomic `.tmp -> os.replace` writes and full resume support.

---

## Verified 3-Tier Benchmarks (350 Official Games)

All matches use the 10-opening balanced suite in [`scripts/bench_stockfish.py`](scripts/bench_stockfish.py) (playing both White and Black, `temperature=0.0`). Every `.json` and `.pgn` file is published openly in [`benchmarks/`](benchmarks/).

### 1. `Arl-1 Pro` (`25.78M`, 1 Epoch, 0 Tactical Puzzles)

| Tier / Backend | Sims | Opponent | W / D / L | Score | Est. Elo | Avg ms/move | Avg NPS |
|---|---:|---|---:|---:|---:|---:|---:|
| **Pure Model (`0-Search`)** | `1` | Stockfish 19 (`2000` / `2200`) | `1-4-5` / `2-5-3` | `30%` / `45%` | **`~2,009`** *(1,853 / 2,165)* | `67.0 ms` | `15` |
| **Pure Model (`0-Search`)** | `1` | `Maia3-79M` (`2400` / `2600`) | `2-3-5` / `0-4-6` | `35%` / `20%` | *(`-108` / `-241` diff)* | `99.8 ms` | `10` |
| **Python MCTS** | `400` | `Maia3-79M` (`2400` / `2600`) | `8-2-0` / **`9-1-0`** | `90%` / **`95%`** | *(`+382` / `+512` diff)* | `1,124 ms` | `440` |
| **Python MCTS** | `400` | Stockfish 19 (`2200` / `2400`) | **`10-0-0`** / **`10-0-0`** | **`100%` / `100%`** | `3,000+` *(cap)* | `905 ms` | `462` |
| **Python MCTS** | `400` | Stockfish 19 (`2600`) | **`7 / 3 / 0`** | **`85.0%`** | **`2,901.3`** | `875.9 ms` | `551` |
| **Python MCTS** | `400` | Stockfish 19 (`2800`) | **`3 / 5 / 2`** | **`55.0%`** | **`2,834.9`** | `878.7 ms` | `704` |
| **Rust MCTS** *(b=32)* | `400` | Stockfish 19 (`2600`) | `2 / 5 / 3` | `45.0%` | `2,565.1` | **`388.5 ms`** | `6,594` |
| **Rust MCTS** *(b=32)* | **`1,200`** | **Stockfish 19 (`2800`)** | **`4 / 6 / 0`** | **`70.0%`** *(unbeaten)* | **`2,947.2`** | `1,091.2 ms` | **`11,813`** |
| **Rust MCTS** *(b=32)* | **`1,200`** | **Stockfish 19 (`3000`)** | **`1 / 6 / 3`** | **`40.0%`** | **`2,929.6`** | `1,132.4 ms` | `1,215` |

### 2. Scaling Across `Arl-1` Sizes (RTX 4060 Laptop GPU)

| Model | Params | Data | `0-Search` Elo | MCTS (`400 sims`) vs SF 19 | vs `Maia3-79M` (400 sims) |
|---|---:|---|---:|---|---|
| **`Arl-1 Mini`** | `5.84M` | `0.54M` pos | `1,392.5` *(vs SF 1500)* | **`1,740.8`** (`80%` vs SF 1500) | `70%` / `75%` / `65%` vs `1100/1400/1600` |
| **`Arl-1 Base`** | `14.00M` | `3.04M` pos | `~1,731` *(1,653 / 1,809)* | **`2,581.7`** (`90%` vs SF 2200) | `90%` / `95%` / `90%` vs `1900/2200/2400` |
| **`Arl-1 Pro`** | `25.78M` | `20.54M` pos | **`~2,009`** *(1,853 / 2,165)* | **`~2,868`** (`85%` vs SF 2600, `55%` vs SF 2800) | **`90%` / `95%`** vs `2400/2600` |

### 3. Optional Rust MCTS Cold-Cache Speedup (`batch_size=32`, RTX 4060)

| Model | Sims | Python MCTS | Rust MCTS (`arl_mcts_rs`) | Speedup |
|---|---:|---:|---:|---:|
| **`Arl-1 Mini`** | `400` / `1600` | `1,021` / `1,204 NPS` | **`1,730` / `1,890 NPS`** | **`1.69×` / `1.57×`** |
| **`Arl-1 Base`** | `400` / `1600` | `708` / `717 NPS` | **`1,105` / `1,170 NPS`** | **`1.56×` / `1.63×`** |
| **`Arl-1 Pro`** | `400` / `1600` | `669` / `695 NPS` | **`916` / `1,003 NPS`** | **`1.37×` / `1.44×`** |

### 4. Live Lichess BOT Verification (`BOT Paytrizz`)

Live rated matches running pure **`Arl-1 Pro` (`25.78M`) + Native Rust MCTS** (`--max-sims 4500`, dynamic UCI time management, zero opening book, zero Syzygy tablebase) on **https://lichess.org/@/Paytrizz** ([Blitz stats](https://lichess.org/@/Paytrizz/perf/blitz)):

- **Official Non-Provisional Blitz Rating:** **`2,378`** (`2,378.39`, `RD=85.0`)
- **Official Peak Rating:** **`2,466`** (initial provisional peak `2,596?`)
- **Global Blitz Percentile:** **`99.1%`** (**Top 0.9%** of Lichess Blitz players)
- **Rated Record (`3+2`):** **`16W - 9D - 9L`** (`60.3%` score) across `34` rated games vs **`2,253`** avg BOT rating, **`0` disconnects**, max loss streak **`1`**
- **Notable Games:** 2 wins vs `RadianceEngine (2484 & 2482)` (Rust NNUE), 2 wins vs `likeawizard-bot (2277 & 2273)`, 27-move checkmate (`27. Rxd8#`) vs `maia9 (1545)`, and an 82-move draw vs `duchessAI (2705)` (C++ Alpha-Beta NNUE)

---

## Quickstart

### Repository Layout (Python MCTS & Native Rust MCTS)
- **Python Batched GPU MCTS:** [`src/arl_chess/search/mcts.py`](src/arl_chess/search/mcts.py)
- **Rust MCTS Python Wrapper:** [`src/arl_chess/search/rust_mcts.py`](src/arl_chess/search/rust_mcts.py)
- **Native Rust MCTS Crate (`PyO3` + `shakmaty`):** [`rust_mcts/`](rust_mcts/) (`src/lib.rs`, `src/mcts.rs`, `src/encoding.rs`, `src/moves.rs`)
- **UCI & Lichess BOT Runners:** [`scripts/arl_uci.py`](scripts/arl_uci.py), [`scripts/lichess_bot.py`](scripts/lichess_bot.py)

### 1. Install
```bash
git clone https://github.com/Paytrizz-Research/Arl-1.git
cd Arl-1
pip install -e ".[web]"
```

### 2. Optional: Build Native Rust Batched MCTS (`arl_mcts_rs`)
Requires Rust (`rustup`) and `maturin`:
```bash
pip install maturin
cd rust_mcts && maturin develop --release && cd ..
```

### 3. Run Any Tier (`0-Search`, Python MCTS, or Rust MCTS)
```python
import chess
from huggingface_hub import hf_hub_download
from arl_chess.search import BatchedMCTS, MCTSConfig, NeuralEvaluator, RustBatchedMCTS

weights = hf_hub_download("PaytrizzResearch/Arl-1", "arl-1-pro.safetensors")
hf_hub_download("PaytrizzResearch/Arl-1", "arl-1-pro.json")

ev = NeuralEvaluator(weights)
board = chess.Board()

# Option A: Pure base model (0-search, no MCTS)
res = ev.evaluate_batch([(board, 0)])[0]
best_0s = max(res.priors, key=res.priors.get)
print("0-search:", board.san(best_0s), "WDL:", res.wdl)

# Option B: Python MCTS
py_mcts = BatchedMCTS(ev, MCTSConfig(simulations=400, batch_size=16))
print("Python MCTS:", py_mcts.search(board).best_move_san)

# Option C: Rust MCTS (requires arl_mcts_rs)
rs_mcts = RustBatchedMCTS(ev, MCTSConfig(simulations=1200, batch_size=32))
print("Rust MCTS:", rs_mcts.search(board).best_move_san)
```

### 4. UCI Engine, Lichess BOT & Web Studio
```bash
# UCI engine with dynamic clock time management (--backend python | rust | auto)
python scripts/arl_uci.py --checkpoint arl-1-pro.safetensors --simulations 400 --backend auto

# Run as a live Lichess BOT with native Rust MCTS (requires a fresh BOT account + lip_ token)
python scripts/lichess_bot.py --upgrade-to-bot
python scripts/lichess_bot.py --backend rust --max-sims 4500 --auto-match --rated

# Arl Chess Studio Web UI (http://127.0.0.1:8000)
ARL_CHECKPOINT=arl-1-pro.safetensors uvicorn arl_chess.web.app:app --host 127.0.0.1 --port 8000
```

---

## FAQ

**Can Arl-1 run without Rust?**
Yes. The neural weights (`.safetensors` and `.pt`) are completely standalone. You can run pure `0-search` PyTorch inference (`~2,009 Elo` on `Arl-1 Pro`) or pure Python Batched GPU MCTS (`~2,868 Elo` at 400 sims) with zero Rust installation. Native Rust MCTS (`arl_mcts_rs`) is an optional speed layer.

**How does Arl-1 compare to Maia3-79M and Leela Chess Zero (Lc0)?**
`Maia3-79M` is a behavioral model trained to mimic human play without search (`0-search`), so we report both modes honestly: in `0-search`, `Maia3-79M` currently leads `Arl-1 Pro` (`65%`/`80%` at `2400/2600`), while with MCTS 400 sims `Arl-1 Pro` defeats `Maia3-79M 2600` (`9W-1D-0L`, `95%`) with 3× fewer parameters. Compared to Lc0, `Arl-1` adopts a compact BT4/Chessformer design trained leanly from scratch rather than across distributed self-play clusters.

**Can Arl-1 be used commercially?**
Yes, under **Apache-2.0**. Redistributions and commercial derivative works must retain [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) and clearly attribute **PayTrizz Research (`https://paytrizz.com`)**.

---

## Training & Benchmarking Reproduction

```bash
# Stream Lichess PGN (.pgn.zst) into 48-byte shards (resumable, SIGINT-safe)
python scripts/build_dataset.py --out-dir data/stage1 --max-games 10000 --min-elo 2000

# Stream Lichess Stockfish Evaluations DB (depth >= 22)
python scripts/build_eval_db.py --out-dir data/stage4_eval --max-positions 20000000 --min-depth 22

# Train / resume Arl-1 Pro
python scripts/train.py --config configs/arl_stage4_pro.yaml --resume latest

# Export EMA weights to SafeTensors
python scripts/export_safetensors.py --checkpoint checkpoints/arl_stage4_pro/best.pt --out hf_release/arl-1/arl-1-pro.safetensors

# Run official paired-opening benchmark (python or rust backend)
python scripts/bench_stockfish.py --checkpoint checkpoints/arl_stage4_pro/best.pt --backend rust --opponent stockfish --sf-elo 2800 --simulations 1200 --batch-size 32 --pairs 5
```

---

## License & Citation

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full terms.

```bibtex
@software{paytrizz_arl1_2026,
  title  = {Arl-1: From-Scratch Chessformer Neural Chess Engine},
  author = {Syahril Haryono and PayTrizz Research},
  year   = {2026},
  url    = {https://github.com/Paytrizz-Research/Arl-1}
}
```
