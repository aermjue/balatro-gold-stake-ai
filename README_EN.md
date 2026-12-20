# Balatro Gold Stake AI (`solver_v4`)

> [Bilingual README (中文 / English)](README.md)

A Gold Stake Balatro AI powered by **fast Monte Carlo combat simulation + a 4-architecture heterogeneous neural ensemble (V4.1 Joint Value & Dueling Q) + probabilistic chance-tree search**, with **zero hand-coded joker ban lists**.

Evaluated on Yellow Deck Gold Stake (`b_yellow`, Stake 8) under fully unseeded / disjoint random seeds:
- **400-seed disjoint blind benchmark**: **`247 / 400 (61.75%)`** (splits: `VAL 60/100`, `BLD0 61/100`, `BLD1 126/200`)
- **100-game live evaluation (8 parallel `Balatro.exe` windows, 20x speed)**: **`66 / 100 (66.00%)`** (95% Wilson CI `[56.28%, 74.54%]`, 0 bridge errors, 0 Ante 1 deaths, 75 runs reaching Ante 8 Boss with an `88.0%` Finisher Boss win rate, `188 ms` mean shop think time)

> **Disclaimer**: This repository contains only open-source AI solver code, neural inference scripts, the Lovely TCP bridge mod, and ~`47 MB` of trained neural checkpoints. It contains **no** Balatro binaries or copyrighted game assets. You must own an official copy of Balatro to run live games.

---

## Core Architecture

1. **Fast Combat Simulation (`balatro_ai/engine/` & `balatro_ai/solver_v2/fast_sim.py`)**
   - Runs 16 Monte Carlo draw rollouts against the next blind to quantify immediate survival probability and expected scoring margin.
2. **4-Architecture Heterogeneous Neural Ensemble (`balatro_ai/solver_v4/net_v4.py`)**
   - Ensembles 4 complementary Transformer presets (`47.0 MB` total):
     - `v4_deep128`: 6-layer deep narrow equivariant network (`7.59 MB`)
     - `v4_eq160`: 5-layer equivariant network (`10.64 MB`)
     - `v4_sw192`: 4-layer SwiGLU Transformer (`13.69 MB`)
     - `v4_wide224`: 3-layer wide SwiGLU + FiLM network (`15.10 MB`)
   - Outputs `v_fast` (unconditional win probability), `v_cond` (combat-conditioned win probability), `v_shop` (shop value), 48-slot legal-masked Dueling `Q_θ`, and `policy` priors in a single forward pass.
3. **Probabilistic Chance-Tree Search (`balatro_ai/solver_v4/search_v4.py`)**
   - Evaluates shop actions, booster packs (16 draws), and shop rerolls (20 draws) in expectation, fusing tree-backed values with Dueling `Q_θ` (`q_weight=0.40`) and a light policy prior (`pol_weight=0.005`), annealing to exact combat physics at Ante 8 Boss.
4. **Low-Latency Local Inference (`balatro_ai/solver_v4/gpu_server_v4.py`)**
   - Single-window live play runs cleanly on **CPU alone**; multi-window evaluation uses a shared-memory microbatch FP16 server on a single local CUDA GPU (`0 MB` VRAM in worker processes).

---

## Progression Benchmarks (Yellow Deck, Stake 8)

| Milestone | 400-Seed Disjoint Blind | 100-Game Live (`Balatro.exe`) | Mean Shop Time |
|---|---:|---:|---:|
| V2 Champion (1-step ValueNet) | `203 / 400 (50.75%)` | — | `105 ms` |
| V3-Iter2 (Policy + GRPO) | `229 / 400 (57.25%)` | `70 / 100 (70.0%)` | `119 ms` |
| V4-Iter1 + W16 | `237 / 400 (59.25%)` | — | `356 ms` |
| **V4-Iter3-Clean + W18.1 (Included Champion)** | **`247 / 400 (61.75%)`** | **`66 / 100 (66.0%)`** | **`188 ms` (live)** |

---

## Quick Start

### 1. Clone and install Python dependencies

```bash
git clone https://github.com/aermjue/balatro-gold-stake-ai.git
cd balatro-gold-stake-ai
pip install -r requirements.txt
```

*Optional Cython speedup*: install `cython` + a C compiler and run `python balatro_ai/engine/build_fast_core.py`. Without compilation, the engine automatically falls back to the exact pure-Python implementation `py_fast_core.py`.

### 2. Install the Lovely Bridge Mod

1. Install [Lovely Injector](https://github.com/ethangreen-dev/lovely-injector) for Balatro.
2. Copy the 3 files in `balatro_ai/mod/` (`bot_bridge.lua`, `json.lua`, `lovely.toml`) to your Balatro Mods directory:
   - Windows: `%APPDATA%\Balatro\Mods\BalatroAIBridge\`

### 3. Run Single-Window Live Play (CPU Friendly)

Start Balatro normally (the mod listens on `127.0.0.1:12346`), then run:

```powershell
$env:BALATRO_AI_FAST_SIM = "0"
python -m balatro_ai.runner `
  --deck b_yellow --stake 8 --speed 20x --solver v4 `
  --q-weight 0.40 --pol-weight 0.005 --v-shop-leaf-weight 0.0 `
  --value-model "balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_deep128.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_eq160.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_sw192.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_wide224.pt@P0.0"
```

> Automatically switches to isolated **Profile Slot 3 (`AI_BOT`)** without touching your main Profile 1 save.

### 4. Run 8-Window Parallel 100-Game Benchmark (Optional Local GPU)

```powershell
python scripts/run_live_cluster_bench.py `
  --workers 8 --total-games 100 --fresh `
  --deck b_yellow --stake 8 --speed 20x --solver v4 `
  --gpu-server --gpu-dtype fp16 --gpu-microbatch-ms 0.1 `
  --n-sim-samples 16 --booster-draws 16 --reroll-draws 20 `
  --q-weight 0.40 --pol-weight 0.005 --v-shop-leaf-weight 0.0 --q-temp 0.015 `
  --value-model "v4_gold_iter3_clean_v4_deep128.pt,v4_gold_iter3_clean_v4_eq160.pt,v4_gold_iter3_clean_v4_sw192.pt,v4_gold_iter3_clean_v4_wide224.pt@P0.0" `
  --out-dir "logs/live100_v4_gold"
```

---

## Roadmap

- Eliminate confounded open-slot scoring-joker sell bias to reduce avoidable Ante 1–3 losses.
- Close fast-sim physics edge cases (Marble + Hologram scaling, Burglar vs The Needle).
- Strengthen Ante 5–7 scaling xMult planning and anti-Violet-Vessel insurance (Director's Cut, Luchador, Mr. Bones).
- Generalize training from Yellow Deck to multi-deck Gold Stake play.
