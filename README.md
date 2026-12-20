# Balatro Gold Stake AI (`solver_v4`)

> **Bilingual README (中文 / English)** · [Pure English Version (`README_EN.md`)](README_EN.md)

基于**物理快模拟 + 四架构异构神经网络（V4.1 Joint Value & Dueling Q）+ 概率树搜索**的小丑牌（Balatro）金注 AI，全程**零手写禁牌表**。  
*A Gold Stake Balatro AI built on **fast Monte Carlo combat simulation + a 4-architecture heterogeneous neural ensemble (V4.1 Joint Value & Dueling Q) + probabilistic chance-tree search**, with **zero hand-coded joker ban lists**.*

在黄牌组金注（`b_yellow`, Stake 8）纯随机无固定种子环境下：  
*Evaluated on Yellow Deck Gold Stake (`b_yellow`, Stake 8) under fully unseeded / disjoint random seeds:*

- **400 局独立随机种子盲测**：**`247 / 400 (61.75%)`**（分桶 `VAL 60/100`、`BLD0 61/100`、`BLD1 126/200`）  
  ***400-seed disjoint blind benchmark**: **`247 / 400 (61.75%)`** (splits: `VAL 60/100`, `BLD0 61/100`, `BLD1 126/200`).*
- **100 局真机实测（8 路 `Balatro.exe` 并行，20x 倍速）**：**`66 / 100 (66.00%)`**（95% CI `[56.28%, 74.54%]`，零通信报错，零 Ante 1 暴毙，75 局进入 Ante 8 Boss 且终局胜率 `88.0%`，单店平均思考 `188 ms`）  
  ***100-game live evaluation (8 parallel `Balatro.exe` windows at 20x speed)**: **`66 / 100 (66.00%)`** (95% Wilson CI `[56.28%, 74.54%]`, 0 bridge errors, 0 Ante 1 deaths, 75 runs reaching Ante 8 Boss with an `88.0%` Finisher Boss win rate, and `188 ms` mean shop think time).*

> **免责与版权说明 / Copyright & Disclaimer**  
> 本仓库仅包含开源 AI 求解器、强化学习推理代码、Lovely 桥接插件脚本与约 `47 MB` 开源神经网络权重，**不包含** Balatro 游戏本体及任何版权资源；运行实机对战需自行在 Steam 购买并安装正版 Balatro。  
> *This repository contains only open-source AI solver code, neural inference scripts, the Lovely bridge mod, and ~`47 MB` of trained neural network checkpoints. It includes **no** Balatro binaries or copyrighted game assets; running live matches requires owning an official copy of Balatro.*

---

## 核心架构原理 / Core Architecture

1. **物理快模拟兜底眼下战力 / Fast Combat Simulation for Immediate Survival (`balatro_ai/engine/` & `balatro_ai/solver_v2/fast_sim.py`)**
   - 对下一关盲注执行 16 次蒙特卡洛抽牌模拟，精确评估当前阵容的过关概率与预期得分。  
     *Runs 16 Monte Carlo draw rollouts against the upcoming blind to accurately measure immediate clear probability and expected scoring margin.*

2. **四架构异构神经网络评估长期胜率 / 4-Architecture Heterogeneous Neural Ensemble (`balatro_ai/solver_v4/net_v4.py`)**
   - 并行集成 4 套互补 Transformer 结构（总权重仅 `47.0 MB`）：  
     *Ensembles 4 complementary Transformer architectures in parallel (`47.0 MB` total across all 4 checkpoints):*
     - `v4_deep128`：6 层深窄等变网络（7.59 MB） / *6-layer deep narrow equivariant network (7.59 MB)*
     - `v4_eq160`：5 层等变网络（10.64 MB） / *5-layer equivariant network (10.64 MB)*
     - `v4_sw192`：4 层 SwiGLU 网络（13.69 MB） / *4-layer SwiGLU Transformer (13.69 MB)*
     - `v4_wide224`：3 层宽幅 SwiGLU + FiLM 网络（15.10 MB） / *3-layer wide SwiGLU + FiLM network (15.10 MB)*
   - 单次前向输出 `v_fast`（无模拟快估）、`v_cond`（条件战斗胜率）、`v_shop`（商店估值）、48 合法动作槽位的 Dueling `Q_θ` 与 `policy` 先验。  
     *A single forward pass jointly outputs `v_fast` (fast unconditional win rate), `v_cond` (combat-conditioned win rate), `v_shop` (shop value), 48-slot legal-masked Dueling `Q_θ`, and `policy` priors.*

3. **商店 / 卡包 / 盲注概率树搜索 / Probabilistic Chance-Tree Search (`balatro_ai/solver_v4/search_v4.py`)**
   - 商店重随抽样 20 次、卡包抽样 16 次，融合树搜索备份价值、Dueling `Q_θ`（`q_weight=0.40`）与极轻策略先验（`pol_weight=0.005`），并在 Ante 8 Boss 处退火对齐局内物理。  
     *Expands shop rerolls (20 draws) and booster packs (16 draws) in expectation, blending tree-backed values with Dueling `Q_θ` (`q_weight=0.40`) and a light policy prior (`pol_weight=0.005`), annealing cleanly to exact combat physics at the Ante 8 Boss.*

4. **低延迟本地推理架构 / Low-Latency Local Inference (`balatro_ai/solver_v4/gpu_server_v4.py`)**
   - 单窗观战**纯 CPU 即可运行**；多路并行评测支持通过共享内存微批服务由单进程本地 CUDA 显卡统一做 FP16 推理（工作进程 `0 MB` 显存占用）。  
     *Single-window live play runs smoothly on **CPU alone**; multi-window benchmarking supports a shared-memory microbatch FP16 server on a single local CUDA GPU (`0 MB` VRAM per worker process).*

---

## 演进与实测成绩 / Benchmarks (Yellow Deck, Gold Stake / Stake 8)

| 里程碑版本 / Milestone | 400 局独立随机盲测 / 400-Seed Blind | 100 局真机实测 / 100-Game Live | 单店平均耗时 / Shop Latency |
|---|---:|---:|---:|
| V2 冠军（单步 ValueNet） / *V2 Champ (1-step ValueNet)* | `203 / 400 (50.75%)` | — | `105 ms` |
| V3-Iter2（策略 + GRPO） / *V3-Iter2 (Policy + GRPO)* | `229 / 400 (57.25%)` | `70 / 100 (70.0%)` | `119 ms` |
| V4-Iter1 + W16 | `237 / 400 (59.25%)` | — | `356 ms` |
| **V4-Iter3-Clean + W18.1（内置冠军 / Included Champion）** | **`247 / 400 (61.75%)`** | **`66 / 100 (66.0%)`** | **`188 ms` (live)** |

---

## 快速上手（四步接管真机） / Quick Start (4 Steps to Live Play)

### 1. 克隆仓库并安装 Python 依赖 / Clone & Install Dependencies

```bash
git clone https://github.com/aermjue/balatro-gold-stake-ai.git
cd balatro-gold-stake-ai
pip install -r requirements.txt
```

> 可选提速：如需 Cython 加速物理快模拟，安装 `cython` 与 C 编译器后执行 `python balatro_ai/engine/build_fast_core.py`（未编译时自动回退至纯 Python 等价实现 `py_fast_core.py`）。  
> *Optional speedup: install `cython` and a C compiler, then run `python balatro_ai/engine/build_fast_core.py` (without compilation, the engine automatically falls back to the bit-identical pure-Python `py_fast_core.py`).*

### 2. 安装桥接 Mod / Install the Lovely Bridge Mod

1. 为 Balatro 安装 [Lovely Injector](https://github.com/ethangreen-dev/lovely-injector)。  
   *Install [Lovely Injector](https://github.com/ethangreen-dev/lovely-injector) for Balatro.*
2. 将本仓库 `balatro_ai/mod/` 下的 3 个文件（`bot_bridge.lua`、`json.lua`、`lovely.toml`）复制到游戏 Mod 目录：  
   *Copy the 3 files under `balatro_ai/mod/` (`bot_bridge.lua`, `json.lua`, `lovely.toml`) into your Balatro Mods folder:*
   - Windows: `%APPDATA%\Balatro\Mods\BalatroAIBridge\`

### 3. 单窗口接管实机观战（CPU 即可运行） / Single-Window Live Play (CPU Friendly)

先正常启动 Balatro 游戏（Mod 默认监听 `127.0.0.1:12346`），然后运行：  
*Launch Balatro normally (the mod listens on `127.0.0.1:12346` by default), then run:*

```powershell
$env:BALATRO_AI_FAST_SIM = "0"
python -m balatro_ai.runner `
  --deck b_yellow --stake 8 --speed 20x --solver v4 `
  --q-weight 0.40 --pol-weight 0.005 --v-shop-leaf-weight 0.0 `
  --value-model "balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_deep128.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_eq160.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_sw192.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_wide224.pt@P0.0"
```

> 默认会自动切换到 **3 号独立存档（`AI_BOT`）**，不会影响你的 1 号主存档进度。  
> *Automatically switches to isolated **Profile Slot 3 (`AI_BOT`)** so your main Profile 1 save is never touched.*

### 4. 多路平铺实机百局评测 / Multi-Window 100-Game Live Benchmark (Optional Local GPU)

将 `scripts/` 配合本地 Balatro 安装路径启动多窗口集群后，执行：  
*After launching tiled Balatro worker windows with `scripts/start_live_balatro_cluster.ps1`, run:*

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

## 目录说明 / Repository Layout

- `balatro_ai/solver_v4/`：V4.1 独立神经网络、特征编码、动作空间、概率树搜索、纯 Bellman 局内战斗决策及内置 4 架构冠军权重（`checkpoints/`）  
  *Standalone V4.1 neural architectures, feature encoder, action space, chance-tree search, Bellman in-round combat solver, and the 4 bundled champion checkpoints.*
- `balatro_ai/solver_v2/`：核心状态编码、蒙特卡洛快模拟（`fast_sim.py`）与牌局转移物理  
  *Core state featurizer, Monte Carlo fast combat simulator (`fast_sim.py`), and state transition physics.*
- `balatro_ai/engine/`：精确算分引擎、牌型识别与可选 Cython 加速源码  
  *Exact Balatro hand scoring engine, hand evaluator, and optional Cython accelerator source.*
- `balatro_ai/mod/`：Balatro Lovely TCP 桥接插件（`bot_bridge.lua`）  
  *Lovely TCP bridge mod (`bot_bridge.lua`) for real-time state reading and action execution.*
- `balatro_ai/runner.py` & `scripts/run_live_cluster_bench.py`：单窗与多路并发实机运行入口  
  *Single-window live runner and parallel multi-window benchmark harness.*
- `balatro_ai/tests/`：核心物理、算分与求解器回归测试集  
  *Regression test suite covering scoring, combat physics, transitions, and V4 search.*

---

## 下一步优化方向 / Next Training Directions

- 消除空位误卖战力小丑的因果混杂偏差，压低前 3 底注无谓阵亡  
  *Eliminate confounded open-slot scoring-joker sell bias to cut avoidable Ante 1–3 deaths.*
- 补齐大理石配全息、窃贼遇单手盲注等极端局内快模拟物理  
  *Close remaining fast-sim physics edge cases such as Marble + Hologram scaling and Burglar vs The Needle.*
- 强化底注 5–7 后期乘算倍率与防紫罗兰大杯保险（导演剪辑券、摔跤手、骨头先生）的跨关规划  
  *Strengthen Ante 5–7 scaling xMult planning and anti-Violet-Vessel insurance (Director's Cut, Luchador, Mr. Bones).*
- 从黄牌组扩展至全牌组联合泛化训练  
  *Generalize from Yellow Deck to multi-deck Gold Stake training across all decks.*
