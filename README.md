# Balatro Gold Stake AI (`solver_v4`)

基于**物理快模拟 + 四架构异构神经网络（V4.1 Joint Value & Dueling Q）+ 概率树搜索**的小丑牌（Balatro）金注 AI，全程**零手写禁牌表**。

在黄牌组金注（`b_yellow`, Stake 8）纯随机无固定种子环境下：
- **400 局独立随机种子盲测**：**`247 / 400 (61.75%)`**（分桶 `VAL 60/100`、`BLD0 61/100`、`BLD1 126/200`）
- **100 局真机实测（8 路 `Balatro.exe` 并行，20x 倍速）**：**`66 / 100 (66.00%)`**（95% CI `[56.28%, 74.54%]`，零通信报错，零 Ante 1 暴毙，75 局进入 Ante 8 Boss 且终局胜率 `88.0%`，单店平均思考 `188 ms`）

> **免责与版权说明**：本仓库仅包含开源 AI 求解器、强化学习推理代码、Lovely 桥接插件脚本与约 `47 MB` 开源神经网络权重，**不包含** Balatro 游戏本体及任何版权资源；运行实机对战需自行在 Steam 购买并安装正版 Balatro。

---

## 核心架构原理

1. **物理快模拟兜底眼下战力（`balatro_ai/engine/` & `balatro_ai/solver_v2/fast_sim.py`）**
   - 对下一关盲注执行 16 次蒙特卡洛抽牌模拟，精确评估当前阵容的过关概率与预期得分。
2. **四架构异构神经网络评估长期胜率（`balatro_ai/solver_v4/net_v4.py`）**
   - 并行集成 4 套互补 Transformer 结构（总权重仅 `47.0 MB`）：
     - `v4_deep128`（6 层深窄等变网络，7.59 MB）
     - `v4_eq160`（5 层等变网络，10.64 MB）
     - `v4_sw192`（4 层 SwiGLU，13.69 MB）
     - `v4_wide224`（3 层宽幅 SwiGLU + FiLM，15.10 MB）
   - 单次前向输出 `v_fast`（无模拟快估）、`v_cond`（条件战斗胜率）、`v_shop`（商店估值）、48 合法动作槽位的 Dueling `Q_θ` 与 `policy` 先验。
3. **商店 / 卡包 / 盲注概率树搜索（`balatro_ai/solver_v4/search_v4.py`）**
   - 商店重随抽样 20 次、卡包抽样 16 次，融合树搜索备份价值、Dueling `Q_θ`（`q_weight=0.40`）与极轻策略先验（`pol_weight=0.005`），并在 Ante 8 Boss 处退火对齐局内物理。
4. **低延迟本地推理架构（`balatro_ai/solver_v4/gpu_server_v4.py`）**
   - 单窗观战**纯 CPU 即可运行**；多路并行评测支持通过共享内存微批服务由单进程本地 CUDA 显卡统一做 FP16 推理（工作进程 `0 MB` 显存占用）。

---

## 演进与实测成绩（黄牌组金注 `b_yellow`, Stake 8）

| 里程碑版本 | 400 局独立随机盲测 | 100 局真机实测 | 单店平均耗时 |
|---|---:|---:|---:|
| V2 冠军（单步 ValueNet） | `203 / 400 (50.75%)` | — | `105 ms` |
| V3-Iter2（策略 + GRPO） | `229 / 400 (57.25%)` | `70 / 100 (70.0%)` | `119 ms` |
| V4-Iter1 + W16 | `237 / 400 (59.25%)` | — | `356 ms` |
| **V4-Iter3-Clean + W18.1（本仓库内置冠军）** | **`247 / 400 (61.75%)`** | **`66 / 100 (66.0%)`** | **`188 ms`（实机）** |

---

## 快速上手（四步接管真机）

### 1. 克隆仓库并安装 Python 依赖

```bash
git clone https://github.com/aermjue/balatro-gold-stake-ai.git
cd balatro-gold-stake-ai
pip install -r requirements.txt
```

> 可选提速：如需 Cython 加速物理快模拟，安装 `cython` 与 C 编译器后执行 `python balatro_ai/engine/build_fast_core.py`（未编译时自动回退至纯 Python 等价实现 `py_fast_core.py`）。

### 2. 安装桥接 Mod（Lovely）

1. 为 Balatro 安装 [Lovely Injector](https://github.com/ethangreen-dev/lovely-injector)。
2. 将本仓库 `balatro_ai/mod/` 下的 3 个文件（`bot_bridge.lua`、`json.lua`、`lovely.toml`）复制到游戏 Mod 目录：
   - Windows：`%APPDATA%\Balatro\Mods\BalatroAIBridge\`

### 3. 单窗口接管实机观战（CPU 即可运行）

先正常启动 Balatro 游戏（Mod 默认监听 `127.0.0.1:12346`），然后运行：

```powershell
$env:BALATRO_AI_FAST_SIM = "0"
python -m balatro_ai.runner `
  --deck b_yellow --stake 8 --speed 20x --solver v4 `
  --q-weight 0.40 --pol-weight 0.005 --v-shop-leaf-weight 0.0 `
  --value-model "balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_deep128.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_eq160.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_sw192.pt,balatro_ai/solver_v4/checkpoints/v4_gold_iter3_clean_v4_wide224.pt@P0.0"
```

> 默认会自动切换到 **3 号独立存档（`AI_BOT`）**，不会影响你的 1 号主存档进度。

### 4. 多路平铺实机百局评测（支持本地显卡微批加速）

将 `scripts/` 配合本地 Balatro 安装路径启动多窗口集群后，执行：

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

## 目录说明

- `balatro_ai/solver_v4/`：V4.1 独立神经网络、特征编码、动作空间、概率树搜索、纯 Bellman 局内战斗决策及内置 4 架构冠军权重（`checkpoints/`）
- `balatro_ai/solver_v2/`：核心状态编码、蒙特卡洛快模拟（`fast_sim.py`）与牌局转移物理
- `balatro_ai/engine/`：精确算分引擎、牌型识别与可选 Cython 加速源码
- `balatro_ai/mod/`：Balatro Lovely TCP 桥接插件（`bot_bridge.lua`）
- `balatro_ai/runner.py` & `scripts/run_live_cluster_bench.py`：单窗与多路并发实机运行入口
- `balatro_ai/tests/`：核心物理、算分与求解器回归测试集

---

## 下一步优化方向

- 消除空位误卖战力小丑的因果混杂偏差，压低前 3 底注无谓阵亡
- 补齐大理石配全息、窃贼遇单手盲注等极端局内快模拟物理
- 强化底注 5–7 后期乘算倍率与防紫罗兰大杯保险（导演剪辑券、摔跤手、骨头先生）的跨关规划
- 从黄牌组扩展至全牌组联合泛化训练
