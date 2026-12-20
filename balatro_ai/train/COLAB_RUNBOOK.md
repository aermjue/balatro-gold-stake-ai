# Balatro AI — Pure-RL Google Colab Runbook (`b_yellow` Gold Stake)

Train `BalatroShopTransformer` with **Free-Space PPO (`--bc-games 0`)** in `FreeShopEnv` without touching shop heuristics.

---

## 0. Colab Compute-Unit & Concurrency Economics

> **Critical:** Over **95%** of Shop PPO runtime is CPU self-play inside `sim/env.py` + `solver/hand_solver.py` (`BALATRO_AI_RL_FAST=1` during training rollouts; full `BALATRO_AI_FAST_SIM=1` during held-out validation). Updating the ~600k-param Transformer takes `< 0.5s` on T4 GPU or `~2–3s` on an 8-core CPU.
> - **Best value:** **High-RAM CPU** (e.g., 8 vCPU, lowest CU/hr) or **T4 GPU High-RAM** (~8 vCPU, moderate CU/hr). **Avoid A100/L4** — an A100 sits 99% idle waiting on CPU rollouts while burning ~10x compute units.
> - **Parallel VMs:** Colab accounts typically allow ~2–5 concurrent runtimes (not 10). Instead of duplicate runs, give each runtime a distinct `--run-tag`, `--seed-offset`, and checkpoint path on Google Drive so you can sweep seeds/hyperparams in parallel without filename collisions.
> - **Crash-safe Resume:** Every `--save-every` updates writes `<out>.latest.pt` atomically (model + AdamW + counters) plus `<out>.metrics.jsonl`. Re-running the same cell with `--resume <out>.latest.pt` picks up seamlessly after Colab disconnects.

---

## 1. Mount Google Drive, Unzip Project & Inspect CPU (Colab Cell 1)

```python
from google.colab import drive
drive.mount('/content/drive')

!rm -rf /content/balatro_proj && mkdir -p /content/balatro_proj
!unzip -q /content/drive/MyDrive/balatro_ai.zip -d /content/balatro_proj

%cd /content/balatro_proj
!python -c "import os, torch; print('CPUs:', os.cpu_count(), '| CUDA:', torch.cuda.is_available())"
!nproc && free -h
```

---

## 2. 30-Second Throughput Sanity Check (Colab Cell 2)

```bash
python -u -m balatro_ai.train.train_shop_rl \
  --deck b_yellow --stake 8 \
  --bc-games 0 \
  --ppo-updates 1 --games-per-update 16 --val-games 0 \
  --out /tmp/sanity_shop.pt
```

Check the printed `games/s` rate and verify no import or worker errors appear before launching long Drive runs.

---

## 3. Long Resumable Pure-RL Training on Drive (Colab Cell 3)

### Primary VM (`vm1` — Pure RL baseline)

```bash
python -u -m balatro_ai.train.train_shop_rl \
  --deck b_yellow --stake 8 \
  --bc-games 0 \
  --ppo-updates 400 --games-per-update 128 --val-games 60 \
  --eval-every 5 --save-every 5 \
  --lr 3e-4 --gamma 0.995 --ent-coef-start 0.025 --ent-coef-end 0.005 \
  --d-model 128 --nhead 4 --dim-ff 256 --num-layers 3 \
  --run-tag vm1 --seed-offset 0 \
  --resume /content/drive/MyDrive/balatro_ckpts/pure_vm1.latest.pt \
  --out /content/drive/MyDrive/balatro_ckpts/pure_vm1.pt
```

### Parallel Sweep Variants (for additional Colab runtimes)

| Runtime | `--run-tag` | `--seed-offset` | Hyperparam / Mode Difference | `--out` / `--resume` Base |
| :--- | :--- | :--- | :--- | :--- |
| VM 1 | `vm1` | `0` | Pure RL baseline (`lr=3e-4`, `ent 0.025 -> 0.005`) | `/content/drive/MyDrive/balatro_ckpts/pure_vm1` |
| VM 2 | `vm2` | `10000` | Higher exploration (`lr=4e-4`, `ent 0.035 -> 0.008`) | `/content/drive/MyDrive/balatro_ckpts/pure_vm2` |
| VM 3 | `vm3` | `20000` | Conservative (`lr=2e-4`, `gamma=0.998`, `games-per-update 192`) | `/content/drive/MyDrive/balatro_ckpts/pure_vm3` |
| VM 4 | `vm4` | `30000` | Light BC sanity control (`--bc-games 40 --bc-epochs 2`) | `/content/drive/MyDrive/balatro_ckpts/bc40_vm4` |

> Tip: If an earlier run finishes `400` updates and keeps climbing, increase `--ppo-updates 800` with the exact same `--resume` path to continue without losing optimizer state.

---

## 4. Plot Training & Validation Curves from Drive (Colab Cell 4)

```python
import json, glob
import matplotlib.pyplot as plt

paths = sorted(glob.glob('/content/drive/MyDrive/balatro_ckpts/*.metrics.jsonl'))
fig, axes = plt.subplots(2, 2, figsize=(13, 8))

for p in paths:
    rows = [json.loads(line) for line in open(p, encoding='utf-8') if line.strip()]
    if not rows:
        continue
    name = p.rsplit('/', 1)[-1].replace('.metrics.jsonl', '')
    games = [r['total_games'] for r in rows]
    axes[0, 0].plot(games, [r['rollout']['avg_ante'] for r in rows], alpha=0.5, label=f'{name} rollout')
    val_rows = [r for r in rows if r.get('val')]
    if val_rows:
        vg = [r['total_games'] for r in val_rows]
        axes[0, 0].plot(vg, [r['val']['avg_ante'] for r in val_rows], marker='o', label=f'{name} VAL')
        axes[0, 1].plot(vg, [r['val']['win_rate'] * 100 for r in val_rows], marker='o', label=name)
        axes[1, 0].plot(vg, [r['val']['a5_plus_rate'] * 100 for r in val_rows], marker='o', label=name)
    axes[1, 1].plot(games, [r['entropy'] for r in rows], label=f'{name} ent')

axes[0, 0].set_title('Avg Ante (Rollout vs Full-Fidelity VAL)')
axes[0, 1].set_title('VAL Win Rate (%)')
axes[1, 0].set_title('VAL Ante 5+ Rate (%)')
axes[1, 1].set_title('Policy Entropy')
for ax in axes.flat:
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
```

---

## 5. Local Windows A/B & Live `Balatro.exe` Verification

Download the best `.pt` into `balatro_ai/train/checkpoints/` and run from `f:\SteamLibrary\steamapps\common\Balatro`:

```powershell
# Paired fixed-seed A/B comparison against heuristic baseline
python -m balatro_ai.tools.parity_ci --ab-seeds --deck b_yellow --runs 60 `
  --policy-a heuristic --policy-b shop_policy:balatro_ai/train/checkpoints/pure_vm1.pt

# Live Balatro.exe Gold Stake benchmark
python -u -m balatro_ai.runner --benchmark --decks b_yellow --runs 30 --seed-prefix ABY --speed turbo `
  --shop-policy balatro_ai/train/checkpoints/pure_vm1.pt
```

---

## Appendix: Optional Rust Engine Reference Parity CI

> Note: `azazo1/balatro` Rust bindings (`balatro_engine`) only act as a scoring/seed reference check inside `parity_ci.py` — they do **not** export Shop/Joker/Deck state and do **not** accelerate `FreeShopEnv` PPO rollouts.

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source ~/.cargo/env
pip install -q maturin pytest
python -m balatro_ai.tools.build_rust_engine --test-engine
python -m balatro_ai.tools.parity_ci --all
```
