"""TDD tests for V2 Task 8: solver_v2.train_value ExIt collector, trainer, calibrator & CLI."""
from __future__ import annotations

import ast
import random
import subprocess
import sys
from pathlib import Path
from typing import Set

import numpy as np
import pytest

from balatro_ai.engine.cards import ShopItem
from balatro_ai.sim.env import run_headless_game
from balatro_ai.tests.conftest import base_state, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {"balatro_ai.train", "balatro_ai.solver"}


def _imported_modules(py_path: Path) -> Set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_collect_records_strictly_blind_entry_states_no_pre_spend_aliasing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Collect 4 Stake-3 games and verify strict BLIND_ENTRY targets, shapes, and .npz parity."""
    from balatro_ai.solver_v2.benchmarks import make_train_seeds
    from balatro_ai.solver_v2.train_value import collect_blind_entry_dataset

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    out_npz = tmp_path / "d.npz"
    seeds = make_train_seeds(1, 4)
    ds = collect_blind_entry_dataset(
        seeds=seeds,
        deck="b_yellow",
        stake=3,
        model_path="",
        temperature=0.03,
        workers=1,
        out_npz=str(out_npz),
        early_perturb_prob=0.10,
    )
    assert out_npz.exists()
    with np.load(out_npz) as z:
        reloaded = {k: z[k] for k in z.files}
    assert set(ds.keys()) == set(reloaded.keys())
    for k in ds:
        assert np.array_equal(ds[k], reloaded[k]), f".npz mismatch on {k}"

    n = int(ds["won_run"].shape[0])
    assert n >= 4
    assert ds["global_feats"].shape == (n, 72)
    assert ds["sim_feats"].shape == (n, 10)
    assert ds["hand_feats"].shape == (n, 12, 6)
    assert ds["pad_mask"].shape == (n, 28)
    assert ds["reached_ante"].shape == (n, 8)
    assert ds["boss_id"].shape == (n,)
    assert ds["joker_ids"].shape == (n, 8)
    assert ds["joker_cats"].shape == (n, 8, 4)
    assert ds["joker_nums"].shape == (n, 8, 8)
    assert ds["joker_sem"].shape == (n, 8, 20)
    assert ds["cons_ids"].shape == (n, 4)
    assert ds["cons_nums"].shape == (n, 4, 4)

    for k, arr in ds.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), f"Non-finite values in {k}"

    assert set(np.unique(ds["won_run"]).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(ds["survived_next"]).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(ds["reached_ante"]).tolist()).issubset({0.0, 1.0})
    assert np.all(ds["reached_ante"][:, :-1] >= ds["reached_ante"][:, 1:])
    assert np.all((ds["final_ante"] >= 1.0) & (ds["final_ante"] <= 9.0))
    assert np.all((ds["ante"] >= 1) & (ds["ante"] <= 8))

    for g in range(4):
        mask = ds["game_idx"] == g
        cnt = int(mask.sum())
        assert 1 <= cnt <= 24, f"Game {g} recorded {cnt} BLIND_ENTRY rows (expected 1..24)"
        surv = ds["survived_next"][mask]
        won = ds["won_run"][mask]
        nxt_j = ds["next_j_pred"][mask]
        assert np.all(surv[:-1] == 1.0)
        assert float(surv[-1]) == float(won[-1])
        assert float(nxt_j[-1]) == pytest.approx(float(won[-1]), abs=1e-6)


def test_train_and_calibrate_reduces_loss_and_brier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Train fresh & warm-start+replay, calibrate on CAL_SEEDS_100[:8], run shop/game & workers=2."""
    from balatro_ai.solver_v2.benchmarks import CAL_SEEDS_100, make_train_seeds
    from balatro_ai.solver_v2.search import V2SolverContext, solve_shop
    from balatro_ai.solver_v2.train_value import (
        calibrate_temperatures_greedy,
        collect_blind_entry_dataset,
        train_value_iteration,
    )
    from balatro_ai.solver_v2.value_model import load_value_model

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    npz_p = tmp_path / "d.npz"
    ds = collect_blind_entry_dataset(
        seeds=make_train_seeds(1, 4),
        deck="b_yellow",
        stake=3,
        model_path="",
        temperature=0.03,
        workers=1,
        out_npz=str(npz_p),
    )
    n_base = int(ds["won_run"].shape[0])

    ckpt1 = tmp_path / "m1.pt"
    m1 = train_value_iteration(
        dataset_paths=[str(npz_p)],
        prev_ckpt="",
        out_ckpt=str(ckpt1),
        td_lambda=1.0,
        epochs=5,
        batch_size=32,
        lr=3e-3,
    )
    assert m1["final_loss"] < m1["initial_loss"]
    assert m1["n_rows"] == n_base
    assert ckpt1.exists()

    ckpt2 = tmp_path / "m2.pt"
    m2 = train_value_iteration(
        dataset_paths=[str(npz_p), str(npz_p)],
        prev_ckpt=str(ckpt1),
        out_ckpt=str(ckpt2),
        td_lambda=0.7,
        epochs=5,
        batch_size=32,
        lr=3e-3,
        replay_prev_frac=0.4,
    )
    assert m2["final_loss"] < m2["initial_loss"]
    assert m2["n_rows"] == n_base + int(round(0.4 * n_base))

    cal = calibrate_temperatures_greedy(
        ckpt_path=str(ckpt2),
        deck="b_yellow",
        stake=3,
        workers=1,
        seeds=CAL_SEEDS_100[:8],
    )
    assert 1.0 <= cal["temp_full"] <= 5.0
    assert 1.0 <= cal["temp_fast"] <= 5.0
    for key in (
        "cal_win_rate",
        "brier_full",
        "ece_full",
        "brier_fast",
        "ece_fast",
        "A1-3_brier_full",
        "A1-3_ece_full",
        "A4-5_brier_full",
        "A4-5_ece_full",
        "A6-8_brier_full",
        "A6-8_ece_full",
        "A1-3_brier_fast",
        "A1-3_ece_fast",
        "A4-5_brier_fast",
        "A4-5_ece_fast",
        "A6-8_brier_fast",
        "A6-8_ece_fast",
    ):
        val = float(cal[key])
        assert np.isfinite(val) and 0.0 <= val <= 1.0, f"Invalid calibration metric {key}={val}"

    model, meta = load_value_model(str(ckpt2), device="cpu")
    assert float(model.temp_full.item()) == pytest.approx(cal["temp_full"], abs=1e-5)
    assert float(model.temp_fast.item()) == pytest.approx(cal["temp_fast"], abs=1e-5)
    assert "calibration" in meta

    st_shop = base_state(deck="b_yellow", ante=3, money=20, stake=3, state_name="SHOP")
    st_shop.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_shop.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    sdec = solve_shop(st_shop, ctx=V2SolverContext(model=model, n_sim_samples=8))
    assert sdec.action in ("buy_joker", "buy_booster", "reroll", "next_round", "buy_voucher", "buy_and_use", "sell_joker")

    rec, _ = run_headless_game(deck="b_yellow", stake=3, seed="V2_CAL_SMOKE", solver="v2", value_model=model)
    assert 1 <= rec["ante"] <= 9

    # Windows ProcessPoolExecutor spawn-safety + (model_path, mtime_ns) worker cache verification
    ds_mp = collect_blind_entry_dataset(
        seeds=make_train_seeds(2, 2),
        deck="b_yellow",
        stake=3,
        model_path=str(ckpt2),
        temperature=0.03,
        workers=2,
    )
    assert ds_mp["won_run"].shape[0] >= 2


def test_no_sabotage_exploration_never_randomly_sells_carry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Boltzmann + early_perturb exploration must NEVER randomly sell an active scaling xMult carry."""
    from balatro_ai.solver_v2.search import V2SolverContext, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    st = base_state(deck="b_yellow", ante=3, money=22, stake=3, state_name="SHOP")
    st.jokers = [
        make_joker("j_constellation", index=1, sort_id=1, ability={"x_mult": 3.0}),
        make_joker("j_joker", index=2, sort_id=2),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=201, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=5, rarity=1),
        ShopItem(index=2, sort_id=202, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=301, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
    ]

    ctx = V2SolverContext(
        model=BootstrapValueV0(),
        n_sim_samples=10,
        temperature=0.04,
        explore_margin=0.08,
        early_perturb_prob=0.15,
        rng=random.Random(12345),
    )
    for _ in range(40):
        dec = solve_shop(st, ctx=ctx, shop_actions_taken=0)
        assert not (dec.action == "sell_joker" and not dec.buy_after_sell_key), (
            f"Exploration selected destructive standalone sell_joker: {dec}"
        )


def test_by_game_val_split_early_stopping_and_warm_start_dropout(tmp_path: Path) -> None:
    """Verify by-game split (zero leakage), early-stopping restoration, arch kwargs, and warm-start dropout."""
    import torch
    import torch.nn.functional as F
    from balatro_ai.solver_v2.features import GLOBAL_DIM, MAX_CONSUMABLES, MAX_JOKERS, NUM_HANDS, NUM_STATE_TOKENS, NUM_VOUCHERS, SIM_DIM
    from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM
    from balatro_ai.solver_v2.train_value import _MODEL_KEYS, _by_game_val_mask, _td_targets, _to_torch_batch, train_value_iteration
    from balatro_ai.solver_v2.value_model import load_value_model

    assert _by_game_val_mask(np.repeat(np.arange(9), 4), 9, 0.20, np.random.default_rng(0)) is None
    gkeys_20 = np.repeat(np.arange(20), 5)
    m_20 = _by_game_val_mask(gkeys_20, 20, 0.15, np.random.default_rng(0))
    assert m_20 is not None
    assert set(gkeys_20[m_20].tolist()).isdisjoint(set(gkeys_20[~m_20].tolist()))
    assert len(set(gkeys_20[m_20].tolist())) == 3

    rng = np.random.default_rng(123)
    n_games, rows_per_game = 20, 6
    n_rows = n_games * rows_per_game
    pad = np.zeros((n_rows, NUM_STATE_TOKENS), dtype=np.bool_)
    pad[:, 16:] = True
    won = rng.integers(0, 2, size=(n_rows,)).astype(np.float32)
    surv = np.ones((n_rows,), dtype=np.float32)
    surv[rows_per_game - 1 :: rows_per_game] = won[rows_per_game - 1 :: rows_per_game]
    ds = {
        "global_feats": rng.normal(size=(n_rows, GLOBAL_DIM)).astype(np.float32),
        "sim_feats": rng.normal(size=(n_rows, SIM_DIM)).astype(np.float32),
        "boss_id": np.zeros((n_rows,), dtype=np.int16),
        "owned_vouchers": np.zeros((n_rows, NUM_VOUCHERS), dtype=np.float32),
        "hand_feats": rng.normal(size=(n_rows, NUM_HANDS, 6)).astype(np.float32),
        "joker_ids": np.zeros((n_rows, MAX_JOKERS), dtype=np.int16),
        "joker_cats": np.zeros((n_rows, MAX_JOKERS, 4), dtype=np.int16),
        "joker_nums": np.zeros((n_rows, MAX_JOKERS, 8), dtype=np.float32),
        "joker_sem": np.zeros((n_rows, MAX_JOKERS, JOKER_SEM_DIM), dtype=np.float32),
        "cons_ids": np.zeros((n_rows, MAX_CONSUMABLES), dtype=np.int16),
        "cons_nums": np.zeros((n_rows, MAX_CONSUMABLES, 4), dtype=np.float32),
        "pad_mask": pad,
        "survived_next": surv,
        "reached_ante": np.ones((n_rows, 8), dtype=np.float32),
        "final_ante": np.full((n_rows,), 5.0, dtype=np.float32),
        "won_run": won,
        "next_j_pred": won.copy(),
        "game_idx": np.repeat(np.arange(n_games, dtype=np.int32), rows_per_game),
        "win_rate": np.array(float(won.mean()), dtype=np.float32),
    }
    npz_p, ckpt_p = tmp_path / "syn.npz", tmp_path / "es.pt"
    np.savez_compressed(str(npz_p), **ds)

    m = train_value_iteration(
        dataset_paths=[str(npz_p)],
        prev_ckpt="",
        out_ckpt=str(ckpt_p),
        td_lambda=0.7,
        epochs=10,
        batch_size=32,
        lr=3e-2,
        seed=42,
        d_model=64,
        num_layers=2,
        dropout=0.15,
        weight_decay=1e-2,
        val_frac=0.20,
        patience=2,
    )
    assert m["epochs"] < 10.0, f"Expected early stopping before epoch 10, ran {m['epochs']}"
    assert 1.0 <= m["best_epoch"] < m["epochs"]

    model, meta = load_value_model(str(ckpt_p), device="cpu")
    assert (model.d_model, model.num_layers) == (64, 2)
    assert model.dropout == pytest.approx(0.15)
    assert meta["train"]["val_loss"] == pytest.approx(m["val_loss"], abs=1e-7)
    assert meta["train"]["best_epoch"] == m["best_epoch"]

    # Re-evaluate loaded checkpoint on the exact val split to confirm best_sd was restored
    va_m = _by_game_val_mask(ds["game_idx"], n_games, 0.20, np.random.default_rng(42))
    assert va_m is not None
    t_all = _to_torch_batch(ds, list(_MODEL_KEYS) + ["survived_next", "won_run", "next_j_pred"])
    va_idx = torch.from_numpy(va_m).nonzero(as_tuple=False).squeeze(1)
    with torch.inference_mode():
        vo = model({k: t_all[k][va_idx] for k in _MODEL_KEYS})
        sm, tc, tf = _td_targets(t_all, va_idx, 0.7)
        val_re = float(F.binary_cross_entropy_with_logits(vo["win_cond_logit"][sm], tc[sm])) + float(
            F.binary_cross_entropy_with_logits(vo["win_fast_logit"], tf)
        )
    assert val_re == pytest.approx(m["val_loss"], abs=1e-5)

    # Fallback when game_idx is absent + warm-start dropout propagation
    ds_no_gidx = {k: v for k, v in ds.items() if k != "game_idx"}
    npz_no_g, ckpt_warm = tmp_path / "no_gidx.npz", tmp_path / "warm.pt"
    np.savez_compressed(str(npz_no_g), **ds_no_gidx)
    m_warm = train_value_iteration(
        dataset_paths=[str(npz_no_g)],
        prev_ckpt=str(ckpt_p),
        out_ckpt=str(ckpt_warm),
        epochs=2,
        batch_size=32,
        lr=1.5e-3,
        dropout=0.25,
        val_frac=0.10,
        patience=0,
    )
    assert m_warm["epochs"] == 2.0
    warm_model, _ = load_value_model(str(ckpt_warm), device="cpu")
    assert warm_model.dropout == pytest.approx(0.25)
    for mod in warm_model.modules():
        if isinstance(mod, torch.nn.Dropout):
            assert mod.p == pytest.approx(0.25)
        elif hasattr(mod, "attn_drop_p"):
            assert mod.attn_drop_p == pytest.approx(0.25)


def test_cli_reuse_npz_and_new_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --reuse-npz skips collection and CLI defaults wire d_model=64, num_layers=2, dropout=0.15."""
    import json
    from balatro_ai.solver_v2 import train_value
    from balatro_ai.solver_v2.features import GLOBAL_DIM, MAX_CONSUMABLES, MAX_JOKERS, NUM_HANDS, NUM_STATE_TOKENS, NUM_VOUCHERS, SIM_DIM
    from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM
    from balatro_ai.solver_v2.value_model import load_value_model

    n_rows = 8
    pad = np.zeros((n_rows, NUM_STATE_TOKENS), dtype=np.bool_)
    pad[:, 16:] = True
    npz_p, out_ckpt, jsonl_p = tmp_path / "reuse.npz", tmp_path / "cli.pt", tmp_path / "metrics.jsonl"
    np.savez_compressed(
        str(npz_p),
        global_feats=np.zeros((n_rows, GLOBAL_DIM), dtype=np.float32),
        sim_feats=np.zeros((n_rows, SIM_DIM), dtype=np.float32),
        boss_id=np.zeros((n_rows,), dtype=np.int16),
        owned_vouchers=np.zeros((n_rows, NUM_VOUCHERS), dtype=np.float32),
        hand_feats=np.zeros((n_rows, NUM_HANDS, 6), dtype=np.float32),
        joker_ids=np.zeros((n_rows, MAX_JOKERS), dtype=np.int16),
        joker_cats=np.zeros((n_rows, MAX_JOKERS, 4), dtype=np.int16),
        joker_nums=np.zeros((n_rows, MAX_JOKERS, 8), dtype=np.float32),
        joker_sem=np.zeros((n_rows, MAX_JOKERS, JOKER_SEM_DIM), dtype=np.float32),
        cons_ids=np.zeros((n_rows, MAX_CONSUMABLES), dtype=np.int16),
        cons_nums=np.zeros((n_rows, MAX_CONSUMABLES, 4), dtype=np.float32),
        pad_mask=pad,
        survived_next=np.ones((n_rows,), dtype=np.float32),
        reached_ante=np.ones((n_rows, 8), dtype=np.float32),
        final_ante=np.full((n_rows,), 4.0, dtype=np.float32),
        won_run=np.array([0, 1] * 4, dtype=np.float32),
        next_j_pred=np.full((n_rows,), 0.5, dtype=np.float32),
        game_idx=np.arange(n_rows, dtype=np.int32),
        win_rate=np.array(0.25, dtype=np.float32),
    )

    monkeypatch.setattr(train_value, "collect_blind_entry_dataset", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("collect called despite --reuse-npz")))
    monkeypatch.setattr(
        train_value,
        "calibrate_temperatures_greedy",
        lambda *a, **kw: {"temp_full": 1.0, "temp_fast": 1.0, "ece_full": 0.0, "ece_fast": 0.0, "cal_win_rate": 0.25},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_value", "--reuse-npz", str(npz_p), "--out", str(out_ckpt), "--metrics-jsonl", str(jsonl_p), "--epochs", "2", "--skip-eval"],
    )
    assert train_value.main() == 0
    model, _ = load_value_model(str(out_ckpt), device="cpu")
    assert (model.d_model, model.num_layers) == (64, 2)
    assert model.dropout == pytest.approx(0.15)
    logged = json.loads(jsonl_p.read_text(encoding="utf-8").strip())
    assert logged["train"]["epochs"] == 2.0


def test_zero_legacy_imports_and_loc_budget() -> None:
    """AST check: train_value.py has zero train/V1 imports, <=370 LOC, solver_v2 <=3500 LOC, CLI --help works."""
    tv_path = _REPO_ROOT / "balatro_ai/solver_v2/train_value.py"
    assert tv_path.exists(), f"Missing {tv_path}"

    for mod in _imported_modules(tv_path):
        for bad in _FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(bad + "."), (
                f"Forbidden import {mod!r} found in train_value.py"
            )

    tv_loc = len(tv_path.read_text(encoding="utf-8").splitlines())
    assert tv_loc <= 370, f"train_value.py LOC {tv_loc} > 370 budget"

    total_v2_loc = sum(
        len(p.read_text(encoding="utf-8").splitlines())
        for p in (_REPO_ROOT / "balatro_ai/solver_v2").glob("*.py")
    )
    assert total_v2_loc <= 3500, f"Total solver_v2 LOC {total_v2_loc} > 3500 budget"

    proc = subprocess.run(
        [sys.executable, "-m", "balatro_ai.solver_v2.train_value", "--help"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"


def test_fit_temperature_clamps_floor_at_one_and_softens_overconfident() -> None:
    """_fit_temperature never sharpens below T=1.0 when greedy WR > raw sigmoid, yet softens T>1.0 when overconfident."""
    from balatro_ai.solver_v2.train_value import _fit_temperature

    # 1. Empirical WR (87%) exceeds mean raw sigmoid (~69-73%): unconstrained T* < 1.0 must clamp at >= 1.0
    logits_under = np.concatenate([np.full(80, 1.2), np.full(20, 0.2)]).astype(np.float64)
    y_under = np.concatenate([np.ones(74), np.zeros(6), np.ones(13), np.zeros(7)]).astype(np.float64)
    raw_mean = float(np.mean(1.0 / (1.0 + np.exp(-logits_under))))
    assert float(np.mean(y_under)) > raw_mean + 0.10
    t_under = _fit_temperature(logits_under, y_under)
    assert 1.0 <= t_under <= 1.001, f"Expected T clamped at ~1.0 when greedy WR > raw sigmoid, got {t_under}"

    # 2. Overconfident logits (+/- 4.0 -> 98.2% confidence, only 76% accurate): must soften with T > 1.0
    logits_over = np.concatenate([np.full(50, 4.0), np.full(50, -4.0)]).astype(np.float64)
    y_over = np.concatenate([np.ones(38), np.zeros(12), np.zeros(38), np.ones(12)]).astype(np.float64)
    t_over = _fit_temperature(logits_over, y_over)
    assert 2.5 < t_over <= 5.0, f"Expected T > 2.5 to soften overconfident logits, got {t_over}"
