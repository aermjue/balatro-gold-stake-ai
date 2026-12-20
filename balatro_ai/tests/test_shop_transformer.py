"""Tests for Attention Shop Transformer, FreeShopEnv, PPO RL trainer, Parity CI, and Rust engine adapter."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from balatro_ai.engine.cards import ShopItem
from balatro_ai.sim.env import HeadlessBalatroClient, run_headless_game
from balatro_ai.sim.rust_engine import compare_rust_and_python_seed, is_rust_engine_available
from balatro_ai.tools.parity_ci import check_sim_parity, state_digest
from balatro_ai.train.free_shop_env import FreeShopEnv
from balatro_ai.train.shop_transformer import (
    ACT_BUY_BASE,
    ACT_NEXT_ROUND,
    ACT_REROLL,
    NUM_SHOP_ACTIONS,
    NUM_TOKENS,
    BalatroShopTransformer,
    ShopStateTokenizer,
    choose_shop_action,
    collate_obs,
    load_shop_policy,
    save_shop_policy,
)
from balatro_ai.train.train_shop_rl import run_shop_rl_training


def test_tokenizer_shapes_and_rule_only_legal_mask() -> None:
    client = HeadlessBalatroClient(seed="TOK_RULE_01")
    client.start_run(deck="b_yellow", stake=8, seed="TOK_RULE_01")
    client._state_name = "SHOP"
    client._populate_shop(is_reroll=False)
    client._money = 20
    client._reroll_cost = 7
    # Inject Eternal Hanging Chad in slot 0 (which heuristic shop_solver used to block with -260)
    client._shop_jokers[0] = ShopItem(
        index=1,
        sort_id=99901,
        key="j_hanging_chad",
        set="Joker",
        name="Hanging Chad",
        cost=4,
        rarity=1,
        eternal=True,
    )
    st = client.get_state()

    obs = ShopStateTokenizer.encode(st, shop_actions_taken=0, max_shop_actions=24)
    assert obs["pad_mask"].shape == (NUM_TOKENS,)
    assert obs["legal_mask"].shape == (NUM_SHOP_ACTIONS,)
    assert np.all(np.isfinite(obs["global_feats"]))
    assert np.all(np.isfinite(obs["hand_feats"]))
    assert np.all(np.isfinite(obs["entity_nums"]))

    # Both Eternal Hanging Chad and $7 reroll with $20 must be LEGAL (no heuristic bans!)
    assert bool(obs["legal_mask"][ACT_NEXT_ROUND]) is True
    assert bool(obs["legal_mask"][ACT_REROLL]) is True
    assert bool(obs["legal_mask"][ACT_BUY_BASE + 0]) is True

    dec = ShopStateTokenizer.action_to_decision(st, ACT_BUY_BASE + 0)
    assert dec.action == "buy_joker" and dec.index == 1
    assert ShopStateTokenizer.decision_to_action(st, dec) == ACT_BUY_BASE + 0

    # Action cap forces only next_round legal to avoid infinite intra-shop loops
    capped_mask = ShopStateTokenizer.legal_mask(st, shop_actions_taken=24, max_shop_actions=24)
    assert bool(capped_mask[ACT_NEXT_ROUND]) is True
    assert int(capped_mask.sum()) == 1


def test_gated_transformer_forward_grad_and_checkpoint(tmp_path: Path) -> None:
    client = HeadlessBalatroClient(seed="TRN_FWD_01")
    client.start_run(deck="b_yellow", stake=8, seed="TRN_FWD_01")
    client._state_name = "SHOP"
    client._populate_shop(is_reroll=False)
    st = client.get_state()

    obs = ShopStateTokenizer.encode(st)
    batch = collate_obs([obs, obs], device="cpu")
    model = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    logits, val = model(batch)
    assert logits.shape == (2, NUM_SHOP_ACTIONS)
    assert val.shape == (2,)
    assert torch.all(torch.isfinite(val))

    illegal = ~batch["legal_mask"]
    if illegal.any():
        assert torch.all(logits[illegal] <= -1e8)

    loss = logits[:, ACT_NEXT_ROUND].mean() + val.mean()
    loss.backward()
    assert model.transformer.layers[0].gate1.grad is not None
    assert torch.isfinite(model.transformer.layers[0].gate1.grad).all()

    ckpt = tmp_path / "shop_tr.pt"
    save_shop_policy(ckpt, model, meta={"tag": "unit"})
    loaded, meta = load_shop_policy(ckpt, device="cpu")
    assert meta["tag"] == "unit"
    dec, a_idx, logp, v, _ = choose_shop_action(st, loaded, deterministic=True)
    assert 0 <= a_idx < NUM_SHOP_ACTIONS
    assert np.isfinite(logp) and np.isfinite(v)
    assert dec.action in {"next_round", "reroll", "buy_joker", "buy_and_use", "buy_booster", "buy_voucher", "sell_joker"}


def test_free_shop_env_deterministic_episode(monkeypatch) -> None:
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    env1 = FreeShopEnv(deck="b_yellow", stake=8, fast_sim=True)
    obs1, done1, info1 = env1.reset(seed="FREE_ENV_1")
    steps1 = 0
    while not done1 and obs1 is not None and steps1 < 80:
        steps1 += 1
        obs1, _, done1, info1 = env1.step(ACT_NEXT_ROUND)

    env2 = FreeShopEnv(deck="b_yellow", stake=8, fast_sim=True)
    obs2, done2, info2 = env2.reset(seed="FREE_ENV_1")
    steps2 = 0
    while not done2 and obs2 is not None and steps2 < 80:
        steps2 += 1
        obs2, _, done2, info2 = env2.step(ACT_NEXT_ROUND)

    assert done1 and done2
    assert steps1 == steps2
    assert info1["ante"] == info2["ante"]
    assert info1["round"] == info2["round"]


def test_mini_bc_ppo_and_headless_inference(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    ckpt = tmp_path / "mini_rl.pt"
    model, metrics = run_shop_rl_training(
        deck="b_yellow",
        stake=8,
        bc_games=2,
        bc_epochs=1,
        ppo_updates=1,
        games_per_update=2,
        ppo_epochs=1,
        batch_size=32,
        val_games=2,
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        num_layers=2,
        workers=1,
        device="cpu",
        out_path=ckpt,
    )
    assert ckpt.is_file()
    assert metrics["games"] == 2.0
    assert np.isfinite(metrics["avg_ante"])

    loaded, _ = load_shop_policy(ckpt, device="cpu")
    rec, _ = run_headless_game(deck="b_yellow", stake=8, seed="RL_HEADLESS_1", shop_policy=loaded)
    assert 1 <= rec["ante"] <= 9


def test_parity_ci_and_rust_adapter(monkeypatch) -> None:
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    sim_ok, details = check_sim_parity(trace_dir="balatro_ai/logs/traces")
    assert sim_ok is True
    assert details["digest_ok"] is True
    assert details["invariants_ok"] is True
    assert details["blind_ok"] is True

    c = HeadlessBalatroClient(seed="DIG_1")
    st = c.start_run(deck="b_yellow", stake=8, seed="DIG_1")
    d1 = state_digest(st)
    c2 = HeadlessBalatroClient(seed="DIG_1")
    st2 = c2.start_run(deck="b_yellow", stake=8, seed="DIG_1")
    assert d1 == state_digest(st2)

    res = compare_rust_and_python_seed(seed="RUST_CHK_1", deck="b_yellow", stake=8)
    assert "available" in res
    assert res["available"] == is_rust_engine_available()
    assert res["ok"] is True


def test_tokenizer_fixes_and_shop_solver_sell_swap(tmp_path: Path) -> None:
    """Verify g[19]<0, perish_tally=0->0.0, owned vouchers/consumables, $0 negative-cash mask, and sell/swap."""
    from balatro_ai.engine.cards import ConsumableCard, JokerCard
    from balatro_ai.solver.shop_solver import solve_shop
    from balatro_ai.train.shop_transformer import ACT_SELL_BASE, NUM_VOUCHERS
    from balatro_ai.train.train_shop_rl import train_bc_warmstart

    c = HeadlessBalatroClient(seed="TOK_FIX_01")
    c.start_run(deck="b_yellow", stake=8, seed="TOK_FIX_01")
    c._ante = 6
    c._blind_ante = 6
    c._blind_choices["Small"]["chips_needed"] = 100000
    c._state_name = "SHOP"
    c._money = -5
    c._vouchers = ["v_grabber", "v_seed_money"]
    c._consumables = [
        ConsumableCard(index=1, sort_id=701, key="c_hermit", set="Tarot", name="The Hermit", sell_cost=1, can_use=True)
    ]
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_joker", name="Joker", cost=2, sell_cost=1, perishable=True, perish_tally=0, debuff=True),
        JokerCard(index=2, sort_id=2, key="j_cavendish", name="Cavendish", cost=4, sell_cost=2, ability={"extra": 3.0}),
    ]
    c._shop_jokers = [
        ShopItem(index=1, sort_id=801, key="j_blueprint", set="Joker", name="Blueprint", cost=0, rarity=3),
    ]
    st = c.get_state()

    obs = ShopStateTokenizer.encode(st)
    assert obs["global_feats"][19] < -0.5  # Underpowered state must be negative, not clamped to 0
    assert obs["entity_nums"][0, 7] == 0.0  # Expired perishable perish_tally=0 must be 0.0, not 1.0
    assert obs["owned_vouchers"].shape == (NUM_VOUCHERS,)
    assert float(obs["owned_vouchers"].sum()) == 2.0
    assert obs["entity_ids"][19] > 0  # Held consumable encoded in entity slot 19
    assert bool(obs["legal_mask"][ACT_BUY_BASE + 0]) is True  # $0 item legal even with negative money
    assert bool(obs["legal_mask"][ACT_SELL_BASE + 0]) is True

    # solve_shop must sell expired perishable joker first
    dec_exp = solve_shop(st)
    assert dec_exp.action == "sell_joker" and dec_exp.index == 1

    # solve_shop must perform 5/5 swap when Blueprint appears over weak non-eternal jokers
    c._money = 30
    c._jokers = [
        JokerCard(index=i, sort_id=10 + i, key="j_joker", name="Joker", cost=2, sell_cost=1, ability={"mult": 4.0})
        for i in range(1, 6)
    ]
    c._shop_jokers = [
        ShopItem(index=1, sort_id=802, key="j_blueprint", set="Joker", name="Blueprint", cost=10, rarity=3),
    ]
    dec_swap = solve_shop(c.get_state())
    assert dec_swap.action == "sell_joker" and dec_swap.buy_after_sell_key == "j_blueprint"

    # BC warmstart calibrates value_head (non-zero finite values)
    m = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    train_bc_warmstart(m, deck="b_yellow", stake=8, bc_games=2, bc_epochs=2, lr=1e-3, workers=1, device="cpu")
    with torch.no_grad():
        _, vals = m(collate_obs([obs], device="cpu"))
    assert torch.isfinite(vals).all() and abs(float(vals[0].item())) > 1e-5


def test_synergy_features_and_doc_rules() -> None:
    """Verify g[34..37] synergy features, Madness Eternal vs non-Eternal, Baseball Uncommon scaling, and Plant Boss lookahead."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.shop_solver import evaluate_joker_value, solve_blind_select

    c = HeadlessBalatroClient(seed="SYN_DOC_01")
    c.start_run(deck="b_yellow", stake=8, seed="SYN_DOC_01")
    c._ante = 4
    c._blind_ante = 4
    c._state_name = "SHOP"
    c._blind_choices["Boss"] = {"key": "bl_plant", "name": "The Plant", "chips_needed": 18000}
    for idx in range(16):
        c._full_deck[idx].enhancement = "m_bonus"
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_hologram", name="Hologram", rarity=2, eternal=True),
        JokerCard(index=2, sort_id=2, key="j_constellation", name="Constellation", rarity=2, eternal=True),
        JokerCard(index=3, sort_id=3, key="j_square", name="Square Joker", rarity=1, eternal=True),
    ]
    st = c.get_state()
    obs = ShopStateTokenizer.encode(st)
    assert obs["global_feats"][34] > 0.25
    assert obs["global_feats"][35] == 1.0  # 16+ enhanced cards
    assert abs(float(obs["global_feats"][36]) - 0.4) < 1e-5  # 2 Uncommons / 5
    assert obs["global_feats"][37] == 1.0  # bl_plant warning

    # Madness positive with all-Eternal team, negative with non-Eternal core
    mad_item = ShopItem(index=1, sort_id=810, key="j_madness", set="Joker", name="Madness", cost=7, rarity=2)
    assert evaluate_joker_value(mad_item, st, price=7) > 10.0

    c._jokers[0].eternal = False
    st_non_et = c.get_state()
    assert evaluate_joker_value(mad_item, st_non_et, price=7) < -10.0

    # Baseball Card boosted with 3 Uncommons
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_hologram", name="Hologram", rarity=2),
        JokerCard(index=2, sort_id=2, key="j_constellation", name="Constellation", rarity=2),
        JokerCard(index=3, sort_id=3, key="j_trousers", name="Spare Trousers", rarity=2),
    ]
    bb_item = ShopItem(index=1, sort_id=811, key="j_baseball", set="Joker", name="Baseball Card", cost=8, rarity=3)
    assert evaluate_joker_value(bb_item, c.get_state(), price=8) > 25.0

    # solve_blind_select rerolls bl_plant when holding Triboulet
    c._state_name = "BLIND_SELECT"
    c._blind_on_deck = "Boss"
    c._vouchers = ["v_directors_cut"]
    c._money = 20
    c._jokers = [JokerCard(index=1, sort_id=1, key="j_triboulet", name="Triboulet", rarity=4)]
    assert solve_blind_select(c.get_state()).action == "reroll_boss"


def test_pure_rl_resume_and_rl_fast_isolation(tmp_path: Path, monkeypatch) -> None:
    import json

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    monkeypatch.setenv("BALATRO_AI_RL_FAST", "0")

    env_fast = FreeShopEnv(deck="b_yellow", stake=8, fast_sim=True, rl_fast=True)
    with env_fast._sim_env_scope():
        assert os.environ.get("BALATRO_AI_RL_FAST") == "1"
    env_fast.reset(seed="RL_FAST_ISO_1")
    assert os.environ.get("BALATRO_AI_RL_FAST") == "0"
    env_fast.step(ACT_NEXT_ROUND)
    assert os.environ.get("BALATRO_AI_RL_FAST") == "0"

    env_full = FreeShopEnv(deck="b_yellow", stake=8, fast_sim=True, rl_fast=False)
    with env_full._sim_env_scope():
        assert os.environ.get("BALATRO_AI_RL_FAST") == "0"
    env_full.reset(seed="RL_FAST_ISO_1")
    assert os.environ.get("BALATRO_AI_RL_FAST") == "0"

    best_p = tmp_path / "pure_rl.pt"
    latest_p = tmp_path / "pure_rl.latest.pt"
    metrics_p = tmp_path / "pure_rl.metrics.jsonl"

    run_shop_rl_training(
        deck="b_yellow",
        stake=8,
        bc_games=0,
        ppo_updates=2,
        games_per_update=2,
        ppo_epochs=1,
        batch_size=32,
        val_games=2,
        eval_every=1,
        save_every=1,
        rl_fast_rollout=True,
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        num_layers=2,
        workers=1,
        device="cpu",
        out_path=best_p,
        latest_path=latest_p,
        metrics_log=metrics_p,
        run_tag="t1",
        seed_offset=10,
    )
    assert best_p.is_file()
    assert latest_p.is_file()
    assert metrics_p.is_file()
    rows1 = [json.loads(line) for line in metrics_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["update"] for r in rows1] == [1, 2]
    assert all(r["games_per_sec"] > 0 for r in rows1)

    # Resume from update 2 to update 4
    run_shop_rl_training(
        deck="b_yellow",
        stake=8,
        bc_games=0,
        ppo_updates=4,
        games_per_update=2,
        ppo_epochs=1,
        batch_size=32,
        val_games=2,
        eval_every=1,
        save_every=1,
        rl_fast_rollout=True,
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        num_layers=2,
        workers=1,
        device="cpu",
        out_path=best_p,
        resume_path=latest_p,
        latest_path=latest_p,
        metrics_log=metrics_p,
        run_tag="t1",
        seed_offset=10,
    )
    rows2 = [json.loads(line) for line in metrics_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["update"] for r in rows2] == [1, 2, 3, 4]
    assert rows2[-1]["total_games"] > rows1[-1]["total_games"]

    loaded_best, _ = load_shop_policy(best_p, device="cpu")
    loaded_latest, _ = load_shop_policy(latest_p, device="cpu")
    assert loaded_best is not None and loaded_latest is not None


def test_audit_p0_p1_rl_fixes(tmp_path: Path, monkeypatch) -> None:
    import json
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.train.shop_transformer import ENTITY_NUM_DIM, GLOBAL_CONT_DIM, _joker_live_scalars
    from balatro_ai.train.train_shop_rl import compute_gae

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    monkeypatch.setenv("BALATRO_AI_RL_FAST", "0")

    assert GLOBAL_CONT_DIM == 58
    assert ENTITY_NUM_DIM == 14

    c = HeadlessBalatroClient(seed="AUD_P01_01")
    c.start_run(deck="b_yellow", stake=8, seed="AUD_P01_01")
    c._state_name = "SHOP"
    c._blind_choices["Small"]["state"] = "Defeated"
    c._blind_choices["Big"]["state"] = "Select"
    c._blind_on_deck = "Big"
    c._free_rerolls = 2
    c._bankrupt_at = -20
    c._money = 30
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_drivers_license", name="Driver's License", rarity=3, ability={"extra": 3.0}),
        JokerCard(index=2, sort_id=2, key="j_bull", name="Bull", rarity=2, ability={"extra": 2.0}),
        JokerCard(index=3, sort_id=3, key="j_stencil", name="Joker Stencil", rarity=2),
        JokerCard(index=4, sort_id=4, key="j_invisible", name="Invisible Joker", rarity=3, ability={"extra": 2, "invis_rounds": 1}),
    ]
    st0 = c.get_state()
    obs0 = ShopStateTokenizer.encode(st0, shop_actions_taken=6, max_shop_actions=24)
    assert obs0["global_feats"][42] == 1.0  # Big blind flag
    assert obs0["global_feats"][41] == 0.0  # Small blind flag
    assert abs(float(obs0["global_feats"][45]) - 0.4) < 1e-5  # 2 free rerolls / 5
    assert abs(float(obs0["global_feats"][46]) - 1.0) < 1e-5  # -20 bankrupt_at
    assert abs(float(obs0["global_feats"][47]) - 0.25) < 1e-5  # 6 / 24 shop actions

    # Driver's License must NOT inflate to x3.0 when <16 enhanced cards
    _, _, dl_xm_low = _joker_live_scalars(st0.jokers[0], state=st0)
    bull_ch, _, _ = _joker_live_scalars(st0.jokers[1], state=st0)
    _, _, st_xm = _joker_live_scalars(st0.jokers[2], state=st0)
    assert dl_xm_low == 1.0
    assert bull_ch == 60.0
    assert st_xm == 2.0  # 5 slots - 3 other jokers = 2x
    assert abs(float(obs0["entity_nums"][3, 10]) - 0.5) < 1e-5  # invis_rounds=1/2

    for idx in range(16):
        c._full_deck[idx].enhancement = "m_steel"
    st1 = c.get_state()
    _, _, dl_xm_high = _joker_live_scalars(st1.jokers[0], state=st1)
    assert dl_xm_high == 3.0

    # Non-zero residual gates + state-dependent initial value_head
    m_fresh = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    assert float(m_fresh.transformer.layers[0].gate1.mean().item()) > 0.05
    obs1 = ShopStateTokenizer.encode(st1, shop_actions_taken=0, max_shop_actions=24)
    with torch.no_grad():
        _, vals = m_fresh(collate_obs([obs0, obs1], device="cpu"))
    assert abs(float(vals[0].item()) - float(vals[1].item())) > 1e-5

    # Per-step gamma GAE: intra-shop steps do not discount when gamma_t = 1.0
    adv, ret = compute_gae([0.0, 1.0], [0.0, 0.0], gamma=0.5, lam=1.0, gammas=[1.0, 0.5])
    assert abs(float(ret[0]) - 1.0) < 1e-5

    # FreeShopEnv: no -0.002 intra-shop penalty & is_next_round metadata & Hieroglyph anti-farm
    env = FreeShopEnv(deck="b_yellow", stake=8, fast_sim=True, rl_fast=False)
    eobs, edone, _ = env.reset(seed="HIER_ANTI_01")
    assert not edone and eobs is not None
    assert env.client is not None
    env.max_progress = 6  # Pretend we already cleared Ante 2 Boss
    env.client._ante = 2
    env.client._blind_on_deck = "Small"
    env.client._state_name = "ROUND_EVAL"
    env.client._round_eval_dollars = 0
    env.state = env.client.get_state()
    r_dup, _ = env._advance_until_shop_or_done()
    assert r_dup == 0.0  # Already-cleared progress must not pay again

    # Resume monotonically preserves LR/ent_coef and auto-infers num_layers=2
    best_p = tmp_path / "mon_rl.pt"
    latest_p = tmp_path / "mon_rl.latest.pt"
    metrics_p = tmp_path / "mon_rl.metrics.jsonl"
    run_shop_rl_training(
        deck="b_yellow", stake=8, bc_games=0, ppo_updates=2, games_per_update=2,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=2, save_every=1,
        lr=3e-4, ent_coef_start=0.03, ent_coef_end=0.01,
        d_model=64, nhead=4, dim_feedforward=128, num_layers=2,
        workers=1, device="cpu", out_path=best_p, latest_path=latest_p, metrics_log=metrics_p,
    )
    # Intentionally pass num_layers=4 and larger ppo_updates=6: must auto-load layers=2 and not jump LR/ent up
    run_shop_rl_training(
        deck="b_yellow", stake=8, bc_games=0, ppo_updates=6, games_per_update=2,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=2, save_every=1,
        lr=3e-4, ent_coef_start=0.03, ent_coef_end=0.01,
        d_model=64, nhead=4, dim_feedforward=128, num_layers=4,
        workers=1, device="cpu", out_path=best_p, resume_path=latest_p, latest_path=latest_p, metrics_log=metrics_p,
    )
    rows = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["update"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert rows[2]["lr"] <= rows[1]["lr"] + 1e-9
    assert rows[2]["ent_coef"] <= rows[1]["ent_coef"] + 1e-9

    # Post-audit P0/P1 checks: deterministic g[38..39], j_rocket extra.dollars, j_ramen decay, version guard, BC gamma/seed_offset
    import pytest
    from balatro_ai.train.train_shop_rl import load_trainer_checkpoint, save_trainer_checkpoint, train_bc_warmstart

    c_p2 = HeadlessBalatroClient(seed="AUD2_01")
    c_p2.start_run(deck="b_yellow", stake=8, seed="AUD2_01")
    c_p2._state_name = "SHOP"
    c_p2._hands_left = 0  # leftover from winning on last hand must NOT leak into g[38]
    c_p2._discards_left = 0
    c_p2._vouchers = ["v_grabber"]
    c_p2._add_joker("j_drunkard")
    c_p2._add_joker("j_rocket")
    rj = next(j for j in c_p2._jokers if j.key == "j_rocket")
    rj.ability["extra"]["dollars"] = 7
    c_p2._add_joker("j_ramen")
    c_p2.select_blind()
    c_p2._hand = c_p2._full_deck[:5]
    c_p2.discard([1, 2, 3, 4, 5])  # Ramen drops 2.0 -> 1.95
    c_p2._state_name = "SHOP"
    st_p2 = c_p2.get_state()
    obs_p2 = ShopStateTokenizer.encode(st_p2)
    assert abs(float(obs_p2["global_feats"][38]) - (5.0 / 6.0)) < 1e-5  # 4 + v_grabber = 5
    assert abs(float(obs_p2["global_feats"][39]) - (3.0 / 5.0)) < 1e-5  # 2 + j_drunkard = 3
    rocket_idx = next(i for i, j in enumerate(st_p2.jokers) if j.key == "j_rocket")
    ramen_j = next(j for j in st_p2.jokers if j.key == "j_ramen")
    assert abs(float(obs_p2["entity_nums"][rocket_idx, 10]) - (7.0 / 15.0)) < 1e-5
    _, _, ramen_xm = _joker_live_scalars(ramen_j, state=st_p2)
    assert abs(ramen_xm - 1.95) < 1e-4

    # Checkpoint version guard rejects old v4 checkpoints cleanly
    bad_p = tmp_path / "old_v4.pt"
    m_v5 = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    torch.save({"state_dict": m_v5.state_dict(), "tokenizer_version": 4, "d_model": 64, "nhead": 4, "dim_feedforward": 128, "num_layers": 2}, bad_p)
    with pytest.raises(ValueError, match="tokenizer_version"):
        load_shop_policy(bad_p, device="cpu")
    opt_v5 = torch.optim.AdamW(m_v5.parameters(), lr=1e-4)
    with pytest.raises(ValueError, match="tokenizer_version"):
        load_trainer_checkpoint(bad_p, m_v5, opt_v5, device="cpu")

    # BC warmstart respects custom gamma & seed_offset cleanly
    bc_loss = train_bc_warmstart(
        m_v5, deck="b_yellow", stake=8, bc_games=2, bc_epochs=1, lr=1e-3,
        workers=1, device="cpu", gamma=0.98, seed_offset=7,
    )
    assert np.isfinite(bc_loss)
    v5_ckpt = save_trainer_checkpoint(tmp_path / "good_v5.pt", m_v5, opt_v5, 1, 2, 10, 0.0, {})
    assert torch.load(v5_ckpt, map_location="cpu", weights_only=False)["tokenizer_version"] == 7


def test_v5_semantics_power_proxy_curriculum_and_spawn(tmp_path: Path) -> None:
    """Verify all 150 joker semantics, shop live scalars, power proxy, curriculum promotion/dedup, and spawn eval."""
    import json
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.sim.catalog import JOKERS
    from balatro_ai.train.joker_semantics import JOKER_SEM_DIM, JOKER_SEM_NAMES, JOKER_SEM_TABLE, _SEM_SETS, joker_semantic_vec
    from balatro_ai.train.shop_transformer import TOKENIZER_VERSION, _joker_live_scalars, _quick_power_proxy
    from balatro_ai.train.train_shop_rl import _parse_curriculum, evaluate_shop_policy

    assert TOKENIZER_VERSION == 7
    assert JOKER_SEM_DIM == 20
    assert not (set().union(*_SEM_SETS) - set(JOKERS.keys()))
    assert all(JOKER_SEM_TABLE[k].shape == (20,) and JOKER_SEM_TABLE[k].sum() >= 1.0 for k in JOKERS)

    idx_xmult = JOKER_SEM_NAMES.index("is_xmult")
    idx_scale = JOKER_SEM_NAMES.index("is_scaling")
    idx_copier = JOKER_SEM_NAMES.index("is_copier")
    idx_trig = JOKER_SEM_NAMES.index("is_scored_card_trigger")
    idx_face = JOKER_SEM_NAMES.index("syn_face")
    idx_cgen = JOKER_SEM_NAMES.index("is_consumable_gen")
    assert joker_semantic_vec("j_hologram")[idx_xmult] == 1.0 and joker_semantic_vec("j_hologram")[idx_scale] == 1.0
    assert joker_semantic_vec("j_blueprint")[idx_copier] == 1.0
    assert joker_semantic_vec("j_order")[idx_xmult] == 1.0
    assert joker_semantic_vec("j_dusk")[idx_trig] == 1.0 and joker_semantic_vec("j_selzer")[idx_trig] == 1.0
    assert joker_semantic_vec("j_ride_the_bus")[idx_face] == 0.0
    assert joker_semantic_vec("j_space")[idx_cgen] == 0.0
    assert joker_semantic_vec("j_burnt")[idx_cgen] == 0.0

    # Stake-accurate official Balatro blind scaling (White / Green / Purple+)
    from balatro_ai.engine.cards import base_blind_amount

    assert base_blind_amount(8, stake=1) == 50000
    assert base_blind_amount(8, stake=4) == 100000
    assert base_blind_amount(8, stake=8) == 200000
    c_w = HeadlessBalatroClient(seed="W_BLIND_01")
    st_w = c_w.start_run(deck="b_yellow", stake=1, seed="W_BLIND_01")
    c_w._roll_ante_blinds(2)
    assert c_w._blind_choices["Small"]["chips_needed"] == 800
    assert c_w._blind_choices["Boss"]["chips_needed"] >= 800  # 1600 normal / 800 needle

    c = HeadlessBalatroClient(seed="V5_SEM_01")
    c.start_run(deck="b_yellow", stake=4, seed="V5_SEM_01")
    c._state_name = "SHOP"
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": 3.0}),
        JokerCard(index=2, sort_id=2, key="j_blueprint", name="Blueprint", rarity=3),
    ]
    c._shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_acrobat", set="Joker", name="Acrobat", cost=6, rarity=2),
        ShopItem(index=2, sort_id=902, key="j_drivers_license", set="Joker", name="Driver's License", cost=7, rarity=3),
    ]
    st = c.get_state()
    obs = ShopStateTokenizer.encode(st)
    assert obs["entity_sem"].shape == (23, 20)
    assert obs["entity_nums"].shape == (23, 14)
    assert abs(float(obs["global_feats"][48]) - 0.5) < 1e-5  # stake=4 / 8
    # Blueprint copies Cavendish (3.0x -> col 3 = 0.6), Shop Acrobat shows 3.0x (col 12 = 0.6)
    assert abs(float(obs["entity_nums"][1, 3]) - 0.6) < 1e-5
    assert obs["entity_sem"][8, idx_xmult] == 1.0
    assert abs(float(obs["entity_nums"][8, 12]) - 0.6) < 1e-5
    # Blueprint left of debuffed Cavendish must NOT credit 3.0x
    deb_state = HeadlessBalatroClient(seed="DEB_BP_01").start_run(deck="b_yellow", stake=8, seed="DEB_BP_01")
    deb_state.jokers = [
        JokerCard(index=1, sort_id=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, sort_id=2, key="j_cavendish", name="Cavendish", rarity=1, debuff=True, ability={"extra": 3.0}),
    ]
    assert _joker_live_scalars(deb_state.jokers[0], state=deb_state)[2] == 1.0
    assert _joker_live_scalars(deb_state.jokers[1], state=deb_state) == (0.0, 0.0, 1.0)
    deb_state.jokers[0].debuff = True
    deb_state.jokers[1].debuff = False
    assert _joker_live_scalars(deb_state.jokers[0], state=deb_state) == (0.0, 0.0, 1.0)
    assert _joker_live_scalars(JokerCard(key="j_blackboard"), state=st)[2] > 1.5
    assert _joker_live_scalars(JokerCard(key="j_baron"), state=st)[2] > 1.1
    assert _quick_power_proxy(st) > 1000.0

    # Curriculum parsing & promotion + clean metrics dedup on resume
    assert _parse_curriculum("auto", 8) == [(1, 0.30), (4, 0.15), (6, 0.10), (8, 1.01)]
    best_p = tmp_path / "curr.pt"
    latest_p = tmp_path / "curr.latest.pt"
    metrics_p = tmp_path / "curr.metrics.jsonl"
    run_shop_rl_training(
        deck="b_yellow", stake=1, bc_games=0, ppo_updates=3, games_per_update=2,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=1, save_every=1,
        ent_coef_start=0.04, ent_coef_end=0.005,
        curriculum="1:0.0,8:1.01", promote_consecutive=1,  # forces promotion 1 -> 8 at update 1!
        d_model=64, nhead=4, dim_feedforward=128, num_layers=2,
        workers=1, device="cpu", out_path=best_p, latest_path=latest_p, metrics_log=metrics_p,
    )
    assert (tmp_path / "curr.stake1.pt").is_file()
    rows = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["stake"] for r in rows] == [1, 8, 8]
    assert [r["curriculum_idx"] for r in rows] == [0, 1, 1]
    assert rows[1]["ent_coef"] <= rows[0]["ent_coef"] + 1e-9  # smooth monotonic entropy across promotion
    # Resume should NOT duplicate rows even if an extra higher update row existed in metrics_p
    with metrics_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"update": 99, "stake": 8}) + "\n")
    run_shop_rl_training(
        deck="b_yellow", stake=1, bc_games=0, ppo_updates=4, games_per_update=2,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=1, save_every=1,
        curriculum="1:0.0,8:1.01", promote_consecutive=1,
        d_model=64, nhead=4, dim_feedforward=128, num_layers=2,
        workers=1, device="cpu", out_path=best_p, resume_path=latest_p, latest_path=latest_p, metrics_log=metrics_p,
    )
    rows2 = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["update"] for r in rows2] == [1, 2, 3, 4]
    assert rows2[-1]["stake"] == 8

    # Consecutive-VAL promotion requires 2 consecutive passes before promoting
    prom_best = tmp_path / "prom_end.pt"
    prom_lat = tmp_path / "prom_end.latest.pt"
    prom_met = tmp_path / "prom_end.metrics.jsonl"
    run_shop_rl_training(
        deck="b_yellow", stake=1, bc_games=0, ppo_updates=2, games_per_update=2,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=1, save_every=1,
        ent_coef_start=0.04, ent_coef_end=0.005, curriculum="1:0.0,8:1.01", promote_consecutive=2,
        d_model=64, nhead=4, dim_feedforward=128, num_layers=2,
        workers=1, device="cpu", out_path=prom_best, latest_path=prom_lat, metrics_log=prom_met,
    )
    prom_rows = [json.loads(ln) for ln in prom_met.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["stake"] for r in prom_rows] == [1, 1]  # only promotes AFTER 2nd consecutive pass (for upd 3)
    prom_ckpt = torch.load(prom_lat, map_location="cpu", weights_only=False)
    assert prom_ckpt["curriculum_idx"] == 1 and prom_ckpt["promote_streak"] == 0

    # Atomic Factored Joker Swap (full 5/5 slots, Negative/Eternal/Credit Card rules, FreeShopEnv.step, choose_shop_action, GAE lams, stake_mix, branch resume)
    from balatro_ai.train.train_shop_rl import _allocate_stake_mix, _parse_stake_mix, compute_gae

    c_sw = HeadlessBalatroClient(seed="SW_AT_01")
    c_sw.start_run(deck="b_yellow", stake=8, seed="SW_AT_01")
    c_sw._state_name = "SHOP"
    c_sw._money = 5
    c_sw._jokers = [
        JokerCard(index=1, sort_id=1, key="j_joker", name="Joker", cost=2, sell_cost=1, eternal=True),
        JokerCard(index=2, sort_id=2, key="j_credit_card", name="Credit Card", cost=5, sell_cost=1),
        JokerCard(index=3, sort_id=3, key="j_sly", name="Sly", cost=3, sell_cost=2, edition="negative"),
        JokerCard(index=4, sort_id=4, key="j_popcorn", name="Popcorn", cost=5, sell_cost=3),
        JokerCard(index=5, sort_id=5, key="j_banner", name="Banner", cost=5, sell_cost=2),
        JokerCard(index=6, sort_id=6, key="j_greedy_joker", name="Greedy", cost=5, sell_cost=2),
    ]
    c_sw._sync_bankrupt_at()  # bankrupt_at = -20 -> avail_cash = 25
    c_sw._shop_jokers = [
        ShopItem(index=1, sort_id=951, key="j_trio", set="Joker", name="The Trio", cost=8, rarity=3),
        ShopItem(index=2, sort_id=952, key="j_cavendish", set="Joker", name="Cavendish", cost=7, rarity=1),
    ]
    st_sw = c_sw.get_state()
    sw_mask = ShopStateTokenizer.swap_sell_mask(st_sw, 0)
    assert list(sw_mask[:6]) == [False, False, False, True, True, True]  # Eternal=F, CC(25+1-20=6<8)=F, Neg=F
    st_sw.shop_jokers[0].cost = 6
    sw_mask_cheap = ShopStateTokenizer.swap_sell_mask(st_sw, 0)
    assert list(sw_mask_cheap[:6]) == [False, True, False, True, True, True]  # CC post_avail=6 >= cost=6 -> True!
    st_sw.shop_jokers[0].cost = 8

    lm_sw = ShopStateTokenizer.legal_mask(st_sw)
    assert bool(lm_sw[ACT_BUY_BASE + 0]) is True  # unmasked via atomic swap!

    obs_sw = ShopStateTokenizer.encode(st_sw)
    assert obs_sw["swap_sell_masks"].shape == (6, 8)
    dec_sw = ShopStateTokenizer.action_to_decision(st_sw, ACT_BUY_BASE + 0, swap_sell_slot=3)
    assert dec_sw.action == "sell_joker" and dec_sw.index == 4 and dec_sw.buy_after_sell_key == "j_trio"

    env_sw = FreeShopEnv(deck="b_yellow", stake=8, fast_sim=True, rl_fast=False)
    env_sw.reset(seed="SW_ENV_01")
    assert env_sw.client is not None
    env_sw.client._state_name = "SHOP"
    env_sw.client._money = 20
    env_sw.client._jokers = [
        JokerCard(index=i, sort_id=i, key="j_joker", name="Joker", cost=4, sell_cost=2, eternal=(i < 5))
        for i in range(1, 6)
    ]
    env_sw.client._shop_jokers = [
        ShopItem(index=1, sort_id=961, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
    ]
    env_sw.state = env_sw.client.get_state()
    _, _, _, info_sw = env_sw.step(ACT_BUY_BASE + 0, swap_sell_slot=4)
    assert info_sw["is_swap"] is True
    assert any(j.key == "j_cavendish" for j in env_sw.client._jokers) and len(env_sw.client._jokers) == 5

    # GAE lams=[1.0, 0.95] keeps exact return without intra-shop lambda decay
    adv_l, _ = compute_gae([0.0, 1.0], [0.0, 0.0], gamma=0.5, lam=0.5, gammas=[1.0, 0.5], lams=[1.0, 0.5])
    assert abs(float(adv_l[0]) - 1.0) < 1e-5

    # Stake mix + branch resume into fresh out_path
    mix = _parse_stake_mix("4:0.5,8:0.5", 8)
    assert mix == [(4, 0.5), (8, 0.5)] and _allocate_stake_mix(mix, 4) == [4, 4, 8, 8]
    br_best = tmp_path / "branch_mix.pt"
    br_lat = tmp_path / "branch_mix.latest.pt"
    br_met = tmp_path / "branch_mix.metrics.jsonl"
    run_shop_rl_training(
        deck="b_yellow", stake=8, stake_mix="4:0.5,8:0.5", bc_games=0, ppo_updates=3, games_per_update=4,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=1, save_every=1,
        d_model=64, nhead=4, dim_feedforward=128, num_layers=2,
        workers=1, device="cpu", resume_path=prom_lat,
        out_path=br_best, latest_path=br_lat, metrics_log=br_met,
    )
    assert br_best.is_file()  # fresh branch cleanly saves its own best checkpoint
    br_rows = [json.loads(ln) for ln in br_met.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(br_rows) == 1 and "swap_pct" in br_rows[0] and br_rows[0]["stake"] == 8

    # Spawn ProcessPoolExecutor smoke test with workers=2
    m_spawn = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    vm = evaluate_shop_policy(m_spawn, deck="b_yellow", stake=8, val_games=2, workers=2)
    assert vm["games"] == 2.0


def test_v6_decoupled_swap_features_convex_reward_and_bc_wins_only(tmp_path: Path) -> None:
    import torch.nn.functional as F
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.shop_solver import ShopDecision
    from balatro_ai.train.shop_transformer import TOKENIZER_VERSION
    from balatro_ai.train.train_shop_rl import (
        _bc_actor_mask_for_episodes,
        _normalize_advantages_by_stake,
        save_trainer_checkpoint,
    )

    assert TOKENIZER_VERSION == 7

    # 1. Verify g[49..53] and entity_nums[..., 12..13]
    c = HeadlessBalatroClient(seed="V6_FEAT_01")
    c.start_run(deck="b_yellow", stake=8, seed="V6_FEAT_01")
    c._state_name = "SHOP"
    c._money = 25
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_joker", name="Joker", cost=4, sell_cost=2, rental=True, edition="negative"),
        JokerCard(index=2, sort_id=2, key="j_constellation", name="Constellation", cost=6, sell_cost=3, perishable=True, perish_tally=2),
        JokerCard(index=3, sort_id=3, key="j_banner", name="Banner", cost=5, sell_cost=2, rental=True),
        JokerCard(index=4, sort_id=4, key="j_sly", name="Sly", cost=3, sell_cost=1),
        JokerCard(index=5, sort_id=5, key="j_half", name="Half", cost=5, sell_cost=2),
        JokerCard(index=6, sort_id=6, key="j_abstract", name="Abstract", cost=4, sell_cost=2),
    ]
    c._shop_jokers = [
        ShopItem(index=1, sort_id=981, key="j_duo", set="Joker", name="The Duo", cost=8, rarity=3),
    ]
    st = c.get_state()
    obs = ShopStateTokenizer.encode(st)
    g = obs["global_feats"]
    assert abs(float(g[49]) - (6.0 / 15.0)) < 1e-5  # 2 rentals -> $6/round
    assert float(g[51]) > 0.15  # 1 expiring perishable (tally=2)
    assert float(g[52]) > 0.0   # max rank count / deck_size
    assert abs(float(g[53]) - 0.25) < 1e-5  # 1 scaling xMult (j_constellation)
    assert float(obs["entity_nums"][0, 12]) == 1.0  # negative edition
    assert float(obs["entity_nums"][1, 13]) == 1.0  # perishable expiring soon
    assert float(obs["entity_nums"][8, 13]) == 1.0  # shop joker 0 requires atomic swap

    # 2. Verify decision_to_action_and_swap
    dec_swap = ShopDecision(
        action="sell_joker", index=4, buy_after_sell_sort_id=981, buy_after_sell_key="j_duo"
    )
    a_dec, sw_slot = ShopStateTokenizer.decision_to_action_and_swap(st, dec_swap)
    assert a_dec == ACT_BUY_BASE + 0 and sw_slot == 3

    # 3. Verify decoupled swap head: zero gradient to sell_head, distinct victim query, ratio==1.0
    m = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    batch = collate_obs([obs], device="cpu")
    logits, swap_logits, _ = m.forward_policy(batch)
    assert swap_logits.shape == (1, 6, 8)
    sw_mask = torch.from_numpy(obs["swap_sell_masks"][0]).bool()
    v_logits = swap_logits[0, 0].masked_fill(~sw_mask, -1e9)
    swap_loss = F.cross_entropy(v_logits.unsqueeze(0), torch.tensor([3], dtype=torch.long))
    m.zero_grad(set_to_none=True)
    swap_loss.backward()
    for p in m.sell_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in m.swap_q_proj.parameters())

    _, a_c, lp_c, _, _ = choose_shop_action(st, m, deterministic=True)
    if ACT_BUY_BASE <= a_c < ACT_BUY_BASE + 6 and obs["swap_sell_masks"][a_c - ACT_BUY_BASE].any():
        with torch.no_grad():
            l2, sw2, _ = m.forward_policy(batch)
            from torch.distributions import Categorical
            d1 = Categorical(logits=l2[0])
            sh_slot = a_c - ACT_BUY_BASE
            vm2 = torch.from_numpy(obs["swap_sell_masks"][sh_slot]).bool()
            vl2 = sw2[0, sh_slot].masked_fill(~vm2, -1e9)
            d2 = Categorical(logits=vl2)
            vict = int(torch.argmax(vl2).item())
            lp_re = float(d1.log_prob(torch.tensor(a_c)).item() + d2.log_prob(torch.tensor(vict)).item())
            assert abs(np.exp(lp_re - lp_c) - 1.0) < 1e-5

    # 4. Verify convex progression rewards (Ante 5-8 > 3 * Ante 1-4, v7 win=1.5)
    early_sum = sum(((a ** 1.5) * 0.003 * 2 + (a ** 1.5) * 0.006) for a in range(1, 5))
    late_sum = sum(((a ** 1.5) * 0.003 * 2 + (a ** 1.5) * 0.006) for a in range(5, 9))
    assert late_sum > 3.0 * early_sum
    env_r = FreeShopEnv(deck="b_yellow", stake=1, fast_sim=True, rl_fast=False)
    env_r.reset(seed="V6_REW_01")
    assert env_r.client is not None
    env_r.client._state_name = "ROUND_EVAL"
    env_r.client._ante = 8
    env_r.client._blind_on_deck = "Boss"
    env_r.client._won = True
    env_r.state = env_r.client.get_state()
    rew_win, done_win = env_r._advance_until_shop_or_done_inner()
    assert done_win is True and rew_win >= 1.5

    # 5. Per-stake advantage normalization & BC wins-only helper
    raw_adv = np.array([1.0, 3.0, 10.0, 20.0], dtype=np.float32)
    normed = _normalize_advantages_by_stake(raw_adv, [4, 4, 8, 8])
    assert abs(float(normed[:2].mean())) < 1e-5 and abs(float(normed[2:].mean())) < 1e-5
    flags_fb, used_fb, _ = _bc_actor_mask_for_episodes([{"won": True}] * 3 + [{"won": False}] * 5, True, min_wins=8)
    assert used_fb is False and all(flags_fb)
    flags_ok, used_ok, _ = _bc_actor_mask_for_episodes([{"won": True}] * 8 + [{"won": False}] * 4, True, min_wins=8)
    assert used_ok is True and sum(flags_ok) == 8

    # 6. Weights-only .pt resume triggers critic_warmup_updates cleanly
    w_only = tmp_path / "weights_only_v6.pt"
    lat_w = tmp_path / "weights_only_v6.latest.pt"
    met_w = tmp_path / "weights_only_v6.metrics.jsonl"
    out_w = tmp_path / "resumed_w.pt"
    save_shop_policy(w_only, BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2), meta={"update": 10})
    run_shop_rl_training(
        deck="b_yellow", stake=1, bc_games=0, ppo_updates=2, games_per_update=2,
        ppo_epochs=1, batch_size=16, val_games=2, eval_every=2, save_every=2,
        d_model=64, nhead=4, dim_feedforward=128, num_layers=2,
        workers=1, device="cpu", resume_path=w_only,
        out_path=out_w, latest_path=lat_w, metrics_log=met_w, critic_warmup_updates=1,
    )
    assert out_w.is_file() and met_w.is_file()


def test_post_v6_audit_p0_p1_p2_bugfixes() -> None:
    """Regression suite for P0/P1/P2 audit fixes across env, hand_solver, shop_solver, consumable_solver, and features."""
    import inspect
    from balatro_ai.engine.cards import BlindInfo, JokerCard, PlayingCard
    from balatro_ai.solver.consumable_solver import solve_pack
    from balatro_ai.solver.hand_solver import _effective_eval_state, solve_hand
    from balatro_ai.solver.shop_solver import _count_pillars, _effective_boss_target, evaluate_joker_value, solve_blind_select
    from balatro_ai.train.shop_transformer import _joker_live_scalars, _quick_power_proxy
    from balatro_ai.train.train_shop_rl import run_shop_rl_training

    # P0-1: Held face-down Steel, Shoot the Moon, and Blackboard score in HeadlessBalatroClient.play()
    # while unplayed held cards stay hidden in client._hand.
    c_mark = HeadlessBalatroClient(seed="AUDIT_P0_1")
    c_mark.start_run(deck="b_yellow", stake=1, seed="AUDIT_P0_1")
    c_mark._state_name = "SELECTING_HAND"
    c_mark._blind = BlindInfo(key="bl_mark", name="The Mark", boss=True, chips_needed=10_000_000)
    c_mark._chips = 0.0
    c_mark._hands_left = 4
    c_mark._discards_left = 3
    c_mark._jokers = [
        JokerCard(index=1, sort_id=1, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1),
        JokerCard(index=2, sort_id=2, key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3.0}),
    ]
    c_mark._hand = [
        PlayingCard(index=1, sort_id=11, rank="2", rank_id=2, suit="Spades", base_chips=2, hidden=False),
        PlayingCard(index=2, sort_id=12, rank="Q", rank_id=12, suit="Spades", base_chips=10, enhancement="m_steel", hidden=True),
    ]
    c_mark.play([1])
    # High Card 2 (Lv1: 5c+1m + 2c = 7 chips), held Steel Queen triggers x1.5 (=1.5) then Shoot the Moon +13 (=14.5), Blackboard x3 (=43.5) => floor(7 * 43.5) = 304!
    assert c_mark._chips == 304.0
    assert len(c_mark._hand) >= 1 and any(c.sort_id == 12 and c.hidden for c in c_mark._hand)

    # Verify Reserved Parking (+$1 deterministic with Oops) & end-of-round Gold (+$3) both proc on held face-down cards
    c_mark2 = HeadlessBalatroClient(seed="AUDIT_P0_1B")
    c_mark2.start_run(deck="b_yellow", stake=1, seed="AUDIT_P0_1B")
    c_mark2._state_name = "SELECTING_HAND"
    c_mark2._blind = BlindInfo(key="bl_mark", name="The Mark", boss=True, chips_needed=10)
    c_mark2._chips = 0.0
    c_mark2._money = 10
    c_mark2._hands_left = 4
    c_mark2._jokers = [
        JokerCard(index=1, sort_id=81, key="j_reserved_parking", name="Reserved Parking", rarity=1),
        JokerCard(index=2, sort_id=82, key="j_oops", name="Oops! All 6s", rarity=2),
    ]
    c_mark2._hand = [
        PlayingCard(index=1, sort_id=91, rank="5", rank_id=5, suit="Spades", base_chips=5, hidden=False),
        PlayingCard(index=2, sort_id=92, rank="Q", rank_id=12, suit="Hearts", base_chips=10, enhancement="m_gold", hidden=True),
    ]
    c_mark2.play([1])
    assert c_mark2._money == 14  # +$1 Reserved Parking + $3 Gold held at blind win

    # P0-2: Amber Acorn strips hidden joker keys in get_state(), uses pessimistic reversed order via known_jokers,
    # disables false Phase-1 lethal, stays hidden mid-blind, and unhides on defeat.
    c_acorn = HeadlessBalatroClient(seed="AUDIT_P0_2")
    c_acorn.start_run(deck="b_yellow", stake=1, seed="AUDIT_P0_2")
    c_acorn._state_name = "SELECTING_HAND"
    c_acorn._blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", boss=True, chips_needed=100)
    c_acorn._chips = 0.0
    c_acorn._hands_left = 4
    c_acorn._discards_left = 0
    real_jokers = [
        JokerCard(index=1, sort_id=21, key="j_joker", name="Joker", rarity=1, ability={"mult": 10.0}),
        JokerCard(index=2, sort_id=22, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": 3.0}),
    ]
    c_acorn._jokers = [JokerCard(index=1, sort_id=22, key="j_cavendish", name="Cavendish", hidden=True, ability={"extra": 3.0}),
                       JokerCard(index=2, sort_id=21, key="j_joker", name="Joker", hidden=True, ability={"mult": 10.0})]
    c_acorn._hand = [
        PlayingCard(index=1, sort_id=31, rank="A", rank_id=14, suit="Spades", base_chips=11),
        PlayingCard(index=2, sort_id=32, rank="9", rank_id=9, suit="Hearts", base_chips=9),
    ]
    st_acorn = c_acorn.get_state()
    assert st_acorn.jokers[0].hidden is True and st_acorn.jokers[0].key == ""
    st_acorn.known_jokers = list(real_jokers)
    eval_ac, acorn_flag = _effective_eval_state(st_acorn)
    assert acorn_flag is True
    # Worst-case order puts Cavendish (xmult) BEFORE Joker (+mult)
    assert eval_ac.jokers[0].key == "j_cavendish" and eval_ac.jokers[1].key == "j_joker"
    # Hand 1 solve_hand must NOT return Phase-1 "lethal" when acorn_hidden=True
    dec_ac = solve_hand(st_acorn)
    assert dec_ac.action == "play" and dec_ac.reason != "lethal"
    # Mid-blind play (208 < 1000) keeps jokers hidden (real 1.0.1o never unhides mid-blind)
    c_acorn._blind.chips_needed = 1000
    c_acorn.play([1])
    assert all(j.hidden for j in c_acorn._jokers)
    # Defeating Amber Acorn unhides all jokers
    c_acorn._chips = 1000.0
    c_acorn._finish_blind_win()
    assert all(not j.hidden for j in c_acorn._jokers)

    # P0-3: Safe local CPU & higher-precision validation defaults
    sig = inspect.signature(run_shop_rl_training)
    assert sig.parameters["val_games"].default == 120
    assert sig.parameters["eval_every"].default == 8

    # P1-1a: Blueprint/Brainstorm do not fake xmult pillar when no real xMult joker is owned
    bp = JokerCard(index=1, sort_id=41, key="j_blueprint", name="Blueprint", rarity=3)
    gj = JokerCard(index=2, sort_id=42, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 8.0})
    co = JokerCard(index=3, sort_id=43, key="j_constellation", name="Constellation", rarity=2, ability={"x_mult": 1.5})
    assert _count_pillars([bp, gj])["xmult"] == 0
    assert _count_pillars([bp, co])["xmult"] == 2

    # P1-1b: 5/5 Buffoon Pack chooses victim using unified _score_pack_option ranking matching the 4/5 pick
    c_pack = HeadlessBalatroClient(seed="AUDIT_P1_1B")
    c_pack.start_run(deck="b_yellow", stake=1, seed="AUDIT_P1_1B")
    c_pack._state_name = "SMODS_BOOSTER_OPENED"
    c_pack._pack_type = "BUFFOON_PACK"
    c_pack._ante = 3
    c_pack._joker_slots = 5
    c_pack._jokers = [
        JokerCard(index=1, sort_id=51, key="j_joker", name="Joker", rarity=1, cost=2, sell_cost=1, ability={"mult": 4.0}),
        JokerCard(index=2, sort_id=52, key="j_green_joker", name="Green Joker", rarity=1, cost=4, sell_cost=2, ability={"mult": 12.0}),
        JokerCard(index=3, sort_id=53, key="j_supernova", name="Supernova", rarity=1, cost=5, sell_cost=2),
        JokerCard(index=4, sort_id=54, key="j_bull", name="Bull", rarity=2, cost=6, sell_cost=3),
        JokerCard(index=5, sort_id=55, key="j_blue_joker", name="Blue Joker", rarity=1, cost=5, sell_cost=2),
    ]
    c_pack._pack_cards = [
        {"index": 1, "sort_id": 501, "key": "j_loyalty_card", "set": "Joker", "name": "Loyalty Card", "rarity": 2, "cost": 5, "can_select": False, "ability": {"loyalty_remaining": 5, "extra": {"Xmult": 4, "every": 5}}},
        {"index": 2, "sort_id": 502, "key": "j_constellation", "set": "Joker", "name": "Constellation", "rarity": 2, "cost": 6, "can_select": False, "ability": {"x_mult": 1.0, "extra": 0.1}},
    ]
    st_p5 = c_pack.get_state()
    act5 = solve_pack(st_p5)
    assert act5.action == "sell_joker" and "Constellation" in act5.reason
    st_p4 = c_pack.sell_joker(act5.index)
    act4 = solve_pack(st_p4)
    assert act4.action == "pack_select" and act4.index == 2  # Constellation, matching the sell reason!

    # P1-2: The Eye never burns a 0-pt debuffed Pair hand when discards remain
    c_eye = HeadlessBalatroClient(seed="AUDIT_P1_2")
    c_eye.start_run(deck="b_yellow", stake=1, seed="AUDIT_P1_2")
    c_eye._state_name = "SELECTING_HAND"
    c_eye._blind = BlindInfo(key="bl_eye", name="The Eye", boss=True, chips_needed=1500)
    c_eye._hands["Pair"].played_this_round = 1
    c_eye._hands["Pair"].level = 5
    c_eye._hands_left = 3
    c_eye._discards_left = 2
    c_eye._hand = [
        PlayingCard(index=1, sort_id=61, rank="A", rank_id=14, suit="Spades", base_chips=11),
        PlayingCard(index=2, sort_id=62, rank="A", rank_id=14, suit="Hearts", base_chips=11),
        PlayingCard(index=3, sort_id=63, rank="2", rank_id=2, suit="Clubs", base_chips=2),
        PlayingCard(index=4, sort_id=64, rank="5", rank_id=5, suit="Diamonds", base_chips=5),
        PlayingCard(index=5, sort_id=65, rank="7", rank_id=7, suit="Spades", base_chips=7),
    ]
    dec_eye = solve_hand(c_eye.get_state())
    assert not (dec_eye.action == "play" and dec_eye.hand_name == "Pair")

    # P1-3, P2-1, P2-2: Boss rerolls, Shoot the Moon live scalar, Needle SHOP boss target
    c_reroll = HeadlessBalatroClient(seed="AUDIT_REROLL")
    c_reroll.start_run(deck="b_yellow", stake=1, seed="AUDIT_REROLL")
    c_reroll._state_name = "BLIND_SELECT"
    c_reroll._blind_on_deck = "Boss"
    c_reroll._money = 20
    c_reroll._vouchers.append("v_directors_cut")
    c_reroll._jokers = [JokerCard(index=1, sort_id=71, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1)]
    c_reroll._blind_choices["Boss"] = {"key": "bl_mark", "name": "The Mark", "chips_needed": 1600, "state": "Select"}
    assert solve_blind_select(c_reroll.get_state()).action == "reroll_boss"
    c_reroll._jokers = [JokerCard(index=1, sort_id=72, key="j_blueprint", name="Blueprint", rarity=3)]
    c_reroll._blind_choices["Boss"] = {"key": "bl_final_acorn", "name": "Amber Acorn", "chips_needed": 50000, "state": "Select"}
    assert solve_blind_select(c_reroll.get_state()).action == "reroll_boss"

    stm = JokerCard(index=1, sort_id=73, key="j_shoot_the_moon", name="Shoot the Moon", rarity=1)
    assert _joker_live_scalars(stm, state=c_reroll.get_state())[1] > 0.0
    assert _joker_live_scalars(stm, state=None)[1] == 13.0

    c_reroll._state_name = "SHOP"
    c_reroll._hands_left = 0
    c_reroll._blind_choices["Boss"] = {"key": "bl_needle", "name": "The Needle", "chips_needed": 1000, "state": "Select"}
    # With 4 expected full hands in SHOP, 1000 * (4 * 0.75) = 3000 (not 1500 from leftover hands_left=0)
    assert _effective_boss_target(c_reroll.get_state()) == 3000.0

    # Off-archetype hand-locked xMult checks (j_family in Pair vs Four of a Kind)
    fam = JokerCard(index=1, sort_id=99, key="j_family", name="The Family", rarity=3, ability={"extra": 4.0})
    assert _count_pillars([fam], primary_hand="Pair")["xmult"] == 0
    assert _count_pillars([fam], primary_hand="Four of a Kind")["xmult"] == 1
    c_pair = HeadlessBalatroClient(seed="AUDIT_ARCH_01")
    c_pair.start_run(deck="b_yellow", stake=1, seed="AUDIT_ARCH_01")
    c_pair._state_name = "SHOP"
    c_pair._ante = 4
    c_pair._hands["Pair"].level = 6
    c_pair._hands["Pair"].played = 8
    c_pair._jokers = [
        JokerCard(index=1, sort_id=101, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10.0}),
    ]
    assert evaluate_joker_value(fam, c_pair.get_state(), price=0) < 0.0

    # Boss-aware _quick_power_proxy (The Flint ~0.25x, The Needle ~0.25x)
    c_pair._blind_on_deck = "Boss"
    c_pair._blind_choices["Small"] = {"key": "bl_small", "name": "Small Blind", "chips_needed": 1000, "state": "Defeated"}
    c_pair._blind_choices["Big"] = {"key": "bl_big", "name": "Big Blind", "chips_needed": 1500, "state": "Defeated"}
    c_pair._blind_choices["Boss"] = {"key": "bl_goad", "name": "The Goad", "chips_needed": 2000, "state": "Select"}
    p_base = _quick_power_proxy(c_pair.get_state())
    c_pair._blind_choices["Boss"] = {"key": "bl_flint", "name": "The Flint", "chips_needed": 2000, "state": "Select"}
    p_flint = _quick_power_proxy(c_pair.get_state())
    c_pair._blind_choices["Boss"] = {"key": "bl_needle", "name": "The Needle", "chips_needed": 1000, "state": "Select"}
    p_needle = _quick_power_proxy(c_pair.get_state())
    assert 0.20 * p_base <= p_flint <= 0.30 * p_base
    assert 0.20 * p_base <= p_needle <= 0.30 * p_base

    # reset_schedule parameter exists on run_shop_rl_training
    assert sig.parameters["reset_schedule"].default is False


def test_audit_batch2_rl_and_v6_ckpt_compat(tmp_path: Path) -> None:
    import torch
    from balatro_ai.engine.cards import ConsumableCard, JokerCard, ShopItem
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.train.free_shop_env import _auto_use_shop_consumables
    from balatro_ai.train.shop_transformer import (
        BalatroShopTransformer,
        ShopStateTokenizer,
        _expected_round_hands_discards,
        _joker_live_scalars,
        _quick_power_proxy,
        choose_shop_action,
        collate_obs,
        load_shop_policy,
    )

    # 1. Dynamic scalars & Plasma proxy & Burglar Blueprint chain
    c = HeadlessBalatroClient(seed="BATCH2_FEAT")
    c.start_run(deck="b_plasma", stake=1, seed="BATCH2_FEAT")
    c._state_name = "SHOP"
    c._tarots_used = 7
    c._skips = 3
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, sort_id=2, key="j_burglar", name="Burglar", rarity=2),
        JokerCard(index=3, sort_id=3, key="j_fortune_teller", name="Fortune Teller", rarity=1),
        JokerCard(index=4, sort_id=4, key="j_throwback", name="Throwback", rarity=2, ability={"x_mult": 1.0}),
        JokerCard(index=5, sort_id=5, key="j_brainstorm", name="Brainstorm", rarity=3),
    ]
    st = c.get_state()
    _, ft_m, _ = _joker_live_scalars(st.jokers[2], state=st)
    _, _, tb_x = _joker_live_scalars(st.jokers[3], state=st)
    assert ft_m == 7.0 and tb_x == 1.75
    assert _expected_round_hands_discards(st)[0] == 13
    assert _quick_power_proxy(st) > 2000.0

    # 2. Ready Invisible Joker blocked in swap_sell_mask; Perkeo protects c_hex/c_death when len(consumables)==1
    c._jokers = [
        JokerCard(index=1, sort_id=11, key="j_invisible", name="Invisible Joker", rarity=3, ability={"invis_rounds": 2, "extra": 2}),
        JokerCard(index=2, sort_id=12, key="j_joker", name="Joker", rarity=1, sell_cost=2),
        JokerCard(index=3, sort_id=13, key="j_perkeo", name="Perkeo", rarity=4),
        JokerCard(index=4, sort_id=14, key="j_sly", name="Sly Joker", rarity=1),
        JokerCard(index=5, sort_id=15, key="j_wily", name="Wily Joker", rarity=1),
    ]
    c._shop_jokers = [ShopItem(index=1, sort_id=21, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    c._consumables = [ConsumableCard(index=1, sort_id=31, key="c_death", set="Tarot", name="Death", can_use=True)]
    c._money = 10
    st2 = c.get_state()
    sw_mask = ShopStateTokenizer.swap_sell_mask(st2, 0)
    assert bool(sw_mask[0]) is False and bool(sw_mask[1]) is True

    c._consumables = [ConsumableCard(index=1, sort_id=32, key="c_hermit", set="Tarot", name="The Hermit", can_use=True)]
    st_auto = _auto_use_shop_consumables(c, c.get_state())
    assert len(st_auto.consumables) == 1

    # 3. Verify v6 checkpoint fails cleanly with ValueError on v7 tokenizer, and v7 save/load round-trip works
    import pytest
    ckpt_p = Path("balatro_ai/train/checkpoints/v6_y_s1_vm2_explore.pt")
    if ckpt_p.is_file():
        with pytest.raises(ValueError, match="tokenizer_version"):
            load_shop_policy(ckpt_p, device="cpu")
    m_v7 = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    v7_ckpt = tmp_path / "v7_roundtrip.pt"
    from balatro_ai.train.shop_transformer import save_shop_policy
    save_shop_policy(v7_ckpt, m_v7, meta={"v": 7})
    m_v7_loaded, meta_v7 = load_shop_policy(v7_ckpt, device="cpu")
    assert meta_v7.get("v") == 7
    dec_v7, act_i, _, _, _ = choose_shop_action(st2, model=m_v7_loaded, deterministic=True)
    assert dec_v7.action and isinstance(act_i, int)

    # 4. Verify critic warmup optimizer only steps value_head without changing backbone/actor weights
    m_test = BalatroShopTransformer(d_model=64, nhead=4, dim_feedforward=128, num_layers=2)
    before_actor = {k: v.detach().clone() for k, v in m_test.named_parameters() if not k.startswith("value_head.")}
    c_opt = torch.optim.AdamW(m_test.value_head.parameters(), lr=1e-3, weight_decay=0.0)
    obs = ShopStateTokenizer.encode(st2)
    batch = collate_obs([obs], device="cpu")
    for p_name, p_param in m_test.named_parameters():
        p_param.requires_grad_(p_name.startswith("value_head."))
    _, _, vals = m_test.forward_policy(batch)
    c_opt.zero_grad()
    torch.nn.functional.smooth_l1_loss(vals, torch.ones_like(vals)).backward()
    c_opt.step()
    for p_param in m_test.parameters():
        p_param.requires_grad_(True)
    for k, prev_v in before_actor.items():
        cur_v = dict(m_test.named_parameters())[k]
        assert torch.equal(cur_v, prev_v)


def test_v7_features_and_ppo_stability(tmp_path: Path) -> None:
    import json
    import math
    from balatro_ai.engine.cards import JokerCard, ShopItem
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.train.free_shop_env import FreeShopEnv
    from balatro_ai.train.shop_transformer import (
        ACT_SELL_BASE,
        MAX_BOOSTERS,
        MAX_OWNED_JOKERS,
        MAX_SHOP_ITEMS,
        ShopStateTokenizer,
        _joker_live_scalars,
        _quick_power_proxy,
    )
    from balatro_ai.train.train_shop_rl import run_shop_rl_training

    c = HeadlessBalatroClient(seed="V7_FEAT_01")
    c.start_run(deck="b_yellow", stake=1, seed="V7_FEAT_01")
    c._state_name = "SHOP"
    c._money = 30
    c._jokers = [
        JokerCard(index=1, sort_id=1, key="j_photograph", name="Photograph", rarity=1, sell_cost=2),
        JokerCard(index=2, sort_id=2, key="j_hanging_chad", name="Hanging Chad", rarity=1, sell_cost=2),
        JokerCard(index=3, sort_id=3, key="j_mime", name="Mime", rarity=2, sell_cost=2),
    ]
    c._shop_jokers = [
        ShopItem(index=1, sort_id=11, key="c_mercury", set="Planet", name="Mercury", cost=3, can_buy_and_use=True),
        ShopItem(index=2, sort_id=12, key="c_hermit", set="Tarot", name="The Hermit", cost=3, can_buy_and_use=True),
    ]
    c._shop_vouchers = [
        ShopItem(index=1, sort_id=21, key="v_nacho_tong", set="Voucher", name="Nacho Tong", cost=10),
        ShopItem(index=2, sort_id=22, key="v_directors_cut", set="Voucher", name="Director's Cut", cost=10),
    ]
    st = c.get_state()

    # 1. Retrigger scalars non-trivial
    _, _, chad_xm = _joker_live_scalars(st.jokers[1], state=st)
    _, _, mime_xm = _joker_live_scalars(st.jokers[2], state=st)
    assert chad_xm == 1.75 and mime_xm >= 1.15

    # 2. Voucher & consumable semantic columns + g[54..57]
    obs = ShopStateTokenizer.encode(st)
    v_off = MAX_OWNED_JOKERS + MAX_SHOP_ITEMS + MAX_BOOSTERS
    assert obs["entity_nums"][v_off + 0, 2] == 1.0  # v_nacho_tong -> hand voucher
    assert obs["entity_nums"][v_off + 0, 10] == 1.0  # tier2
    assert obs["entity_nums"][v_off + 1, 8] == 1.0  # v_directors_cut -> boss reroll
    assert obs["entity_nums"][MAX_OWNED_JOKERS + 0, 10] == 1.0  # Mercury matches Pair primary
    assert obs["entity_nums"][MAX_OWNED_JOKERS + 1, 11] > 0.5  # Hermit positive net profit ($20 - $3) / 20
    assert obs["global_feats"][56] > 0.0 or obs["global_feats"][54] != 0.0

    # 3. Acrobat scales final hand only: 4 hands -> (3 + 3) / 4 = 1.5x of baseline
    c_acr = HeadlessBalatroClient(seed="V7_ACR_01")
    c_acr.start_run(deck="b_yellow", stake=1, seed="V7_ACR_01")
    c_acr._state_name = "SHOP"
    c_acr._jokers = [JokerCard(index=1, sort_id=31, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})]
    p_base = _quick_power_proxy(c_acr.get_state())
    c_acr._jokers.append(JokerCard(index=2, sort_id=32, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3}))
    p_acr = _quick_power_proxy(c_acr.get_state())
    assert math.isclose(p_acr / p_base, 1.5, rel_tol=1e-5)

    # 4. FreeShopEnv raw blunder sell shaping penalty (-0.03)
    env = FreeShopEnv(deck="b_yellow", stake=1, fast_sim=True)
    env.reset(seed="V7_ENV_01")
    assert env.client is not None
    env.client._state_name = "SHOP"
    env.client._money = 12
    env.client._jokers = [JokerCard(index=1, sort_id=41, key="j_joker", name="Joker", rarity=1, sell_cost=1, ability={"mult": 4})]
    env.state = env.client.get_state()
    _, rew_sell, done_sell, _ = env.step(ACT_SELL_BASE + 0)
    assert not done_sell and math.isclose(rew_sell, -0.03, abs_tol=1e-6)

    # 5. End-to-end 1-update v7 BC + PPO smoke test logs ev & rollout_temp cleanly
    mpath = tmp_path / "v7_smoke.metrics.jsonl"
    out_pt = tmp_path / "v7_smoke.pt"
    run_shop_rl_training(
        deck="b_yellow",
        stake=1,
        bc_games=2,
        bc_epochs=1,
        ppo_updates=1,
        games_per_update=2,
        val_games=0,
        workers=1,
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        num_layers=1,
        out_path=out_pt,
        metrics_log=mpath,
        device="cpu",
    )
    rows = [json.loads(ln) for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert "ev" in rows[0] and "rollout_temp" in rows[0]
    assert abs(rows[0]["rollout_temp"] - 0.85) < 1e-3


def test_carbon_audit_15_rl_and_proxy_fixes(tmp_path: Path) -> None:
    import json
    import math
    import torch
    from torch.distributions import Categorical
    from balatro_ai.engine.cards import JokerCard, ShopItem
    from balatro_ai.sim.env import HeadlessBalatroClient
    from balatro_ai.train.free_shop_env import FreeShopEnv
    from balatro_ai.train.shop_transformer import (
        ACT_SELL_BASE,
        BalatroShopTransformer,
        _joker_live_scalars,
        _quick_power_proxy,
        save_shop_policy,
    )
    from balatro_ai.train.train_shop_rl import _tempered_masked_logits, run_shop_rl_training

    # [P0-1] Tempered rollout & update distribution match identically (step-0 ratio == 1.0, E[grad log pi] == 0)
    raw_logits = torch.tensor([[1.7, -0.4, 0.9, 3.1]], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([[True, True, False, True]])
    t_logits = _tempered_masked_logits(raw_logits, mask, 0.85)
    dist = Categorical(logits=t_logits)
    act = torch.tensor([0])
    old_lp = dist.log_prob(act).detach()
    new_lp = Categorical(logits=_tempered_masked_logits(raw_logits, mask, 0.85)).log_prob(act)
    assert torch.allclose(torch.exp(new_lp - old_lp), torch.ones_like(new_lp), atol=1e-6)
    # Score-function zero-baseline expectation: sum_a pi_T(a) * d/d(raw_logits) log pi_T(a) == 0
    probs = dist.probs.detach()
    weighted_logp = (probs * dist.logits).sum()
    weighted_logp.backward()
    assert raw_logits.grad is not None and float(raw_logits.grad.abs().max().item()) < 1e-6

    # [P0-2] Cross-stake resume resets best_fitness and triggers unclipped critic warmup
    m_s1 = BalatroShopTransformer(d_model=32, nhead=4, dim_feedforward=64, num_layers=1)
    s1_ckpt = tmp_path / "s1_prev.pt"
    save_shop_policy(
        s1_ckpt,
        m_s1,
        meta={"stake": 1, "cur_stake": 1, "best_fitness": 99.0, "promote_streak": 2, "upd": 5},
    )
    s2_metrics = tmp_path / "s2_resume.metrics.jsonl"
    s2_out = tmp_path / "s2_out.pt"
    run_shop_rl_training(
        deck="b_yellow",
        stake=2,
        resume_path=s1_ckpt,
        bc_games=0,
        ppo_updates=1,
        games_per_update=1,
        val_games=0,
        critic_warmup_updates=2,
        workers=1,
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        num_layers=1,
        out_path=s2_out,
        metrics_log=s2_metrics,
        device="cpu",
    )
    s2_rows = [json.loads(ln) for ln in s2_metrics.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(s2_rows) == 1
    assert s2_rows[0]["critic_warmup"] is True and s2_rows[0]["pi_loss"] == 0.0
    saved_s2 = torch.load(s2_out.with_suffix(".latest.pt"), map_location="cpu", weights_only=False)
    assert float(saved_s2["best_fitness"]) < 90.0

    # [P1-2] SHOP Blueprint target: [Acrobat, Blueprint] == [Blueprint, Acrobat], and skips incompatible Golden Joker
    c_bp = HeadlessBalatroClient(seed="AUDIT_BP_SHOP")
    c_bp.start_run(deck="b_yellow", stake=1, seed="AUDIT_BP_SHOP")
    c_bp._state_name = "SHOP"
    j_base = JokerCard(index=1, sort_id=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 4})
    j_acr = JokerCard(index=2, sort_id=2, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3})
    j_bp = JokerCard(index=3, sort_id=3, key="j_blueprint", name="Blueprint", rarity=3)
    c_bp._jokers = [j_base]
    p_only_base = _quick_power_proxy(c_bp.get_state())
    c_bp._jokers = [j_base, j_acr, j_bp]
    p_acr_bp = _quick_power_proxy(c_bp.get_state())
    c_bp._jokers = [j_base, j_bp, j_acr]
    p_bp_acr = _quick_power_proxy(c_bp.get_state())
    # 3 normal hands (1x) + 1 final hand (3x * 3x = 9x) -> 12 / 4 = 3.0x of base (NOT 9.0x!)
    assert math.isclose(p_acr_bp, p_bp_acr, rel_tol=1e-5)
    assert math.isclose(p_acr_bp / p_only_base, 3.0, rel_tol=1e-5)

    j_gold = JokerCard(index=2, sort_id=4, key="j_golden", name="Golden Joker", rarity=1)
    j_cav = JokerCard(index=3, sort_id=5, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3}})
    c_bp._jokers = [j_bp, j_gold, j_cav]
    _, _, bp_xm = _joker_live_scalars(c_bp.get_state().jokers[0], state=c_bp.get_state())
    assert math.isclose(bp_xm, 3.0, rel_tol=1e-5)

    # [P1-6] FreeShopEnv sell_joker exemptions: j_egg and cash-unlocking sells are NOT penalized
    env = FreeShopEnv(deck="b_yellow", stake=1, fast_sim=True)
    env.reset(seed="AUDIT_SELL_EXEMPT")
    assert env.client is not None
    env.client._state_name = "SHOP"
    env.client._money = 10
    env.client._jokers = [JokerCard(index=1, sort_id=51, key="j_egg", name="Egg", rarity=1, sell_cost=9)]
    env.state = env.client.get_state()
    _, r_egg, _, _ = env.step(ACT_SELL_BASE + 0)
    assert math.isclose(r_egg, 0.0, abs_tol=1e-6)

    env.client._money = 3
    env.client._jokers = [JokerCard(index=1, sort_id=52, key="j_joker", name="Joker", rarity=1, sell_cost=2)]
    env.client._shop_jokers = [ShopItem(index=1, sort_id=61, key="j_cavendish", set="Joker", name="Cavendish", cost=5, rarity=1)]
    env.state = env.client.get_state()
    _, r_unlock, _, _ = env.step(ACT_SELL_BASE + 0)
    assert math.isclose(r_unlock, 0.0, abs_tol=1e-6)


def test_live_overhaul_tcp_free_shop_env_and_port_parser() -> None:
    import json
    import socket
    import threading
    from balatro_ai.train.free_shop_env import FreeShopEnv
    from balatro_ai.train.train_shop_rl import _live_balatro_seed, parse_live_ports

    assert parse_live_ports("12346-12353") == [12346, 12347, 12348, 12349, 12350, 12351, 12352, 12353]
    assert parse_live_ports("12346, 12348-12349") == [12346, 12348, 12349]
    assert _live_balatro_seed("PPO_U1_b_yellow_0001", deterministic=False) is None
    det_s = _live_balatro_seed("RL_VAL_b_yellow_0001", deterministic=True)
    assert det_s is not None and len(det_s) == 8 and det_s.isalnum() and det_s.isupper()

    # Spin up a local loopback JSON-RPC bridge server to verify FreeShopEnv(live_port=...) over real TCP
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(2)
    seen_actions: list[str] = []
    phase = {"state": "MENU", "won": False}

    def _make_mock_state() -> dict:
        return {
            "state_name": phase["state"],
            "ready": True,
            "won": phase["won"],
            "game_over": False,
            "deck": "b_yellow",
            "stake": 1,
            "ante": 1,
            "round": 1,
            "money": 20,
            "bankrupt_at": 0,
            "interest_cap": 25,
            "hands_left": 4,
            "discards_left": 3,
            "hand_size": 8,
            "joker_slots": 5,
            "consumable_slots": 2,
            "blind_on_deck": "Big",
            "blind": {"key": "bl_small", "name": "Small Blind", "chips_needed": 300, "boss": False, "disabled": False},
            "blind_choices": {
                "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 300},
                "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 450},
                "Boss": {"key": "bl_club", "state": "Upcoming", "chips_needed": 600},
            },
            "hand": [
                {"index": i, "sort_id": i, "rank": "Ace", "id": 14, "suit": "Spades", "base_chips": 11}
                for i in range(1, 6)
            ],
            "full_deck": [
                {"index": i, "sort_id": i, "rank": "Ace", "id": 14, "suit": "Spades", "base_chips": 11}
                for i in range(1, 15)
            ],
            "jokers": [],
            "consumables": [],
            "hands": {
                "Flush Five": {"visible": True, "level": 1, "chips": 160, "mult": 16, "l_chips": 50, "l_mult": 3, "played": 0, "played_this_round": 0},
                "Pair": {"visible": True, "level": 1, "chips": 10, "mult": 2, "l_chips": 15, "l_mult": 1, "played": 0, "played_this_round": 0},
            },
            "shop": {"reroll_cost": 5, "free_rerolls": 0, "jokers": [], "vouchers": [], "boosters": []},
        }

    def _server_loop() -> None:
        conn, _ = srv.accept()
        buf = b""
        try:
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    req = json.loads(line.decode("utf-8"))
                    act = req["action"]
                    seen_actions.append(act)
                    if act == "start_run":
                        phase["state"] = "BLIND_SELECT"
                        phase["won"] = False
                    elif act == "select_blind":
                        phase["state"] = "SELECTING_HAND"
                    elif act == "play":
                        phase["state"] = "ROUND_EVAL"
                    elif act == "cash_out":
                        phase["state"] = "SHOP"
                    elif act == "next_round":
                        phase["state"] = "ROUND_EVAL"
                        phase["won"] = True
                    elif act == "dismiss_win":
                        phase["state"] = "MENU"
                        phase["won"] = False
                    resp = {"ok": True, "data": _make_mock_state()} if act == "get_state" else {"ok": True}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_server_loop, daemon=True)
    t.start()
    env_live = FreeShopEnv(deck="b_yellow", stake=1, live_port=port, live_speed="20x")
    try:
        obs, done, info = env_live.reset()
        assert not done and obs is not None and info["stake"] == 1
        assert "switch_profile" in seen_actions and "set_speed" in seen_actions and "start_run" in seen_actions
        obs2, rew2, done2, info2 = env_live.step(0)  # next_round -> mock win -> dismiss_win!
        assert done2 and obs2 is None and info2["won"] is True and rew2 >= 1.5
        assert "dismiss_win" in seen_actions
    finally:
        if env_live.live_client is not None:
            env_live.live_client.close()
        t.join(timeout=2.0)




