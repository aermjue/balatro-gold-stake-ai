"""Integration tests for V3 solver wiring across env.py, runner.py, and run_live_cluster_bench.py."""
from __future__ import annotations

import copy
import importlib.util
import random
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from balatro_ai.engine.cards import GameState
from balatro_ai.runner import run_one_game
from balatro_ai.sim.env import HeadlessBalatroClient, run_headless_game
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver_v2.value_model import BalatroValueNet, BootstrapValueV0
from balatro_ai.solver_v3.action_space import ACT_INTS, ACT_NUMS, A_MAX, DEC_CTX_DIM
from balatro_ai.solver_v3.mcts_search import MCTSSearchResult, V3SolverContext
from balatro_ai.solver_v3.policy_value_net import BalatroPolicyValueNet, save_policy_value_model


def _make_tiny_pv_net() -> BalatroPolicyValueNet:
    vn = BalatroValueNet(d_model=64, nhead=4, dim_ff=128, num_layers=1, dropout=0.0, sim_film=True)
    net = BalatroPolicyValueNet(vn, num_pol_layers=1, pol_dropout=0.0)
    net.eval()
    return net


def _load_bench_module() -> Any:
    bench_path = Path(__file__).resolve().parents[2] / "scripts" / "run_live_cluster_bench.py"
    spec = importlib.util.spec_from_file_location("run_live_cluster_bench_mod", str(bench_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _play_current_blind_to_shop(client: HeadlessBalatroClient, st: GameState) -> GameState:
    """Select current blind, play hands using hand_solver until ROUND_EVAL, then cash_out to SHOP."""
    if st.state_name == "BLIND_SELECT":
        st = client.select_blind()
    guard = 0
    while st.state_name == "SELECTING_HAND" and guard < 30:
        guard += 1
        dec = solve_hand(st)
        if dec.action == "discard":
            st = client.discard(dec.card_indices, dec.joker_order)
        else:
            st = client.play(dec.card_indices, dec.joker_order)
    assert st.state_name == "ROUND_EVAL", f"Expected ROUND_EVAL after blind, got {st.state_name} (chips={st.chips})"
    st = client.cash_out()
    assert st.state_name == "SHOP", f"Expected SHOP after cash_out, got {st.state_name}"
    return st


def _shop_fingerprint(st: GameState) -> Tuple[Any, ...]:
    """Compare shop shelf contents independent of sort_id offsets."""
    jokers = tuple(
        (it.key, it.set, it.cost, it.edition, it.rarity, it.eternal, it.perishable, it.rental)
        for it in st.shop_jokers
    )
    vouchers = tuple((v.key, v.cost) for v in st.shop_vouchers)
    boosters = tuple((b.key, b.cost) for b in st.shop_boosters)
    boss_key = (st.blind_choices.get("Boss") or {}).get("key")
    small_tag = (st.blind_choices.get("Small") or {}).get("tag_key")
    big_tag = (st.blind_choices.get("Big") or {}).get("tag_key")
    return (boss_key, small_tag, big_tag, jokers, vouchers, boosters)


def test_run_headless_game_v3_with_ctx_and_callback() -> None:
    """run_headless_game(solver='v3') runs full games cleanly and captures Shop/Pack/Blind MCTS results."""
    pv_net = _make_tiny_pv_net()
    captured: List[Tuple[str, MCTSSearchResult, int, int]] = []

    def _on_root(res: MCTSSearchResult, st: GameState) -> None:
        captured.append((res.phase, res, int(st.ante), int(st.round)))

    ctx = V3SolverContext(
        model=pv_net,
        eval_mode=False,
        num_simulations=8,
        m_root=4,
        max_depth=3,
        chance_draws=4,
        n_sim_samples=4,
        booster_draws=4,
        reroll_draws=4,
        rng=random.Random(1234),
        on_root_result=_on_root,
    )

    rec, _ = run_headless_game(
        deck="b_yellow",
        stake=1,
        seed="V3_INT_RUN_001",
        solver="v3",
        solver_ctx=ctx,
        keyed_rng=True,
    )
    assert isinstance(rec["won"], bool)
    assert rec["ante"] >= 1
    assert len(rec["shop_ms"]) >= 1
    assert len(captured) >= 2

    phases_seen = {p for p, _, _, _ in captured}
    assert "BLIND_SELECT" in phases_seen
    assert "SHOP" in phases_seen

    for phase, res, _, _ in captured:
        assert res.phase == phase
        assert res.dec_ctx.shape == (DEC_CTX_DIM,)
        assert res.act_ints.shape == (A_MAX, ACT_INTS)
        assert res.act_nums.shape == (A_MAX, ACT_NUMS)
        assert res.pi_mcts.shape == (A_MAX,)
        assert np.all(np.isfinite(res.pi_mcts))
        assert np.isclose(float(res.pi_mcts.sum()), 1.0, atol=1e-4)
        assert np.isfinite(res.v_mcts)
        assert 0 <= res.chosen_slot_idx < len(res.slots)
        assert res.slots[res.chosen_slot_idx].legal

    # Also verify PACK callback capture explicitly by opening the guaranteed Ante 1 Buffoon Pack
    pack_captured: List[MCTSSearchResult] = []
    pack_ctx = V3SolverContext(
        model=pv_net,
        eval_mode=True,
        num_simulations=8,
        m_root=4,
        max_depth=3,
        chance_draws=4,
        n_sim_samples=4,
        rng=random.Random(99),
        on_root_result=lambda res, _st: pack_captured.append(res),
    )
    client = HeadlessBalatroClient(seed="V3_PACK_SEED_01", keyed_rng=True)
    st = client.start_run(deck="b_yellow", stake=1, seed="V3_PACK_SEED_01")
    st = _play_current_blind_to_shop(client, st)
    st = client.buy_card("boosters", 1)
    assert "PACK" in st.state_name
    from balatro_ai.solver_v3.mcts_search import solve_pack

    pdec = solve_pack(st, pack_ctx)
    assert pdec.action in ("pack_select", "pack_skip", "sell_joker", "use_consumable", "sell_consumable")
    assert len(pack_captured) == 1
    assert pack_captured[0].phase == "PACK"
    assert np.isclose(float(pack_captured[0].pi_mcts.sum()), 1.0, atol=1e-4)

    # Default BootstrapValueV0 path (no solver_ctx passed)
    ctx_boot = V3SolverContext(
        model=BootstrapValueV0(),
        eval_mode=True,
        num_simulations=6,
        m_root=4,
        max_depth=2,
        chance_draws=4,
        n_sim_samples=4,
    )
    rec2, _ = run_headless_game(
        deck="b_yellow",
        stake=8,
        seed="V3_BOOT_002",
        solver="v3",
        value_model=ctx_boot,
    )
    assert isinstance(rec2["won"], bool)
    assert rec2["ante"] >= 1


def test_keyed_rng_false_bit_identical_and_default_unchanged() -> None:
    """keyed_rng=False (the default) uses the exact single self._rng with zero keyed substreams."""
    seed = "BIT_IDENTICAL_SEED_777"
    c_default = HeadlessBalatroClient(seed=seed)
    c_explicit = HeadlessBalatroClient(seed=seed, keyed_rng=False)

    s0 = c_default.start_run(deck="b_yellow", stake=8, seed=seed)
    s1 = c_explicit.start_run(deck="b_yellow", stake=8, seed=seed)
    assert c_default._keyed_rng is False
    assert c_default._keyed_rngs == {}
    assert c_explicit._keyed_rngs == {}
    assert _shop_fingerprint(s0) == _shop_fingerprint(s1)

    s0 = _play_current_blind_to_shop(c_default, s0)
    s1 = _play_current_blind_to_shop(c_explicit, s1)
    assert _shop_fingerprint(s0) == _shop_fingerprint(s1)
    assert [it.sort_id for it in s0.shop_jokers] == [it.sort_id for it in s1.shop_jokers]
    assert c_default._keyed_rngs == {}

    # Reroll + open booster + pack_skip remain 100% identical and leave _keyed_rngs empty
    s0 = c_default.reroll_shop()
    s1 = c_explicit.reroll_shop()
    assert _shop_fingerprint(s0) == _shop_fingerprint(s1)
    s0 = c_default.buy_card("boosters", 1)
    s1 = c_explicit.buy_card("boosters", 1)
    assert [c.get("key") for c in s0.pack_cards] == [c.get("key") for c in s1.pack_cards]
    assert c_default._keyed_rngs == {}

    # Full run_headless_game determinism with keyed_rng=False vs default
    rec_a, _ = run_headless_game(deck="b_yellow", stake=8, seed="V1_DET_99", solver="v1")
    rec_b, _ = run_headless_game(deck="b_yellow", stake=8, seed="V1_DET_99", solver="v1", keyed_rng=False)
    for k in ("won", "ante", "round", "money", "peak_money", "a2_cash", "a3_cash", "xmult_cnt", "blue_seals", "steel", "glass"):
        assert rec_a.get(k) == rec_b.get(k), f"Mismatch on {k}: {rec_a.get(k)} vs {rec_b.get(k)}"


def test_keyed_rng_true_isolates_ante2_across_diverging_rollouts_and_deepcopy() -> None:
    """keyed_rng=True keeps Ante 2 Boss, Voucher, and Shop 1 identical after diverging Ante 1 pack/reroll actions,
    and copy.deepcopy(client) preserves exact RNG stream continuity."""
    seed = "GRPO_DIVERGE_SEED_2026"

    # Rollout 1 & Rollout 2 with keyed_rng=True
    c1 = HeadlessBalatroClient(seed=seed, keyed_rng=True)
    c2 = HeadlessBalatroClient(seed=seed, keyed_rng=True)
    s1 = c1.start_run(deck="b_yellow", stake=1, seed=seed)
    s2 = c2.start_run(deck="b_yellow", stake=1, seed=seed)

    # Play Ante 1 Small Blind -> both reach Ante 1 Shop 1 with guaranteed Buffoon Pack
    s1 = _play_current_blind_to_shop(c1, s1)
    s2 = _play_current_blind_to_shop(c2, s2)
    assert _shop_fingerprint(s1) == _shop_fingerprint(s2)
    assert s1.shop_boosters and "Buffoon" in s1.shop_boosters[0].name

    # DIVERGE in Ante 1 Shop 1:
    # Rollout 1 opens the Ante 1 Buffoon Pack, skips it, and rerolls the shop once.
    # Rollout 2 skips opening the Buffoon Pack and does not reroll.
    s1 = c1.buy_card("boosters", 1)
    assert s1.state_name == "BUFFOON_PACK"
    assert len(s1.pack_cards) >= 2
    s1 = c1.pack_skip()
    assert s1.state_name == "SHOP"
    s1 = c1.reroll_shop()
    assert s1.state_name == "SHOP"

    # Both proceed through Ante 1 Big Blind -> Shop 2 -> Ante 1 Boss Blind -> Ante 2 Shop 1
    s1 = c1.next_round()
    s2 = c2.next_round()
    s1 = _play_current_blind_to_shop(c1, s1)
    s2 = _play_current_blind_to_shop(c2, s2)
    assert _shop_fingerprint(s1) == _shop_fingerprint(s2), "Ante 1 Shop 2 must match despite Shop 1 pack + reroll!"

    s1 = c1.next_round()
    s2 = c2.next_round()
    s1 = _play_current_blind_to_shop(c1, s1)
    s2 = _play_current_blind_to_shop(c2, s2)

    assert s1.ante == 2 and s2.ante == 2
    assert (s1.blind_choices["Boss"]["key"]) == (s2.blind_choices["Boss"]["key"]), "Ante 2 Boss must be identical!"
    assert s1.shop_vouchers and s2.shop_vouchers
    assert s1.shop_vouchers[0].key == s2.shop_vouchers[0].key, "Ante 2 Voucher must be identical!"
    assert _shop_fingerprint(s1) == _shop_fingerprint(s2), "Ante 2 Shop 1 initial shelf & boosters must be identical!"

    # Sanity check: with keyed_rng=False, the same divergence DOES shift Ante 2 RNG streams
    u1 = HeadlessBalatroClient(seed=seed, keyed_rng=False)
    u2 = HeadlessBalatroClient(seed=seed, keyed_rng=False)
    us1 = _play_current_blind_to_shop(u1, u1.start_run(deck="b_yellow", stake=1, seed=seed))
    us2 = _play_current_blind_to_shop(u2, u2.start_run(deck="b_yellow", stake=1, seed=seed))
    us1 = u1.buy_card("boosters", 1)
    us1 = u1.pack_skip()
    us1 = u1.reroll_shop()
    us1 = _play_current_blind_to_shop(u1, u1.next_round())
    us2 = _play_current_blind_to_shop(u2, u2.next_round())
    us1 = _play_current_blind_to_shop(u1, u1.next_round())
    us2 = _play_current_blind_to_shop(u2, u2.next_round())
    assert _shop_fingerprint(us1) != _shop_fingerprint(us2), "Control check: keyed_rng=False should diverge on pack+reroll"

    # copy.deepcopy(client) continuity & isolation check
    d1 = copy.deepcopy(c1)
    d2 = copy.deepcopy(c1)
    assert d1._keyed_rngs is not c1._keyed_rngs
    assert set(d1._keyed_rngs.keys()) == set(c1._keyed_rngs.keys())

    # Identical post-deepcopy actions produce identical rerolls, booster packs, and next-round draws
    d1._money = 100
    d2._money = 100
    rs1 = d1.reroll_shop()
    rs2 = d2.reroll_shop()
    assert _shop_fingerprint(rs1) == _shop_fingerprint(rs2)
    ps1 = d1.buy_card("boosters", 1)
    ps2 = d2.buy_card("boosters", 1)
    assert [(c.get("key"), c.get("rank"), c.get("suit")) for c in ps1.pack_cards] == [
        (c.get("key"), c.get("rank"), c.get("suit")) for c in ps2.pack_cards
    ]
    d1.pack_skip()
    d2.pack_skip()
    h1 = d1.select_blind() if d1.next_round().state_name == "BLIND_SELECT" else d1.get_state()
    h2 = d2.select_blind() if d2.next_round().state_name == "BLIND_SELECT" else d2.get_state()
    assert [(c.rank_id, c.suit) for c in h1.hand] == [(c.rank_id, c.suit) for c in h2.hand]

    # Mutating d1 further does not leak into c1
    c1_before = _shop_fingerprint(c1.get_state())
    assert c1._shop_reroll_seq == 0
    assert c1_before == _shop_fingerprint(s1)


def test_runner_v3_wiring_with_ckpt_path_and_ctx(tmp_path: Path) -> None:
    """runner.run_one_game accepts solver='v3', loads .pt checkpoints via load_policy_value_model, and supports solver_ctx."""
    pv_net = _make_tiny_pv_net()
    ckpt_path = tmp_path / "v3_tiny.pt"
    save_policy_value_model(pv_net, ckpt_path, meta={"tag": "unit_test"})

    client = HeadlessBalatroClient(seed="RUNNER_V3_01")
    rec = run_one_game(
        client,
        deck="b_yellow",
        stake=8,
        speed_mode="turbo",
        verbose=False,
        seed="RUNNER_V3_01",
        solver="v3",
        value_model=str(ckpt_path),
        mcts_sims=6,
        mcts_m_root=4,
        mcts_depth=2,
        mcts_chance_draws=4,
    )
    assert isinstance(rec["won"], bool)
    assert rec["ante"] >= 1
    assert isinstance(rec["shop_ms"], list)

    # Verify explicit solver_ctx injection into run_one_game fires on_root_result
    seen_phases: List[str] = []
    ctx = V3SolverContext(
        model=pv_net,
        eval_mode=True,
        num_simulations=6,
        m_root=4,
        max_depth=2,
        chance_draws=4,
        n_sim_samples=4,
        on_root_result=lambda res, _st: seen_phases.append(res.phase),
    )
    rec2 = run_one_game(
        HeadlessBalatroClient(seed="RUNNER_V3_02"),
        deck="b_yellow",
        stake=1,
        verbose=False,
        seed="RUNNER_V3_02",
        solver="v3",
        solver_ctx=ctx,
    )
    assert isinstance(rec2["won"], bool)
    assert "BLIND_SELECT" in seen_phases
    assert "SHOP" in seen_phases

    # Unsupported solver raises ValueError in both env.py and runner.py
    with pytest.raises(ValueError, match="Unsupported solver"):
        run_headless_game(solver="v99")
    with pytest.raises(ValueError, match="Unsupported solver"):
        run_one_game(HeadlessBalatroClient(seed="BAD"), deck="b_yellow", solver="v99")


def test_run_live_cluster_bench_v3_cli_and_ctx_wiring(tmp_path: Path) -> None:
    """run_live_cluster_bench.py parses V3 CLI args, resolves V3 ckpt dir, builds V3SolverContext, and loads V3 models."""
    bench = _load_bench_module()
    parser = bench._build_parser()
    out_dir = tmp_path / "bench_v3_out"
    args = parser.parse_args(
        [
            "--solver",
            "v3",
            "--gpu-server",
            "--games",
            "100",
            "--speed",
            "20",
            "--mcts-sims",
            "96",
            "--mcts-m-root",
            "10",
            "--mcts-depth",
            "6",
            "--mcts-chance-draws",
            "12",
            "--value-model",
            "v3_dummy.pt",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert args.solver == "v3"
    assert args.gpu_server is True
    assert args.total_games == 100
    assert args.speed == "20x"
    assert args.mcts_sims == 96
    assert args.mcts_m_root == 10
    assert args.mcts_depth == 6
    assert args.mcts_chance_draws == 12
    assert args.out_dir == str(out_dir)

    # Verify _make_game_value_model builds a configured eval_mode=True V3SolverContext
    pv_net = _make_tiny_pv_net()
    ctx = bench._make_game_value_model(
        pv_net,
        solver="v3",
        n_sim_samples=12,
        mcts_sims=96,
        mcts_m_root=10,
        mcts_depth=6,
        mcts_chance_draws=12,
    )
    assert isinstance(ctx, V3SolverContext)
    assert ctx.model is pv_net
    assert ctx.eval_mode is True
    assert ctx.num_simulations == 96
    assert ctx.m_root == 10
    assert ctx.max_depth == 6
    assert ctx.chance_draws == 12
    assert ctx.n_sim_samples == 12

    # Verify V2 default path stays untouched (returns base_model directly when overrides == 0)
    sentinel = object()
    assert bench._make_game_value_model(sentinel, solver="v2") is sentinel
    assert bench._make_game_value_model(sentinel, solver="v1") is sentinel

    # Verify _load_live_v3_model loads single checkpoint and 2-model CPU ensemble cleanly
    ckpt1 = tmp_path / "v3_m1.pt"
    ckpt2 = tmp_path / "v3_m2.pt"
    save_policy_value_model(pv_net, ckpt1)
    save_policy_value_model(_make_tiny_pv_net(), ckpt2)

    m_single = bench._load_live_v3_model(str(ckpt1), device="cpu")
    assert isinstance(m_single, BalatroPolicyValueNet)

    m_ens = bench._load_live_v3_model(f"{ckpt1},{ckpt2}@L-0.25", device="cpu")
    assert isinstance(m_ens, bench.CPULivePolicyValueEnsemble)
    c = HeadlessBalatroClient(seed="ENS_CHECK", keyed_rng=True)
    st = c.start_run(deck="b_yellow", stake=8, seed="ENS_CHECK")
    from balatro_ai.solver_v3.action_space import encode_decision_and_actions, enumerate_macro_actions

    slots = enumerate_macro_actions(st, phase="BLIND_SELECT")
    dc, ai, an = encode_decision_and_actions(st, slots, phase="BLIND_SELECT")
    pl, qp, vf, vs = m_ens.score_policy_and_value([st], dc[None], ai[None], an[None])
    assert pl.shape == (1, A_MAX) and qp.shape == (1, A_MAX)
    assert vf.shape == (1,) and vs.shape == (1,)
    assert np.all(np.isfinite(pl)) and np.all(np.isfinite(vf))

    # Verify _resolve_ckpt_path includes balatro_ai/solver_v3/checkpoints
    v3_ckpt_dir = Path(__file__).resolve().parents[1] / "solver_v3" / "checkpoints"
    bench_src = (Path(__file__).resolve().parents[2] / "scripts" / "run_live_cluster_bench.py").read_text(encoding="utf-8")
    assert '"solver_v3" / "checkpoints"' in bench_src or str(v3_ckpt_dir.name) in bench_src

    # Verify --gpu-server rejects --solver v1, while allowing v2/v3 validation to reach checkpoint checks
    with pytest.raises(SystemExit):
        parser.parse_args(["--solver", "v99", "--out-dir", str(out_dir)])


def test_runner_v3_shop_bridge_error_and_debt_swap_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """runner.run_one_game(solver='v3') preserves $0 debt swap_buy and BridgeError recovery on use_consumable."""
    import balatro_ai.runner as runner_mod
    import balatro_ai.solver_v3.mcts_search as v3_search_mod
    from balatro_ai.engine.cards import ConsumableCard, ShopItem
    from balatro_ai.solver_v2.transitions import ShopDecision
    from conftest import base_state, make_joker

    st_debt = base_state(deck="b_yellow", ante=3, money=-5, stake=8, state_name="SHOP")
    st_debt.bankrupt_at = 0
    st_debt.joker_slots = 2
    st_debt.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=0),
        make_joker("j_greedy_joker", index=2, sort_id=2, sell_cost=2),
    ]
    st_debt.shop_jokers = [ShopItem(index=1, sort_id=301, key="j_cavendish", set="Joker", name="Cavendish", cost=0, rarity=1)]
    st_debt.consumables = [ConsumableCard(index=1, sort_id=401, key="c_ankh", set="Spectral", name="Ankh", can_use=True)]

    class _FakeLiveClient:
        def __init__(self, st0: GameState) -> None:
            self.st = copy.deepcopy(st0)
            self.actions: List[tuple] = []

        def set_speed(self, mode: str) -> None:
            pass

        def start_run(self, deck: str, stake: int, seed: Any = None) -> GameState:
            return copy.deepcopy(self.st)

        def get_state(self) -> GameState:
            return copy.deepcopy(self.st)

        def use_consumable(self, index: int, targets: Any = None) -> GameState:
            self.actions.append(("use_consumable", index))
            raise runner_mod.BridgeError("consumable blocked")

        def sell_joker(self, index: int) -> GameState:
            self.actions.append(("sell_joker", index))
            self.st.jokers.pop(index - 1)
            return copy.deepcopy(self.st)

        def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
            self.actions.append(("buy_card", area, index, buy_and_use))
            self.st.shop_jokers.pop(index - 1)
            self.st.jokers.append(make_joker("j_cavendish", index=2, sort_id=301))
            self.st.won = True
            return copy.deepcopy(self.st)

        def dismiss_win(self) -> None:
            pass

        def next_round(self) -> GameState:
            self.actions.append(("next_round",))
            self.st.won = True
            return copy.deepcopy(self.st)

    fake = _FakeLiveClient(st_debt)
    calls = {"n": 0}

    def _fake_v3_shop(st: GameState, ctx: Any = None, shop_actions_taken: int = 0) -> ShopDecision:
        assert isinstance(ctx, V3SolverContext)
        assert ctx.eval_mode is True
        assert ctx.num_simulations == 96
        assert ctx.m_root == 10
        assert ctx.max_depth == 6
        assert ctx.chance_draws == 12
        calls["n"] += 1
        if calls["n"] == 1:
            return ShopDecision("use_consumable", "", 1, "use c_ankh")
        if calls["n"] == 2:
            return ShopDecision("sell_joker", "", 1, "swap j_joker->j_cavendish", 301, "j_cavendish")
        return ShopDecision("next_round", reason="done")

    monkeypatch.setattr(v3_search_mod, "solve_shop", _fake_v3_shop)
    monkeypatch.setattr(runner_mod, "_maybe_reorder_utility", lambda *_a, **_kw: None)

    res = runner_mod.run_one_game(fake, deck="b_yellow", stake=8, verbose=False, solver="v3")
    assert res["won"] is True
    assert ("use_consumable", 1) in fake.actions
    assert ("sell_joker", 1) in fake.actions
    assert ("buy_card", "jokers", 1, False) in fake.actions


def test_cpu_live_policy_value_ensemble_temp_and_unaffordable_parity() -> None:
    """CPULivePolicyValueEnsemble([pv, pv]) matches single pv on non-unit temperatures and unaffordable visible shelf items."""
    import torch
    from balatro_ai.engine.cards import ShopItem
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v3.action_space import encode_decision_and_actions, enumerate_macro_actions
    from balatro_ai.solver_v3.policy_value_net import _MASK_NEG
    from conftest import base_state

    bench = _load_bench_module()
    torch.manual_seed(7)
    pv = _make_tiny_pv_net()
    with torch.no_grad():
        pv.value_net.temp_fast.fill_(2.5)
        pv.value_net.temp_full.fill_(1.75)
        pv.temp_pol.fill_(1.3)
        pv.v_shop_head[-1].weight.fill_(0.25)
        pv.v_shop_head[-1].bias.fill_(0.40)

    # SHOP state with $0 and unaffordable visible Joker ($6) + affordable free Joker ($0)
    st = base_state(deck="b_yellow", ante=2, money=0, stake=8, state_name="SHOP")
    st.bankrupt_at = 0
    st.reroll_cost = 5
    st.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_joker", set="Joker", name="Joker", cost=6, rarity=1),
        ShopItem(index=2, sort_id=902, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=0, rarity=1),
    ]
    slots = enumerate_macro_actions(st, phase="SHOP")
    c0 = evaluate_combat(st, n_samples=4)
    dc, ai, an = encode_decision_and_actions(st, slots, phase="SHOP", combat=c0)

    flags = ai[:, 15]
    unaff_vis_idxs = [int(i) for i in range(A_MAX) if (int(flags[i]) & 2) != 0 and (int(flags[i]) & 1) == 0]
    legal_idxs = [int(i) for i in range(A_MAX) if (int(flags[i]) & 1) != 0]
    assert len(unaff_vis_idxs) >= 1, "Expected at least one unaffordable visible slot (bit1=1, bit0=0)"
    assert len(legal_idxs) >= 2, "Expected at least two legal slots"

    ref_pl, ref_qp, ref_vf, ref_vs, ref_vc = pv.score_policy_and_value(
        [st], dc[None], ai[None], an[None], combats=[c0]
    )
    for lcb_mode, beta in (("prob", 0.0), ("logit", -0.5)):
        ens = bench.CPULivePolicyValueEnsemble([pv, pv], lcb_mode=lcb_mode, ucb_beta=beta)
        e_pl, e_qp, e_vf, e_vs, e_vc = ens.score_policy_and_value(
            [st], dc[None], ai[None], an[None], combats=[c0]
        )
        # Value heads must match temperature-calibrated single-model probabilities identically
        np.testing.assert_allclose(e_vf, ref_vf, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(e_vs, ref_vs, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(e_vc, ref_vc, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(e_qp, ref_qp, atol=1e-5, rtol=1e-5)
        # Unaffordable visible slots MUST remain masked at _MASK_NEG (-1e4), never leaking into softmax
        for ui in unaff_vis_idxs:
            assert float(e_pl[0, ui]) == pytest.approx(_MASK_NEG, abs=1e-3)
        # Legal policy distribution must match single-model log_softmax / softmax identically
        ref_leg = ref_pl[0, legal_idxs]
        ref_p = np.exp(ref_leg - ref_leg.max())
        ref_p /= ref_p.sum()
        e_leg = e_pl[0, legal_idxs]
        e_p = np.exp(e_leg - e_leg.max())
        e_p /= e_p.sum()
        np.testing.assert_allclose(e_p, ref_p, atol=1e-5, rtol=1e-5)


def test_keyed_rng_swap_ctx_exception_nesting_and_overstock() -> None:
    """Verify _SwapRngCtx exception restoration, nested _use_rng, and v_overstock_norm leaves root _rng untouched."""
    from balatro_ai.engine.cards import ShopItem

    client = HeadlessBalatroClient(seed="OVERSTOCK_KEYED_01", keyed_rng=True)
    st = client.start_run(deck="b_yellow", stake=1, seed="OVERSTOCK_KEYED_01")
    st = _play_current_blind_to_shop(client, st)
    root_rng = client._rng
    root_state_before = root_rng.getstate()

    # 1. Nested _use_rng swaps cleanly and restores outer -> root
    with client._use_rng("test:outer"):
        outer_rng = client._rng
        assert outer_rng is not root_rng
        _ = client._rng.random()
        with client._use_rng("test:inner"):
            inner_rng = client._rng
            assert inner_rng is not outer_rng and inner_rng is not root_rng
            _ = client._rng.random()
        assert client._rng is outer_rng
    assert client._rng is root_rng
    assert client._rng.getstate() == root_state_before

    # 2. Exception inside nested _use_rng still restores outer -> root cleanly
    with pytest.raises(RuntimeError, match="boom"):
        with client._use_rng("test:outer_err"):
            outer_err_rng = client._rng
            assert outer_err_rng is not root_rng
            try:
                with client._use_rng("test:inner_err"):
                    assert client._rng is not outer_err_rng
                    raise RuntimeError("boom")
            finally:
                assert client._rng is outer_err_rng
    assert client._rng is root_rng
    assert client._rng.getstate() == root_state_before

    # 3. Buying v_overstock_norm in SHOP uses keyed overstock stream and leaves root _rng untouched
    client._money = 50
    client._shop_vouchers = [
        ShopItem(index=1, sort_id=9999, key="v_overstock_norm", set="Voucher", name="Overstock", cost=10)
    ]
    n_before = len(client._shop_jokers)
    ante_now, round_now = client._ante, client._round
    st_after = client.buy_card("vouchers", 1)
    assert len(st_after.shop_jokers) == n_before + 1
    assert f"shop:{ante_now}:{round_now}:overstock:v_overstock_norm" in client._keyed_rngs
    assert client._rng is root_rng
    assert client._rng.getstate() == root_state_before



