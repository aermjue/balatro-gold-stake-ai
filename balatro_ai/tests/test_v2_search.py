"""TDD tests for V2 Task 7: solver_v2.search & CLI/runner/sim integration."""
from __future__ import annotations

import ast
import copy
import time
from pathlib import Path
from typing import Any, List, Set

import pytest
import torch

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, ShopItem
from balatro_ai.sim.env import run_headless_game
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {
    "balatro_ai.train",
    "balatro_ai.solver",
}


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


def test_zero_legacy_imports_and_zero_per_joker_bans() -> None:
    """AST & source check: search.py/__init__.py have zero legacy/train imports, zero joker bans, and <=520 LOC."""
    search_path = _REPO_ROOT / "balatro_ai/solver_v2/search.py"
    init_path = _REPO_ROOT / "balatro_ai/solver_v2/__init__.py"
    assert search_path.exists(), f"Missing {search_path}"
    assert init_path.exists(), f"Missing {init_path}"

    for fpath in (search_path, init_path):
        mods = _imported_modules(fpath)
        for mod in mods:
            for bad in _FORBIDDEN_IMPORTS:
                assert mod != bad and not mod.startswith(bad + "."), (
                    f"Forbidden import {mod!r} found in {fpath.name}"
                )

    src = search_path.read_text(encoding="utf-8")
    assert "j_hologram" not in src, "search.py must NOT contain hardcoded j_hologram branches"
    assert len(src.splitlines()) <= 520, f"search.py LOC {len(src.splitlines())} > 520 budget"

    total_v2_loc = sum(
        len(p.read_text(encoding="utf-8").splitlines())
        for p in (_REPO_ROOT / "balatro_ai/solver_v2").glob("*.py")
    )
    assert total_v2_loc <= 3500, f"Total solver_v2 LOC {total_v2_loc} > 3500 budget"


def test_hologram_opens_standard_pack_instead_of_paid_reroll() -> None:
    """Reconstructs G49 A6 The Water: Hologram ($22, two $4 Standard Packs) prefers Standard Pack over paid reroll."""
    from balatro_ai.engine.cards import HandInfo
    from balatro_ai.solver_v2.search import V2SolverContext, solve_pack, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    st = base_state(deck="b_yellow", ante=6, money=22, stake=3, state_name="SHOP")
    st.round = 17
    st.blind_on_deck = "Boss"
    st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 36000},
        "Big": {"state": "Defeated", "chips_needed": 54000},
        "Boss": {"key": "bl_water", "name": "The Water", "state": "Select", "chips_needed": 72000},
    }
    st.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=38, visible=True)
    st.jokers = [
        make_joker("j_hanging_chad", index=1, sort_id=1, sell_cost=2),
        make_joker("j_supernova", index=2, sort_id=2, sell_cost=2),
        make_joker("j_vagabond", index=3, sort_id=3, edition="polychrome", sell_cost=5),
        make_joker("j_card_sharp", index=4, sort_id=4, sell_cost=3, ability={"extra": {"Xmult": 3.0}}),
        make_joker("j_hologram", index=5, sort_id=5, ability={"extra": 0.25, "x_mult": 1.0}),
    ]
    st.shop_jokers = []
    st.shop_boosters = [
        ShopItem(index=1, sort_id=201, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
        ShopItem(index=2, sort_id=202, key="p_standard_normal_2", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
    ]
    st.reroll_cost = 5

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12)
    dec = solve_shop(st, ctx=ctx)
    assert dec.action == "buy_booster", f"Expected buy_booster (Standard Pack) for Hologram, got {dec}"

    # Opening a Standard Pack with Hologram should select a playing card rather than skipping
    st_pack = copy.copy(st)
    st_pack.state_name = "STANDARD_PACK"
    st_pack.pack_choices_left = 1
    st_pack.pack_cards = [
        {"index": 1, "set": "Enhanced", "rank": "King", "rank_id": 13, "suit": "Hearts", "base_chips": 10, "enhancement": "m_steel", "seal": "Blue", "can_select": True},
        {"index": 2, "set": "Default", "rank": "7", "rank_id": 7, "suit": "Clubs", "base_chips": 7, "enhancement": "none", "seal": None, "can_select": True},
    ]
    pdec = solve_pack(st_pack, ctx=ctx)
    assert pdec.action == "pack_select" and pdec.index in (1, 2)


def test_review_focus_ante8_terminal_violet_vessel_and_directors_cut() -> None:
    """Pins Review Focus #5: terminal A8 P_next (V_cond=1.0), Director's Cut $10 option preservation & reroll, and Verdant Leaf."""
    from balatro_ai.solver_v2.search import (
        V2SolverContext,
        choose_verdant_leaf_sell,
        solve_blind_select,
        solve_shop,
    )
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _TerminalSpyModel(BootstrapValueV0):
        def __init__(self) -> None:
            self.full_calls = 0

        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            raise AssertionError("model.score_full must NOT be called when dev_rounds == 0 (V_cond === 1.0)")

    # (a) dev_rounds == 0 (A8 R23 shop before 600k Violet Vessel): pure physics P_next without calling score_full
    st_a8 = base_state(deck="b_yellow", ante=8, money=12, stake=3, state_name="SHOP")
    st_a8.round = 23
    st_a8.blind_on_deck = "Boss"
    st_a8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    st_a8.hands["Pair"].level = 11
    st_a8.hands["Pair"].chips = 160
    st_a8.hands["Pair"].mult = 12
    st_a8.hands["Pair"].played = 30
    st_a8.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
    ]
    st_a8.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
    ]
    spy = _TerminalSpyModel()
    dec_a8 = solve_shop(st_a8, ctx=V2SolverContext(model=spy, n_sim_samples=16))
    assert spy.full_calls == 0
    assert dec_a8.action == "buy_joker" and dec_a8.index == 1

    # (b) Director's Cut owned at $14 before 600k Violet Vessel (p_vessel < 0.30, p_alt > 0.85):
    #     must preserve >= $10 instead of buying marginal $5 card that leaves $9, then reroll_boss in BLIND_SELECT
    st_dc = copy.deepcopy(st_a8)
    st_dc.vouchers = ["v_directors_cut"]
    st_dc.money = 14
    st_dc.hands["Pair"].level = 15
    st_dc.hands["Pair"].chips = 220
    st_dc.hands["Pair"].mult = 16
    st_dc.hands["Pair"].played = 45
    st_dc.jokers = [
        make_joker("j_supernova", index=1, sort_id=1, eternal=True),
        make_joker("j_photograph", index=2, sort_id=2, eternal=True),
        make_joker("j_hanging_chad", index=3, sort_id=3, eternal=True),
        make_joker("j_duo", index=4, sort_id=4, eternal=True),
        make_joker("j_cavendish", index=5, sort_id=5, eternal=True),
    ]
    st_dc.shop_jokers = [
        ShopItem(index=1, sort_id=102, key="c_mercury", set="Planet", name="Mercury", cost=5),
    ]
    st_dc.shop_boosters = []
    st_dc.reroll_cost = 5
    ctx_dc = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)
    dec_dc = solve_shop(st_dc, ctx=ctx_dc)
    assert dec_dc.action == "next_round", f"Expected next_round preserving $14 >= $10 for Director's Cut, got {dec_dc}"

    st_bs = copy.copy(st_dc)
    st_bs.state_name = "BLIND_SELECT"
    bdec = solve_blind_select(st_bs, ctx=ctx_dc)
    assert bdec.action == "reroll_boss", f"Expected reroll_boss on Violet Vessel with Director's Cut, got {bdec}"

    # (c) Verdant Leaf: 4 Eternal + 1 sellable -> returns sellable 1-based index; all 5 Eternal -> None
    st_vl = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SELECTING_HAND")
    st_vl.round = 24
    st_vl.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=120000, mult=2.0, boss=True)
    st_vl.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Current", "chips_needed": 120000},
    }
    st_vl.hands["Pair"].level = 10
    st_vl.hands["Pair"].chips = 145
    st_vl.hands["Pair"].mult = 11
    st_vl.hands["Pair"].played = 30
    for c in st_vl.full_deck:
        c.debuff = True
    st_vl.jokers = [
        make_joker("j_photograph", index=1, eternal=True),
        make_joker("j_hanging_chad", index=2, eternal=True),
        make_joker("j_duo", index=3, eternal=True),
        make_joker("j_supernova", index=4, eternal=True),
        make_joker("j_joker", index=5, eternal=False),
    ]
    assert choose_verdant_leaf_sell(st_vl, ctx=ctx_dc) == 5

    st_vl_all_et = copy.deepcopy(st_vl)
    st_vl_all_et.jokers[4].eternal = True
    st_vl_all_et.jokers[4].can_sell = False
    assert choose_verdant_leaf_sell(st_vl_all_et, ctx=ctx_dc) is None


def test_review_focus_shop_anti_loop_and_free_reroll_persistence() -> None:
    """Pins Review Focus #4: Chaos free_rerolls cap, Campfire cycling halt, and shelf Joker bought before reroll."""
    from balatro_ai.solver_v2.search import V2SolverContext, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12)

    # (a) Chaos with free_rerolls=1 terminates cleanly at action cap
    st_ch = base_state(deck="b_yellow", ante=3, money=20, stake=3, state_name="SHOP")
    st_ch.free_rerolls = 1
    st_ch.jokers = [make_joker("j_chaos", index=1, sort_id=1)]
    st_ch.shop_jokers = []
    cap_dec = solve_shop(st_ch, ctx=ctx, shop_actions_taken=24)
    assert cap_dec.action == "next_round" and cap_dec.reason == "action_cap"

    st_ch_a8 = copy.copy(st_ch)
    st_ch_a8.ante = 8
    assert solve_shop(st_ch_a8, ctx=ctx, shop_actions_taken=33).action in ("reroll", "next_round")
    cap_dec_a8 = solve_shop(st_ch_a8, ctx=ctx, shop_actions_taken=34)
    assert cap_dec_a8.action == "next_round" and cap_dec_a8.reason == "action_cap"

    # (b) Campfire buy-sell cycling stops once marginal win prob gain < 1e-4 (e.g. terminal Ante 8 Boss already 100% cleared)
    st_cf = base_state(deck="b_yellow", ante=8, money=50, stake=3, state_name="SHOP")
    st_cf.round = 23
    st_cf.blind_on_deck = "Boss"
    st_cf.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 1000},
    }
    st_cf.hands["Pair"].level = 15
    st_cf.hands["Pair"].chips = 220
    st_cf.hands["Pair"].mult = 16
    st_cf.jokers = [
        make_joker("j_campfire", index=1, sort_id=1, ability={"x_mult": 5.0}),
        make_joker("j_cavendish", index=2, sort_id=2),
        make_joker("j_joker", index=3, sort_id=3, sell_cost=2),
    ]
    st_cf.shop_jokers = []
    cf_dec = solve_shop(st_cf, ctx=ctx)
    assert cf_dec.action == "next_round", f"Campfire must halt cycling when gain < 1e-4, got {cf_dec}"

    # (c) Strictly positive non-persistent shelf Joker is bought BEFORE paying to reroll (even with free reroll)
    st_pers = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st_pers.free_rerolls = 1
    st_pers.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_pers.shop_jokers = [
        ShopItem(index=1, sort_id=301, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
    ]
    pers_dec = solve_shop(st_pers, ctx=ctx)
    assert pers_dec.action == "buy_joker" and pers_dec.index == 1


def test_review_focus_vagabond_temperance_and_negative_on_all_eternal() -> None:
    """Pins Review Focus #2: Vagabond preserves $3 vs modest Temperance, and full 5-Eternal buys Negative Joker."""
    from balatro_ai.solver_v2.search import V2SolverContext, decide_shop_consumable, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12)

    # (a) Vagabond at $3 with modest Temperance (+$4 -> $7) keeps $3 (or sells for $1->$4 <= $4) instead of breaking Vagabond
    st_vag = base_state(deck="b_yellow", ante=3, money=3, stake=3, state_name="SHOP")
    st_vag.jokers = [make_joker("j_vagabond", index=1, sort_id=1, sell_cost=4)]
    st_vag.consumables = [
        ConsumableCard(index=1, sort_id=10, key="c_temperance", set="Tarot", name="Temperance", can_use=True),
    ]
    cdec_modest = decide_shop_consumable(st_vag, ctx=ctx)
    assert cdec_modest is None or cdec_modest.action != "use", (
        f"Expected Vagabond at $3 not to use modest Temperance (+$4), got {cdec_modest}"
    )
    st_vag4 = copy.deepcopy(st_vag)
    st_vag4.money = 4
    cdec_vag4 = decide_shop_consumable(st_vag4, ctx=ctx)
    assert cdec_vag4 is None, f"Expected Vagabond at $4 to hold modest Temperance (+$4), got {cdec_vag4}"

    # Huge Temperance (+$25 -> $28) IS worth taking even with Vagabond
    st_vag_rich = copy.deepcopy(st_vag)
    st_vag_rich.jokers.append(make_joker("j_blueprint", index=2, sort_id=2, sell_cost=21))
    cdec_rich = decide_shop_consumable(st_vag_rich, ctx=ctx)
    assert cdec_rich is not None and cdec_rich.action == "use"

    # (b) Full 5-Eternal lineup still legally evaluates and buys a Negative shop Joker
    st_et5 = base_state(deck="b_yellow", ante=4, money=25, stake=8, state_name="SHOP")
    st_et5.joker_slots = 5
    st_et5.jokers = [
        make_joker("j_joker", index=1, sort_id=1, eternal=True),
        make_joker("j_jolly", index=2, sort_id=2, eternal=True),
        make_joker("j_duo", index=3, sort_id=3, eternal=True),
        make_joker("j_supernova", index=4, sort_id=4, eternal=True),
        make_joker("j_abstract", index=5, sort_id=5, eternal=True),
    ]
    st_et5.shop_jokers = [
        ShopItem(index=1, sort_id=401, key="j_cavendish", set="Joker", name="Cavendish", cost=9, edition="negative", rarity=1),
    ]
    dec_neg = solve_shop(st_et5, ctx=ctx)
    assert dec_neg.action == "buy_joker" and dec_neg.index == 1


def test_live_shop_latency_under_250ms_and_full_game_under_1_5s(monkeypatch: pytest.MonkeyPatch) -> None:
    """1 full Stake 3 headless game on 1 core: mean shop < 250ms, max shop < 1.0s, total <= 1.5s; also test BalatroValueNet."""
    from balatro_ai.solver_v2.value_model import BalatroValueNet

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Warm up Cython/imports outside timed game
        run_headless_game(deck="b_yellow", stake=3, seed="V2_WARM_01", solver="v2")

        t0 = time.perf_counter()
        rec, _ = run_headless_game(deck="b_yellow", stake=3, seed="V2_SPEED_01", solver="v2")
        dt = time.perf_counter() - t0

        shop_ms: List[float] = list(rec["shop_ms"])
        assert len(shop_ms) > 0
        mean_ms = sum(shop_ms) / len(shop_ms)
        max_ms = max(shop_ms)
        assert mean_ms < 250.0, f"Mean shop {mean_ms:.1f}ms >= 250ms"
        assert max_ms < 1000.0, f"Max shop {max_ms:.1f}ms >= 1000ms"
        # Round-normalized latency check (V2_SPEED_01 reaches A8 R24 with hand_size=12 Troubadour/Paint Brush)
        rounds = max(1, int(rec["round"]))
        shop_per_round = (sum(shop_ms) / 1000.0) / rounds
        per_round = dt / rounds
        assert shop_per_round <= 0.12, f"Solver shop latency {shop_per_round:.3f}s/round > 0.12s/round"
        assert per_round <= 0.22, f"Full headless Stake 3 game took {dt:.3f}s ({per_round:.3f}s/round > 0.22s/round)"

        # End-to-end BalatroValueNet integration check
        net = BalatroValueNet().eval()
        rec_net, _ = run_headless_game(deck="b_yellow", stake=3, seed="V2_NET_01", solver="v2", value_model=net)
        assert 1 <= rec_net["ante"] <= 9
        assert len(rec_net["shop_ms"]) > 0
        assert (sum(rec_net["shop_ms"]) / len(rec_net["shop_ms"])) < 250.0
        assert max(rec_net["shop_ms"]) < 1000.0
    finally:
        torch.set_num_threads(prev_threads)


def test_in_round_consumable_and_blind_select_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify decide_in_round_consumable targets & use on tight blind, and solve_blind_select skip logic."""
    from balatro_ai.solver_v2.search import V2SolverContext, decide_in_round_consumable, solve_blind_select
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)

    # In-round Justice on tight A8 Boss must fire (not hold forever via phantom boost)
    st_in = base_state(deck="b_yellow", ante=8, money=10, stake=3, state_name="SELECTING_HAND")
    st_in.round = 24
    st_in.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=600000, mult=6.0, boss=True)
    st_in.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "state": "Current", "chips_needed": 600000}}
    st_in.hands["Pair"].level = 12
    st_in.hands["Pair"].chips = 175
    st_in.hands["Pair"].mult = 13
    st_in.jokers = [
        make_joker("j_jolly", index=1),
        make_joker("j_photograph", index=2),
        make_joker("j_hanging_chad", index=3),
        make_joker("j_duo", index=4),
        make_joker("j_cavendish", index=5),
    ]
    st_in.hand = [make_card("King", "Spades", index=i + 1, sort_id=st_in.full_deck[i].sort_id) for i in range(8)]
    st_in.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
    cact = decide_in_round_consumable(st_in, ctx=ctx)
    assert cact is not None and cact.action == "use" and cact.index == 1 and cact.targets

    # Blind select with Throwback + Orbital/Economy tag vs no-tag Small blind
    st_sk = base_state(deck="b_yellow", ante=2, money=10, stake=3, state_name="BLIND_SELECT")
    st_sk.jokers = [make_joker("j_throwback", index=1, ability={"x_mult": 1.0})]
    st_sk.blind_on_deck = "Small"
    st_sk.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 900, "tag_key": "tag_orbital", "orbital_hand": "Pair"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 1350, "tag_key": "tag_skip"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 1800},
    }
    bdec = solve_blind_select(st_sk, ctx=ctx)
    assert bdec.action == "skip_blind"


def test_integration_wiring_and_non_sabotage_exploration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runner(solver='v2'), parity_ci('v2'), benchmarks._load_value_model, and non-sabotage tau>0."""
    import random
    import balatro_ai.runner as runner_mod
    from balatro_ai.solver_v2 import BalatroValueNet, V2SolverContext, save_value_model, solve_shop
    from balatro_ai.solver_v2.benchmarks import _load_value_model
    from balatro_ai.solver_v2.value_model import BootstrapValueV0
    from balatro_ai.tests.test_runner import _ScriptedMockClient, _make_state
    from balatro_ai.tools.parity_ci import _ab_worker, _load_policy_spec

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    monkeypatch.setattr(runner_mod, "TRACE_DIR", tmp_path)

    # 1. runner.run_one_game(solver="v2") dispatches SHOP & PACK and emits shop_ms/mean_shop_ms/p99_shop_ms
    st0 = _make_state("SHOP", ante=2, round_num=4, money=20)
    st0.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
    ]
    client = _ScriptedMockClient(st0)

    def _on_buy(st: GameState, area: str, index: int, buy_and_use: bool = False) -> GameState:
        nxt = copy.copy(st)
        nxt.won = True
        nxt.state_name = "ROUND_EVAL"
        return nxt

    client.handlers["buy_card"] = _on_buy
    client.handlers["next_round"] = lambda st: _on_buy(st, "", 0)
    rec = runner_mod.run_one_game(client, deck="b_yellow", stake=3, verbose=False, solver="v2")
    assert rec["won"] is True
    assert isinstance(rec["shop_ms"], list) and len(rec["shop_ms"]) >= 1
    assert "mean_shop_ms" in rec and "p99_shop_ms" in rec

    # 2. benchmarks._load_value_model & parity_ci v2 / v2:<ckpt>
    ckpt_p = tmp_path / "val_smoke.pt"
    save_value_model(BalatroValueNet().eval(), str(ckpt_p))
    m1 = _load_value_model(str(ckpt_p))
    m2 = _load_value_model(str(ckpt_p))
    assert m1 is m2
    assert _load_policy_spec("v2") == {"kind": "v2", "path": ""}
    assert _load_policy_spec(f"v2:{ckpt_p}") == {"kind": "v2", "path": str(ckpt_p)}
    rec_ci = _ab_worker((f"v2:{ckpt_p}", "b_yellow", 3, "CI_V2_SMOKE"))
    assert 1 <= rec_ci["ante"] <= 9

    # 3. Non-sabotage Boltzmann sampling (tau > 0) never randomly sells an active xMult carry
    st_ns = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="SHOP")
    st_ns.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1),
        make_joker("j_constellation", index=2, sort_id=2, ability={"x_mult": 2.4}),
    ]
    st_ns.shop_jokers = []
    ctx_exp = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=10, temperature=0.05, explore_margin=0.08, rng=random.Random(7))
    for _ in range(15):
        d_exp = solve_shop(st_ns, ctx=ctx_exp)
        assert d_exp.action != "sell_joker", f"Boltzmann exploration must NOT sell active carry: {d_exp}"


def test_state_sig_distinguishes_standard_arcana_spectral_packs() -> None:
    """Regression test (Critical #1): _state_sig must NOT collide across pack cards, free rerolls, or joker abilities."""
    from balatro_ai.solver_v2.search import _state_sig
    from balatro_ai.solver_v2.transitions import apply_pack_card, apply_pack_skip

    st = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st.pack_choices_left = 1
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=1, perishable=True, perish_tally=5, rental=True, sell_cost=1, ability={"extra": {"chips": 4}}),
    ]

    # 1. Blue Seal Spectral (c_trance) must NEVER collide with apply_pack_skip
    st_skip = apply_pack_skip(st)
    st_trance, _ = apply_pack_card(st, {"index": 1, "key": "c_trance", "set": "Spectral", "name": "Trance", "can_select": True})
    assert st_trance is not None
    assert _state_sig(st_trance) != _state_sig(st_skip)

    # 2. Two Standard Pack picks (Steel Red-Seal King vs plain 2 of Clubs) have distinct signatures
    st_std_good, _ = apply_pack_card(st, {"index": 1, "set": "Enhanced", "rank": "King", "rank_id": 13, "suit": "Hearts", "base_chips": 10, "enhancement": "m_steel", "seal": "Red", "can_select": True})
    st_std_plain, _ = apply_pack_card(st, {"index": 2, "set": "Default", "rank": "2", "rank_id": 2, "suit": "Clubs", "base_chips": 2, "enhancement": "none", "seal": None, "can_select": True})
    assert st_std_good is not None and st_std_plain is not None
    assert _state_sig(st_std_good) != _state_sig(st_std_plain)

    # 3. Two Arcana Pack outcomes (c_chariot vs c_justice) have distinct signatures
    st_chariot, _ = apply_pack_card(st, {"index": 1, "key": "c_chariot", "set": "Tarot", "name": "The Chariot", "can_select": True})
    st_justice, _ = apply_pack_card(st, {"index": 2, "key": "c_justice", "set": "Tarot", "name": "Justice", "can_select": True})
    assert st_chariot is not None and st_justice is not None
    assert _state_sig(st_chariot) != _state_sig(st_justice)

    # 4. free_rerolls decrement & Joker sticker/ability changes have distinct signatures
    st_fr1 = copy.copy(st); st_fr1.free_rerolls = 1
    st_fr0 = copy.copy(st); st_fr0.free_rerolls = 0
    assert _state_sig(st_fr1) != _state_sig(st_fr0)

    st_perish = copy.deepcopy(st)
    st_perish.jokers[0].perish_tally = 1
    assert _state_sig(st) != _state_sig(st_perish)

    st_ab = copy.deepcopy(st)
    st_ab.jokers[0].ability = {"extra": {"chips": 48}}
    assert _state_sig(st) != _state_sig(st_ab)

    # 5. Duplicate rank/suit/enhancement cards with mixed None vs str edition/seal sort cleanly without TypeError
    st_dup = copy.deepcopy(st)
    st_dup.full_deck[0] = make_card("King", "Hearts", index=1, enhancement="none", edition="foil", seal="Blue")
    assert _state_sig(st_dup) != _state_sig(st)


def test_held_consumables_not_sold_for_dollar_and_fast_calibrated() -> None:
    """Regression test (Important #2): held Tarots/Planets aren't recklessly sold for $1, and score_fast tracks retrigger/card-trigger power."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.search import V2SolverContext, decide_shop_consumable
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    vm = BootstrapValueV0()
    ctx = V2SolverContext(model=vm, n_sim_samples=12)

    # Even right below an interest bracket ($19 or $24), valuable held Tarots/matching Planets are NOT sold for $1
    for m in (19, 24):
        st_d = base_state(deck="b_yellow", ante=4, money=m, stake=3, state_name="SHOP")
        st_d.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
        st_d.consumables = [ConsumableCard(index=1, sort_id=50, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=False)]
        assert decide_shop_consumable(st_d, ctx=ctx) is None, f"c_death must NOT be sold for $1 at ${m}"

    # Strong retrigger + card-trigger lineup in Ante 4: score_fast shouldn't sit far below J_full
    st_ret = base_state(deck="b_yellow", ante=4, money=25, stake=3, state_name="SHOP")
    st_ret.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_smiley", index=3, sort_id=3),
    ]
    c_ret = evaluate_combat(st_ret, n_samples=16)
    j_full = float(c_ret.p_next) * float(vm.score_full([(st_ret, c_ret)])[0])
    fast_v = float(vm.score_fast([st_ret])[0])
    assert abs(fast_v - j_full) < 0.25, f"score_fast={fast_v:.4f} badly miscalibrated vs j_full={j_full:.4f}"


def test_all_swap_victims_and_standalone_sells_evaluated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix Round 2 Important #1: ALL 5 swap victims & ALL legal standalone sells reach Full Mode evaluation."""
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    seen_combat_rosters: List[tuple[str, ...]] = []
    seen_full_rosters: List[tuple[str, ...]] = []

    orig_ec = search_mod.evaluate_combat

    def _spy_ec(state: GameState, n_samples: int = 16, cache: Any = None, **kw: Any) -> Any:
        seen_combat_rosters.append(tuple(sorted(j.key for j in state.jokers)))
        return orig_ec(state, n_samples=n_samples, cache=cache, **kw)

    monkeypatch.setattr(search_mod, "evaluate_combat", _spy_ec)

    class _FullSpyModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            seen_full_rosters.extend(tuple(sorted(j.key for j in s.jokers)) for s, _ in states)
            return super().score_full(states)

    owned = ["j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy"]
    st = base_state(deck="b_yellow", ante=3, money=23, stake=3, state_name="SHOP")
    st.joker_slots = 5
    st.jokers = [make_joker(k, index=i + 1, sort_id=i + 1, sell_cost=2) for i, k in enumerate(owned)]
    st.shop_jokers = [ShopItem(index=1, sort_id=501, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st.shop_boosters = []
    st.shop_vouchers = []
    st.reroll_cost = 5

    ctx = search_mod.V2SolverContext(model=_FullSpyModel(), n_sim_samples=10)
    dec = search_mod.solve_shop(st, ctx=ctx)
    assert dec.action == "sell_joker" and dec.buy_after_sell_key == "j_cavendish"

    expected_swaps = {tuple(sorted([*owned[:i], *owned[i + 1:], "j_cavendish"])) for i in range(5)}
    expected_sells = {tuple(sorted([*owned[:i], *owned[i + 1:]])) for i in range(5)}
    assert expected_swaps.issubset(set(seen_combat_rosters)), "Some swap victim dropped before evaluate_combat!"
    assert expected_swaps.issubset(set(seen_full_rosters)), "Some swap victim dropped before score_full!"
    assert expected_sells.issubset(set(seen_combat_rosters)), "Some standalone sell dropped before evaluate_combat!"
    assert expected_sells.issubset(set(seen_full_rosters)), "Some standalone sell dropped before score_full!"

    # Empty shop with zero unaffordable items still generates all legal standalone sell_joker candidates (zero allowlist)
    seen_combat_rosters.clear()
    seen_full_rosters.clear()
    st_empty = copy.deepcopy(st)
    st_empty.money = 24
    st_empty.shop_jokers = []
    search_mod.solve_shop(st_empty, ctx=search_mod.V2SolverContext(model=_FullSpyModel(), n_sim_samples=10))
    assert expected_sells.issubset(set(seen_combat_rosters)) and expected_sells.issubset(set(seen_full_rosters))


def test_ante8_terminal_zero_model_calls_and_live_boss_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix Round 2 Important #2: A8 terminal dev_rounds==0 makes 0 score_full/score_fast calls; live mode keeps full Boss pool."""
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.sim.catalog import SHOWDOWN_BOSSES
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _ZeroModelSpy(BootstrapValueV0):
        def __init__(self) -> None:
            self.full_calls = 0
            self.fast_calls = 0

        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            raise AssertionError("model.score_full must NOT be called when dev_rounds == 0")

        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            raise AssertionError("model.score_fast must NOT be called when dev_rounds == 0")

    st_a8 = base_state(deck="b_yellow", ante=8, money=35, stake=3, state_name="SHOP")
    st_a8.round = 23
    st_a8.blind_on_deck = "Boss"
    st_a8.vouchers = ["v_directors_cut"]
    st_a8.free_rerolls = 1
    st_a8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    st_a8.hands["Pair"].level = 11
    st_a8.hands["Pair"].chips = 160
    st_a8.hands["Pair"].mult = 12
    st_a8.hands["Pair"].played = 30
    st_a8.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_joker", index=5, sort_id=5),
    ]
    st_a8.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1),
        ShopItem(index=3, sort_id=103, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    st_a8.shop_boosters = [
        ShopItem(index=1, sort_id=201, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4),
    ]
    st_a8.consumables = [ConsumableCard(index=1, sort_id=301, key="c_mercury", set="Planet", name="Mercury", can_use=True)]

    for fast_flag in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        spy = _ZeroModelSpy()
        ctx = search_mod.V2SolverContext(model=spy, n_sim_samples=10, booster_draws=2, reroll_draws=2)
        search_mod.solve_shop(st_a8, ctx=ctx)
        search_mod.decide_shop_consumable(st_a8, ctx=ctx)
        st_pk = copy.copy(st_a8)
        st_pk.state_name = "BUFFOON_PACK"
        st_pk.pack_choices_left = 2
        st_pk.pack_cards = [
            {"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 4, "can_select": True},
            {"index": 2, "set": "Joker", "key": "j_abstract", "name": "Abstract Joker", "rarity": 1, "cost": 4, "can_select": True},
        ]
        search_mod.solve_pack(st_pk, ctx=ctx)
        st_bs = copy.copy(st_a8)
        st_bs.state_name = "BLIND_SELECT"
        search_mod.solve_blind_select(st_bs, ctx=ctx)
        assert spy.full_calls == 0 and spy.fast_calls == 0

    # Live mode (BALATRO_AI_FAST_SIM=0): multi-candidate Boss reroll Bellman evaluates ALL 4 Showdown Bosses
    # and u2 expansion runs without score_fast truncation
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")
    rerolled_bosses: List[str] = []
    orig_abr = search_mod.apply_boss_reroll

    def _spy_abr(st: GameState, bkey: str) -> Any:
        rerolled_bosses.append(bkey)
        return orig_abr(st, bkey)

    monkeypatch.setattr(search_mod, "apply_boss_reroll", _spy_abr)
    st_live_a8 = copy.deepcopy(st_a8)
    st_live_a8.hands["Pair"].level = 6  # tight vs 600k Violet Vessel -> triggers Boss reroll Bellman
    st_live_a8.hands["Pair"].chips = 85
    st_live_a8.hands["Pair"].mult = 7
    ctx_live = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=10)
    search_mod._eval_j_full_batch([st_live_a8, copy.deepcopy(st_live_a8)], ctx_live, 10)
    expected_showdown = {b for b in SHOWDOWN_BOSSES if b != "bl_final_vessel"}
    assert set(rerolled_bosses) == expected_showdown
    assert len(rerolled_bosses) == 2 * len(expected_showdown)

    class _LiveNoFastTruncSpy(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0

        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return super().score_fast(states)

    st_live_a5 = copy.deepcopy(st_live_a8)
    st_live_a5.ante = 5
    st_live_a5.round = 13
    st_live_a5.shop_jokers = [st_live_a8.shop_jokers[0], st_live_a8.shop_jokers[2]]  # normal 2-item shop (<= 16 u2 states)
    st_live_a5.shop_boosters = []
    st_live_a5.free_rerolls = 0
    st_live_a5.money = 20
    st_live_a5.reroll_cost = 25  # disable reroll so ONLY u2 runs -> normal live shop makes 0 score_fast calls
    live_spy = _LiveNoFastTruncSpy()
    search_mod.solve_shop(st_live_a5, ctx=search_mod.V2SolverContext(model=live_spy, n_sim_samples=8))
    assert live_spy.fast_calls == 0, f"Normal live shop must not call score_fast for u2 truncation, got {live_spy.fast_calls}"

    # Overstock 3-item 5/5 live shop (> 16 u2 states) DOES pre-screen u2 via score_fast to cap blowups
    st_live_over = copy.deepcopy(st_live_a5)
    st_live_over.shop_jokers = copy.deepcopy(st_live_a8.shop_jokers)
    over_spy = _LiveNoFastTruncSpy()
    search_mod.solve_shop(st_live_over, ctx=search_mod.V2SolverContext(model=over_spy, n_sim_samples=8))
    assert over_spy.fast_calls == 1, f"Overstock live shop (>16 u2 states) should pre-screen u2 once, got {over_spy.fast_calls}"


def test_card_key_and_reroll_distinguish_stake8_stickers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix Round 2 Important #3: _card_key and reroll cache keys distinguish eternal/perishable/rental/bonus_chips/debuff."""
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # Direct _card_key distinction across Stake 8 stickers and playing card flags
    base_j = {"set": "Joker", "key": "j_jolly", "edition": None, "eternal": False, "perishable": False, "perish_tally": None, "rental": False, "debuff": False}
    k_clean = search_mod._card_key(base_j)
    k_perish5 = search_mod._card_key({**base_j, "perishable": True, "perish_tally": 5})
    k_perish1 = search_mod._card_key({**base_j, "perishable": True, "perish_tally": 1})
    k_eternal = search_mod._card_key({**base_j, "eternal": True})
    k_rental = search_mod._card_key({**base_j, "rental": True})
    assert len({k_clean, k_perish5, k_perish1, k_eternal, k_rental}) == 5

    base_p = {"set": "Default", "key": "", "edition": None, "enhancement": "none", "seal": None, "rank_id": 13, "suit": "Hearts", "bonus_chips": 0, "debuff": False}
    assert len({
        search_mod._card_key(base_p),
        search_mod._card_key({**base_p, "bonus_chips": 30}),
        search_mod._card_key({**base_p, "debuff": True}),
    }) == 3

    # End-to-end _eval_boosters_and_reroll: distinct sticker/card outcomes are NOT aliased in pcache or rcache
    seen_synth: List[GameState] = []

    def _spy_synth(synth: Any, ctx: Any, dev_rounds: int, fast: bool, dc_sig: Any = None, *a: Any, **kw: Any) -> List[float]:
        seen_synth.extend(synth)
        return [0.5] * len(synth)

    monkeypatch.setattr(search_mod, "_score_synth", _spy_synth)
    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda st, b, n_draws=16: [
            (0.5, [{**base_j, "index": 1, "cost": 0, "can_select": True}]),
            (0.5, [{**base_j, "index": 1, "cost": 0, "perishable": True, "perish_tally": 5, "can_select": True}]),
        ],
    )
    pc_plain = make_card("King", "Hearts", index=1, bonus_chips=0, debuff=False)
    pc_bonus = make_card("King", "Hearts", index=1, bonus_chips=50, debuff=False)
    pc_deb = make_card("King", "Hearts", index=1, bonus_chips=0, debuff=True)
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (0.25, [ShopItem(index=1, sort_id=0, key="j_jolly", set="Joker", name="Jolly Joker", cost=3)]),
            (0.25, [ShopItem(index=1, sort_id=0, key="j_jolly", set="Joker", name="Jolly Joker", cost=3, perishable=True, perish_tally=5)]),
            (0.25, [ShopItem(index=1, sort_id=0, key="j_jolly", set="Joker", name="Jolly Joker", cost=3, eternal=True)]),
            (0.25, [
                ShopItem(index=1, sort_id=0, key="c_base", set="Default", name="King of Hearts", cost=4, card=pc_plain),
                ShopItem(index=2, sort_id=0, key="c_base", set="Default", name="King of Hearts", cost=4, card=pc_bonus),
                ShopItem(index=3, sort_id=0, key="c_base", set="Default", name="King of Hearts", cost=4, card=pc_deb),
            ]),
        ],
    )

    st = base_state(deck="b_yellow", ante=3, money=30, stake=8, state_name="SHOP")
    st.jokers = []
    st.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=10)
    search_mod._eval_boosters_and_reroll(st, ctx, dev_rounds=10, j_stay=0.5, j_fight_stay=0.5, dc_sig={}, allow_reroll=True)

    # Check both perishable=False & perishable=True Joker post-states AND eternal=True post-state exist distinctly
    j_flags = {(bool(s.jokers[0].perishable), bool(s.jokers[0].eternal)) for s in seen_synth if len(s.jokers) == 1}
    assert j_flags == {(False, False), (True, False), (False, True)}, f"Missing sticker variants: {j_flags}"
    added_cards = {(int(s.full_deck[-1].bonus_chips), bool(s.full_deck[-1].debuff)) for s in seen_synth if len(s.full_deck) > len(st.full_deck)}
    assert added_cards == {(0, False), (50, False), (0, True)}, f"Missing playing card variants: {added_cards}"


def test_emergency_low_p_next_high_cash_rerolls_instead_of_dying_rich(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 9 regression: emergency low p_next with $50-$70 cash rerolls instead of walking rich into a lethal Boss."""
    import numpy as np
    from balatro_ai.solver_v2.fast_sim import evaluate_combat, remaining_horizon
    from balatro_ai.solver_v2.search import V2SolverContext, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _ZeroModelSpy(BootstrapValueV0):
        def __init__(self) -> None:
            self.full_calls = 0
            self.fast_calls = 0

        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            raise AssertionError("model.score_full must NOT be called when dev_rounds == 0")

        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            raise AssertionError("model.score_fast must NOT be called when dev_rounds == 0")

    class _CashFastStub(BootstrapValueV0):
        def __init__(self) -> None:
            self.full_calls = 0

        def score_fast(self, states: Any) -> Any:
            # Flat/cash-preferring fast head (ignores p_next jump)
            return np.array([0.40 + 0.002 * min(100, int(s.money)) for s in states], dtype=np.float32)

        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            return np.array([0.85 + 0.0005 * min(100, int(s.money)) for s, _ in states], dtype=np.float32)

    # (a) Ante 8 Final Boss (dev_rounds == 0, Crimson Heart, $70 cash, weak shelf, p_next < 0.15):
    #     multi-roll Bellman rerolls without any neural calls
    st_a8 = base_state(deck="b_green", ante=8, money=70, stake=3, state_name="SHOP")
    st_a8.round = 23
    st_a8.blind_on_deck = "Boss"
    st_a8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Defeated", "chips_needed": 75000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 135000},
    }
    st_a8.hands["Pair"].level = 11
    st_a8.hands["Pair"].chips = 160
    st_a8.hands["Pair"].mult = 12
    st_a8.hands["Pair"].played = 40
    st_a8.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_abstract", index=5, sort_id=5),
    ]
    st_a8.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]
    st_a8.shop_boosters = []
    st_a8.reroll_cost = 5
    assert remaining_horizon(st_a8)[0] == 0
    assert evaluate_combat(st_a8, n_samples=20).p_next < 0.15

    # (b) Ante 4 Boss (dev_rounds > 0, The House, $50 cash, weak shelf, p_next < 0.50):
    #     emergency Full Mode + Bellman stopping sees p_next jump despite cash-preferring score_fast
    st_a4 = base_state(deck="b_green", ante=4, money=50, stake=3, state_name="SHOP")
    st_a4.round = 11
    st_a4.blind_on_deck = "Boss"
    st_a4.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 6000},
        "Big": {"state": "Defeated", "chips_needed": 9000},
        "Boss": {"key": "bl_house", "name": "The House", "state": "Select", "chips_needed": 12000},
    }
    st_a4.hands["Pair"].level = 4
    st_a4.hands["Pair"].chips = 55
    st_a4.hands["Pair"].mult = 5
    st_a4.hands["Pair"].played = 18
    st_a4.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_supernova", index=2, sort_id=2),
        make_joker("j_joker", index=3, sort_id=3),
    ]
    st_a4.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]
    st_a4.shop_boosters = []
    st_a4.reroll_cost = 5
    assert remaining_horizon(st_a4)[0] > 0
    assert evaluate_combat(st_a4, n_samples=16).p_next < 0.50

    for fast_flag in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        spy = _ZeroModelSpy()
        dec_a8 = solve_shop(st_a8, ctx=V2SolverContext(model=spy, n_sim_samples=16))
        assert spy.full_calls == 0 and spy.fast_calls == 0
        assert dec_a8.action in ("reroll", "buy_booster"), f"Expected emergency spend on A8 Crimson Heart, got {dec_a8}"

        stub = _CashFastStub()
        dec_a4 = solve_shop(st_a4, ctx=V2SolverContext(model=stub, n_sim_samples=12))
        assert stub.full_calls >= 2, "Emergency dev_rounds>0 must score synth in Full Mode via score_full"
        assert dec_a4.action in ("reroll", "buy_booster"), f"Expected emergency spend on A4 The House, got {dec_a4}"


def test_tag_boss_ante8_big_blind_uniform_expectation() -> None:
    """Task 9 regression: tag_boss evaluates uniform real alt-boss pool (including 600k Violet Vessel) instead of erasing Boss."""
    from balatro_ai.sim.catalog import SHOWDOWN_BOSSES
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.search import V2SolverContext, _tag_boss_states, apply_skip_blind, solve_blind_select
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    st = base_state(deck="b_yellow", ante=8, money=25, stake=3, state_name="BLIND_SELECT")
    st.round = 23
    st.blind_on_deck = "Big"
    st.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 100000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 150000, "tag_key": "tag_boss"},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 200000},
    }
    st.hands["Pair"].level = 12
    st.hands["Pair"].chips = 175
    st.hands["Pair"].mult = 13
    st.hands["Pair"].played = 35
    st.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_cavendish", index=5, sort_id=5),
    ]
    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)

    # Facing clearable Amber Acorn (200k) while Violet Vessel (600k) is dangerous -> MUST select_blind
    dec_acorn = solve_blind_select(st, ctx=ctx)
    assert dec_acorn.action == "select_blind", f"Must not skip A8 Big for tag_boss into Violet Vessel risk, got {dec_acorn}"

    # Mirror: facing dangerous Violet Vessel (600k) -> skipping for tag_boss into 200k Showdown Bosses IS optimal
    st_vessel = copy.deepcopy(st)
    st_vessel.blind_choices["Boss"] = {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000}
    dec_vessel = solve_blind_select(st_vessel, ctx=ctx)
    assert dec_vessel.action == "skip_blind", f"Expected skip_blind for tag_boss to escape Violet Vessel, got {dec_vessel}"

    # Direct _tag_boss_states invariants: all 4 Showdown alts, real 600k Vessel, boss_rerolled=True, free ($0), Chicot, missing blind_choices
    s_sk = apply_skip_blind(st, "Big", "tag_boss")
    tb_states = _tag_boss_states(s_sk, "bl_final_acorn")
    assert {x.blind.key for x in tb_states} == {b for b in SHOWDOWN_BOSSES if b != "bl_final_acorn"}
    vessel_s = next(x for x in tb_states if x.blind.key == "bl_final_vessel")
    assert vessel_s.blind.chips_needed == 600000 and vessel_s.blind_choices["Boss"]["chips_needed"] == 600000
    assert evaluate_combat(vessel_s, n_samples=16).p_next < 0.50
    assert all(x.boss_rerolled and x.money == st.money and not x.blind.disabled for x in tb_states)

    s_sk_chicot = copy.deepcopy(s_sk)
    s_sk_chicot.jokers = [make_joker("j_chicot", index=1, sort_id=1)]
    s_sk_chicot.blind_choices = None  # missing blind_choices handled safely
    tb_chicot = _tag_boss_states(s_sk_chicot, "bl_final_acorn")
    assert len(tb_chicot) == 4 and all(x.blind.disabled and x.boss_rerolled for x in tb_chicot)


def test_ante8_big_blind_bellman_lower_bound_and_throwback() -> None:
    """Task 9 regression: A8 Big Blind lower bound aligns non-terminal Big with terminal Boss without faking Throwback skips."""
    import numpy as np
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.search import V2SolverContext, apply_skip_blind, solve_blind_select
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _UnderestimatingModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.full(len(states), 0.80, dtype=np.float32)

    st = base_state(deck="b_yellow", ante=8, money=25, stake=3, state_name="BLIND_SELECT")
    st.round = 23
    st.blind_on_deck = "Big"
    st.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 100000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 150000, "tag_key": "tag_economy"},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 200000},
    }
    st.hands["Pair"].level = 18
    st.hands["Pair"].chips = 265
    st.hands["Pair"].mult = 19
    st.hands["Pair"].played = 50
    st.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_cavendish", index=5, sort_id=5),
    ]
    c_chk = evaluate_combat(st, n_samples=16)
    assert c_chk.p_next >= 0.999 and c_chk.p_boss >= 0.99

    ctx_low = V2SolverContext(model=_UnderestimatingModel(), n_sim_samples=16)
    for tag in ("tag_economy", ""):
        st.blind_choices["Big"]["tag_key"] = tag
        dec = solve_blind_select(st, ctx=ctx_low)
        assert dec.action == "select_blind", f"Must not skip strong A8 Big ({tag!r}) despite score_full=0.80, got {dec}"

    # Throwback edge case: s_noop must NOT increment skips/j_throwback; real skip boost still wins over fighting Big at $0
    st_tb = copy.deepcopy(st)
    st_tb.money = 0
    st_tb.skips = 0
    st_tb.blind_choices["Big"]["chips_needed"] = 35000  # p_next(Big) == 1.0 -> buggy apply_skip_blind s_noop would tie j_alt!
    st_tb.blind_choices["Big"]["tag_key"] = ""
    st_tb.hands["Pair"].level = 15
    st_tb.hands["Pair"].chips = 220
    st_tb.hands["Pair"].mult = 16
    st_tb.hands["Pair"].played = 45
    st_tb.jokers = [
        make_joker("j_throwback", index=1, sort_id=1, ability={"x_mult": 1.0}),
        make_joker("j_supernova", index=2, sort_id=2),
        make_joker("j_photograph", index=3, sort_id=3),
        make_joker("j_hanging_chad", index=4, sort_id=4),
        make_joker("j_duo", index=5, sort_id=5),
    ]
    c_tb = evaluate_combat(st_tb, n_samples=16)
    c_tb_sk = evaluate_combat(apply_skip_blind(st_tb, "Big", ""), n_samples=16)
    assert c_tb.p_next >= 0.999 and c_tb_sk.p_next > c_tb.p_boss + 0.10
    dec_tb = solve_blind_select(st_tb, ctx=ctx_low)
    assert dec_tb.action == "skip_blind", f"Expected skip_blind when Throwback 1.25x genuinely beats no-skip Boss at $0, got {dec_tb}"
    # At $25 (+$12 payout -> $37 final A8 shop, 4 rerolls), multi-roll final shop to upgrade 1.0x Throwback beats 1.25x skip
    st_tb_rich = copy.deepcopy(st_tb)
    st_tb_rich.money = 25
    assert solve_blind_select(st_tb_rich, ctx=ctx_low).action == "select_blind"


def test_relative_survival_epsilon_low_j_rescues() -> None:
    """Task 9 regression: relative epsilon unblocks low-J Boss rerolls (V500_0062 Plant) and desperate shop buys."""
    import numpy as np
    from balatro_ai.solver_v2.search import V2SolverContext, _alt_boss_pool, _eval_j_fight_batch, apply_boss_reroll, solve_blind_select, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # (a) Blind select: A5 The Plant with Director's Cut, $40, j_sel < 1e-4, j_alt in (1e-4, 1e-3) -> MUST reroll_boss
    st = base_state(deck="b_yellow", ante=5, money=40, stake=3, state_name="BLIND_SELECT")
    st.round = 14
    st.blind_on_deck = "Boss"
    st.vouchers = ["v_directors_cut"]
    st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 15000},
        "Big": {"state": "Defeated", "chips_needed": 22500},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 50000},
    }
    st.hands["Pair"].level = 2
    st.hands["Pair"].chips = 25
    st.hands["Pair"].mult = 3
    st.hands["Pair"].played = 10
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_smiley", index=3, sort_id=3),
    ]
    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)
    j_sel = _eval_j_fight_batch([st], ctx, 16)[0][0]
    rr_s = [sr for b in _alt_boss_pool(st, "bl_plant") if (sr := apply_boss_reroll(st, b)) is not None]
    j_alt = sum(_eval_j_fight_batch(rr_s, ctx, 16)[0]) / len(rr_s)
    assert j_sel < 1e-4 and j_sel < j_alt < 1e-3, f"Expected low-J regime (j_sel={j_sel}, j_alt={j_alt})"
    bdec = solve_blind_select(st, ctx=ctx)
    assert bdec.action == "reroll_boss", f"Relative epsilon must allow low-J Plant reroll, got {bdec}"

    # (b) Shop: desperate low-J state (j_stay ~ 5e-4) with +5e-5 buy (< 1e-4 old eps, > 0.05*j_stay) -> MUST buy
    class _LowJShopStub(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.00055 if s.has_joker("j_cavendish") else 0.00050 for s, _ in states], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([0.00055 if s.has_joker("j_cavendish") else 0.00050 for s in states], dtype=np.float32)

    st_sh = base_state(deck="b_yellow", ante=5, money=40, stake=3, state_name="SHOP")
    st_sh.round = 14
    st_sh.blind_on_deck = "Small"
    st_sh.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 100}, "Big": {"state": "Upcoming", "chips_needed": 150}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 200}}
    st_sh.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_sh.shop_jokers = [ShopItem(index=1, sort_id=701, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st_sh.shop_boosters = []
    st_sh.reroll_cost = 99
    sdec = solve_shop(st_sh, ctx=V2SolverContext(model=_LowJShopStub(), n_sim_samples=12))
    assert sdec.action == "buy_joker" and sdec.index == 1, f"Relative epsilon must buy +10% rescue in low-J shop, got {sdec}"


def test_live_directors_cut_5_joker_shop_latency_under_250ms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 9 regression: live FAST_SIM=0 5/5 joker shop with v_directors_cut & tight Boss finishes well under 250ms."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.search import V2SolverContext, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")
    st = base_state(deck="b_yellow", ante=5, money=40, stake=3, state_name="SHOP")
    st.round = 14
    st.blind_on_deck = "Boss"
    st.vouchers = ["v_directors_cut"]
    st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 15000},
        "Big": {"state": "Defeated", "chips_needed": 22500},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 30000},
    }
    st.hands["Pair"].level = 6
    st.hands["Pair"].chips = 85
    st.hands["Pair"].mult = 7
    st.hands["Pair"].played = 20
    st.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_abstract", index=5, sort_id=5),
    ]
    st.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
        ShopItem(index=2, sort_id=102, key="j_supernova", set="Joker", name="Supernova", cost=5, rarity=1),
        ShopItem(index=3, sort_id=103, key="c_mercury", set="Planet", name="Mercury", cost=3),
    ]
    st.shop_boosters = [
        ShopItem(index=1, sort_id=201, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4),
        ShopItem(index=2, sort_id=202, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]
    st.reroll_cost = 5
    assert evaluate_combat(st, n_samples=16).p_next < 0.92  # ensures Boss-reroll Bellman fires on every candidate

    # Warm up outside timer
    solve_shop(st, ctx=V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16))
    t0 = time.perf_counter()
    dec = solve_shop(st, ctx=V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert dec.action == "sell_joker" and dec.buy_after_sell_key == "j_cavendish"
    assert elapsed_ms < 250.0, f"Live FAST_SIM=0 5/5 v_directors_cut shop took {elapsed_ms:.1f}ms >= 250ms"


def test_ante8_big_blind_lower_bound_respects_perishable_and_madness() -> None:
    """Review Critical #1: Gold Stake A8 Big Blind lower bound debuffs perish_tally==1 carry and skips lower bound under Madness."""
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.search import V2SolverContext, apply_skip_blind, solve_blind_select
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)

    # (a) Gold Stake (stake=8) A8 Big Blind with perishable j_cavendish (perish_tally=1):
    #     fighting Big expires Cavendish before Boss -> MUST skip_blind to keep Cavendish live for Boss
    st_p = base_state(deck="b_yellow", ante=8, money=15, stake=8, state_name="BLIND_SELECT")
    st_p.round = 23
    st_p.blind_on_deck = "Big"
    st_p.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 200000},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Select", "chips_needed": 300000, "tag_key": ""},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 400000},
    }
    st_p.hands["Pair"].level = 15
    st_p.hands["Pair"].chips = 220
    st_p.hands["Pair"].mult = 16
    st_p.hands["Pair"].played = 40
    st_p.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_cavendish", index=5, sort_id=5, perishable=True, perish_tally=1),
    ]
    c_p = evaluate_combat(st_p, n_samples=16)
    c_p_sk = evaluate_combat(apply_skip_blind(st_p, "Big", ""), n_samples=16)
    assert c_p.p_next > 0.95 and c_p.p_boss < 0.15 and c_p_sk.p_next > 0.80
    dec_p = solve_blind_select(st_p, ctx=ctx)
    assert dec_p.action == "skip_blind", f"Must skip Gold Stake A8 Big to prevent perish_tally==1 Cavendish expiry, got {dec_p}"

    # (b) Gold Stake A8 Big Blind with Eternal Madness + non-eternal Cavendish:
    #     fighting Big destroys Cavendish -> s_noop lower bound skipped -> MUST skip_blind
    st_m = copy.deepcopy(st_p)
    st_m.jokers = [
        make_joker("j_madness", index=1, sort_id=1, eternal=True, ability={"x_mult": 3.0}),
        make_joker("j_cavendish", index=2, sort_id=2, eternal=False),
        make_joker("j_photograph", index=3, sort_id=3, eternal=True),
        make_joker("j_hanging_chad", index=4, sort_id=4, eternal=True),
        make_joker("j_supernova", index=5, sort_id=5, eternal=True),
    ]
    dec_m = solve_blind_select(st_m, ctx=ctx)
    assert dec_m.action == "skip_blind", f"Must skip A8 Big when Madness would destroy non-eternal carry, got {dec_m}"


def test_terminal_j_non_negative_and_low_p_next_violet_vessel_shop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review Critical #2: _terminal_j_fight is strictly >= 0; low-p_next Violet Vessel buys Cavendish over junk Standard Pack and skips useless pack."""
    from balatro_ai.solver_v2 import search as search_mod
    from balatro_ai.solver_v2.fast_sim import evaluate_combat
    from balatro_ai.solver_v2.search import V2SolverContext, _terminal_j_fight, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [
        {"index": 1, "sort_id": 0, "set": "Default", "rank": "2", "rank_id": 2, "suit": "Clubs", "base_chips": 2, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True},
        {"index": 2, "sort_id": 0, "set": "Default", "rank": "5", "rank_id": 5, "suit": "Diamonds", "base_chips": 5, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True},
        {"index": 3, "sort_id": 0, "set": "Default", "rank": "7", "rank_id": 7, "suit": "Hearts", "base_chips": 7, "bonus_chips": 0, "enhancement": "none", "edition": None, "seal": None, "can_select": True},
    ])])

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)
    st_v = base_state(deck="b_yellow", ante=8, money=12, stake=3, state_name="SHOP")
    st_v.round = 23
    st_v.blind_on_deck = "Boss"
    st_v.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    st_v.hands["Pair"].level = 6
    st_v.hands["Pair"].chips = 85
    st_v.hands["Pair"].mult = 7
    st_v.hands["Pair"].played = 25
    st_v.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_duo", index=3, sort_id=3),
        make_joker("j_supernova", index=4, sort_id=4),
    ]
    st_v.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st_v.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3)]
    st_v.reroll_cost = 99

    c_stay = evaluate_combat(st_v, n_samples=16)
    assert c_stay.p_next < 1e-6 and _terminal_j_fight(c_stay) >= 0.0

    # Cavendish ($4) beats junk Standard Pack ($4) even when both stay at tiny p_next (< 1e-5)
    dec_cav = solve_shop(st_v, ctx=ctx)
    assert dec_cav.action == "buy_joker" and dec_cav.index == 1, f"Expected buy_joker j_cavendish over junk pack, got {dec_cav}"

    # Without Cavendish, useless/harmful Standard Pack is NOT bought over next_round when p_next ~ 0
    st_junk = copy.deepcopy(st_v)
    st_junk.shop_jokers = []
    dec_junk = solve_shop(st_junk, ctx=ctx)
    assert dec_junk.action == "next_round", f"Must not buy useless Standard Pack when p_next ~ 0, got {dec_junk}"


def test_shop_batch_boss_pool_consistency_and_low_j_consumable_epsilon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review Important + Minor #2: eval_u2 len==1 matches step1 boss-pool cap via shop_batch=True, and low-J consumables use relative eps."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # (a) shop_batch=True keeps identical alt-boss pool cap (4 live, 3 fast) even when eval_u2 has len == 1
    caps_seen: List[Any] = []
    orig_pool = search_mod._alt_boss_pool

    def _spy_pool(s: GameState, boss_key: str, cap: Any = None) -> List[str]:
        caps_seen.append(cap)
        return orig_pool(s, boss_key, cap=cap)

    monkeypatch.setattr(search_mod, "_alt_boss_pool", _spy_pool)

    st_u2 = base_state(deck="b_yellow", ante=5, money=25, stake=3, state_name="SHOP")
    st_u2.round = 14
    st_u2.blind_on_deck = "Boss"
    st_u2.vouchers = ["v_directors_cut"]
    st_u2.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 15000},
        "Big": {"state": "Defeated", "chips_needed": 22500},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 30000},
    }
    st_u2.jokers = [make_joker("j_photograph", index=1, sort_id=1, eternal=True)]
    # 2 cheap shelf items -> eval_u2 has len == 1 (buy both!)
    st_u2.shop_jokers = [
        ShopItem(index=1, sort_id=801, key="j_jolly", set="Joker", name="Jolly Joker", cost=3, rarity=1),
        ShopItem(index=2, sort_id=802, key="j_abstract", set="Joker", name="Abstract Joker", cost=3, rarity=1),
    ]
    st_u2.shop_boosters = []
    st_u2.reroll_cost = 99

    for fast_flag, expected_cap in (("0", 4), ("1", 3)):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        caps_seen.clear()
        search_mod.solve_shop(st_u2, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8))
        assert len(caps_seen) >= 4 and set(caps_seen) == {expected_cap}, (
            f"FAST_SIM={fast_flag}: expected uniform cap={expected_cap} across step1 & len-1 eval_u2, got {caps_seen}"
        )

    # Single-state non-shop call (shop_batch=False) uses full legal boss pool (cap=None) on Ante 1-7
    caps_seen.clear()
    search_mod._eval_j_full_batch([st_u2], search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8), 8)
    assert caps_seen == [None]

    # (b) Minor #2: decide_shop_consumable & decide_in_round_consumable use relative survival epsilon on low-J states
    class _LowJConsStub(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.00056 if int(s.hands["Pair"].level) >= 2 else 0.00050 for s, _ in states], dtype=np.float32)

    st_c = base_state(deck="b_yellow", ante=5, money=20, stake=3, state_name="SHOP")
    st_c.round = 14
    st_c.blind_on_deck = "Small"
    st_c.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 100}, "Big": {"state": "Upcoming", "chips_needed": 150}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 200}}
    st_c.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_c.consumables = [ConsumableCard(index=1, sort_id=50, key="c_mercury", set="Planet", name="Mercury", can_use=True)]
    ctx_c = search_mod.V2SolverContext(model=_LowJConsStub(), n_sim_samples=8)
    cdec_sh = search_mod.decide_shop_consumable(st_c, ctx=ctx_c)
    assert cdec_sh is not None and cdec_sh.action == "use", f"Low-J shop consumable must fire via relative eps, got {cdec_sh}"

    st_ir = copy.deepcopy(st_c)
    st_ir.state_name = "SELECTING_HAND"
    st_ir.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    cdec_ir = search_mod.decide_in_round_consumable(st_ir, ctx=ctx_c)
    assert cdec_ir is not None and cdec_ir.action == "use", f"Low-J in-round consumable must fire via relative eps, got {cdec_ir}"


def test_blind_select_values_tag_investment_and_rejects_worthless_skip() -> None:
    """Task 9 regression: same-horizon select_blind rejects worthless skips; tag_investment/coupon/pack/joker valued; A8 Big stays model-free on dev_rounds==0."""
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)

    # (a) Strong A6 Big Blind with worthless tag_juggle MUST select_blind (no slot time-warp skip!)
    st_a6 = base_state(deck="b_yellow", ante=6, money=20, stake=3, state_name="BLIND_SELECT")
    st_a6.round = 16
    st_a6.blind_on_deck = "Big"
    st_a6.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 36000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 54000, "tag_key": "tag_juggle"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_a6.hands["Pair"].level = 12
    st_a6.hands["Pair"].chips = 175
    st_a6.hands["Pair"].mult = 13
    st_a6.hands["Pair"].played = 35
    st_a6.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_cavendish", index=5, sort_id=5),
    ]
    dec_a6 = search_mod.solve_blind_select(st_a6, ctx=ctx)
    assert dec_a6.action == "select_blind", f"Strong A6 Big must reject worthless tag_juggle skip, got {dec_a6}"

    # (b) A2 Small with tag_investment (+$25) when Big & Boss are safe properly values +$25 over $0 tag
    st_a2 = base_state(deck="b_yellow", ante=2, money=8, stake=3, state_name="BLIND_SELECT")
    st_a2.round = 3
    st_a2.blind_on_deck = "Small"
    st_a2.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 900, "tag_key": "tag_investment"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 1350},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 1800},
    }
    st_a2.hands["Pair"].level = 4
    st_a2.hands["Pair"].chips = 55
    st_a2.hands["Pair"].mult = 5
    st_a2.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_abstract", index=2, sort_id=2)]
    dec_inv = search_mod.solve_blind_select(st_a2, ctx=ctx)
    st_a2_zero = copy.deepcopy(st_a2)
    st_a2_zero.blind_choices["Small"]["tag_key"] = "tag_juggle"
    dec_zero = search_mod.solve_blind_select(st_a2_zero, ctx=ctx)
    assert dec_inv.action == "skip_blind", f"Safe A2 Small with tag_investment (+$25) should skip, got {dec_inv}"
    assert dec_zero.action == "select_blind", f"Safe A2 Small with worthless tag_juggle should fight, got {dec_zero}"

    # (c) A8 Big knows has_next_shop=False for tag_coupon/tag_negative and keeps dev_rounds==0 100% model-free
    class _SpyFast(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0
            self.full_calls = 0

        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return super().score_fast(states)

        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            return super().score_full(states)

    class _ZeroModelSpy(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            raise AssertionError("score_fast must NOT be called when dev_rounds == 0")

        def score_full(self, states: Any) -> Any:
            raise AssertionError("score_full must NOT be called when dev_rounds == 0")

    st_a8 = base_state(deck="b_yellow", ante=8, money=25, stake=3, state_name="BLIND_SELECT")
    st_a8.round = 23
    st_a8.blind_on_deck = "Big"
    st_a8.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 100000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 150000, "tag_key": "tag_coupon"},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Upcoming", "chips_needed": 200000},
    }
    st_a8.hands["Pair"].level = 12
    st_a8.hands["Pair"].chips = 175
    st_a8.hands["Pair"].mult = 13
    st_a8.hands["Pair"].played = 45
    st_a8.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_cavendish", index=5, sort_id=5),
    ]
    for shop_tag in ("tag_coupon", "tag_negative"):
        st_a8.blind_choices["Big"]["tag_key"] = shop_tag
        spy = _SpyFast()
        dec_a8 = search_mod.solve_blind_select(st_a8, ctx=search_mod.V2SolverContext(model=spy, n_sim_samples=12))
        assert spy.fast_calls == 0, f"A8 Big {shop_tag} (has_next_shop=False) must make 0 score_fast calls, got {spy.fast_calls}"
        assert spy.full_calls == 1, f"A8 Big {shop_tag} must only call score_full once for Big itself, got {spy.full_calls}"
        assert dec_a8.action == "select_blind"

    # Booster tag on A8 Big -> s_sk has dev_rounds==0 -> _eval_deferred_tag makes ZERO model calls!
    s_sk_a8 = search_mod.apply_skip_blind(st_a8, "Big", "tag_buffoon")
    zctx = search_mod.V2SolverContext(model=_ZeroModelSpy(), n_sim_samples=8)
    j_buf = search_mod._eval_deferred_tag(s_sk_a8, "tag_buffoon", 1, 0.50, zctx, {})
    assert 0.0 <= j_buf <= 1.0
    # A8 Boss blind_select (dev_rounds==0) makes ZERO model calls
    search_mod.solve_blind_select(s_sk_a8, ctx=zctx)

    # (d) Important #1: tag_investment / tag_coupon must NOT leak phantom j_bull combat or phantom v_directors_cut Boss rerolls
    st_dc = base_state(deck="b_yellow", ante=4, money=5, stake=3, state_name="BLIND_SELECT")
    st_dc.round = 10
    st_dc.blind_on_deck = "Big"
    st_dc.vouchers = ["v_directors_cut"]
    st_dc.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 6000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 9000, "tag_key": "tag_investment"},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Upcoming", "chips_needed": 25000},
    }
    st_dc.hands["Pair"].level = 3
    st_dc.hands["Pair"].chips = 40
    st_dc.hands["Pair"].mult = 4
    st_dc.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_smiley", index=3, sort_id=3),
    ]
    for post_tag in ("tag_investment", "tag_coupon"):
        st_dc.blind_choices["Big"]["tag_key"] = post_tag
        dec_dc = search_mod.solve_blind_select(st_dc, ctx=ctx)
        assert dec_dc.action == "select_blind", f"{post_tag} at $5 must NOT unlock phantom $10 Director's Cut Boss reroll, got {dec_dc}"

    # j_bull ($10) on A4 Big facing high Boss: tag_investment must NOT re-sim combat with phantom +$25 Bull chips
    st_bull = base_state(deck="b_yellow", ante=4, money=10, stake=3, state_name="BLIND_SELECT")
    st_bull.round = 10
    st_bull.blind_on_deck = "Big"
    st_bull.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 6000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 9000, "tag_key": "tag_investment"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Upcoming", "chips_needed": 32000},
    }
    st_bull.hands["Pair"].level = 3
    st_bull.hands["Pair"].chips = 40
    st_bull.hands["Pair"].mult = 4
    st_bull.jokers = [make_joker("j_bull", index=1, sort_id=1), make_joker("j_jolly", index=2, sort_id=2)]
    ec_moneys: List[int] = []
    orig_ec = search_mod.evaluate_combat

    def _spy_bull_ec(s: GameState, *args: Any, **kwargs: Any) -> Any:
        ec_moneys.append(int(s.money))
        return orig_ec(s, *args, **kwargs)

    search_mod.evaluate_combat = _spy_bull_ec
    try:
        search_mod.solve_blind_select(st_bull, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12))
    finally:
        search_mod.evaluate_combat = orig_ec
    assert 35 not in ec_moneys, f"tag_investment must NOT simulate j_bull combat at phantom $35: moneys={ec_moneys}"

    # (e) Important #2: _TAG_JOKERS (next-shop tag_polychrome) gated by p_next(s_sk) on A4 Big vs The Wall
    s_sk_wall = search_mod.apply_skip_blind(st_bull, "Big", "tag_polychrome")
    j_sk_w, _, c_sk_w = search_mod._eval_j_full_batch([s_sk_wall], ctx, 12, sig_cache={})
    p_wall = float(c_sk_w[0].p_next)
    assert p_wall < 0.25
    j_poly = search_mod._eval_deferred_tag(s_sk_wall, "tag_polychrome", 1, j_sk_w[0], ctx, {}, p_sk=p_wall)
    assert j_poly <= max(j_sk_w[0], p_wall) + 1e-9, f"Next-shop tag_polychrome ({j_poly:.4f}) must not exceed p_next(The Wall)={p_wall:.4f}"

    # (f) Minor #2: Gold Stake _blind_win_payout deducts $3*rentals BEFORE computing interest ($25 - $3 = $22 -> $4 interest, not $5)
    st_rent = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="BLIND_SELECT")
    st_rent.jokers = [make_joker("j_joker", index=1, rental=True)]
    assert search_mod._blind_win_payout(st_rent, "Small", 0.0) == 1  # $0 base + $4 interest ($22//5) - $3 rental = +$1


def test_linear_transfer_preserves_order_and_bounds() -> None:
    """Task 9 regression: linear _val_xfer preserves identity/order/[0,1] bounds; multi-reroll respects $25 cap & clamps NN noise."""
    import numpy as np
    import pytest
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    assert search_mod._val_xfer(0.088, 0.030, 0.035) == pytest.approx(0.093)
    for anc in (0.0, 0.088, 0.5, 1.0):
        assert search_mod._val_xfer(anc, 0.030, 0.030) == anc
    assert search_mod._val_xfer(0.088, 0.030, 0.040) > search_mod._val_xfer(0.088, 0.030, 0.035) > 0.088
    assert search_mod._val_xfer(0.02, 0.50, 0.10) == 0.0
    assert search_mod._val_xfer(0.95, 0.20, 0.50) == 1.0

    # Rich A5 $45 shop vs $25 cap shop: realistic $25 interest plateau -> $45 rerolls via multi-roll Bellman, $25 stays!
    class _FixedLowJStub(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.full(len(states), 0.40, dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            out = []
            for s in states:
                has_hit = any(j.rarity >= 2 and j.key not in ("j_jolly", "j_abstract", "j_cavendish") for j in s.jokers)
                m = max(0, int(s.money))
                econ = 0.004 * min(25, m) + 0.0005 * max(0, min(50, m) - 25)
                v = 0.20 + (0.022 if has_hit else 0.0) + econ
                out.append(max(0.01, min(0.99, v)))
            return np.array(out, dtype=np.float32)

    st_rich = base_state(deck="b_yellow", ante=5, money=45, stake=3, state_name="SHOP")
    st_rich.round = 13
    st_rich.blind_on_deck = "Small"
    st_rich.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 1000},
        "Big": {"state": "Upcoming", "chips_needed": 1500},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 2000},
    }
    st_rich.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_abstract", index=2, sort_id=2), make_joker("j_cavendish", index=3, sort_id=3)]
    st_rich.shop_jokers = []
    st_rich.shop_boosters = []
    st_rich.reroll_cost = 5
    ctx = search_mod.V2SolverContext(model=_FixedLowJStub(), n_sim_samples=8, reroll_draws=16)

    cands_45 = search_mod._eval_boosters_and_reroll(st_rich, ctx, dev_rounds=9, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.99)
    st_25 = copy.copy(st_rich)
    st_25.money = 25
    cands_25 = search_mod._eval_boosters_and_reroll(st_25, ctx, dev_rounds=9, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.99)
    rr_45 = next(c for c in cands_45 if c.decision.action == "reroll")
    rr_25 = next(c for c in cands_25 if c.decision.action == "reroll")
    assert rr_45.j_val > 0.40 and rr_45.j_val > rr_25.j_val + 0.005, f"Rich $45 multi-reroll ({rr_45.j_val:.4f}) must beat $25 ({rr_25.j_val:.4f})"
    assert rr_25.j_val < 0.40, f"$25 cap shop must NOT inflate reroll above j_stay=0.40, got {rr_25.j_val:.4f}"
    assert search_mod.solve_shop(st_25, ctx=ctx).action == "next_round"
    assert search_mod.solve_shop(st_rich, ctx=ctx).action == "reroll"

    # Important #4: positive NN delta_cash noise (spending cash looks slightly higher without Flash/Vagabond) must NOT compound!
    class _NoisyCashStub(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.305 if int(s.money) < 45 else 0.300 for s in states], dtype=np.float32)

    cands_n = search_mod._eval_boosters_and_reroll(st_rich, search_mod.V2SolverContext(model=_NoisyCashStub(), n_sim_samples=8, reroll_draws=8), dev_rounds=9, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.99)
    rr_n = next(c for c in cands_n if c.decision.action == "reroll")
    # Without clamping delta_cash (+0.005 * 3 = +0.015), v_bell would exceed 0.315; with clamp, max hit is 0.305
    expected_single = search_mod._val_xfer(0.40, 0.300, 0.305)
    assert rr_n.j_val <= expected_single + 1e-6, f"Noisy positive delta_cash compounded: {rr_n.j_val:.5f} > {expected_single:.5f}"


def test_blind_select_shop_symmetry_and_orbital_parity() -> None:
    """Task 9 regression: symmetric 1-free-shop on select_blind stops A1 tag_uncommon skip; orbital_hand parity; dev_rounds==0 stays model-free."""
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)

    # (a) A1 Small $14 with tag_uncommon MUST select Small Blind (not skip Shop 1 into A1 Hook)
    st_a1 = base_state(deck="b_yellow", ante=1, money=14, stake=3, state_name="BLIND_SELECT")
    st_a1.round = 0
    st_a1.blind_on_deck = "Small"
    st_a1.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 300, "tag_key": "tag_uncommon"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 450, "tag_key": "tag_foil"},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
    }
    dec_a1 = search_mod.solve_blind_select(st_a1, ctx=ctx)
    assert dec_a1.action == "select_blind", f"A1 Small $14 with tag_uncommon must select Small Blind, got {dec_a1}"

    # (b) A6 Small with tag_orbital: useless off-hand ("Straight Flush") selects Small; primary ("Pair") skips; missing orbital_hand uses uniform avg and selects Small
    st_a6 = base_state(deck="b_yellow", ante=6, money=25, stake=3, state_name="BLIND_SELECT")
    st_a6.round = 15
    st_a6.blind_on_deck = "Small"
    st_a6.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 36000, "tag_key": "tag_orbital", "orbital_hand": "Straight Flush"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 54000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 72000},
    }
    st_a6.hands["Pair"].level = 8
    st_a6.hands["Pair"].chips = 115
    st_a6.hands["Pair"].mult = 9
    st_a6.hands["Pair"].played = 30
    st_a6.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
    ]
    dec_sf = search_mod.solve_blind_select(st_a6, ctx=ctx)
    assert dec_sf.action == "select_blind", f"A6 Small tag_orbital(Straight Flush) must select Small, got {dec_sf}"

    st_a6_pair = copy.deepcopy(st_a6)
    st_a6_pair.blind_choices["Small"]["orbital_hand"] = "Pair"
    dec_pair = search_mod.solve_blind_select(st_a6_pair, ctx=ctx)
    assert dec_pair.action == "skip_blind", f"A6 Small tag_orbital(Pair) must value primary +3 levels, got {dec_pair}"

    st_a6_unk = copy.deepcopy(st_a6)
    st_a6_unk.blind_choices["Small"].pop("orbital_hand")
    dec_unk = search_mod.solve_blind_select(st_a6_unk, ctx=ctx)
    assert dec_unk.action == "select_blind", f"A6 Small tag_orbital(unknown) must average visible hands and select Small, got {dec_unk}"

    # (c) dev_rounds == 0 ZERO model calls invariant for _eval_win_shop and A8 Big unknown tag_orbital
    class _ZeroModelSpy(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            raise AssertionError("score_fast must NOT be called when dev_rounds == 0")

        def score_full(self, states: Any) -> Any:
            raise AssertionError("score_full must NOT be called when dev_rounds == 0")

    class _SpyModel(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0
            self.full_calls = 0

        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return super().score_fast(states)

        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            return super().score_full(states)

    st_a8 = base_state(deck="b_yellow", ante=8, money=25, stake=3, state_name="BLIND_SELECT")
    st_a8.round = 23
    st_a8.blind_on_deck = "Big"
    st_a8.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 100000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 150000, "tag_key": "tag_orbital"},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 600000},
    }
    st_a8.hands["Pair"].level = 14
    st_a8.hands["Pair"].chips = 205
    st_a8.hands["Pair"].mult = 15
    st_a8.hands["Pair"].played = 45
    st_a8.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
        make_joker("j_cavendish", index=5, sort_id=5),
    ]
    s_win_a8 = copy.copy(st_a8)
    s_win_a8.blind_on_deck = "Boss"
    s_win_a8.blind_choices = {**st_a8.blind_choices, "Big": {**st_a8.blind_choices["Big"], "state": "Defeated"}, "Boss": {**st_a8.blind_choices["Boss"], "state": "Select"}}
    zctx = search_mod.V2SolverContext(model=_ZeroModelSpy(), n_sim_samples=8)
    j_ws = search_mod._eval_win_shop(s_win_a8, 0.40, zctx, {})
    assert 0.40 <= j_ws <= 1.0
    assert search_mod._eval_win_shop(s_win_a8, 1.00001, zctx, {}) == 1.0

    spy = _SpyModel()
    search_mod.solve_blind_select(st_a8, ctx=search_mod.V2SolverContext(model=spy, n_sim_samples=10))
    assert spy.fast_calls == 0, f"A8 Big must make 0 score_fast calls on dev_win==0, got {spy.fast_calls}"
    assert spy.full_calls == 1, f"A8 Big must call score_full only once for Big itself, got {spy.full_calls}"

    # (d) Review fixes: all 3 secret hands unlocked (12 visible) keeps Pair/High Card in vis_orb + tag_double (+6)
    from balatro_ai.engine.cards import HandInfo

    st_12 = copy.deepcopy(st_a6_unk)
    st_12.hands = {
        "Flush Five": HandInfo(name="Flush Five", visible=True, level=1, chips=160, mult=16, l_chips=50, l_mult=3),
        "Flush House": HandInfo(name="Flush House", visible=True, level=1, chips=140, mult=14, l_chips=40, l_mult=4),
        "Five of a Kind": HandInfo(name="Five of a Kind", visible=True, level=1, chips=120, mult=12, l_chips=35, l_mult=3),
        **st_12.hands,
    }
    st_12.tags = ["tag_double"]
    captured_batches: List[List[GameState]] = []
    orig_full_batch = search_mod._eval_j_full_batch

    def _spy_full_batch(states: Any, *args: Any, **kwargs: Any) -> Any:
        captured_batches.append(list(states))
        return orig_full_batch(states, *args, **kwargs)

    search_mod._eval_j_full_batch = _spy_full_batch
    try:
        search_mod.solve_blind_select(st_12, ctx=ctx)
    finally:
        search_mod._eval_j_full_batch = orig_full_batch
    orb_batch = next((b for b in captured_batches if len(b) == 12), None)
    assert orb_batch is not None, f"Expected 12-hand uniform orbital batch with secret hands unlocked, got {[len(b) for b in captured_batches]}"
    assert any(s.hands["Pair"].level == 14 for s in orb_batch), "12-hand vis_orb with tag_double must include Pair (+6)"
    assert any(s.hands["High Card"].level == 7 for s in orb_batch), "12-hand vis_orb with tag_double must include High Card (+6)"

    # (e) _eval_win_shop ignores stale shop_jokers/vouchers/boosters on s_win AND early-returns on dev_win>0, j_win<=1e-7
    from balatro_ai.engine.cards import ShopItem

    s_win_clean = copy.deepcopy(st_a6)
    s_win_clean.blind_on_deck = "Big"
    s_win_clean.shop_jokers, s_win_clean.shop_vouchers, s_win_clean.shop_boosters = [], [], []
    s_win_stale = copy.deepcopy(s_win_clean)
    s_win_stale.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="j_joker", set="Joker", name="Joker", cost=2),
        ShopItem(index=2, sort_id=102, key="j_jolly", set="Joker", name="Jolly Joker", cost=3),
    ]
    s_win_stale.shop_vouchers = [ShopItem(index=1, sort_id=103, key="v_overstock_norm", set="Voucher", name="Overstock", cost=10)]
    s_win_stale.shop_boosters = [ShopItem(index=1, sort_id=104, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4)]
    assert search_mod._eval_win_shop(s_win_stale, 0.35, ctx, {}) == search_mod._eval_win_shop(s_win_clean, 0.35, ctx, {})
    assert len(s_win_stale.shop_jokers) == 2  # defensive copy does not mutate caller
    assert search_mod._eval_win_shop(s_win_clean, 0.0, zctx, {}) == 0.0  # early return, zero model calls

    # (f) HeadlessBalatroClient.next_round() clears stale shop areas and resets reroll_cost/free_rerolls on BLIND_SELECT
    from balatro_ai.sim.env import HeadlessBalatroClient

    c_nr = HeadlessBalatroClient(seed="NEXT_ROUND_CLEAN_1")
    c_nr.start_run(deck="b_yellow", stake=3, seed="NEXT_ROUND_CLEAN_1")
    c_nr._populate_shop(is_reroll=False)
    c_nr._reroll_cost = 9
    c_nr._free_rerolls = 1
    assert c_nr.get_state().shop_jokers
    st_nr = c_nr.next_round()
    assert st_nr.state_name == "BLIND_SELECT"
    assert st_nr.shop_jokers == [] and st_nr.shop_vouchers == [] and st_nr.shop_boosters == []
    assert st_nr.reroll_cost == 5 and st_nr.free_rerolls == 0


def test_task9_consumable_chain_wheel_no_hoard_and_pack_fool() -> None:
    """Task 9 regression: Fool/Priestess/Wheel value, zero spurious hoarding, Mega Pack Fool order, sell->booster, Banner/Burglar."""
    from balatro_ai.solver_v2.search import (
        V2SolverContext,
        _cons_eval_branches,
        _eval_j_full_batch,
        _expand_shop_items,
        decide_in_round_consumable,
        decide_shop_consumable,
        solve_pack,
        solve_shop,
    )
    from balatro_ai.solver_v2.semantics import joker_live_scalars
    from balatro_ai.solver_v2.transitions import apply_buy_and_use_consumable
    from balatro_ai.solver_v2.value_model import BootstrapValueV0, load_value_model

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12)

    # 1. c_fool with last_tarot_planet="c_hermit" at $25 is BOUGHT AND USED (both BootstrapValueV0 & d96_2stage if present)
    st_fool = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st_fool.round = 8
    st_fool.last_tarot_planet = "c_hermit"
    st_fool.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_duo", index=2, sort_id=2)]
    st_fool.shop_jokers = [ShopItem(index=1, sort_id=101, key="c_fool", set="Tarot", name="The Fool", cost=3)]
    st_fool.shop_boosters = []
    st_fool.reroll_cost = 99
    dec_fool = solve_shop(st_fool, ctx=ctx)
    assert dec_fool.action == "buy_and_use" and dec_fool.index == 1, f"Expected buy_and_use c_fool, got {dec_fool}"
    ckpt_p = _REPO_ROOT / "balatro_ai/solver_v2/checkpoints/v2_green_d96_2stage.pt"
    if ckpt_p.exists():
        m_nn, _ = load_value_model(str(ckpt_p), device="cpu")
        m_nn.eval()
        dec_fool_nn = solve_shop(st_fool, ctx=V2SolverContext(model=m_nn, n_sim_samples=12))
        assert dec_fool_nn.action == "buy_and_use" and dec_fool_nn.index == 1, f"NN expected buy_and_use c_fool, got {dec_fool_nn}"

    # 2. c_high_priestess with j_constellation is BOUGHT AND USED
    st_hp = base_state(deck="b_yellow", ante=3, money=38, stake=3, state_name="SHOP")
    st_hp.round = 8
    st_hp.hands["Pair"].level = 3
    st_hp.hands["Pair"].chips = 40
    st_hp.hands["Pair"].mult = 4
    st_hp.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_constellation", index=2, sort_id=2, ability={"x_mult": 1.2, "extra": 0.1}),
    ]
    st_hp.shop_jokers = [ShopItem(index=1, sort_id=102, key="c_high_priestess", set="Tarot", name="The High Priestess", cost=3)]
    st_hp.shop_boosters = []
    st_hp.reroll_cost = 5
    dec_hp = solve_shop(st_hp, ctx=ctx)
    assert dec_hp.action == "buy_and_use" and dec_hp.index == 1, f"Expected buy_and_use c_high_priestess, got {dec_hp}"
    if ckpt_p.exists():
        st_hp_nn = copy.deepcopy(st_hp)
        st_hp_nn.money = 25
        dec_hp_nn = solve_shop(st_hp_nn, ctx=V2SolverContext(model=m_nn, n_sim_samples=12))
        assert dec_hp_nn.action == "buy_and_use" and dec_hp_nn.index == 1, f"NN expected buy_and_use c_high_priestess, got {dec_hp_nn}"

    # 3. c_wheel_of_fortune at probabilities_normal=1.0 with 4 editionless jokers has strictly positive value over no-op
    st_wh = base_state(deck="b_yellow", ante=4, money=25, stake=3, state_name="SHOP")
    st_wh.round = 10
    st_wh.probabilities_normal = 1.0
    st_wh.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_supernova", index=2, sort_id=2),
        make_joker("j_abstract", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
    ]
    wh_item = ShopItem(index=1, sort_id=103, key="c_wheel_of_fortune", set="Tarot", name="The Wheel of Fortune", cost=0)
    nxt_wh = apply_buy_and_use_consumable(st_wh, wh_item)
    assert nxt_wh is not None
    wh_brs = _cons_eval_branches(st_wh, "c_wheel_of_fortune", nxt_wh, 0)
    assert len(wh_brs) == 4 and abs(sum(w for w, _ in wh_brs) - 1.0) < 1e-9
    jv_wh = _eval_j_full_batch([st_wh] + [s for _, s in wh_brs], ctx, 12)[0]
    exp_wh = sum(w * jv_wh[i + 1] for i, (w, _) in enumerate(wh_brs))
    assert exp_wh > jv_wh[0] + 1e-4, f"Free Wheel with 4 editionless jokers must strictly beat no-op: {exp_wh:.5f} vs {jv_wh[0]:.5f}"

    # 4. Zero spurious hoarding: solve_shop does NOT offer hold c_mercury without Observatory/Perkeo;
    #    decide_shop_consumable uses held c_mercury & sells unusable c_judgement at 5/5 jokers
    st_mh = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st_mh.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    merc_it = ShopItem(index=1, sort_id=104, key="c_mercury", set="Planet", name="Mercury", cost=3)
    exp_merc = _expand_shop_items(st_mh, [merc_it], [], emit_dec=True)
    assert [d.action for _, d in exp_merc if d is not None] == ["buy_and_use"]

    st_mh_obs = copy.deepcopy(st_mh)
    st_mh_obs.vouchers = ["v_observatory"]
    exp_obs = _expand_shop_items(st_mh_obs, [merc_it], [], emit_dec=True)
    assert {d.action for _, d in exp_obs if d is not None} == {"buy_and_use", "buy_joker"}

    st_held_m = copy.deepcopy(st_mh)
    st_held_m.consumables = [ConsumableCard(index=1, sort_id=61, key="c_mercury", set="Planet", name="Mercury", can_use=True)]
    act_hm = decide_shop_consumable(st_held_m, ctx=ctx)
    assert act_hm is not None and act_hm.action == "use"

    st_judg = base_state(deck="b_yellow", ante=4, money=19, stake=3, state_name="SHOP")
    st_judg.joker_slots = 5
    st_judg.jokers = [make_joker(k, index=i + 1, sort_id=i + 1) for i, k in enumerate(("j_jolly", "j_duo", "j_abstract", "j_supernova", "j_joker"))]
    st_judg.consumables = [ConsumableCard(index=1, sort_id=62, key="c_judgement", set="Tarot", name="Judgement", cost=3, sell_cost=1, can_use=False)]
    act_judg = decide_shop_consumable(st_judg, ctx=ctx)
    assert act_judg is not None and act_judg.action == "sell", f"Unusable c_judgement at 5/5 must sell, got {act_judg}"

    # 5. Hand-aware decide_in_round_consumable: fires c_justice for immediate lethal & cleans non-combat c_empress / c_magician
    st_leth = base_state(deck="b_yellow", ante=2, money=10, stake=3, state_name="SELECTING_HAND")
    st_leth.round = 6
    st_leth.hands_left = 1
    st_leth.discards_left = 0
    st_leth.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=220, mult=2.0, boss=True)
    st_leth.jokers = [make_joker("j_joker", index=1)]
    st_leth.hand = [
        make_card("King", "Spades", index=1, sort_id=st_leth.full_deck[0].sort_id),
        make_card("King", "Hearts", index=2, sort_id=st_leth.full_deck[1].sort_id),
        make_card("4", "Clubs", index=3, sort_id=st_leth.full_deck[2].sort_id),
        make_card("3", "Diamonds", index=4, sort_id=st_leth.full_deck[3].sort_id),
        make_card("2", "Clubs", index=5, sort_id=st_leth.full_deck[4].sort_id),
    ]
    st_leth.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
    act_just = decide_in_round_consumable(st_leth, ctx=ctx)
    assert act_just is not None and act_just.action == "use" and act_just.targets in ([1], [2])

    for tk, tname in (("c_empress", "The Empress"), ("c_magician", "The Magician")):
        st_nc = copy.deepcopy(st_leth)
        st_nc.hands_left = 4
        st_nc.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
        st_nc.consumables = [ConsumableCard(index=1, key=tk, set="Tarot", name=tname, min_highlighted=1, max_highlighted=2, can_use=True)]
        act_nc = decide_in_round_consumable(st_nc, ctx=ctx)
        assert act_nc is not None and act_nc.action == "use" and act_nc.targets, f"Expected in-round {tk} to fire, got {act_nc}"

    # 5b. c_chariot smart target picks a held card NOT in the best play; c_death quality guard waits on plain junk
    st_ch = copy.deepcopy(st_leth)
    st_ch.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=200, mult=2.0, boss=True)
    st_ch.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True)]
    act_ch = decide_in_round_consumable(st_ch, ctx=ctx)
    assert act_ch is not None and act_ch.action == "use" and act_ch.targets and act_ch.targets[0] in (3, 4, 5)

    st_dg = base_state(deck="b_yellow", ante=3, money=20, stake=3, state_name="SELECTING_HAND")
    st_dg.hands_left = 4
    st_dg.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    st_dg.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
    st_dg.hand = [make_card(r, s, index=k + 1, sort_id=st_dg.full_deck[k].sort_id) for k, (r, s) in enumerate((("2", "Clubs"), ("3", "Diamonds"), ("4", "Hearts"), ("5", "Spades"), ("6", "Clubs")))]
    st_dg.consumables = [ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", min_highlighted=2, max_highlighted=2, can_use=True)]
    assert decide_in_round_consumable(st_dg, ctx=ctx) is None, "c_death with free slot & plain junk cards must wait"
    st_dg_good = copy.deepcopy(st_dg)
    st_dg_good.hand[4].seal = "Blue"
    st_dg_good.full_deck[4].seal = "Blue"
    act_dg = decide_in_round_consumable(st_dg_good, ctx=ctx)
    assert act_dg is not None and act_dg.action == "use" and act_dg.targets and act_dg.targets[1] == 5

    # 6. Mega Arcana Pack [c_fool, c_hermit] picks c_hermit FIRST (even when c_fool starts can_select=False)
    for last_tp, fool_sel in (("c_empress", True), ("", False)):
        st_mega = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="ARCANA_PACK")
        st_mega.round = 8
        st_mega.pack_choices_left = 2
        st_mega.last_tarot_planet = last_tp
        st_mega.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
        st_mega.pack_cards = [
            {"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": fool_sel},
            {"index": 2, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
        ]
        pdec = solve_pack(st_mega, ctx=ctx)
        assert pdec.action == "pack_select" and pdec.index == 2, f"Mega Pack must pick c_hermit first (last={last_tp!r}), got {pdec}"

    # 7. solve_shop 2-step sell_joker -> buy_booster when $1-$3 short of an affordable pack (empty shelf!)
    st_sb = base_state(deck="b_yellow", ante=3, money=3, stake=3, state_name="SHOP")
    st_sb.round = 7
    st_sb.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1, sell_cost=2),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=2),
    ]
    st_sb.shop_jokers = []
    st_sb.shop_vouchers = []
    st_sb.shop_boosters = []
    st_sb.reroll_cost = 5
    assert solve_shop(st_sb, ctx=ctx).action == "next_round"
    st_sb_pk = copy.deepcopy(st_sb)
    st_sb_pk.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    dec_sb = solve_shop(st_sb_pk, ctx=ctx)
    assert dec_sb.action == "sell_joker" and dec_sb.index == 2, f"Expected sell_joker(j_joker) to unlock $4 Buffoon Pack, got {dec_sb}"

    # 8. semantics.joker_live_scalars: Banner+Burglar == 0 Chips & Mystic Summit+Burglar == +15 Mult
    st_bb = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="SHOP")
    st_bb.base_discards = 3
    st_bb.discards_left = 3
    j_ban = make_joker("j_banner", index=1, ability={"extra": 30})
    j_ms = make_joker("j_mystic_summit", index=2, ability={"extra": {"mult": 15, "d_remaining": 0}})
    j_burg = make_joker("j_burglar", index=3)
    st_bb.jokers = [j_ban, j_ms, j_burg]
    assert joker_live_scalars(j_ban, st_bb)[0] == 0.0
    assert joker_live_scalars(j_ms, st_bb)[1] == 15.0
    j_burg.debuff = True
    assert joker_live_scalars(j_ban, st_bb)[0] == 90.0
    assert joker_live_scalars(j_ms, st_bb)[1] == 5.0


def test_task9_review_fixes_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for all 6 critical/important + 3 minor review fixes on Task 9."""
    import numpy as np
    from balatro_ai.solver_v2 import search as search_mod
    from balatro_ai.solver_v2.fast_sim import best_hand_imm_score
    from balatro_ai.solver_v2.search import (
        V2SolverContext, _can_reroll_boss, _expand_shop_items,
        decide_in_round_consumable, decide_shop_consumable, solve_pack, solve_shop,
    )
    from balatro_ai.solver_v2.transitions import expand_consumable_eval_branches
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12)

    # 1. [CRITICAL] solve_shop must NOT double-count Step-2 shelf gain into sb_c booster/reroll anchor
    class _DoubleCountProbeModel(BootstrapValueV0):
        def _val(self, s: GameState) -> float:
            keys = {j.key for j in s.jokers}
            if "j_jolly" in keys:
                return 0.60  # stay anchor
            if "j_greedy_joker" in keys:
                return 0.58  # sell -> buy shelf (< 0.60)
            if keys:
                return 0.55  # sell -> buy booster (+0.10 over 0.45 = 0.55 < 0.60; bug would yield 0.58+0.10=0.68!)
            return 0.45  # raw sell sb_j1

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._val(s) for s, _ in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([self._val(s) for s in states], dtype=np.float32)

    st_dc = base_state(deck="b_yellow", ante=1, money=2, stake=3, state_name="SHOP")
    st_dc.round = 1
    st_dc.hands["Pair"].level = 15
    st_dc.hands["Pair"].chips = 220
    st_dc.hands["Pair"].mult = 16
    st_dc.jokers = [make_joker("j_jolly", index=1, sort_id=1, sell_cost=3)]
    st_dc.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_greedy_joker", set="Joker", name="Greedy Joker", cost=4, rarity=1)]
    st_dc.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    st_dc.reroll_cost = 5
    dec_dc = solve_shop(st_dc, ctx=V2SolverContext(model=_DoubleCountProbeModel(), n_sim_samples=8))
    assert dec_dc.action == "next_round", f"Double-counting shelf+booster falsely triggered sell: {dec_dc}"

    # 2a. [IMPORTANT] preview_hand_consumable must NEVER expand in solve_shop Step 2 (no 3-in-2 hold or phantom c_death->c_fool)
    st_p2 = base_state(deck="b_yellow", ante=3, money=20, stake=3, state_name="SHOP")
    st_p2.round = 7
    st_p2.consumable_slots = 2
    st_p2.last_tarot_planet = ""
    st_p2.consumables = [ConsumableCard(index=1, sort_id=50, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1)]
    st_p2.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="c_death", set="Tarot", name="Death", cost=3),
        ShopItem(index=2, sort_id=102, key="c_fool", set="Tarot", name="The Fool", cost=3),
        ShopItem(index=3, sort_id=103, key="c_chariot", set="Tarot", name="The Chariot", cost=3),
    ]
    st_p2.shop_boosters = []
    step2_seen: List[GameState] = []
    orig_shelf = search_mod._shelf_actions

    def _spy_shelf(st: GameState, allow_sells: bool, bought_keys: set[str], has_campfire: bool, emit_dec: bool = True) -> Any:
        if not emit_dec:
            step2_seen.append(st)
        return orig_shelf(st, allow_sells, bought_keys, has_campfire, emit_dec)

    monkeypatch.setattr(search_mod, "_shelf_actions", _spy_shelf)
    solve_shop(st_p2, ctx=ctx)
    monkeypatch.setattr(search_mod, "_shelf_actions", orig_shelf)
    assert all(s.last_tarot_planet != "c_death" for s in step2_seen), "preview_hand_consumable leaked phantom last_tarot_planet into Step 2"
    assert all(any(it.key == "c_death" for it in s.shop_jokers) for s in step2_seen), "preview_hand_consumable state expanded in Step 2 (phantom free slot)"

    # 2b. c_immolate on Ghost Deck stays on apply_hold_consumable (no phantom +$20 / _can_reroll_boss before blind)
    st_imm = base_state(deck="b_ghost", ante=4, money=5, stake=3, state_name="SHOP")
    st_imm.vouchers = ["v_directors_cut"]
    st_imm.boss_rerolled = False
    imm_it = ShopItem(index=1, sort_id=110, key="c_immolate", set="Spectral", name="Immolate", cost=4)
    exp_imm = _expand_shop_items(st_imm, [imm_it], [], emit_dec=True)
    assert len(exp_imm) == 1
    nxt_imm = exp_imm[0][0][0][1]
    assert nxt_imm.money == 1 and len(nxt_imm.consumables) == 1 and nxt_imm.consumables[0].key == "c_immolate"
    assert not _can_reroll_boss(nxt_imm), "Holding c_immolate at $5->$1 must not unlock pre-blind boss reroll"

    # 3. [IMPORTANT + MINOR #9] c_justice on The Psychic (both key & name-only) targets scoring 2, NOT high non-scoring kicker
    for b_key, b_name in (("bl_psychic", "The Psychic"), ("bl_psychic_alt", "The Psychic")):
        st_psy = base_state(deck="b_yellow", ante=2, money=10, stake=3, state_name="SELECTING_HAND")
        st_psy.round = 6
        st_psy.hands_left = 1
        st_psy.discards_left = 0
        st_psy.blind = BlindInfo(key=b_key, name=b_name, chips_needed=200, mult=2.0, boss=True)
        st_psy.jokers = [make_joker("j_jolly", index=1)]
        st_psy.hand = [
            make_card("2", "Spades", index=1, sort_id=st_psy.full_deck[0].sort_id),
            make_card("2", "Hearts", index=2, sort_id=st_psy.full_deck[1].sort_id),
            make_card("Ace", "Clubs", index=3, sort_id=st_psy.full_deck[2].sort_id),
            make_card("King", "Diamonds", index=4, sort_id=st_psy.full_deck[3].sort_id),
            make_card("Queen", "Clubs", index=5, sort_id=st_psy.full_deck[4].sort_id),
            make_card("9", "Spades", index=6, sort_id=st_psy.full_deck[5].sort_id),
        ]
        imm_sc, bp, bsp = best_hand_imm_score(st_psy)
        assert len(bp) == 5 and set(bsp) == {0, 1}, f"Expected 5-card Psychic play with scoring Pair of 2s, got bp={bp}, bsp={bsp}"
        st_psy.blind.chips_needed = int(imm_sc * 1.5)
        st_psy.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
        act_psy = decide_in_round_consumable(st_psy, ctx=ctx)
        assert act_psy is not None and act_psy.action == "use" and act_psy.targets in ([1], [2]), (
            f"c_justice on Psychic ({b_key!r}/{b_name!r}) must target a scoring 2, got {act_psy}"
        )

    # 4. [IMPORTANT] c_temperance + j_vagabond at $2 is NOT fired in decide_in_round_consumable
    st_vag_ir = base_state(deck="b_yellow", ante=3, money=2, stake=3, state_name="SELECTING_HAND")
    st_vag_ir.round = 7
    st_vag_ir.hands_left = 4
    st_vag_ir.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=800, mult=1.0, boss=False)
    st_vag_ir.jokers = [make_joker("j_vagabond", index=1, sort_id=1, sell_cost=4)]
    st_vag_ir.hand = [make_card(r, s, index=k + 1, sort_id=st_vag_ir.full_deck[k].sort_id) for k, (r, s) in enumerate((("King", "Spades"), ("King", "Hearts"), ("7", "Clubs"), ("5", "Diamonds"), ("3", "Clubs")))]
    st_vag_ir.consumables = [ConsumableCard(index=1, sort_id=10, key="c_temperance", set="Tarot", name="Temperance", can_use=True)]
    assert decide_in_round_consumable(st_vag_ir, ctx=ctx) is None, "Must hold modest c_temperance in-round with Vagabond at $2"

    # 5. [IMPORTANT] Unusable held c_fool (last_tarot_planet=None) is NOT sold in Magic Deck Shop 1 / free slot
    st_magic = base_state(deck="b_magic", ante=1, money=4, stake=3, state_name="SHOP")
    st_magic.round = 1
    st_magic.consumable_slots = 2
    st_magic.last_tarot_planet = None
    st_magic.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_fool", set="Tarot", name="The Fool", cost=3, sell_cost=1, can_use=False),
        ConsumableCard(index=2, sort_id=2, key="c_fool", set="Tarot", name="The Fool", cost=3, sell_cost=1, can_use=False),
    ]
    st_magic.shop_jokers = []
    st_magic.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3)]
    assert decide_shop_consumable(st_magic, ctx=ctx) is None, "Magic Deck 2x starting Fools with Arcana Pack in shop must NOT be sold"

    st_magic_tarot = copy.deepcopy(st_magic)
    st_magic_tarot.shop_boosters = []
    st_magic_tarot.shop_jokers = [ShopItem(index=1, sort_id=202, key="c_hermit", set="Tarot", name="The Hermit", cost=3)]
    assert decide_shop_consumable(st_magic_tarot, ctx=ctx) is None, "Magic Deck 2x Fools with Tarot in shop must NOT be sold"

    st_spare_fool = copy.deepcopy(st_magic)
    st_spare_fool.shop_boosters = []
    st_spare_fool.consumables = [st_magic.consumables[0]]
    assert decide_shop_consumable(st_spare_fool, ctx=ctx) is None, "Unusable c_fool with free consumable slot in Ante < 8 must NOT be sold"

    # 6. [IMPORTANT] Mega Arcana Pack [c_fool, c_temperance] with last=c_hermit at $25 picks c_fool FIRST; [c_fool, c_hermit] with last=None picks c_hermit FIRST
    st_mega_ft = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="ARCANA_PACK")
    st_mega_ft.round = 8
    st_mega_ft.pack_choices_left = 2
    st_mega_ft.last_tarot_planet = "c_hermit"
    st_mega_ft.jokers = [
        make_joker("j_jolly", index=1, sort_id=1, sell_cost=4),
        make_joker("j_duo", index=2, sort_id=2, sell_cost=8),
    ]
    st_mega_ft.pack_cards = [
        {"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": True},
        {"index": 2, "key": "c_temperance", "set": "Tarot", "name": "Temperance", "can_select": True},
    ]
    pdec_ft = solve_pack(st_mega_ft, ctx=ctx)
    assert pdec_ft.action == "pack_select" and pdec_ft.index == 1, f"Mega Pack [c_fool, c_temperance($12)] with last=c_hermit($20) must pick c_fool first, got {pdec_ft}"

    st_mega_fh = copy.deepcopy(st_mega_ft)
    st_mega_fh.last_tarot_planet = None
    st_mega_fh.pack_cards = [
        {"index": 1, "key": "c_fool", "set": "Tarot", "name": "The Fool", "can_select": False},
        {"index": 2, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
    ]
    pdec_fh = solve_pack(st_mega_fh, ctx=ctx)
    assert pdec_fh.action == "pack_select" and pdec_fh.index == 2, f"Mega Pack [c_fool, c_hermit] with last=None must pick c_hermit first, got {pdec_fh}"

    # 7. [MINOR #7] c_wheel_of_fortune prefers live editionless joker over debuffed joker
    st_wh = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="SHOP")
    j_deb = make_joker("j_joker", index=1, sort_id=1)
    j_deb.debuff = True
    j_live = make_joker("j_cavendish", index=2, sort_id=2)
    st_wh.jokers = [j_deb, j_live]
    wh_brs = expand_consumable_eval_branches(st_wh, "c_wheel_of_fortune", copy.deepcopy(st_wh))
    assert len(wh_brs) == 4 and all(s.jokers[1].edition is not None and s.jokers[0].edition is None for _, s in wh_brs[1:])

    # 8. [MINOR #8] c_chariot Blue Seal slot-freeing checks unplayed Blue Seal IN state.hand (not full_deck)
    st_bs = base_state(deck="b_yellow", ante=2, money=20, stake=3, state_name="SELECTING_HAND")
    st_bs.round = 5
    st_bs.hands_left = 4
    st_bs.consumable_slots = 1
    st_bs.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=150, mult=1.0, boss=False)
    st_bs.jokers = [make_joker("j_cavendish", index=1, sort_id=1), make_joker("j_perkeo", index=2, sort_id=2)]
    for k in range(10, 16):
        st_bs.full_deck[k].enhancement = "m_steel"
    st_bs.full_deck[-1].seal = "Blue"  # Blue Seal ONLY in undrawn deck, NOT in hand
    st_bs.hand = [
        make_card("King", "Spades", index=1, sort_id=st_bs.full_deck[0].sort_id),
        make_card("King", "Hearts", index=2, sort_id=st_bs.full_deck[1].sort_id),
        make_card("5", "Clubs", index=3, sort_id=st_bs.full_deck[2].sort_id),
        make_card("4", "Diamonds", index=4, sort_id=st_bs.full_deck[3].sort_id),
        make_card("3", "Clubs", index=5, sort_id=st_bs.full_deck[4].sort_id),
    ]
    st_bs.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_bs, ctx=ctx) is None, "Must NOT dump c_chariot when Blue Seal is only in undrawn deck"
    st_bs_inhand = copy.deepcopy(st_bs)
    st_bs_inhand.hand[4].seal = "Blue"
    st_bs_inhand.full_deck[4].seal = "Blue"
    act_bs = decide_in_round_consumable(st_bs_inhand, ctx=ctx)
    assert act_bs is not None and act_bs.action == "use" and act_bs.index == 1, f"Expected c_chariot to free slot for in-hand Blue Seal, got {act_bs}"


def test_ankh_hex_uniform_expectation_and_passive_restoration() -> None:
    """c_ankh and c_hex expand uniformly over eligible victims without double-decrementing passives."""
    from balatro_ai.solver_v2.search import V2SolverContext, solve_pack
    from balatro_ai.solver_v2.transitions import (
        apply_buy_and_use_consumable,
        apply_use_held_consumable,
        expand_consumable_eval_branches,
    )
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. c_ankh (held Negative Spectral) with 3 jokers: Juggler (+1 hand), Negative Joker (+1 slot), Credit Card (-$20)
    st_a = base_state(deck="b_green", ante=5, money=15, stake=3, state_name="SHOP")
    st_a.joker_slots = 6
    st_a.hand_size = 9
    st_a.bankrupt_at = -20
    st_a.consumable_slots = 3
    st_a.jokers = [
        make_joker("j_juggler", index=1, sort_id=1),
        make_joker("j_joker", index=2, sort_id=2, edition="negative"),
        make_joker("j_credit_card", index=3, sort_id=3),
    ]
    st_a.consumables = [
        ConsumableCard(index=1, sort_id=50, key="c_ankh", set="Spectral", name="Ankh", edition="negative", can_use=True),
    ]
    nxt_a = apply_use_held_consumable(st_a, 0)
    assert nxt_a is not None
    brs_a = expand_consumable_eval_branches(st_a, "c_ankh", nxt_a)
    assert len(brs_a) == 3
    assert sum(w for w, _ in brs_a) == pytest.approx(1.0)
    assert all(w == pytest.approx(1.0 / 3.0) for w, _ in brs_a)
    # base_state untouched & Negative consumable slot decrement preserved in every branch
    assert len(st_a.jokers) == 3 and st_a.joker_slots == 6 and st_a.hand_size == 9 and st_a.bankrupt_at == -20
    assert all(s.consumable_slots == 2 and not s.consumables for _, s in brs_a)

    s_jug, s_neg, s_cc = brs_a[0][1], brs_a[1][1], brs_a[2][1]
    assert [j.key for j in s_jug.jokers] == ["j_juggler", "j_juggler"]
    assert (s_jug.joker_slots, s_jug.hand_size, s_jug.bankrupt_at) == (5, 10, 0)
    assert [j.key for j in s_neg.jokers] == ["j_joker", "j_joker"]
    assert [j.edition for j in s_neg.jokers] == ["negative", None]
    assert (s_neg.joker_slots, s_neg.hand_size, s_neg.bankrupt_at) == (6, 8, 0)
    assert [j.key for j in s_cc.jokers] == ["j_credit_card", "j_credit_card"]
    assert (s_cc.joker_slots, s_cc.hand_size, s_cc.bankrupt_at) == (5, 8, -40)

    # 2. c_hex with 3 jokers: Eternal Chaos (no edition), Negative Joker (already has edition), Juggler (no edition)
    st_h = base_state(deck="b_green", ante=5, money=15, stake=4, state_name="SHOP")
    st_h.joker_slots = 6
    st_h.hand_size = 9
    st_h.free_rerolls = 1
    st_h.jokers = [
        make_joker("j_chaos", index=1, sort_id=1, eternal=True),
        make_joker("j_joker", index=2, sort_id=2, edition="negative"),
        make_joker("j_juggler", index=3, sort_id=3),
    ]
    hex_it = ShopItem(index=1, sort_id=60, key="c_hex", set="Spectral", name="Hex", cost=4)
    st_h.shop_jokers = [hex_it]
    nxt_h = apply_buy_and_use_consumable(st_h, hex_it)
    assert nxt_h is not None
    brs_h = expand_consumable_eval_branches(st_h, "c_hex", nxt_h)
    assert len(brs_h) == 2
    assert all(w == pytest.approx(0.5) for w, _ in brs_h)
    assert all(s.money == 11 and not s.shop_jokers for _, s in brs_h)
    assert st_h.jokers[0].edition is None and st_h.jokers[2].edition is None
    sh0, sh1 = brs_h[0][1], brs_h[1][1]
    assert [(j.key, j.edition) for j in sh0.jokers] == [("j_chaos", "polychrome")]
    assert (sh0.joker_slots, sh0.hand_size, sh0.free_rerolls) == (5, 8, 1)
    assert [(j.key, j.edition) for j in sh1.jokers] == [("j_chaos", None), ("j_juggler", "polychrome")]
    assert (sh1.joker_slots, sh1.hand_size, sh1.free_rerolls) == (5, 9, 1)

    # Single eligible c_hex candidate -> 1 deterministic branch
    st_h1 = copy.deepcopy(st_h)
    st_h1.jokers[0].edition = "foil"
    nxt_h1 = apply_buy_and_use_consumable(st_h1, hex_it)
    assert nxt_h1 is not None
    brs_h1 = expand_consumable_eval_branches(st_h1, "c_hex", nxt_h1)
    assert len(brs_h1) == 1 and brs_h1[0][0] == 1.0 and brs_h1[0][1] is nxt_h1

    # 2b. j_astronomer destroyed vs kept under c_hex and c_ankh reprices shop Planet & Celestial Pack COW-safely
    for sp_key, sp_name in (("c_hex", "Hex"), ("c_ankh", "Ankh")):
        st_ast = base_state(deck="b_green", ante=5, money=20, stake=3, state_name="SHOP")
        st_ast.jokers = [
            make_joker("j_astronomer", index=1, sort_id=1),
            make_joker("j_cavendish", index=2, sort_id=2),
        ]
        sp_it = ShopItem(index=1, sort_id=70, key=sp_key, set="Spectral", name=sp_name, cost=4)
        pl_it = ShopItem(index=2, sort_id=71, key="c_mercury", set="Planet", name="Mercury", cost=0)
        cel_b = ShopItem(index=1, sort_id=72, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=0, choose=1, extra=3)
        st_ast.shop_jokers = [sp_it, pl_it]
        st_ast.shop_boosters = [cel_b]
        nxt_ast = apply_buy_and_use_consumable(st_ast, sp_it)
        assert nxt_ast is not None
        # Deterministic 1-step kept Cavendish (higher xmult/rarity) -> destroyed Astronomer -> repriced to $3/$4
        assert nxt_ast.shop_jokers[0].cost == 3 and nxt_ast.shop_boosters[0].cost == 4
        assert st_ast.shop_jokers[1].cost == 0 and st_ast.shop_boosters[0].cost == 0
        brs_ast = expand_consumable_eval_branches(st_ast, sp_key, nxt_ast)
        assert len(brs_ast) == 2
        s_keep_a, s_drop_a = brs_ast[0][1], brs_ast[1][1]
        assert s_keep_a.has_joker("j_astronomer") and s_keep_a.shop_jokers[0].cost == 0 and s_keep_a.shop_boosters[0].cost == 0
        assert (not s_drop_a.has_joker("j_astronomer")) and s_drop_a.shop_jokers[0].cost == 3 and s_drop_a.shop_boosters[0].cost == 4
        # Neither base_state nor nxt_raw mutated by branch expansion
        assert st_ast.shop_jokers[1].cost == 0 and st_ast.shop_boosters[0].cost == 0
        assert nxt_ast.shop_jokers[0].cost == 3 and nxt_ast.shop_boosters[0].cost == 4

    # 3. V500_0336 regression: Ante 8 solve_pack with [strong_green, strong_stencil, weak_misprint] refuses c_ankh
    st_pk = base_state(deck="b_green", ante=8, money=20, stake=3, state_name="SPECTRAL_PACK")
    st_pk.round = 23
    st_pk.blind_on_deck = "Boss"
    st_pk.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 50000},
        "Big": {"state": "Defeated", "chips_needed": 75000},
        "Boss": {"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Select", "chips_needed": 100000},
    }
    st_pk.hands["Pair"].level = 10
    st_pk.hands["Pair"].chips = 145
    st_pk.hands["Pair"].mult = 11
    st_pk.hands["Pair"].played = 45
    st_pk.jokers = [
        make_joker("j_green_joker", index=1, sort_id=1, ability={"mult": 65.0}),
        make_joker("j_stencil", index=2, sort_id=2, ability={"x_mult": 3.0}),
        make_joker("j_misprint", index=3, sort_id=3),
    ]
    st_pk.pack_choices_left = 1
    st_pk.pack_cards = [{"index": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}]
    pdec = solve_pack(st_pk, ctx=V2SolverContext(model=BootstrapValueV0(), n_sim_samples=20))
    assert pdec.action == "pack_skip", f"Ante 8 solve_pack must refuse 67%-lethal c_ankh gamble, got {pdec}"


def test_sim_crimson_heart_non_repeat_debuff_parity() -> None:
    """sim/env.py bl_final_heart never debuffs the same joker two hands in a row when >=2 live jokers exist."""
    from balatro_ai.sim.env import HeadlessBalatroClient

    def _setup_heart(seed: str, jokers: List[Any], chips_needed: int = 10**9) -> HeadlessBalatroClient:
        env = HeadlessBalatroClient(seed=seed)
        env.start_run(deck="b_green", stake=8)
        env._ante = 8
        env._base_hands = 20
        env._blind_on_deck = "Boss"
        env._blind_choices["Boss"] = {
            "key": "bl_final_heart",
            "name": "Crimson Heart",
            "state": "Select",
            "chips_needed": chips_needed,
            "tag_key": None,
        }
        env._jokers = jokers
        env._reindex_areas()
        return env

    # 1. 3 live + 1 perished: consecutive hands never repeat the same live debuff; perished always stays debuffed
    env3 = _setup_heart("HEART_3LIVE", [
        make_joker("j_joker", index=1, sort_id=1001),
        make_joker("j_jolly", index=2, sort_id=1002),
        make_joker("j_greedy_joker", index=3, sort_id=1003),
        make_joker("j_lusty_joker", index=4, sort_id=1004, perishable=True, perish_tally=0, debuff=True),
    ])
    st = env3.select_blind()
    prev_live = [j.sort_id for j in st.jokers if j.debuff and not (j.perishable and j.perish_tally == 0)]
    assert len(prev_live) == 1
    assert st.jokers[3].debuff is True
    for _ in range(12):
        st = env3.play([1])
        cur_live = [j.sort_id for j in st.jokers if j.debuff and not (j.perishable and j.perish_tally == 0)]
        assert len(cur_live) == 1
        assert cur_live[0] != prev_live[0], f"Crimson Heart repeated debuff on sort_id={cur_live[0]}"
        assert st.jokers[3].debuff is True
        prev_live = cur_live

    # 2. Hand 1 uniform across all live jokers (no stale debuff)
    first_picks = set()
    for s_i in range(30):
        e = _setup_heart(f"HEART_INIT_{s_i}", [
            make_joker("j_joker", index=1, sort_id=1),
            make_joker("j_jolly", index=2, sort_id=2),
            make_joker("j_greedy_joker", index=3, sort_id=3),
        ])
        st0 = e.select_blind()
        debs = [j.sort_id for j in st0.jokers if j.debuff]
        assert len(debs) == 1
        first_picks.add(debs[0])
    assert first_picks == {1, 2, 3}

    # 3. 2 live jokers strictly alternate every hand
    env2 = _setup_heart("HEART_2LIVE", [
        make_joker("j_joker", index=1, sort_id=10),
        make_joker("j_jolly", index=2, sort_id=20),
    ])
    st2 = env2.select_blind()
    seq = [[j.sort_id for j in st2.jokers if j.debuff][0]]
    for _ in range(6):
        st2 = env2.play([1])
        seq.append([j.sort_id for j in st2.jokers if j.debuff][0])
    assert all(seq[k] != seq[k - 1] for k in range(1, len(seq)))

    # 4. 1 live + 1 perished: sole live joker is still debuffed every hand
    env1 = _setup_heart("HEART_1LIVE", [
        make_joker("j_joker", index=1, sort_id=100),
        make_joker("j_jolly", index=2, sort_id=200, perishable=True, perish_tally=0, debuff=True),
    ])
    st1 = env1.select_blind()
    assert [j.debuff for j in st1.jokers] == [True, True]
    for _ in range(3):
        st1 = env1.play([1])
        assert [j.debuff for j in st1.jokers] == [True, True]

    # 5. Winning Crimson Heart clears non-perished joker debuff and restores Credit Card _bankrupt_at (-$20)
    env_win = _setup_heart("HEART_WIN", [
        make_joker("j_credit_card", index=1, sort_id=1),
        make_joker("j_jolly", index=2, sort_id=2, perishable=True, perish_tally=0, debuff=True),
    ], chips_needed=1)
    env_win._sync_bankrupt_at()
    assert env_win._bankrupt_at == -20
    st_sel_win = env_win.select_blind()
    assert st_sel_win.jokers[0].debuff is True  # sole live joker -> Crimson Heart debuffed Credit Card
    st_won = env_win.play([1])
    assert st_won.won and st_won.jokers[0].debuff is False and st_won.jokers[1].debuff is True
    assert st_won.bankrupt_at == -20 and env_win._bankrupt_at == -20


def test_boss_reroll_active_prevents_j_fight_val_xfer_double_count_a7_and_a8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 9 Cal-RR-Dig Fix 2: rr_boss_active suppresses emerg double-count in A7 and uses clean-2x scoring in A8."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # --- 1. Ante 7 bl_plant + v_retcon + $28: j_fight_stay << j_stay ---
    st_a7 = base_state(deck="b_green", ante=7, money=28, stake=3, state_name="SHOP")
    st_a7.round = 20
    st_a7.blind_on_deck = "Boss"
    st_a7.vouchers = ["v_retcon"]
    st_a7.reroll_cost = 5
    st_a7.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 60000},
        "Big": {"state": "Defeated", "chips_needed": 90000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 120000},
    }
    st_a7.hands["Pair"].level = 9
    st_a7.hands["Pair"].chips = 130
    st_a7.hands["Pair"].mult = 10
    st_a7.hands["Pair"].played = 28
    st_a7.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_sock_and_buskin", index=3, sort_id=3),
        make_joker("j_smiley", index=4, sort_id=4),
    ]
    st_a7.shop_boosters = []

    class _FlatFastModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.52 + 0.0005 * min(50, int(s.money)) for s in states], dtype=np.float32)

        def score_full(self, states: Any) -> Any:
            return np.array([0.60 for _ in states], dtype=np.float32)

    fight_calls: List[int] = []
    orig_fight = search_mod._eval_j_fight_batch

    def _spy_fight(*args: Any, **kwargs: Any) -> Any:
        fight_calls.append(len(args[0]))
        return orig_fight(*args, **kwargs)

    # Mock refresh containing Luchador (which would hugely inflate J_fight vs bl_plant if emerg were mistakenly True)
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (1.0, [ShopItem(index=1, sort_id=0, key="j_luchador", set="Joker", name="Luchador", cost=5, rarity=2)]),
        ],
    )
    monkeypatch.setattr(search_mod, "_eval_j_fight_batch", _spy_fight)

    ctx_a7 = search_mod.V2SolverContext(model=_FlatFastModel(), n_sim_samples=10, reroll_draws=4)
    cands_a7 = search_mod._eval_boosters_and_reroll(
        st_a7, ctx_a7, dev_rounds=4, j_stay=0.5144, j_fight_stay=0.0148, dc_sig={}, allow_reroll=True, p_next_stay=0.02,
    )
    rr_a7 = next((c for c in cands_a7 if c.decision.action == "reroll"), None)
    assert rr_a7 is not None
    assert fight_calls == [], f"rr_boss_active in dev_rounds>0 must NOT invoke emerg _eval_j_fight_batch, got {fight_calls}"
    assert rr_a7.j_val <= 0.56, f"Ante 7 bl_plant+v_retcon reroll double-counted boss avoidance: j_val={rr_a7.j_val:.4f}"

    # Non-tautological k_rolls $14-reserve check on b_green (interest cap = 0):
    # With 50% hit (0.72) / 50% miss (s_rr=0.50, base=0.52), money in (18, 19) & rc=5:
    # - rr_boss_active=True reserves res=14 -> k_rolls<=1 (single-roll: v_bell = 0.5*0.72 + 0.5*0.50 = 0.61 -> j_r=0.6044)
    # - rr_boss_active=False uses res=4 -> k_rolls=2 (exact k-step DP with v_paid=[0.50,0.50]: v_bell = 0.5*0.72 + 0.5*0.61 = 0.665 -> j_r=0.6594)
    for m_low in (18, 19):
        class _HitMissFastModel(BootstrapValueV0):
            def score_fast(self, states: Any, _ml: int = m_low) -> Any:
                vals = []
                for s in states:
                    if any(j.key == "j_cavendish" for j in s.jokers):
                        vals.append(0.72)
                    elif int(s.money) < _ml:
                        vals.append(0.50)
                    else:
                        vals.append(0.52)
                return np.array(vals, dtype=np.float32)

        monkeypatch.setattr(
            search_mod,
            "sample_shop_refreshes",
            lambda st, n_draws=20: [
                (0.5, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
                (0.5, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]),
            ],
        )
        ctx_k = search_mod.V2SolverContext(model=_HitMissFastModel(), n_sim_samples=10, reroll_draws=4)
        st_a7_low = copy.deepcopy(st_a7)
        st_a7_low.money = m_low
        cands_rr_res = search_mod._eval_boosters_and_reroll(
            st_a7_low, ctx_k, dev_rounds=4, j_stay=0.5144, j_fight_stay=0.0148, dc_sig={}, allow_reroll=True, p_next_stay=0.02,
        )
        cands_no_res = search_mod._eval_boosters_and_reroll(
            st_a7_low, ctx_k, dev_rounds=4, j_stay=0.5144, j_fight_stay=0.5144, dc_sig={}, allow_reroll=True, p_next_stay=0.90,
        )
        rr_res = next((c for c in cands_rr_res if c.decision.action == "reroll"), None)
        rr_no_res = next((c for c in cands_no_res if c.decision.action == "reroll"), None)
        assert rr_res is not None and rr_no_res is not None
        assert rr_res.j_val == pytest.approx(0.6044, abs=1e-4), f"m={m_low}: expected single-roll 0.6044, got {rr_res.j_val:.4f}"
        assert rr_no_res.j_val == pytest.approx(0.6594, abs=1e-4), f"m={m_low}: expected k_rolls=2 Bellman 0.6594, got {rr_no_res.j_val:.4f}"
        assert rr_res.j_val < rr_no_res.j_val - 0.03

    # --- 2. Ante 8 bl_final_vessel + v_retcon + $28: clean-2x terminal scoring & no state mutation ---
    monkeypatch.setattr(search_mod, "_eval_j_fight_batch", orig_fight)
    st_a8 = base_state(deck="b_yellow", ante=8, money=28, stake=3, state_name="SHOP")
    st_a8.round = 23
    st_a8.blind_on_deck = "Boss"
    st_a8.vouchers = ["v_retcon"]
    st_a8.reroll_cost = 5
    st_a8.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=600000, mult=6.0, boss=True)
    st_a8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000},
    }
    # Strong vs 200k (2x clean A8 Boss, p~1.0) but fails 600k Violet Vessel without Cavendish
    st_a8.hands["Pair"].level = 17
    st_a8.hands["Pair"].chips = 250
    st_a8.hands["Pair"].mult = 18
    st_a8.hands["Pair"].played = 55
    st_a8.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_duo", index=2, sort_id=2),
        make_joker("j_duo", index=3, sort_id=3),
        make_joker("j_jolly", index=4, sort_id=4),
    ]
    st_a8.shop_boosters = [
        ShopItem(index=1, sort_id=201, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4),
    ]
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (1.0, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
        ],
    )
    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda st, b, n_draws=16: [
            (1.0, [
                {"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 0, "can_select": True},
                {"index": 2, "set": "Joker", "key": "j_joker", "name": "Joker", "rarity": 1, "cost": 0, "can_select": True},
            ]),
        ],
    )

    bc_boss_before = dict(st_a8.blind_choices["Boss"])
    blind_before = (st_a8.blind.key, st_a8.blind.chips_needed, st_a8.blind.disabled)

    ctx_a8 = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12, booster_draws=2, reroll_draws=2)
    cands_a8 = search_mod._eval_boosters_and_reroll(
        st_a8, ctx_a8, dev_rounds=0, j_stay=0.84, j_fight_stay=0.02, dc_sig={}, allow_reroll=True, p_next_stay=0.02,
    )
    # Input state must NEVER be mutated by clean-2x terminal scoring
    assert st_a8.blind_choices["Boss"] == bc_boss_before
    assert (st_a8.blind.key, st_a8.blind.chips_needed, st_a8.blind.disabled) == blind_before

    rr_a8 = next((c for c in cands_a8 if c.decision.action == "reroll"), None)
    bk_a8 = next((c for c in cands_a8 if c.decision.action == "buy_booster"), None)
    assert rr_a8 is not None and bk_a8 is not None
    # st_a8 (4 jokers) is vulnerable to worst alt Showdown Boss bl_final_heart (p~0.43), so anti-saturation clean_a8_rr
    # anchors on bl_final_heart instead of saturated disabled 200k Cerulean Bell and rewards Cavendish!
    assert rr_a8.j_val > 0.95, f"Ante 8 clean_a8_rr must reward Cavendish vs vulnerable worst alt Showdown (bl_final_heart), got {rr_a8.j_val:.4f}"
    assert bk_a8.j_val > 0.95, f"Ante 8 clean_a8_rr Mega booster must reward Cavendish vs bl_final_heart, got {bk_a8.j_val:.4f}"

    # When a board genuinely beats ALL 4 alt Showdowns cleanly (order-invariant Stuntman+flat mult, p>=0.99 on all 4)
    # while still failing 600k Violet Vessel (p<0.05), clean_a8_rr MUST NOT double-count 600k Violet Vessel delta!
    st_a8_safe = copy.deepcopy(st_a8)
    st_a8_safe.hands["Pair"].level = 20
    st_a8_safe.hands["Pair"].chips = 295
    st_a8_safe.hands["Pair"].mult = 21
    st_a8_safe.hands["Pair"].played = 55
    st_a8_safe.jokers = [
        make_joker("j_green_joker", index=1, sort_id=1, ability={"mult": 60.0}),
        make_joker("j_ride_the_bus", index=2, sort_id=2, ability={"mult": 60.0}),
        make_joker("j_supernova", index=3, sort_id=3),
        make_joker("j_stuntman", index=4, sort_id=4),
        make_joker("j_red_card", index=5, sort_id=5, ability={"mult": 60.0}),
    ]
    cands_safe = search_mod._eval_boosters_and_reroll(
        st_a8_safe, ctx_a8, dev_rounds=0, j_stay=0.84, j_fight_stay=0.02, dc_sig={}, allow_reroll=True, p_next_stay=0.02,
    )
    rr_safe = next((c for c in cands_safe if c.decision.action == "reroll"), None)
    bk_safe = next((c for c in cands_safe if c.decision.action == "buy_booster"), None)
    assert rr_safe is not None and bk_safe is not None
    assert rr_safe.j_val <= 0.87, f"Safe alt-Showdown board double-counted 600k Violet Vessel delta: j_val={rr_safe.j_val:.4f}"
    assert bk_safe.j_val <= 0.87, f"Safe alt-Showdown Mega booster double-counted 600k delta: j_val={bk_safe.j_val:.4f}"

    # --- 3. Ante 8 clean_a8_rr unified [0, 1] scale paths (a) lost_rr boss-killer, (b) lost_rr Hermit restore, (c) not lost_rr inner buy < $10 ---
    # (a) $15 + $8 Buffoon Pack -> s_paid=$7 (lost_rr=True), hits Cavendish beating 600k Violet Vessel directly -> j_val > j_stay
    st_a8_a = copy.deepcopy(st_a8)
    st_a8_a.money = 15
    st_a8_a.shop_boosters = [
        ShopItem(index=1, sort_id=202, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=8, choose=1, extra=2),
    ]
    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda st, b, n_draws=16: [
            (1.0, [{"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 0, "can_select": True}]),
        ],
    )
    cands_a = search_mod._eval_boosters_and_reroll(
        st_a8_a, ctx_a8, dev_rounds=0, j_stay=0.84, j_fight_stay=0.02, dc_sig={}, allow_reroll=False, p_next_stay=0.02,
    )
    bk_a = next((c for c in cands_a if c.decision.action == "buy_booster"), None)
    assert bk_a is not None and bk_a.j_val > 0.95, f"(a) lost_rr boss-killer Cavendish should exceed j_stay=0.84, got {bk_a}"

    # (b) $12 + $4 Arcana Pack -> s_paid=$8 (lost_rr=True), hits c_hermit restoring $16 >= $10 -> j_val near j_stay (not crushed to 0.02)
    st_a8_b = copy.deepcopy(st_a8)
    st_a8_b.money = 12
    st_a8_b.shop_boosters = [
        ShopItem(index=1, sort_id=203, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3),
    ]
    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda st, b, n_draws=16: [
            (1.0, [{"index": 1, "set": "Tarot", "key": "c_hermit", "name": "The Hermit", "cost": 0, "can_select": True}]),
        ],
    )
    cands_b = search_mod._eval_boosters_and_reroll(
        st_a8_b, ctx_a8, dev_rounds=0, j_stay=0.84, j_fight_stay=0.02, dc_sig={}, allow_reroll=False, p_next_stay=0.02,
    )
    bk_b = next((c for c in cands_b if c.decision.action == "buy_booster"), None)
    assert bk_b is not None and abs(bk_b.j_val - 0.84) <= 0.03, (
        f"(b) lost_rr c_hermit restoring $16 >= $10 must recover j_stay~0.84, got {bk_b}"
    )

    # (c) $16 -> s_rr=$11 (not lost_rr): inner $4 buy drops to $7 < $10
    #     - boss-killer Cavendish beats 600k directly (> scores[paid_idx]=0.84) -> j_val > 0.95
    #     - weak Joker loses to 600k (< scores[paid_idx]=0.84) -> max keeps s_rr, j_val <= 0.85
    st_a8_c = copy.deepcopy(st_a8)
    st_a8_c.money = 16
    st_a8_c.shop_boosters = []
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (1.0, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
        ],
    )
    cands_c_kill = search_mod._eval_boosters_and_reroll(
        st_a8_c, ctx_a8, dev_rounds=0, j_stay=0.84, j_fight_stay=0.02, dc_sig={}, allow_reroll=True, p_next_stay=0.02,
    )
    rr_c_kill = next((c for c in cands_c_kill if c.decision.action == "reroll"), None)
    assert rr_c_kill is not None and rr_c_kill.j_val > 0.95, (
        f"(c) not lost_rr inner boss-killer buy (<$10) should beat scores[paid_idx]=0.84, got {rr_c_kill}"
    )
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (1.0, [ShopItem(index=1, sort_id=0, key="j_joker", set="Joker", name="Joker", cost=4, rarity=1)]),
        ],
    )
    cands_c_weak = search_mod._eval_boosters_and_reroll(
        st_a8_c, ctx_a8, dev_rounds=0, j_stay=0.84, j_fight_stay=0.02, dc_sig={}, allow_reroll=True, p_next_stay=0.02,
    )
    rr_c_weak = next((c for c in cands_c_weak if c.decision.action == "reroll"), None)
    assert rr_c_weak is not None and rr_c_weak.j_val <= 0.85, (
        f"(c) not lost_rr inner weak buy (<$10) must not exceed scores[paid_idx]=0.84, got {rr_c_weak}"
    )


def test_hand_only_tarot_bellman_consistency_no_buy_then_sell() -> None:
    """Fix 1: if solve_shop buys a _HAND_ONLY_KEYS Tarot (c_empress / c_hanged_man), decide_shop_consumable must NOT immediately sell it for $1."""
    from balatro_ai.solver_v2.search import V2SolverContext, decide_shop_consumable, solve_shop
    from balatro_ai.solver_v2.transitions import apply_hold_consumable
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16)

    # (a) c_empress bought at $27 -> $24 (right below $25 interest bracket!) on tight A2 Boss must NOT be sold back for $1
    st_emp = base_state(deck="b_yellow", ante=2, money=27, stake=8, state_name="SHOP")
    st_emp.blind_on_deck = "Boss"
    st_emp.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 800},
        "Big": {"state": "Defeated", "chips_needed": 1200},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 1750},
    }
    st_emp.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    it_emp = ShopItem(index=1, sort_id=101, key="c_empress", set="Tarot", name="The Empress", cost=3)
    st_emp.shop_jokers = [it_emp]
    st_emp.shop_boosters = []
    st_emp.reroll_cost = 10

    dec_emp = solve_shop(st_emp, ctx=ctx)
    assert dec_emp.action == "buy_joker" and dec_emp.index == 1, f"Expected solve_shop to buy c_empress, got {dec_emp}"
    st_emp_held = apply_hold_consumable(st_emp, it_emp)
    assert st_emp_held is not None and st_emp_held.money == 24
    cdec_emp = decide_shop_consumable(st_emp_held, ctx=ctx)
    assert cdec_emp is None, f"Bellman violation: decide_shop_consumable sold newly bought c_empress: {cdec_emp}"

    # (b) c_hanged_man bought in SHOP must NOT be sold back for $1 on the next tick
    st_hm = base_state(deck="b_yellow", ante=3, money=40, stake=3, state_name="SHOP")
    st_hm.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_duo", index=2, sort_id=2)]
    it_hm = ShopItem(index=1, sort_id=102, key="c_hanged_man", set="Tarot", name="The Hanged Man", cost=3)
    st_hm.shop_jokers = [it_hm]
    st_hm.shop_boosters = []
    st_hm.reroll_cost = 10

    dec_hm = solve_shop(st_hm, ctx=ctx)
    assert dec_hm.action == "buy_joker" and dec_hm.index == 1, f"Expected solve_shop to buy c_hanged_man, got {dec_hm}"
    st_hm_held = apply_hold_consumable(st_hm, it_hm)
    assert st_hm_held is not None
    cdec_hm = decide_shop_consumable(st_hm_held, ctx=ctx)
    assert cdec_hm is None, f"Bellman violation: decide_shop_consumable sold newly bought c_hanged_man: {cdec_hm}"

    # (c) Over-full consumable tray (len(consumables) > consumable_slots) holding c_empress must NOT immediately sell it
    st_over = copy.deepcopy(st_emp_held)
    st_over.consumable_slots = 1
    st_over.consumables = [
        ConsumableCard(index=1, sort_id=101, key="c_empress", set="Tarot", name="The Empress", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=2),
        ConsumableCard(index=2, sort_id=102, key="c_chariot", set="Tarot", name="The Chariot", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1),
    ]
    cdec_over = decide_shop_consumable(st_over, ctx=ctx)
    assert cdec_over is None or not (cdec_over.action == "sell" and cdec_over.index == 1), (
        f"Over-full consumable tray must preview c_empress via apply_hand_tarot_preview without selling it: {cdec_over}"
    )


def test_same_shop_buy_then_swap_guard() -> None:
    """Fix 2B: jokers in _shop_bought_keys (non-rental, non-cola, no campfire) cannot be swapped away in the same shop."""
    from balatro_ai.solver_v2.search import _shelf_actions

    st = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st.joker_slots = 5
    st.jokers = [
        make_joker("j_runner", index=1, sort_id=1, sell_cost=2),
        make_joker("j_jolly", index=2, sort_id=2, sell_cost=2),
        make_joker("j_zany", index=3, sort_id=3, sell_cost=2),
        make_joker("j_mad", index=4, sort_id=4, sell_cost=2),
        make_joker("j_crazy", index=5, sort_id=5, sell_cost=2),
    ]
    st.shop_jokers = [ShopItem(index=1, sort_id=201, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st.raw = {"_shop_bought_keys": ["j_runner"]}
    bought = set(st.raw["_shop_bought_keys"])

    acts = _shelf_actions(st, allow_sells=True, bought_keys=bought, has_campfire=False, emit_dec=True)
    swap_victims = {st.jokers[dec.index - 1].key for _, dec, _, _ in acts if dec and dec.action == "sell_joker" and dec.buy_after_sell_key == "j_cavendish"}
    sell_victims = {st.jokers[dec.index - 1].key for _, dec, _, _ in acts if dec and dec.action == "sell_joker" and not dec.buy_after_sell_key}
    assert "j_runner" not in swap_victims, f"Bought j_runner must NOT be a swap victim: {swap_victims}"
    assert "j_runner" not in sell_victims, f"Bought j_runner must NOT be a standalone sell: {sell_victims}"
    assert swap_victims == {"j_jolly", "j_zany", "j_mad", "j_crazy"}

    # Rental exception, Diet Cola exception, and Campfire exception still allow swapping
    st_rent = copy.deepcopy(st)
    st_rent.jokers[0].rental = True
    acts_rent = _shelf_actions(st_rent, allow_sells=True, bought_keys=bought, has_campfire=False, emit_dec=True)
    assert any(dec and dec.buy_after_sell_key == "j_cavendish" and dec.index == 1 for _, dec, _, _ in acts_rent)

    st_cola = copy.deepcopy(st)
    st_cola.jokers[0] = make_joker("j_diet_cola", index=1, sort_id=1, sell_cost=3)
    acts_cola = _shelf_actions(st_cola, allow_sells=True, bought_keys={"j_diet_cola"}, has_campfire=False, emit_dec=True)
    assert any(dec and dec.buy_after_sell_key == "j_cavendish" and dec.index == 1 for _, dec, _, _ in acts_cola)

    acts_cf = _shelf_actions(st, allow_sells=True, bought_keys=bought, has_campfire=True, emit_dec=True)
    assert any(dec and dec.buy_after_sell_key == "j_cavendish" and dec.index == 1 for _, dec, _, _ in acts_cf)


def test_relative_rr_boss_active_nonlinear_kstep_dp_and_xmult_stratification(monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 3: relative rr_boss_active on low-J Gold Stake, true non-linear k-step DP when V_1 <= base_s, and xMult-stratified refresh sampling."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.semantics import joker_semantic_vec
    from balatro_ai.solver_v2.transitions import sample_shop_refreshes
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. Low-J Gold Stake (j_stay=0.015 < 0.02, j_fight_stay=0.005): relative threshold activates rr_boss_active (no emerg fight_calls)
    st_lowj = base_state(deck="b_green", ante=6, money=24, stake=8, state_name="SHOP")
    st_lowj.blind_on_deck = "Boss"
    st_lowj.vouchers = ["v_retcon"]
    st_lowj.reroll_cost = 5
    st_lowj.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 30000},
        "Big": {"state": "Defeated", "chips_needed": 45000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 60000},
    }
    st_lowj.jokers = [make_joker("j_photograph", index=1, sort_id=1)]
    st_lowj.shop_boosters = []

    fight_calls: List[int] = []
    monkeypatch.setattr(search_mod, "_eval_j_fight_batch", lambda states, *a, **kw: (fight_calls.append(len(states)) or ([0.01] * len(states), [])))

    class _LowJModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.015 for _ in states], dtype=np.float32)

    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_luchador", set="Joker", name="Luchador", cost=5, rarity=2)])],
    )
    ctx_l = search_mod.V2SolverContext(model=_LowJModel(), n_sim_samples=8, reroll_draws=4)
    cands_l = search_mod._eval_boosters_and_reroll(st_lowj, ctx_l, dev_rounds=7, j_stay=0.015, j_fight_stay=0.005, dc_sig={}, allow_reroll=True, p_next_stay=0.02)
    assert fight_calls == [], f"Low-J Gold Stake rr_boss_active failed to suppress emerg: {fight_calls}"
    assert any(c.decision.action == "reroll" for c in cands_l)

    # 2. Non-linear k-step cash trajectory DP discovers multi-roll EV even when V_1 <= base_s!
    # base_s($20)=0.60, s_paid_1($15)=0.50, s_paid_2($9)=0.50; 50% hit Cavendish (0.66), 50% miss (0.50)
    # Single-roll V_1 = 0.5*0.66 + 0.5*0.50 = 0.58 <= base_s(0.60) (old linear formula was a NO-OP -> 0.58).
    # True 2-step DP: v_2 = 0.58, v_1 = 0.5*0.66 + 0.5*0.58 = 0.62 > base_s(0.60)!
    class _CliffModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            out = []
            for s in states:
                if any(j.key == "j_cavendish" for j in s.jokers):
                    out.append(0.66)
                elif int(s.money) >= 20:
                    out.append(0.60)
                else:
                    out.append(0.50)
            return np.array(out, dtype=np.float32)

    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (0.5, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
            (0.5, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]),
        ],
    )
    st_nl = base_state(deck="b_green", ante=4, money=20, stake=3, state_name="SHOP")
    st_nl.reroll_cost = 5
    st_nl.shop_boosters = []
    ctx_nl = search_mod.V2SolverContext(model=_CliffModel(), n_sim_samples=8, reroll_draws=4)
    cands_nl = search_mod._eval_boosters_and_reroll(st_nl, ctx_nl, dev_rounds=10, j_stay=0.60, j_fight_stay=0.60, dc_sig={}, allow_reroll=True, p_next_stay=0.95)
    rr_nl = next((c for c in cands_nl if c.decision.action == "reroll"), None)
    assert rr_nl is not None and rr_nl.j_val == pytest.approx(0.62, abs=1e-4), f"Expected 2-step DP 0.62 > 0.60, got {rr_nl}"

    # 3. Non-emerg k_rolls respects effective_interest_cap ($25 on Yellow Deck -> at $29 rc=5, only 0 rolls above cap, so single-roll 0.58)
    st_cap = base_state(deck="b_yellow", ante=4, money=29, stake=3, state_name="SHOP")
    st_cap.reroll_cost = 5
    st_cap.shop_boosters = []

    class _CapModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.66 if any(j.key == "j_cavendish" for j in s.jokers) else (0.60 if int(s.money) >= 29 else 0.50) for s in states], dtype=np.float32)

    cands_cap = search_mod._eval_boosters_and_reroll(st_cap, search_mod.V2SolverContext(model=_CapModel(), n_sim_samples=8, reroll_draws=4), dev_rounds=10, j_stay=0.60, j_fight_stay=0.60, dc_sig={}, allow_reroll=True, p_next_stay=0.95)
    rr_cap = next((c for c in cands_cap if c.decision.action == "reroll"), None)
    assert rr_cap is not None and rr_cap.j_val == pytest.approx(0.58, abs=1e-4), f"Yellow Deck interest cap $25 must restrict k_rolls<=1 at $29: got {rr_cap}"

    # 4. xMult-stratified refresh sampling guarantees xMult jokers in 16 draws + FAST_SIM uses r_draws=16
    seen_nd: List[int] = []
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda st, n_draws=20: (seen_nd.append(n_draws) or sample_shop_refreshes(st, n_draws=n_draws)))
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    search_mod._eval_boosters_and_reroll(st_nl, search_mod.V2SolverContext(model=_CliffModel(), n_sim_samples=8, reroll_draws=20), dev_rounds=10, j_stay=0.60, j_fight_stay=0.60, dc_sig={}, allow_reroll=True, p_next_stay=0.95)
    assert seen_nd == [16], f"Expected FAST_SIM r_draws floor=16, got {seen_nd}"

    for rd in range(1, 13):
        st_str = base_state(deck="b_yellow", ante=5, money=25, stake=8, state_name="SHOP")
        st_str.round = rd
        j_items = [it for _, items in sample_shop_refreshes(st_str, n_draws=16) for it in items if it.set == "Joker"]
        r2 = [it.key for it in j_items if it.rarity == 2]
        r2_xm = sum(1 for k in r2 if joker_semantic_vec(k)[2] > 0.5)
        assert len(j_items) >= 16 and len(r2) >= 4 and 1 <= r2_xm <= 2, f"rd={rd} r2 xMult stratification out of bounds: {r2_xm}/{len(r2)}"


def test_synth_hand_deck_tail_joker_spawn_and_uniform_invisible() -> None:
    """Item 4: sorted _synth_temp_hand sees deck-tail specials; c_judgement/c_wraith/c_soul stratified branches; uniform j_invisible sell branches."""
    from balatro_ai.sim.catalog import JOKERS, JOKERS_BY_RARITY, LEGENDARY_JOKERS
    from balatro_ai.solver_v2.semantics import joker_semantic_vec
    from balatro_ai.solver_v2.transitions import (
        _synth_temp_hand, apply_buy_and_use_consumable, apply_sell_joker,
        expand_consumable_eval_branches, expand_sell_joker_branches,
    )

    # 1. Deck-tail special cards (Blue Seal Steel Kings appended after 52 base cards) MUST appear in _synth_temp_hand
    st_tail = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    for k in range(6):
        st_tail.full_deck.append(make_card("King", "Spades", enhancement="m_steel", seal="Blue", sort_id=950000 + k))
    th = _synth_temp_hand(st_tail)
    assert th is not None and len(th) == 8
    assert any(c.is_steel and c.seal == "Blue" and c.rank_id == 13 for c in th), "Sorted _synth_temp_hand missed deck-tail Steel Blue-Seal Kings"

    # 2. c_judgement (6 stickerless branches, 70/25/5 rarities + xMult stratified), c_wraith (4 Rares, $0), c_soul (all 5 Legendaries)
    st_sp = base_state(deck="b_yellow", ante=4, money=18, stake=8, state_name="SHOP")
    st_sp.jokers = [make_joker("j_jolly", index=1, sort_id=1)]

    it_jud = ShopItem(index=1, sort_id=10, key="c_judgement", set="Tarot", name="Judgement", cost=3)
    s_jud = apply_buy_and_use_consumable(st_sp, it_jud)
    assert s_jud is not None
    br_jud = expand_consumable_eval_branches(st_sp, "c_judgement", s_jud)
    assert len(br_jud) == 11 and sum(w for w, _ in br_jud) == pytest.approx(1.0, abs=1e-6)
    rar_w = {1: 0.0, 2: 0.0, 3: 0.0}
    for w, bs in br_jud:
        nj = bs.jokers[-1]
        assert not nj.eternal and not nj.perishable and not nj.rental
        rar_w[int(JOKERS[nj.key]["rarity"])] += w
    assert rar_w[1] == pytest.approx(0.70, abs=1e-5) and rar_w[2] == pytest.approx(0.25, abs=1e-5) and rar_w[3] == pytest.approx(0.05, abs=1e-5)
    assert any(joker_semantic_vec(bs.jokers[-1].key)[2] > 0.5 for _, bs in br_jud)

    it_wr = ShopItem(index=1, sort_id=11, key="c_wraith", set="Spectral", name="Wraith", cost=4)
    s_wr = apply_buy_and_use_consumable(st_sp, it_wr)
    assert s_wr is not None
    br_wr = expand_consumable_eval_branches(st_sp, "c_wraith", s_wr)
    assert len(br_wr) == len(JOKERS_BY_RARITY[3]) and sum(w for w, _ in br_wr) == pytest.approx(1.0, abs=1e-6)
    assert all(bs.money == 0 and int(JOKERS[bs.jokers[-1].key]["rarity"]) == 3 and w == pytest.approx(1.0 / len(br_wr), abs=1e-6) for w, bs in br_wr)

    it_sl = ShopItem(index=1, sort_id=12, key="c_soul", set="Spectral", name="The Soul", cost=4)
    s_sl = apply_buy_and_use_consumable(st_sp, it_sl)
    assert s_sl is not None
    br_sl = expand_consumable_eval_branches(st_sp, "c_soul", s_sl)
    assert len(br_sl) == len(LEGENDARY_JOKERS) and sum(w for w, _ in br_sl) == pytest.approx(1.0, abs=1e-6)
    assert {bs.jokers[-1].key for _, bs in br_sl} == set(LEGENDARY_JOKERS)

    # 3. Uniform j_invisible sell branches (while apply_sell_joker remains backward-compatible)
    st_inv = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SHOP")
    st_inv.jokers = [
        make_joker("j_invisible", index=1, sort_id=1, ability={"invis_rounds": 2, "extra": 2}),
        make_joker("j_cavendish", index=2, sort_id=2, edition="negative"),
        make_joker("j_joker", index=3, sort_id=3),
    ]
    st_inv.joker_slots = 6
    s_det = apply_sell_joker(st_inv, 0)
    assert s_det is not None and s_det.jokers[-1].key == "j_cavendish" and s_det.jokers[-1].edition is None
    br_inv = expand_sell_joker_branches(st_inv, 0)
    assert len(br_inv) == 2 and all(w == pytest.approx(0.5, abs=1e-6) for w, _ in br_inv)
    assert {bs.jokers[-1].key for _, bs in br_inv} == {"j_cavendish", "j_joker"}


def test_played_vs_held_tarot_targeting_and_shop_cons_churn_guard() -> None:
    """Item 5: played vs held enhancement targeting + c_trance Steel/Gold priority + _shop_bought_cons churn guard."""
    from balatro_ai.solver_v2.search import V2SolverContext, decide_shop_consumable, solve_shop
    from balatro_ai.solver_v2.transitions import apply_hold_consumable, pick_best_consumable_targets
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. Played enhancements avoid Blue/Purple seals and reward Red Seal & rank multiplicity
    st_pl = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SELECTING_HAND")
    st_pl.hands["Pair"].level = 5
    pool_pl = [
        make_card("Ace", "Spades", seal="Blue", index=1, sort_id=1),
        make_card("King", "Hearts", seal="Purple", index=2, sort_id=2),
        make_card("10", "Clubs", seal="Red", index=3, sort_id=3),
        make_card("7", "Diamonds", index=4, sort_id=4),
    ]
    assert pick_best_consumable_targets(st_pl, "c_justice", pool_pl) == [3]
    emp_t = pick_best_consumable_targets(st_pl, "c_empress", pool_pl)
    assert 3 in emp_t and 1 not in emp_t and 2 not in emp_t

    # 2. Held enhancements reward Blue Seal & Baron Kings, avoid Purple Seal & Blackboard Red & Photograph faces
    st_hd = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_hd.jokers = [make_joker("j_baron", index=1), make_joker("j_blackboard", index=2), make_joker("j_photograph", index=3)]
    pool_hd = [
        make_card("Jack", "Hearts", seal="Purple", index=1, sort_id=1),
        make_card("King", "Spades", seal="Blue", index=2, sort_id=2),
        make_card("Queen", "Hearts", index=3, sort_id=3),
        make_card("9", "Clubs", index=4, sort_id=4),
    ]
    assert pick_best_consumable_targets(st_hd, "c_chariot", pool_hd) == [2]
    assert pick_best_consumable_targets(st_hd, "c_devil", pool_hd) == [2]

    # 3. c_trance (Blue Seal) rewards Steel/Gold held cards and penalizes Glass
    pool_tr = [
        make_card("Ace", "Spades", enhancement="m_glass", index=1, sort_id=1),
        make_card("8", "Clubs", enhancement="m_steel", index=2, sort_id=2),
        make_card("9", "Diamonds", enhancement="m_gold", index=3, sort_id=3),
    ]
    assert pick_best_consumable_targets(st_pl, "c_trance", pool_tr) == [2]

    # 4. _shop_bought_cons blocks selling a newly bought hand-only Tarot in the same shop, clears on new shop, bypassed by Campfire
    class _CashHungryModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            import numpy as np
            return np.array([min(0.95, 0.20 + 0.02 * int(s.money)) for s, _ in states], dtype=np.float32)

    st_sh = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SHOP")
    st_sh.round = 7
    it_t = ShopItem(index=1, sort_id=101, key="c_tower", set="Tarot", name="The Tower", cost=3)
    st_held = apply_hold_consumable(st_sh, it_t)
    assert st_held is not None
    from balatro_ai.solver_v2.search import _sync_shop_cons
    ctx = V2SolverContext(model=_CashHungryModel(), n_sim_samples=6)
    _sync_shop_cons(st_held, ctx)
    ctx._shop_bought_cons = {"c_tower": 1}
    assert decide_shop_consumable(st_held, ctx=ctx) is None, "_shop_bought_cons must block same-shop sell of c_tower"

    # Campfire bypasses _shop_bought_cons
    st_cf = copy.deepcopy(st_held)
    st_cf.jokers = [make_joker("j_campfire", index=1, sort_id=1)]
    dec_cf = decide_shop_consumable(st_cf, ctx=ctx)
    assert dec_cf is not None and dec_cf.action == "sell"

    # Advancing to next shop clears _shop_bought_cons
    st_next = copy.deepcopy(st_held)
    st_next.round = 8
    dec_next = decide_shop_consumable(st_next, ctx=ctx)
    assert dec_next is not None and dec_next.action == "sell" and ctx._shop_bought_cons == {}


def test_gold_stake_shop_and_pack_blindspots() -> None:
    """Item 6: $1 Rental j_chaos buy->free reroll->sell, _can_hold_targetless v_observatory/c_fool, consumable sell unlock, pack swaps & Red Card skip."""
    from balatro_ai.solver_v2.search import (
        V2SolverContext, _can_hold_targetless, decide_shop_consumable, solve_pack, solve_shop,
    )
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12, reroll_draws=12)

    # 1. $1 Rental j_chaos: Tick 1 buys $1 Rental j_chaos -> Tick 2 takes free reroll (does NOT sell prematurely) -> Tick 3 sells Rental j_chaos
    st_ch1 = base_state(deck="b_yellow", ante=3, money=30, stake=8, state_name="SHOP")
    st_ch1.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_ch1.shop_jokers = [ShopItem(index=1, sort_id=50, key="j_chaos", set="Joker", name="Chaos the Clown", cost=1, rarity=1, rental=True)]
    st_ch1.shop_boosters = []
    st_ch1.reroll_cost = 5
    d1 = solve_shop(st_ch1, ctx=ctx)
    assert d1.action == "buy_joker" and d1.index == 1, f"Expected buy $1 Rental j_chaos, got {d1}"

    st_ch2 = copy.deepcopy(st_ch1)
    st_ch2.money = 29
    st_ch2.free_rerolls = 1
    st_ch2.jokers.append(make_joker("j_chaos", index=2, sort_id=50, rental=True, sell_cost=1))
    st_ch2.shop_jokers = []
    d2 = solve_shop(st_ch2, ctx=ctx)
    assert d2.action == "reroll", f"Expected free reroll before selling Rental j_chaos, got {d2}"

    st_ch3 = copy.deepcopy(st_ch2)
    st_ch3.free_rerolls = 0
    d3 = solve_shop(st_ch3, ctx=ctx)
    assert d3.action == "sell_joker" and d3.index == 2, f"Expected sell Rental j_chaos after free reroll, got {d3}"

    # 2. _can_hold_targetless: v_observatory ONLY holds primary_hand Planet; c_fool allowed when last is empty/weak and Tarot/Planet in shop
    st_obs = base_state(deck="b_yellow", ante=4, money=25, stake=8, state_name="SHOP")
    st_obs.vouchers = ["v_observatory"]
    st_obs.hands["Pair"].level = 6
    st_obs.hands["Pair"].played = 20
    assert _can_hold_targetless(st_obs, "c_mercury", "Planet") is True
    assert _can_hold_targetless(st_obs, "c_saturn", "Planet") is False

    st_fl = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st_fl.last_tarot_planet = ""
    st_fl.shop_jokers = [ShopItem(index=1, sort_id=1, key="c_mercury", set="Planet", name="Mercury", cost=3)]
    assert _can_hold_targetless(st_fl, "c_fool", "Tarot") is True
    st_fl.last_tarot_planet = "c_hermit"
    assert _can_hold_targetless(st_fl, "c_fool", "Tarot") is False

    # 3. decide_shop_consumable sells weak held consumable to unlock $1-short strong shop joker
    st_un = base_state(deck="b_yellow", ante=4, money=3, stake=8, state_name="SHOP")
    st_un.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_un.consumables = [ConsumableCard(index=1, sort_id=10, key="c_lovers", set="Tarot", name="The Lovers", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1)]
    st_un.shop_jokers = [ShopItem(index=1, sort_id=20, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    u_dec = decide_shop_consumable(st_un, ctx=ctx)
    assert u_dec is not None and u_dec.action == "sell" and u_dec.index == 1, f"Expected consumable sell to unlock $4 Cavendish, got {u_dec}"

    # 4. solve_pack: joker-sell swap at 5/5 slots for c_soul; joker-sell swap for c_ankh at 2 jokers; Red Card Mega skip on 2nd pick
    st_pk = base_state(deck="b_yellow", ante=4, money=15, stake=8, state_name="SPECTRAL_PACK")
    st_pk.joker_slots = 5
    st_pk.pack_choices_left = 1
    st_pk.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=1),
        make_joker("j_cavendish", index=2, sort_id=2, sell_cost=2),
        make_joker("j_duo", index=3, sort_id=3, sell_cost=4),
        make_joker("j_hanging_chad", index=4, sort_id=4, sell_cost=2),
        make_joker("j_photograph", index=5, sort_id=5, sell_cost=2),
    ]
    st_pk.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_soul", "set": "Spectral", "name": "The Soul", "can_select": False}]
    pk_dec = solve_pack(st_pk, ctx=ctx)
    assert pk_dec.action == "sell_joker" and pk_dec.index == 1, f"Expected pack sell_joker for c_soul at 5/5, got {pk_dec}"

    st_ak = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SPECTRAL_PACK")
    st_ak.pack_choices_left = 1
    st_ak.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=1),
        make_joker("j_cavendish", index=2, sort_id=2, sell_cost=2, edition="polychrome"),
    ]
    st_ak.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}]
    ak_dec = solve_pack(st_ak, ctx=ctx)
    assert ak_dec.action == "sell_joker" and ak_dec.index == 1, f"Expected pack sell weak j_joker before c_ankh, got {ak_dec}"

    # Mega Pack 2nd-choice Red Card skip: choose 1 strong card (c_hermit) then skip remaining junk (c_tower) for +3 Mult
    st_rc = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="TAROT_PACK")
    st_rc.pack_choices_left = 2
    st_rc.jokers = [make_joker("j_red_card", index=1, sort_id=1, ability={"mult": 6.0, "extra": 3.0})]
    st_rc.pack_cards = [
        {"index": 1, "sort_id": 1, "key": "c_hermit", "set": "Tarot", "name": "The Hermit", "can_select": True},
        {"index": 2, "sort_id": 2, "key": "c_tower", "set": "Tarot", "name": "The Tower", "can_select": True},
    ]
    rc_dec = solve_pack(st_rc, ctx=ctx)
    assert rc_dec.action == "pack_select" and rc_dec.index == 1


def test_in_round_consumable_ox_bell_chariot_and_lethal_targeting() -> None:
    """Item 7: The Ox cash-pop guard (+j_bull lethal override), Cerulean Bell forced_selection legality, c_justice/c_chariot/Blackboard/Strength targeting."""
    from balatro_ai.solver_v2.search import V2SolverContext, decide_in_round_consumable
    from balatro_ai.solver_v2.transitions import pick_in_round_targets
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = V2SolverContext(model=BootstrapValueV0(), n_sim_samples=10)

    # 1. The Ox guard: holds c_hermit when non-lethal, pops c_hermit when j_bull makes it immediately lethal
    st_ox = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_ox.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=1000, mult=2.0, boss=True, disabled=False)
    st_ox.hands_left = 4
    st_ox.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("9", "Clubs", index=3, sort_id=3),
        make_card("5", "Diamonds", index=4, sort_id=4),
        make_card("2", "Spades", index=5, sort_id=5),
    ]
    st_ox.jokers = [make_joker("j_cavendish", index=1, sort_id=1), make_joker("j_jolly", index=2, sort_id=2)]
    st_ox.consumables = [ConsumableCard(index=1, sort_id=10, key="c_hermit", set="Tarot", name="The Hermit", can_use=True)]
    assert decide_in_round_consumable(st_ox, ctx=ctx) is None, "Must NOT pop c_hermit on active The Ox when non-lethal"

    st_ox_bull = copy.deepcopy(st_ox)
    st_ox_bull.jokers = [make_joker("j_bull", index=1, sort_id=1)]
    st_ox_bull.hands_left = 1
    st_ox_bull.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=200, mult=2.0, boss=True, disabled=False)
    # Pair of Aces = (10+22 + 2*20)*2 = 144 < 200; after Hermit ($40): (32 + 80)*2 = 224 >= 200 (immediate lethal!)
    ox_dec = decide_in_round_consumable(st_ox_bull, ctx=ctx)
    assert ox_dec is not None and ox_dec.action == "use" and ox_dec.index == 1, f"Expected lethal j_bull Hermit pop on The Ox, got {ox_dec}"

    # 2. Cerulean Bell forced_selection legality: forced card MUST be included in returned targets
    st_bell = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_bell.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=50000, mult=2.0, boss=True, disabled=False)
    c_forced = make_card("4", "Diamonds", index=3, sort_id=3)
    c_forced.forced_selection = True
    st_bell.hand = [
        make_card("King", "Spades", seal="Red", index=1, sort_id=1),
        make_card("King", "Hearts", index=2, sort_id=2),
        c_forced,
        make_card("9", "Clubs", index=4, sort_id=4),
    ]
    for key in ("c_justice", "c_empress", "c_death"):
        t_list = pick_in_round_targets(st_bell, key, [0, 1], [0, 1], 100.0, 50000.0)
        assert t_list and all(3 in ts for ts in t_list), f"Cerulean Bell {key} violated forced_selection: {t_list}"

    # 3. c_justice never overwrites existing m_steel when another scoring card exists, and prefers Hanging Chad slot-0 / Red Seal
    st_ju = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_ju.jokers = [make_joker("j_hanging_chad", index=1)]
    st_ju.hand = [
        make_card("Ace", "Spades", enhancement="m_steel", seal="Red", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),
    ]
    ju_t = pick_in_round_targets(st_ju, "c_justice", [0, 1], [0, 1], 500.0, 2000.0)
    assert ju_t == [[2]], f"c_justice must not overwrite m_steel when another scoring card exists: {ju_t}"

    # 4. c_chariot is NOT hoarded forever without Perkeo (uses on held Baron King), and avoids Red cards with Blackboard
    st_ch = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_ch.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=2000, mult=1.0, boss=False)
    st_ch.jokers = [make_joker("j_baron", index=1), make_joker("j_jolly", index=2)]
    st_ch.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("King", "Spades", seal="Blue", index=3, sort_id=3),
        make_card("5", "Diamonds", index=4, sort_id=4),
    ]
    st_ch.consumables = [ConsumableCard(index=1, sort_id=10, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True)]
    ch_dec = decide_in_round_consumable(st_ch, ctx=ctx)
    assert ch_dec is not None and ch_dec.action == "use" and ch_dec.targets == [3], f"Expected c_chariot on held Blue-Seal King, got {ch_dec}"

    # 5. Blackboard Red purge via c_hanged_man / c_world & Straight completion via c_strength
    st_bb = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_bb.jokers = [make_joker("j_blackboard", index=1)]
    st_bb.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Clubs", index=2, sort_id=2),
        make_card("7", "Hearts", index=3, sort_id=3),
        make_card("9", "Spades", index=4, sort_id=4),
    ]
    assert [3] in pick_in_round_targets(st_bb, "c_hanged_man", [0, 1], [0, 1], 300.0, 800.0)
    assert [3] in pick_in_round_targets(st_bb, "c_world", [0, 1], [0, 1], 300.0, 800.0)

    from balatro_ai.solver_v2.transitions import _has_straight_rks, apply_use_held_consumable
    st_str = base_state(deck="b_yellow", ante=2, money=10, stake=8, state_name="SELECTING_HAND")
    st_str.hand = [
        make_card("5", "Spades", index=1, sort_id=1),
        make_card("6", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),
        make_card("8", "Diamonds", index=4, sort_id=4),
        make_card("8", "Spades", index=5, sort_id=5),  # raising 8 -> 9 completes 5-6-7-8-9 Straight!
        make_card("2", "Clubs", index=6, sort_id=6),
    ]
    st_str.consumables = [ConsumableCard(index=1, sort_id=11, key="c_strength", set="Tarot", name="Strength", min_highlighted=1, max_highlighted=2, can_use=True)]
    str_t = pick_in_round_targets(st_str, "c_strength", [3, 4], [3, 4], 100.0, 600.0)
    assert any(len(ts) == 1 and ts[0] in (4, 5) for ts in str_t), f"c_strength must emit 1-card Straight completer, got {str_t}"
    s1_t = next(ts for ts in str_t if len(ts) == 1)
    st_str_after = apply_use_held_consumable(st_str, 0, s1_t)
    assert st_str_after is not None and _has_straight_rks({c.rank_id for c in st_str_after.hand if not c.is_stone}, 5, 1)


def test_track1_review_regressions_major1_to_4_and_minors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for Independent Review Major #1-#4 and Minor #5-#8."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.transitions import pick_in_round_targets
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # MAJOR #1: Already-owned Rental j_chaos at state.jokers[-1] must NOT trigger synthetic free-reroll lookahead for buy-card / hold-consumable
    st_m1 = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SHOP")
    st_m1.round = 8
    st_m1.free_rerolls = 0
    st_m1.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_chaos", index=2, sort_id=2, rental=True, sell_cost=1)]
    st_m1.jokers[-1].cost = 1
    st_m1.shop_jokers = [
        ShopItem(index=1, sort_id=101, key="c_base", set="Default", name="2 of Clubs", cost=4, card=make_card("2", "Clubs")),
        ShopItem(index=2, sort_id=102, key="c_chariot", set="Tarot", name="The Chariot", cost=3),
    ]
    st_m1.shop_boosters = []
    seen_fr: List[int] = []
    orig_ebr = search_mod._eval_boosters_and_reroll
    def _spy_ebr(s: GameState, *a: Any, **kw: Any) -> Any:
        seen_fr.append(int(s.free_rerolls))
        return orig_ebr(s, *a, **kw)
    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_ebr)
    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, reroll_draws=8)
    search_mod.solve_shop(st_m1, ctx=ctx)
    assert all(fr == 0 for fr in seen_fr), f"Major #1 regression: owned Rental j_chaos triggered synthetic free_rerolls=1 on non-joker shop item: {seen_fr}"

    # MAJOR #3: Rental j_astronomer must ONLY credit newly-free Celestial boosters (not Coupon $0 Buffoon Pack or $4 Buffoon Pack),
    # and selling owned Rental j_astronomer must NOT be suppressed by a Coupon $0 Buffoon Pack.
    seen_astro_boosters: List[List[str]] = []
    def _spy_ebr_astro(s: GameState, *a: Any, **kw: Any) -> Any:
        if not kw.get("allow_reroll", True) and s is not st_coup and s is not st_mix:
            seen_astro_boosters.append([b.key for b in s.shop_boosters])
        for r in kw.get("shelf_roots", ()):
            if not r[7] and r[10]:
                seen_astro_boosters.append([b.key for b in r[8]])
        return orig_ebr(s, *a, **kw)
    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_ebr_astro)

    st_coup = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="SHOP")
    st_coup.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_coup.shop_jokers = [ShopItem(index=1, sort_id=201, key="j_astronomer", set="Joker", name="Astronomer", cost=1, rarity=2, rental=True)]
    st_coup.shop_boosters = [ShopItem(index=1, sort_id=202, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=0, choose=1, extra=2)]
    st_mix = copy.deepcopy(st_coup)
    st_mix.shop_boosters = [
        ShopItem(index=1, sort_id=202, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
        ShopItem(index=2, sort_id=203, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]
    d_coup = search_mod.solve_shop(st_coup, ctx=ctx)
    assert seen_astro_boosters == [], f"Major #3 regression: Coupon $0 Buffoon Pack triggered j_astronomer lookahead: {seen_astro_boosters}"
    assert d_coup.action == "buy_booster", f"Expected direct $0 Buffoon Pack buy instead of Rental Astronomer, got {d_coup}"

    search_mod.solve_shop(st_mix, ctx=ctx)
    assert seen_astro_boosters == [["p_celestial_normal_1"]], f"Major #3 regression: sc_as must contain ONLY newly-free Celestial Pack, got {seen_astro_boosters}"

    # Owned Rental j_astronomer with Coupon $0 Buffoon Pack (no Celestial Pack) can be sold if selling beats opening Buffoon Pack
    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", orig_ebr)
    class _SellAstroModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.85 if not any(j.key == "j_astronomer" for j in s.jokers) else 0.40 for s, _ in states], dtype=np.float32)
        def score_fast(self, states: Any) -> Any:
            return np.array([0.50 if len(s.jokers) > 2 else 0.40 for s in states], dtype=np.float32)
    st_own_as = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    st_own_as.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_astronomer", index=2, sort_id=2, rental=True, sell_cost=1)]
    st_own_as.shop_jokers = []
    st_own_as.shop_boosters = [ShopItem(index=1, sort_id=202, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=0, choose=1, extra=2)]
    d_own_as = search_mod.solve_shop(st_own_as, ctx=search_mod.V2SolverContext(model=_SellAstroModel(), n_sim_samples=6, reroll_draws=6))
    assert d_own_as.action == "sell_joker" and d_own_as.index == 2, f"Major #3 regression: Coupon $0 Buffoon Pack suppressed selling Rental j_astronomer: {d_own_as}"

    # MAJOR #4: Stochastic direct-buy (c_judgement) in decide_shop_consumable uses expected _br_val(dir_br), NOT max over individual lucky branches
    class _LuckyBranchModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            vals = []
            for s, _ in states:
                keys = {j.key for j in s.jokers}
                if "j_cavendish" in keys:
                    vals.append(0.70)
                elif any(j.rarity == 3 for j in s.jokers):
                    vals.append(0.95)  # 5% Rare branch of c_judgement; EV of c_judgement is ~0.33 << 0.70!
                else:
                    vals.append(0.30)
            return np.array(vals, dtype=np.float32)
    st_m4 = base_state(deck="b_yellow", ante=4, money=3, stake=8, state_name="SHOP")
    st_m4.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_m4.consumables = [ConsumableCard(index=1, sort_id=10, key="c_lovers", set="Tarot", name="The Lovers", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1)]
    st_m4.shop_jokers = [
        ShopItem(index=1, sort_id=20, key="c_judgement", set="Tarot", name="Judgement", cost=3),
        ShopItem(index=2, sort_id=21, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1),
    ]
    dec_m4 = search_mod.decide_shop_consumable(st_m4, ctx=search_mod.V2SolverContext(model=_LuckyBranchModel(), n_sim_samples=6))
    assert dec_m4 is not None and dec_m4.action == "sell" and dec_m4.index == 1, f"Major #4 regression: lucky 5% Judgement branch blocked selling c_lovers to unlock Cavendish: {dec_m4}"

    # MINOR #5: v_clearance_sale triggers discounted-booster lookahead even when booster was already affordable
    seen_cs_costs: List[List[int]] = []
    def _spy_ebr_cs(s: GameState, *a: Any, **kw: Any) -> Any:
        if "v_clearance_sale" in s.vouchers:
            seen_cs_costs.append([b.cost for b in s.shop_boosters])
        for r in kw.get("shelf_roots", ()):
            if "v_clearance_sale" in r[1].vouchers:
                seen_cs_costs.append([b.cost for b in r[8]])
        return orig_ebr(s, *a, **kw)
    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_ebr_cs)
    st_cs = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="SHOP")
    st_cs.shop_vouchers = [ShopItem(index=1, sort_id=301, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)]
    st_cs.shop_boosters = [ShopItem(index=1, sort_id=302, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    search_mod.solve_shop(st_cs, ctx=ctx)
    assert seen_cs_costs == [[3]], f"Minor #5 regression: v_clearance_sale failed to evaluate discounted $3 booster lookahead: {seen_cs_costs}"
    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", orig_ebr)

    # MINOR #6 & #8: SUIT_TAROTS skips Wild/hidden cards; c_hanged_man preserves j_caino face priority
    st_su = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    c_hid = make_card("9", "Hearts", index=4, sort_id=4); c_hid.hidden = True
    st_su.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("King", "Spades", index=2, sort_id=2),
        make_card("Queen", "Hearts", enhancement="m_wild", index=3, sort_id=3),
        c_hid,
        make_card("8", "Diamonds", index=5, sort_id=5),
        make_card("7", "Clubs", index=6, sort_id=6),
    ]
    su_t = pick_in_round_targets(st_su, "c_world", [0, 1], [0, 1], 100.0, 5000.0)
    assert all(3 not in ts and 4 not in ts for ts in su_t), f"Minor #6 regression: SUIT_TAROTS targeted wild/hidden card: {su_t}"

    st_cn = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st_cn.jokers = [make_joker("j_caino", index=1)]
    st_cn.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("King", "Clubs", index=3, sort_id=3),
        make_card("3", "Diamonds", index=4, sort_id=4),
        make_card("2", "Clubs", index=5, sort_id=5),
    ]
    cn_t = pick_in_round_targets(st_cn, "c_hanged_man", [0, 1], [0, 1], 100.0, 5000.0)
    assert cn_t and 3 in cn_t[0], f"Minor #8 regression: j_caino must prioritize non-played Face card in c_hanged_man: {cn_t}"

    # MINOR #7: Hieroglyph ante decrement mid-shop preserves _shop_bought_cons; action_cap and solve_blind_select clear it
    ctx7 = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6)
    st_h1 = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP"); st_h1.round = 10
    search_mod._sync_shop_cons(st_h1, ctx7)
    ctx7._shop_bought_cons["c_empress"] = 1
    st_h2 = copy.copy(st_h1); st_h2.ante = 3  # Hieroglyph purchased in same shop (round still 10)
    assert search_mod._sync_shop_cons(st_h2, ctx7).get("c_empress") == 1, "Minor #7: Hieroglyph mid-shop must preserve _shop_bought_cons"
    assert search_mod.solve_shop(st_h2, ctx=ctx7, shop_actions_taken=24).reason == "action_cap" and ctx7._shop_bought_cons == {}
    ctx7._shop_bought_cons["c_empress"] = 1
    search_mod.solve_blind_select(base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="BLIND_SELECT"), ctx=ctx7)
    assert ctx7._shop_bought_cons == {}, "Minor #7: solve_blind_select must clear _shop_bought_cons"


def test_wave2b_bug4_payout_boss_emerg_reserve_and_clean_a8_rr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2B items 1-3: live To the Moon payout, boss-aware emerg + A8 vs A5-7 reserve, clean_a8_rr worst alt Showdown."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. BUG-4: _blind_win_payout with live interest_amount=2 + j_to_the_moon pays $2/bracket (NOT $3!)
    st_ttm = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="BLIND_SELECT")
    st_ttm.interest_amount = 2
    st_ttm.jokers = [make_joker("j_to_the_moon", index=1)]
    assert search_mod._blind_win_payout(st_ttm, "Small", 0.0) == 10  # $0 Small + 5*$2 = $10 (NOT $15)

    # 2. Boss-aware emerg fires ONLY on Ante 8 Small/Big (p_boss < 0.85) and caps A8 reserve at min(cap, 25) Small / min(cap, 15) Big,
    #    while A5-7 Small/Big does NOT trigger boss_emerg (stays on score_fast) and keeps res = max(4, cap)
    class _SpyEmergModel(BootstrapValueV0):
        def __init__(self, base_m: int) -> None:
            self.base_m = base_m
            self.full_calls = 0
            self.fast_calls = 0
        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            return np.array([0.70 if any(j.key == "j_cavendish" for j in s.jokers) else (0.50 if int(s.money) >= self.base_m else 0.48) for s, _ in states], dtype=np.float32)
        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return np.array([0.70 if any(j.key == "j_cavendish" for j in s.jokers) else (0.50 if int(s.money) >= self.base_m else 0.48) for s in states], dtype=np.float32)

    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda st, n_draws=20: [
            (0.5, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
            (0.5, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]),
        ],
    )
    st_a8b = base_state(deck="b_yellow", ante=8, money=35, stake=8, state_name="SHOP")
    st_a8b.round = 22
    st_a8b.blind_on_deck = "Big"
    st_a8b.vouchers = ["v_seed_money"]  # $50 interest cap!
    st_a8b.reroll_cost = 5
    st_a8b.blind_choices = {"Small": {"state": "Defeated", "chips_needed": 1000}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 1000}, "Boss": {"key": "bl_final_heart", "state": "Upcoming", "chips_needed": 400000}}
    st_a8b.jokers = [make_joker("j_jolly", index=1), make_joker("j_abstract", index=2)]
    st_a8b.shop_boosters = []
    spy8 = _SpyEmergModel(35)
    cands8 = search_mod._eval_boosters_and_reroll(st_a8b, search_mod.V2SolverContext(model=spy8, n_sim_samples=6, reroll_draws=4), dev_rounds=1, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.98, p_boss_stay=0.10)
    rr8 = next(c for c in cands8 if c.decision.action == "reroll")
    assert spy8.full_calls >= 1 and spy8.fast_calls == 0, "A8 Big low p_boss must trigger combat-backed boss_emerg"
    # With A8 Big cap=min(50, 15)=15 at $35 rc=5 -> multi-roll k_rolls>=3 (strictly higher than single-roll 0.5*0.70+0.5*0.48=0.59)
    assert rr8.j_val > 0.63, f"A8 Big boss_emerg must cap reserve at $15 (not $50 Seed Money) for multi-roll, got {rr8.j_val:.4f}"

    # A8 Small low p_boss: triggers boss_emerg and caps reserve at min(50, 25)=25 ($35 -> single-roll ~0.59; $45 -> multi-roll > 0.63)
    st_a8s = copy.deepcopy(st_a8b)
    st_a8s.round, st_a8s.blind_on_deck = 21, "Small"
    st_a8s.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 800}, "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 1000}, "Boss": {"key": "bl_final_heart", "state": "Upcoming", "chips_needed": 400000}}
    spy8s_lo = _SpyEmergModel(35)
    cands8s_lo = search_mod._eval_boosters_and_reroll(st_a8s, search_mod.V2SolverContext(model=spy8s_lo, n_sim_samples=6, reroll_draws=4), dev_rounds=2, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.98, p_boss_stay=0.10)
    rr8s_lo = next(c for c in cands8s_lo if c.decision.action == "reroll")
    assert spy8s_lo.full_calls >= 1 and spy8s_lo.fast_calls == 0, "A8 Small low p_boss must trigger combat-backed boss_emerg"
    assert rr8s_lo.j_val == pytest.approx(0.59, abs=0.01), f"A8 Small boss_emerg at $35 with res=$25 must stay single-roll (~0.59), got {rr8s_lo.j_val:.4f}"
    st_a8s_hi = copy.deepcopy(st_a8s); st_a8s_hi.money = 45
    spy8s_hi = _SpyEmergModel(45)
    cands8s_hi = search_mod._eval_boosters_and_reroll(st_a8s_hi, search_mod.V2SolverContext(model=spy8s_hi, n_sim_samples=6, reroll_draws=4), dev_rounds=2, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.98, p_boss_stay=0.10)
    rr8s_hi = next(c for c in cands8s_hi if c.decision.action == "reroll")
    assert spy8s_hi.full_calls >= 1 and spy8s_hi.fast_calls == 0 and rr8s_hi.j_val > 0.63, f"A8 Small boss_emerg at $45 must cap reserve at $25 (not $50 Seed Money) for multi-roll, got {rr8s_hi.j_val:.4f}"

    # A8-only boss_emerg (exact C_CLEAN_W4): A6 Big/Small low p_boss (<0.85) AND A3 low p_boss stay on score_fast
    # and preserve res=max(4, cap=25) (never burning below $25 interest reserve or saturating CPU combat in A4-7)
    for slot_6, dev_6, bc_6 in (
        ("Big", 7, {"Small": {"state": "Defeated", "chips_needed": 500}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 500}, "Boss": {"key": "bl_wall", "state": "Upcoming", "chips_needed": 240000}}),
        ("Small", 8, {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 400}, "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 500}, "Boss": {"key": "bl_wall", "state": "Upcoming", "chips_needed": 240000}}),
    ):
        st_a6 = copy.deepcopy(st_a8b)
        st_a6.ante, st_a6.round, st_a6.money, st_a6.vouchers, st_a6.blind_on_deck, st_a6.blind_choices = 6, 16, 29, [], slot_6, bc_6
        spy6 = _SpyEmergModel(29)
        cands6 = search_mod._eval_boosters_and_reroll(st_a6, search_mod.V2SolverContext(model=spy6, n_sim_samples=6, reroll_draws=4), dev_rounds=dev_6, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.98, p_boss_stay=0.20)
        rr6 = next(c for c in cands6 if c.decision.action == "reroll")
        assert spy6.full_calls == 0 and spy6.fast_calls >= 1, f"A6 {slot_6} low p_boss must NOT trigger boss_emerg (A8-only)"
        assert rr6.j_val == pytest.approx(0.59, abs=0.01), f"A6 {slot_6} at $29 must preserve $25 reserve (single-roll ~0.59), got {rr6.j_val:.4f}"
    st_a3 = copy.deepcopy(st_a8b)
    st_a3.ante, st_a3.round, st_a3.money, st_a3.vouchers, st_a3.blind_on_deck = 3, 8, 29, [], "Big"
    spy3 = _SpyEmergModel(29)
    cands3 = search_mod._eval_boosters_and_reroll(st_a3, search_mod.V2SolverContext(model=spy3, n_sim_samples=6, reroll_draws=4), dev_rounds=16, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.98, p_boss_stay=0.20)
    assert spy3.full_calls == 0 and spy3.fast_calls >= 1, "Ante < 8 low p_boss must NOT trigger boss_emerg"

    # 3. clean_a8_rr anchors on hardest alt Showdown Boss (bl_final_leaf when all-Eternal board has 0 fodder!) instead of disabled 400k
    st_leaf = base_state(deck="b_yellow", ante=8, money=45, stake=8, state_name="SHOP")
    st_leaf.round = 23
    st_leaf.blind_on_deck = "Boss"
    st_leaf.vouchers = ["v_directors_cut"]
    st_leaf.reroll_cost = 5
    st_leaf.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
    st_leaf.blind_choices = {"Small": {"state": "Defeated", "chips_needed": 200000}, "Big": {"state": "Defeated", "chips_needed": 300000}, "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 1200000}}
    st_leaf.hands["Pair"].level, st_leaf.hands["Pair"].chips, st_leaf.hands["Pair"].mult, st_leaf.hands["Pair"].played = 12, 175, 13, 35
    # 4 Eternal jokers (1 open slot!): beats Bell/Acorn/Heart easily via Photo+Chad+Sock+Cavendish, but ALL cards debuffed on Verdant Leaf!
    st_leaf.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, eternal=True),
        make_joker("j_sock_and_buskin", index=3, sort_id=3, eternal=True),
        make_joker("j_cavendish", index=4, sort_id=4, eternal=True),
    ]
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda st, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1)])])
    dc_leaf: Dict[Any, Any] = {}
    cands_leaf = search_mod._eval_boosters_and_reroll(st_leaf, search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12, reroll_draws=2), dev_rounds=0, j_stay=0.75, j_fight_stay=0.01, dc_sig=dc_leaf, allow_reroll=True, p_next_stay=0.01)
    rr_leaf = next(c for c in cands_leaf if c.decision.action == "reroll")
    assert dc_leaf.get("_rr", {}).get(search_mod._state_sig(st_leaf, dc_leaf), (1.0, ""))[1] == "bl_final_leaf", f"Expected worst_alt=bl_final_leaf, got {dc_leaf.get('_rr')}"
    assert rr_leaf.j_val > 0.85, f"clean_a8_rr must reward buying Verdant Leaf sacrifice fodder via worst_alt, got {rr_leaf.j_val:.4f}"


def test_wave2b_verdant_leaf_j0_surrender_reroll_floor_and_ankh_cvar() -> None:
    """Wave 2B/2G-A: Verdant Leaf debuffed perishable keep, J=0 non-surrender, $1 paid-reroll floor, c_ankh CVaR guard."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12, reroll_draws=8)

    # 1. Verdant Leaf does NOT auto-sell debuffed Perishable dummy even when len(non_et_sell) == 2
    st_vl = base_state(deck="b_yellow", ante=8, money=15, stake=8, state_name="SHOP")
    st_vl.round = 23
    st_vl.blind_on_deck = "Boss"
    st_vl.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Select", "chips_needed": 400000}}
    st_vl.hands["Pair"].level, st_vl.hands["Pair"].chips, st_vl.hands["Pair"].mult = 14, 205, 15
    j_deb = make_joker("j_jolly", index=2, sort_id=2, perishable=True, perish_tally=0)
    j_deb.debuff = True
    st_vl.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),  # non-Eternal carry!
        j_deb,  # debuffed Perishable dummy (free Verdant Leaf fodder!)
        make_joker("j_hanging_chad", index=3, sort_id=3, eternal=True),
        make_joker("j_cavendish", index=4, sort_id=4, eternal=True),
    ]
    st_vl.shop_jokers, st_vl.shop_boosters, st_vl.reroll_cost = [], [], 99
    dec_vl = search_mod.solve_shop(st_vl, ctx=ctx)
    assert not (dec_vl.action == "sell_joker" and dec_vl.index == 2), f"Verdant Leaf must NOT auto-sell debuffed Perishable fodder, got {dec_vl}"

    # 2. J=0 non-surrender on A6 (dev_rounds>0, p_next=0): buys scoring upgrade instead of staying with cash,
    #    while still refusing pointless sell when no improving action exists
    st_z = base_state(deck="b_yellow", ante=6, money=12, stake=8, state_name="SHOP")
    st_z.round = 16
    st_z.blind_on_deck = "Boss"
    st_z.blind_choices = {"Small": {"state": "Defeated", "chips_needed": 60000}, "Big": {"state": "Defeated", "chips_needed": 90000}, "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 240000}}
    st_z.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_supernova", index=2, sort_id=2)]
    st_z.hands["Pair"].level, st_z.hands["Pair"].chips, st_z.hands["Pair"].mult, st_z.hands["Pair"].played = 4, 55, 5, 20
    st_z.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st_z.shop_boosters, st_z.reroll_cost = [], 99
    dec_z = search_mod.solve_shop(st_z, ctx=ctx)
    assert dec_z.action == "buy_joker" and dec_z.index == 1, f"J=0 shop must buy survival-progress upgrade instead of surrendering, got {dec_z}"
    st_z_empty = copy.deepcopy(st_z)
    st_z_empty.shop_jokers = []
    dec_ze = search_mod.solve_shop(st_z_empty, ctx=ctx)
    assert dec_ze.action == "next_round", f"J=0 shop with only harmful sells must still stay, got {dec_ze}"

    # 3. $1 paid-reroll floor: $5->0 non-Flash paid reroll rejected; $6->1 allowed (Gold Stake $1 Rentals & sell-to-buy); $5->0 Flash allowed
    st_rf = base_state(deck="b_yellow", ante=4, money=5, stake=8, state_name="SHOP")
    st_rf.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_rf.reroll_cost, st_rf.shop_boosters = 5, []
    cands_zero = search_mod._eval_boosters_and_reroll(st_rf, ctx, dev_rounds=10, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.90)
    assert not any(c.decision.action == "reroll" for c in cands_zero), "$5->$0 non-Flash paid reroll must be rejected"
    st_rf_one = copy.deepcopy(st_rf); st_rf_one.money = 6
    cands_one = search_mod._eval_boosters_and_reroll(st_rf_one, ctx, dev_rounds=10, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.90)
    assert any(c.decision.action == "reroll" for c in cands_one), "$6->$1 paid reroll must be allowed for $1 Rentals & sell-to-buy"
    st_rf_fl = copy.deepcopy(st_rf); st_rf_fl.jokers = [make_joker("j_flash", index=1, sort_id=1)]
    cands_fl = search_mod._eval_boosters_and_reroll(st_rf_fl, ctx, dev_rounds=10, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.90)
    assert any(c.decision.action == "reroll" for c in cands_fl), "$5->$0 Flash Card paid reroll must be allowed"

    # 4. c_ankh CVaR guard stops G8DIAG_0016-style 67% carry-wipe suicide flip despite positive risk-neutral mean
    class _AnkhSuicideModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.0050 if sum(1 for j in s.jokers if j.key == "j_castle") >= 2 else 0.0010 for s, _ in states], dtype=np.float32)

    st_ak = base_state(deck="b_yellow", ante=6, money=10, stake=8, state_name="SPECTRAL_PACK")
    st_ak.round = 16
    st_ak.blind_on_deck = "Big"
    st_ak.blind_choices = {"Small": {"state": "Defeated", "chips_needed": 10000}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 12000}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 20000}}
    st_ak.hands["Pair"].level, st_ak.hands["Pair"].chips, st_ak.hands["Pair"].mult = 6, 85, 7
    st_ak.jokers = [
        make_joker("j_splash", index=1, sort_id=1, eternal=True),
        make_joker("j_juggler", index=2, sort_id=2, eternal=True),
        make_joker("j_castle", index=3, sort_id=3, edition="polychrome", ability={"extra": {"chips": 600}}),
    ]
    st_ak.pack_choices_left = 1
    st_ak.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}]
    dec_ak = search_mod.solve_pack(st_ak, ctx=search_mod.V2SolverContext(model=_AnkhSuicideModel(), n_sim_samples=12))
    assert dec_ak.action == "pack_skip", f"c_ankh CVaR guard must refuse 67% carry-wipe gamble, got {dec_ak}"


def test_wave2b_skip_tag_timing_top_up_juggle_investment_and_packs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2B item 5: _TAG_JOKERS fixed-c_sk timing, tag_top_up multi-sample, tag_juggle +3 hand size, tag_investment Small credit, immediate _TAG_PACKS unblocked."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. Wave 4 Fix 3: _TAG_JOKERS on Ante <= 3 uses live combat _score_synth(..., emerg=True) (ZERO score_fast calls, live post-tag p_next, gated by p_sk)
    class _TimingSpyModel(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0
            self.full_p_nexts: List[float] = []
        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return super().score_fast(states)
        def score_full(self, states: Any) -> Any:
            self.full_p_nexts.extend(float(c.p_next) for _, c in states)
            return np.array([0.45 if len(s.jokers) > 0 else 0.30 for s, _ in states], dtype=np.float32)

    st_a1 = base_state(deck="b_yellow", ante=1, money=14, stake=8, state_name="BLIND_SELECT")
    st_a1.blind_on_deck = "Small"
    st_a1.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 300, "tag_key": "tag_polychrome"}, "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 450}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 600}}
    s_sk_p = search_mod.apply_skip_blind(st_a1, "Small", "tag_polychrome")
    c_sk_p = search_mod.evaluate_combat(s_sk_p, n_samples=12)
    t_spy = _TimingSpyModel()
    j_poly = search_mod._eval_deferred_tag(s_sk_p, "tag_polychrome", 1, float(c_sk_p.p_next) * 0.30, search_mod.V2SolverContext(model=t_spy, n_sim_samples=12), {}, p_sk=float(c_sk_p.p_next), c_sk=c_sk_p)
    assert t_spy.fast_calls == 0, "Ante <= 3 _TAG_JOKERS must use live combat emerg=True (0 score_fast calls)"
    assert t_spy.full_p_nexts and max(t_spy.full_p_nexts) > float(c_sk_p.p_next) + 0.05
    assert float(c_sk_p.p_next) * 0.30 < j_poly <= float(c_sk_p.p_next) + 1e-6

    # 2. tag_juggle applies +3 hand size ONLY to next-blind combat (raises p_next on cramped hand_size=5 without mutating s_sk.hand_size)
    st_jg = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="BLIND_SELECT")
    st_jg.round = 10
    st_jg.hand_size = 5
    st_jg.blind_on_deck = "Big"
    st_jg.blind_choices = {"Small": {"state": "Defeated", "chips_needed": 6000}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 9000, "tag_key": "tag_juggle"}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 22000}}
    st_jg.hands["Straight"].level, st_jg.hands["Straight"].chips, st_jg.hands["Straight"].mult = 6, 180, 19
    st_jg.jokers = [make_joker("j_order", index=1), make_joker("j_runner", index=2, ability={"extra": {"chips": 120}})]
    seen_hs_vcond: List[int] = []
    class _JugSpy(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            seen_hs_vcond.extend(int(s.hand_size) for s, _ in states)
            return np.full(len(states), 0.60, dtype=np.float32)
    search_mod.solve_blind_select(st_jg, ctx=search_mod.V2SolverContext(model=_JugSpy(), n_sim_samples=16))
    assert seen_hs_vcond and all(hs == 5 for hs in seen_hs_vcond), f"tag_juggle must NOT leak permanent +3 hand_size into V_cond: {seen_hs_vcond}"
    s_jg_sk = search_mod.apply_skip_blind(st_jg, "Big", "tag_juggle")
    s_jg_plus = copy.copy(s_jg_sk); s_jg_plus.hand_size = 8
    assert search_mod.evaluate_combat(s_jg_plus, n_samples=16).p_next > search_mod.evaluate_combat(s_jg_sk, n_samples=16).p_next + 0.10

    # 3. tag_investment on Small Blind credits post-Big shop via max(p_boss, 0.85*p_alt) > naked p_boss
    st_inv = base_state(deck="b_yellow", ante=1, money=10, stake=8, state_name="BLIND_SELECT")
    st_inv.blind_on_deck = "Small"
    st_inv.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 300, "tag_key": "tag_investment"}, "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 350}, "Boss": {"key": "bl_wall", "state": "Upcoming", "chips_needed": 4000}}
    class _InvProbe(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.80 if int(s.money) >= 30 else 0.20 for s, _ in states], dtype=np.float32)
    dec_inv = search_mod.solve_blind_select(st_inv, ctx=search_mod.V2SolverContext(model=_InvProbe(), n_sim_samples=12))
    assert dec_inv.action == "skip_blind", f"tag_investment on Small Blind with high p_big must credit post-Big shop over naked p_boss=0, got {dec_inv}"

    # 4. Immediate _TAG_PACKS (tag_buffoon) & tag_top_up are UNBLOCKED at j_sk <= 1e-7 and rescue a p_next=0 state!
    st_dead = base_state(deck="b_yellow", ante=3, money=5, stake=8, state_name="BLIND_SELECT")
    st_dead.blind_on_deck = "Small"
    st_dead.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 2000}, "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 2500}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 4000}}
    s_sk_d = search_mod.apply_skip_blind(st_dead, "Small", "tag_buffoon")
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [
        {"index": 1, "set": "Joker", "key": "j_stuntman", "name": "Stuntman", "rarity": 3, "cost": 0, "can_select": True},
        {"index": 2, "set": "Joker", "key": "j_jolly", "name": "Jolly Joker", "rarity": 1, "cost": 0, "can_select": True},
    ])])
    class _FlatRescModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.full(len(states), 0.50, dtype=np.float32)
    ctx_d = search_mod.V2SolverContext(model=_FlatRescModel(), n_sim_samples=12)
    j_resc_pack = search_mod._eval_deferred_tag(s_sk_d, "tag_buffoon", 1, 0.0, ctx_d, {}, p_sk=0.0)
    assert j_resc_pack > 0.25, f"Immediate tag_buffoon must rescue j_sk=0.0 state instead of returning 0, got {j_resc_pack:.4f}"
    j_resc_tu = search_mod._eval_deferred_tag(s_sk_d, "tag_top_up", 1, 0.0, ctx_d, {}, p_sk=0.0)
    assert j_resc_tu > 0.05, f"Immediate tag_top_up multi-sample must rescue j_sk=0.0 state, got {j_resc_tu:.4f}"


def test_wave2b_review_fixes_rr_ref_cache_reserve_and_ha_cvar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2B review fixes: unified rr_ref preserves Director's Cut, per-state _rr cache, A5-7 Boss DC reserve, u2 & DC _ha_val."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. CRITICAL #1: A6 Boss ($12, v_directors_cut, bl_flint, worst_alt=bl_plant): useless $4 pack ($8) and $5 reroll ($7) BOTH score < j_stay
    class _FlatA6Model(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.full(len(states), 0.80, dtype=np.float32)

    st_c1 = base_state(deck="b_yellow", ante=6, money=12, stake=8, state_name="SHOP")
    st_c1.round = 17
    st_c1.blind_on_deck = "Boss"
    st_c1.vouchers = ["v_directors_cut"]
    st_c1.reroll_cost = 5
    st_c1.blind = BlindInfo(key="bl_flint", name="The Flint", chips_needed=120000, mult=2.0, boss=True)
    st_c1.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_flint", "name": "The Flint", "state": "Select", "chips_needed": 120000}}
    st_c1.hands["Pair"].level, st_c1.hands["Pair"].chips, st_c1.hands["Pair"].mult = 10, 145, 11
    st_c1.jokers = [make_joker("j_photograph", index=1), make_joker("j_hanging_chad", index=2), make_joker("j_smiley", index=3), make_joker("j_cavendish", index=4)]
    st_c1.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3)]
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [{"index": 1, "set": "Default", "rank_id": 2, "suit": "Clubs", "can_select": True}])])
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda st, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)])])
    dc_c1: Dict[Any, Any] = {}
    st_c1_sig = search_mod._state_sig(st_c1, dc_c1)
    dc_c1["_rr"] = {st_c1_sig: (0.40, "bl_plant")}
    j_stay_c1 = 0.65
    cands_c1 = search_mod._eval_boosters_and_reroll(st_c1, search_mod.V2SolverContext(model=_FlatA6Model(), n_sim_samples=10, booster_draws=2, reroll_draws=2), dev_rounds=6, j_stay=j_stay_c1, j_fight_stay=0.31, dc_sig=dc_c1, allow_reroll=True, p_next_stay=0.38)
    b_c1 = next(c for c in cands_c1 if c.decision.action == "buy_booster")
    r_c1 = next(c for c in cands_c1 if c.decision.action == "reroll")
    assert b_c1.j_val < j_stay_c1, f"Useless $4 pack losing Director's Cut must score < j_stay ({j_stay_c1}), got {b_c1.j_val:.4f}"
    assert r_c1.j_val < j_stay_c1, f"Useless $5 reroll losing Director's Cut must score < j_stay ({j_stay_c1}), got {r_c1.j_val:.4f}"

    # 2. MAJOR #2: Per-state _rr cache prevents cross-state poisoning across distinct states sharing dc_sig
    st_p1 = copy.deepcopy(st_c1); st_p1.money = 25
    st_p2 = copy.deepcopy(st_c1); st_p2.money = 25; st_p2.jokers = [make_joker("j_jolly", index=1)]
    dc_iso: Dict[Any, Any] = {}
    ctx_iso = search_mod.V2SolverContext(model=_FlatA6Model(), n_sim_samples=8)
    search_mod._eval_j_full_batch([st_p1, st_p2], ctx_iso, n_eff=8, sig_cache=dc_iso, shop_batch=True)
    sig_p1, sig_p2 = search_mod._state_sig(st_p1, dc_iso), search_mod._state_sig(st_p2, dc_iso)
    assert sig_p1 in dc_iso.get("_rr", {}) and sig_p2 in dc_iso.get("_rr", {}), "Both states must record own _rr entries"
    rr_p1_before = dc_iso["_rr"][sig_p1]
    assert rr_p1_before[0] > dc_iso["_rr"][sig_p2][0] + 0.10, f"Distinct boards must not share identical _rr stats: {rr_p1_before} vs {dc_iso['_rr'][sig_p2]}"
    search_mod._eval_j_full_batch([st_p2], ctx_iso, n_eff=8, sig_cache=dc_iso, shop_batch=True)
    assert dc_iso["_rr"][sig_p1] == rr_p1_before, "Evaluating st_p2 must NOT overwrite st_p1's _rr entry"

    # 3. MINOR #3: A6 Boss DC + Seed Money ($50 cap) keeps res=max(4, cap)=$50 (no A6 boss_emerg multi-roll at $35),
    #    while A8 Boss DC + Seed Money clamps reserve to $14 (multi-rolls $30->$24->$17, stops above $14)
    class _SpyRRMul(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.75 if any(j.key == "j_cavendish" for j in s.jokers) else (0.50 - 0.005 * max(0, 25 - int(s.money))) for s, _ in states], dtype=np.float32)

    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda st, n_draws=20: [
        (0.5, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
        (0.5, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]),
    ])
    st_m3 = copy.deepcopy(st_c1)
    st_m3.money, st_m3.vouchers, st_m3.shop_boosters = 35, ["v_directors_cut", "v_seed_money"], []
    seen_synth_moneys: List[List[int]] = []
    orig_score_synth = search_mod._score_synth
    def _capture_synth(synth: Any, *args: Any, **kwargs: Any) -> List[float]:
        seen_synth_moneys.append(sorted({int(s.money) for s in synth}))
        return orig_score_synth(synth, *args, **kwargs)
    monkeypatch.setattr(search_mod, "_score_synth", _capture_synth)
    dc_m3: Dict[Any, Any] = {}
    dc_m3["_rr"] = {search_mod._state_sig(st_m3, dc_m3): (0.40, "bl_plant")}
    search_mod._eval_boosters_and_reroll(st_m3, search_mod.V2SolverContext(model=_SpyRRMul(), n_sim_samples=8, reroll_draws=4), dev_rounds=6, j_stay=0.55, j_fight_stay=0.20, dc_sig=dc_m3, allow_reroll=True, p_next_stay=0.25)
    assert seen_synth_moneys and 30 in seen_synth_moneys[0] and 24 not in seen_synth_moneys[0], f"A6 Boss DC + Seed Money must keep res=$50 (single $30 roll at $35), saw moneys={seen_synth_moneys}"

    seen_synth_moneys.clear()
    st_m3_a8 = copy.deepcopy(st_m3)
    st_m3_a8.ante, st_m3_a8.round = 8, 23
    st_m3_a8.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
    st_m3_a8.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 1200000}}
    dc_m3_a8: Dict[Any, Any] = {}
    dc_m3_a8["_rr"] = {search_mod._state_sig(st_m3_a8, dc_m3_a8): (0.75, "bl_final_heart")}
    search_mod._eval_boosters_and_reroll(st_m3_a8, search_mod.V2SolverContext(model=_SpyRRMul(), n_sim_samples=8, reroll_draws=4), dev_rounds=0, j_stay=0.75, j_fight_stay=0.05, dc_sig=dc_m3_a8, allow_reroll=True, p_next_stay=0.05)
    monkeypatch.setattr(search_mod, "_score_synth", orig_score_synth)
    # At $35 with rc=5 and res=max(4, 14)=14: paid rerolls reach $30, $24, $17 and stop above $14 (no $9 roll!)
    assert seen_synth_moneys and 24 in seen_synth_moneys[0] and 17 in seen_synth_moneys[0] and 9 not in seen_synth_moneys[0], f"A8 Boss DC must clamp reserve to $14 (multi-roll $30->$24->$17), saw moneys={seen_synth_moneys}"

    # 4a. MINOR #4: Director's Cut Boss with raw p_next < 0.15 (high p_alt_rr) STILL engages _ha_val CVaR guard
    class _AnkhDCModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.0080 if sum(1 for j in s.jokers if j.key == "j_photograph") >= 2 else 0.0010 for s, _ in states], dtype=np.float32)

    st_dc_ak = base_state(deck="b_yellow", ante=6, money=14, stake=8, state_name="SPECTRAL_PACK")
    st_dc_ak.round = 17
    st_dc_ak.blind_on_deck = "Boss"
    st_dc_ak.vouchers = ["v_directors_cut"]
    st_dc_ak.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=120000, mult=2.0, boss=True)
    st_dc_ak.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 120000}}
    st_dc_ak.hands["Pair"].level, st_dc_ak.hands["Pair"].chips, st_dc_ak.hands["Pair"].mult = 12, 175, 13
    st_dc_ak.jokers = [
        make_joker("j_splash", index=1, sort_id=1, eternal=True),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3, eternal=True),
        make_joker("j_cavendish", index=4, sort_id=4, eternal=True),
    ]
    st_dc_ak.pack_choices_left = 1
    st_dc_ak.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_ankh", "set": "Spectral", "name": "Ankh", "can_select": True}]
    assert search_mod.evaluate_combat(st_dc_ak, n_samples=12).p_next < 0.15, "Setup precondition: raw p_next vs The Plant must be < 0.15"
    dec_dc_ak = search_mod.solve_pack(st_dc_ak, ctx=search_mod.V2SolverContext(model=_AnkhDCModel(), n_sim_samples=10))
    assert dec_dc_ak.action == "pack_skip", f"Director's Cut Boss with raw p_next<0.15 must still engage _ha_val CVaR guard, got {dec_dc_ak}"

    # 4b. MINOR #4: Step-2 u2_plans c_ankh in solve_shop applies _ha_val CVaR guard (refuses selling j_egg to unlock 67% suicide Ankh)
    class _U2AnkhModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.0050 if sum(1 for j in s.jokers if j.key == "j_castle") >= 2 else (0.0010 if any(j.key == "j_egg" for j in s.jokers) else 0.0009) for s, _ in states], dtype=np.float32)

    st_u2 = base_state(deck="b_yellow", ante=6, money=3, stake=8, state_name="SHOP")
    st_u2.round = 16
    st_u2.blind_on_deck = "Big"
    st_u2.blind_choices = {"Small": {"state": "Defeated", "chips_needed": 10000}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 12000}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 20000}}
    st_u2.hands["Pair"].level, st_u2.hands["Pair"].chips, st_u2.hands["Pair"].mult = 6, 85, 7
    st_u2.jokers = [
        make_joker("j_splash", index=1, sort_id=1, eternal=True),
        make_joker("j_juggler", index=2, sort_id=2, eternal=True),
        make_joker("j_castle", index=3, sort_id=3, edition="polychrome", ability={"extra": {"chips": 600}}),
        make_joker("j_egg", index=4, sort_id=4, sell_cost=2),
    ]
    st_u2.shop_jokers = [ShopItem(index=1, sort_id=301, key="c_ankh", set="Spectral", name="Ankh", cost=4)]
    st_u2.shop_boosters, st_u2.reroll_cost = [], 99
    dec_u2 = search_mod.solve_shop(st_u2, ctx=search_mod.V2SolverContext(model=_U2AnkhModel(), n_sim_samples=10))
    assert dec_u2.action == "next_round", f"Step-2 u2_plans c_ankh must engage _ha_val CVaR guard and refuse selling j_egg for 67% suicide flip, got {dec_u2}"


def test_wave4b_fix1_terminal_a8_dead_cash_hermit_temperance_and_sell_br(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 4B Fix 1: terminal A8 eps=1e-7 dead-cash spend, held/pack c_hermit & c_temperance, zero-combat sell _br_max."""
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _ZeroModelSpy(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            raise AssertionError("score_full must not be called on dev_rounds==0")
        def score_fast(self, states: Any) -> Any:
            raise AssertionError("score_fast must not be called on dev_rounds==0")

    ctx = search_mod.V2SolverContext(model=_ZeroModelSpy(), n_sim_samples=12, reroll_draws=4, booster_draws=2)
    st = base_state(deck="b_yellow", ante=8, money=12, stake=3, state_name="SHOP")
    st.round = 23
    st.blind_on_deck = "Boss"
    st.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000}}
    st.hands["Pair"].level, st.hands["Pair"].chips, st.hands["Pair"].mult, st.hands["Pair"].played = 12, 175, 13, 35
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_duo", index=3, sort_id=3),
        make_joker("j_supernova", index=4, sort_id=4),
        make_joker("j_egg", index=5, sort_id=5, sell_cost=18),
    ]
    c0 = search_mod.evaluate_combat(st, n_samples=20)
    assert 0.0 <= c0.p_next < 0.90

    # 1a. Terminal A8 eps=1e-7 buys a marginal +_prog_tb upgrade (c_mercury) instead of leaving dead cash
    st_eps = copy.deepcopy(st)
    st_eps.money = 28
    st_eps.shop_jokers = [ShopItem(index=1, sort_id=101, key="c_mercury", set="Planet", name="Mercury", cost=3)]
    st_eps.shop_boosters, st_eps.reroll_cost = [], 99
    dec_eps = search_mod.solve_shop(st_eps, ctx=ctx)
    assert dec_eps.action == "buy_and_use" and dec_eps.index == 1, f"A8 dead-cash eps=1e-7 must buy c_mercury, got {dec_eps}"

    # 1b. Held c_hermit ($12 -> $24) and c_temperance (with j_egg $18) are ALWAYS popped in final A8 shop; c_death NOT blindly sold
    st_h = copy.deepcopy(st)
    st_h.shop_jokers, st_h.shop_boosters, st_h.reroll_cost = [], [], 99
    st_h.consumables = [ConsumableCard(index=1, sort_id=10, key="c_hermit", set="Tarot", name="The Hermit", can_use=True)]
    cdec_h = search_mod.decide_shop_consumable(st_h, ctx=ctx)
    assert cdec_h is not None and cdec_h.action == "use" and cdec_h.index == 1, f"Final A8 shop must pop c_hermit, got {cdec_h}"

    st_t = copy.deepcopy(st_h)
    st_t.consumables = [ConsumableCard(index=1, sort_id=11, key="c_temperance", set="Tarot", name="Temperance", can_use=True)]
    cdec_t = search_mod.decide_shop_consumable(st_t, ctx=ctx)
    assert cdec_t is not None and cdec_t.action == "use" and cdec_t.index == 1, f"Final A8 shop must pop c_temperance, got {cdec_t}"

    st_d = copy.deepcopy(st_h)
    st_d.consumables = [ConsumableCard(index=1, sort_id=12, key="c_death", set="Tarot", name="Death", cost=3, sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=False)]
    assert search_mod.decide_shop_consumable(st_d, ctx=ctx) is None, "Final A8 shop must NOT blindly sell c_death for $1 when it unlocks nothing"

    # 1c. A8 Arcana Pack picks c_hermit and c_temperance over pack_skip
    for ck, cname in (("c_hermit", "The Hermit"), ("c_temperance", "Temperance")):
        st_pk = copy.deepcopy(st_h)
        st_pk.state_name = "ARCANA_PACK"
        st_pk.pack_choices_left = 1
        st_pk.pack_cards = [{"index": 1, "sort_id": 1, "key": ck, "set": "Tarot", "name": cname, "can_select": True}]
        pdec = search_mod.solve_pack(st_pk, ctx=ctx)
        assert pdec.action == "pack_select" and pdec.index == 1, f"A8 Arcana Pack must pick {ck} over pack_skip, got {pdec}"

    # 1d. Terminal A8 sells zero-combat j_egg ($18) to fund multi-step rerolls instead of 1-roll at $12
    st_sell = copy.deepcopy(st)
    st_sell.money, st_sell.reroll_cost, st_sell.shop_jokers, st_sell.shop_boosters = 12, 5, [], []
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [
        (0.5, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
        (0.5, [ShopItem(index=1, sort_id=0, key="j_joker", set="Joker", name="Joker", cost=4, rarity=1)]),
    ])
    dec_sell = search_mod.solve_shop(st_sell, ctx=ctx)
    assert dec_sell.action == "sell_joker" and dec_sell.index == 5, f"Terminal A8 must sell zero-combat j_egg ($18) for extra rerolls, got {dec_sell}"


def test_wave4b_fix2_roll_cash_filter_full_bdraws_and_vouchers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 4B Fix 2 (C_CLEAN_W4): roll-k cash filter, full b_draws on FAST_SIM=0 emerg, shop-modifier vouchers & c_hermit _br_max."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 2a. Full b_draws preserved on FAST_SIM=0 emerg (not halved to 8) while junk pack stays below stay & reroll
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")
    seen_bd: List[int] = []
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: (seen_bd.append(n_draws) or [(1.0, [{"index": 1, "set": "Default", "rank_id": 2, "suit": "Clubs", "can_select": True}])]))
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)])])
    st_bd = base_state(deck="b_green", ante=4, money=20, stake=3, state_name="SHOP")
    st_bd.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3)]
    search_mod._eval_boosters_and_reroll(st_bd, search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=16, reroll_draws=2), dev_rounds=10, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.50)
    assert seen_bd == [16], f"C_CLEAN_W4 must keep full b_draws=16 on FAST_SIM=0 emerg, got {seen_bd}"

    # 2b. Roll-k cash filter: at $15 rc=5 res=4 (roll 1 -> $10 >= $8, roll 2 -> $4 < $8), roll 2 CANNOT hallucinate buying $8 Rare
    class _Rare8Model(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.75 if any(j.key == "j_blueprint" for j in s.jokers) else 0.50 for s in states], dtype=np.float32)

    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [
        (0.5, [ShopItem(index=1, sort_id=0, key="j_blueprint", set="Joker", name="Blueprint", cost=8, rarity=3)]),
        (0.5, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]),
    ])
    st_r15 = base_state(deck="b_green", ante=4, money=15, stake=3, state_name="SHOP")
    st_r15.reroll_cost, st_r15.shop_boosters = 5, []
    ctx_r8 = search_mod.V2SolverContext(model=_Rare8Model(), n_sim_samples=8, reroll_draws=4)
    rr_15 = next(c for c in search_mod._eval_boosters_and_reroll(st_r15, ctx_r8, dev_rounds=10, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.95) if c.decision.action == "reroll")
    assert rr_15.j_val == pytest.approx(0.625, abs=1e-4), f"$15 roll 2 ($4 < $8) must NOT hallucinate $8 Blueprint (expected single-roll 0.625, got {rr_15.j_val:.4f})"
    st_r19 = copy.copy(st_r15); st_r19.money = 19  # roll 1 -> $14 >= $8, roll 2 -> $8 >= $8!
    rr_19 = next(c for c in search_mod._eval_boosters_and_reroll(st_r19, ctx_r8, dev_rounds=10, j_stay=0.50, j_fight_stay=0.50, dc_sig={}, p_next_stay=0.95) if c.decision.action == "reroll")
    assert rr_19.j_val == pytest.approx(0.6875, abs=1e-4), f"$19 roll 2 ($8 >= $8) must credit 2-step Blueprint DP 0.6875, got {rr_19.j_val:.4f}"

    # 2c. Shop-modifier vouchers (v_overstock_norm, v_reroll_surplus, v_glow_up, v_omen_globe) & c_hermit trigger _br_max continuation
    seen_vouchers: List[tuple[str, ...]] = []
    seen_moneys: List[int] = []
    orig_ebr = search_mod._eval_boosters_and_reroll
    def _spy_ebr(s: GameState, *a: Any, **kw: Any) -> Any:
        seen_vouchers.append(tuple(s.vouchers))
        seen_moneys.append(int(s.money))
        for r in kw.get("shelf_roots", ()):
            seen_vouchers.append(tuple(r[1].vouchers))
            seen_moneys.append(int(r[1].money))
        return orig_ebr(s, *a, **kw)
    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_ebr)
    ctx_v = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2)
    for vk in ("v_overstock_norm", "v_reroll_surplus", "v_glow_up", "v_omen_globe"):
        seen_vouchers.clear()
        st_v = base_state(deck="b_yellow", ante=4, money=30, stake=3, state_name="SHOP")
        st_v.shop_vouchers = [ShopItem(index=1, sort_id=301, key=vk, set="Voucher", name=vk, cost=10)]
        st_v.shop_boosters = [ShopItem(index=1, sort_id=302, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3)]
        search_mod.solve_shop(st_v, ctx=ctx_v)
        assert any(vk in vt for vt in seen_vouchers), f"Voucher {vk} failed to trigger _br_max continuation: {seen_vouchers}"
    seen_moneys.clear()
    st_hc = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="SHOP")
    st_hc.shop_jokers = [ShopItem(index=1, sort_id=303, key="c_hermit", set="Tarot", name="The Hermit", cost=3)]
    st_hc.shop_boosters, st_hc.reroll_cost = [], 5
    search_mod.solve_shop(st_hc, ctx=ctx_v)
    assert 34 in seen_moneys, f"use c_hermit ($20->$34 increasing k_rolls above $25 cap) must trigger _br_max: {seen_moneys}"


def test_wave4b_fix3_combat_swap_screen_live_samples_and_joker_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 4B Fix 3 (C_CLEAN_W4): combat-aware _screen_swap_bases (term=True, k=3) on emerg, FAST_SIM=0 samples 12/24, live Joker-Tag."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 3a. Combat-aware _screen_swap_bases under emerg protects core Boss carry even when score_fast misranks selling it #1
    class _MisleadingFastModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.99 if not any(j.key == "j_cavendish" for j in s.jokers) else 0.10 for s in states], dtype=np.float32)

    st_sw = base_state(deck="b_yellow", ante=8, money=25, stake=3, state_name="SHOP")
    st_sw.round = 22
    st_sw.blind_on_deck = "Big"
    st_sw.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 15000}, "Boss": {"key": "bl_final_vessel", "state": "Upcoming", "chips_needed": 600000}}
    st_sw.joker_slots = 5
    st_sw.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1),  # core 3x carry!
        make_joker("j_duo", index=2, sort_id=2),        # core 2x carry!
        make_joker("j_egg", index=3, sort_id=3),        # zero combat
        make_joker("j_golden", index=4, sort_id=4),     # zero combat
        make_joker("j_rocket", index=5, sort_id=5),     # zero combat
    ]
    sw_calls: List[tuple[int, bool, List[str]]] = []
    orig_ssb = search_mod._screen_swap_bases
    def _spy_ssb(s: GameState, ctx: Any, bases: Any, k: int = 3, dc: Any = None, term: bool = False) -> Any:
        res = orig_ssb(s, ctx, bases, k=k, dc=dc, term=term)
        sw_calls.append((k, term, [s.jokers[vi].key for vi, _ in res]))
        return res
    monkeypatch.setattr(search_mod, "_screen_swap_bases", _spy_ssb)
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_abstract", set="Joker", name="Abstract", cost=4, rarity=1)])])
    search_mod._eval_boosters_and_reroll(st_sw, search_mod.V2SolverContext(model=_MisleadingFastModel(), n_sim_samples=6, reroll_draws=2), dev_rounds=1, j_stay=0.40, j_fight_stay=0.40, dc_sig={}, p_next_stay=0.95, p_boss_stay=0.30)
    assert sw_calls and sw_calls[0][0] == 3 and sw_calls[0][1] is True, f"A8 Big boss_emerg must call _screen_swap_bases(k=3, term=True), got {sw_calls}"
    assert "j_cavendish" not in sw_calls[0][2], f"Combat-aware swap screening must NOT drop core carry j_cavendish: {sw_calls[0][2]}"

    # 3b. FAST_SIM=0 raises _score_synth emerg samples to 12 and terminal A8 (p_next < 0.90) to 24
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")
    seen_ns: List[int] = []
    orig_ec = search_mod.evaluate_combat
    def _spy_ec(s: GameState, n_samples: int = 16, *a: Any, **kw: Any) -> Any:
        seen_ns.append(int(n_samples))
        return orig_ec(s, n_samples=n_samples, *a, **kw)
    monkeypatch.setattr(search_mod, "evaluate_combat", _spy_ec)
    search_mod._score_synth([st_sw], search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8), dev_rounds=10, fast=False, dc_sig={}, emerg=True)
    assert 12 in seen_ns, f"Expected FAST_SIM=0 emerg samples=12, got {seen_ns}"
    seen_ns.clear()
    st_t8 = copy.deepcopy(st_sw); st_t8.ante, st_t8.round, st_t8.blind_on_deck = 8, 23, "Boss"
    search_mod._score_synth([st_t8], search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8), dev_rounds=0, fast=False, dc_sig={}, emerg=True, hi_ns=True)
    assert 32 in seen_ns, f"Expected FAST_SIM=0 terminal A8 p_next<0.90 samples=32, got {seen_ns}"
    monkeypatch.setattr(search_mod, "evaluate_combat", orig_ec)

    # 3c. _eval_deferred_tag Joker-Tag uses score_fast on safe A5 (p_sk>=0.85) and live emerg=True on low-p_sk A5 (p_sk<0.85)
    class _TagSpy(BootstrapValueV0):
        def __init__(self) -> None: self.fast_c, self.full_c = 0, 0
        def score_fast(self, states: Any) -> Any: self.fast_c += 1; return super().score_fast(states)
        def score_full(self, states: Any) -> Any: self.full_c += 1; return super().score_full(states)
    s_a5 = base_state(deck="b_yellow", ante=5, money=15, stake=3, state_name="BLIND_SELECT")
    s_a5.round, s_a5.blind_on_deck = 13, "Big"
    sp_hi, sp_lo = _TagSpy(), _TagSpy()
    search_mod._eval_deferred_tag(s_a5, "tag_polychrome", 1, 0.50, search_mod.V2SolverContext(model=sp_hi, n_sim_samples=6), {}, p_sk=0.92)
    search_mod._eval_deferred_tag(s_a5, "tag_polychrome", 1, 0.50, search_mod.V2SolverContext(model=sp_lo, n_sim_samples=6), {}, p_sk=0.50)
    assert sp_hi.fast_c >= 1 and sp_hi.full_c == 0, f"Safe A5 Joker-Tag must use score_fast: {sp_hi.fast_c}/{sp_hi.full_c}"
    assert sp_lo.full_c >= 1 and sp_lo.fast_c == 0, f"Low-p A5 Joker-Tag must use live emerg=True: {sp_lo.fast_c}/{sp_lo.full_c}"


def test_wave4b_fix4_consumable_unlocks_and_sell_boost2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 4B Fix 4: full-tray c_emperor/c_high_priestess/c_fool unlocks, booster/reroll/boss-reroll sells, and sell_boost[:2] max-cash unlocker."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=2, reroll_draws=2)

    # 4a. Full consumable tray (2/2) unlocks c_emperor, c_high_priestess, and c_fool (last=c_hermit) by selling weak held tarot
    for sk, sname, jk, last_tp in (("c_emperor", "The Emperor", "j_fortune_teller", None), ("c_high_priestess", "The High Priestess", "j_constellation", None), ("c_fool", "The Fool", "j_jolly", "c_hermit")):
        st_ft = base_state(deck="b_yellow", ante=3, money=35, stake=3, state_name="SHOP")
        st_ft.consumable_slots = 2
        st_ft.last_tarot_planet = last_tp
        st_ft.jokers = [make_joker(jk, index=1)]
        st_ft.consumables = [
            ConsumableCard(index=1, sort_id=10, key="c_lovers", set="Tarot", name="The Lovers", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1),
            ConsumableCard(index=2, sort_id=11, key="c_tower", set="Tarot", name="The Tower", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1),
        ]
        st_ft.shop_jokers = [ShopItem(index=1, sort_id=101, key=sk, set="Tarot", name=sname, cost=3)]
        cdec = search_mod.decide_shop_consumable(st_ft, ctx=ctx)
        assert cdec is not None and cdec.action == "sell", f"Full tray must sell weak tarot to unlock {sk}, got {cdec}"

    # 4b. Selling $1 held consumable unlocks $4 booster, $5 reroll ($5->$6), and $10 Director's Cut boss reroll ($9->$10)
    class _BoostUnlockModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.40 for s in states], dtype=np.float32)
        def score_full(self, states: Any) -> Any:
            return np.array([0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.40 for s, _ in states], dtype=np.float32)

    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 0, "can_select": True}])])
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=1, rarity=1)])])
    ctx_bu = search_mod.V2SolverContext(model=_BoostUnlockModel(), n_sim_samples=8, booster_draws=2, reroll_draws=2)

    st_ub = base_state(deck="b_yellow", ante=3, money=3, stake=3, state_name="SHOP")
    st_ub.jokers = [make_joker("j_jolly", index=1)]
    st_ub.consumables = [ConsumableCard(index=1, sort_id=10, key="c_lovers", set="Tarot", name="The Lovers", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=1)]
    st_ub.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    st_ub.reroll_cost = 99
    cdec_ub = search_mod.decide_shop_consumable(st_ub, ctx=ctx_bu)
    assert cdec_ub is not None and cdec_ub.action == "sell" and cdec_ub.index == 1, f"Must sell $1 c_lovers to unlock $4 Buffoon Pack, got {cdec_ub}"

    st_ur = copy.deepcopy(st_ub)
    st_ur.money, st_ur.shop_boosters, st_ur.reroll_cost = 5, [], 5  # $5 -> $6 unlocks non-Flash $5 reroll
    cdec_ur = search_mod.decide_shop_consumable(st_ur, ctx=ctx_bu)
    assert cdec_ur is not None and cdec_ur.action == "sell" and cdec_ur.index == 1, f"Must sell $1 c_lovers to unlock $5 reroll, got {cdec_ur}"

    st_udc = base_state(deck="b_yellow", ante=5, money=9, stake=3, state_name="SHOP")
    st_udc.round, st_udc.blind_on_deck, st_udc.vouchers = 14, "Boss", ["v_directors_cut"]
    st_udc.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 40000}}
    st_udc.hands["Pair"].level, st_udc.hands["Pair"].chips, st_udc.hands["Pair"].mult, st_udc.hands["Pair"].played = 8, 115, 9, 25
    st_udc.jokers = [make_joker("j_photograph", index=1), make_joker("j_hanging_chad", index=2), make_joker("j_smiley", index=3), make_joker("j_cavendish", index=4)]
    st_udc.consumables = [ConsumableCard(index=1, sort_id=10, key="c_fool", set="Tarot", name="The Fool", cost=3, sell_cost=1, can_use=False)]
    cdec_udc = search_mod.decide_shop_consumable(st_udc, ctx=ctx)
    assert cdec_udc is not None and cdec_udc.action == "sell" and cdec_udc.index == 1, f"Must sell $1 c_fool at $9 to unlock $10 Director's Cut boss reroll, got {cdec_udc}"

    # 4c. sell_boost[:2] includes highest sell_cost unlocker so $10 Voucher isn't masked by $4 pack + weak $1/$2 jokers
    class _VoucherUnlockModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            vals = []
            for s, _ in states:
                if "v_antimatter" in s.vouchers: vals.append(0.95)
                elif any(j.key == "j_egg" for j in s.jokers): vals.append(0.45)  # keeping j_egg ranks higher than selling j_egg!
                else: vals.append(0.40)
            return np.array(vals, dtype=np.float32)

    st_sb = base_state(deck="b_yellow", ante=3, money=3, stake=3, state_name="SHOP")
    st_sb.jokers = [
        make_joker("j_joker", index=1, sort_id=1, sell_cost=1),
        make_joker("j_abstract", index=2, sort_id=2, sell_cost=2),
        make_joker("j_egg", index=3, sort_id=3, sell_cost=8),  # $3+$8=$11 unlocks $10 v_antimatter!
    ]
    st_sb.shop_vouchers = [ShopItem(index=1, sort_id=301, key="v_antimatter", set="Voucher", name="Antimatter", cost=10)]
    st_sb.shop_boosters = [ShopItem(index=1, sort_id=302, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3)]
    st_sb.shop_jokers, st_sb.reroll_cost = [], 99
    dec_sb = search_mod.solve_shop(st_sb, ctx=search_mod.V2SolverContext(model=_VoucherUnlockModel(), n_sim_samples=6, booster_draws=2))
    assert dec_sb.action == "sell_joker" and dec_sb.index == 3, f"sell_boost[:2] must evaluate high-sell_cost j_egg ($8) to unlock $10 v_antimatter despite $4 pack masking, got {dec_sb}"


def test_wave4b_review_blockers_verdant_fodder_ulp_and_fool_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 4B review blockers: (1) sb_t Verdant Leaf fodder guard, (2) IEEE-754 +1 ULP skipped pack guard, (3) c_fool hold guard + Credit Card debt tie-break."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # Blocker 1: Terminal A8 Violet Vessel + v_directors_cut with 4 Eternals + sole non-Eternal j_egg (Verdant Leaf fodder):
    # selling j_egg crashes j_full via Verdant Leaf (even though p_next vs Vessel is unchanged) -> sb_t MUST NOT sell j_egg!
    st_b1 = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SHOP")
    st_b1.round, st_b1.blind_on_deck, st_b1.vouchers, st_b1.reroll_cost = 23, "Boss", ["v_directors_cut"], 5
    st_b1.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
    st_b1.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 1200000}}
    st_b1.hands["Pair"].level, st_b1.hands["Pair"].chips, st_b1.hands["Pair"].mult, st_b1.hands["Pair"].played = 12, 175, 13, 35
    st_b1.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, eternal=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, eternal=True),
        make_joker("j_sock_and_buskin", index=3, sort_id=3, eternal=True),
        make_joker("j_cavendish", index=4, sort_id=4, eternal=True),
        make_joker("j_egg", index=5, sort_id=5, sell_cost=12),  # sole Verdant Leaf sacrifice fodder!
    ]
    st_b1.shop_jokers, st_b1.shop_boosters = [], []
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_joker", set="Joker", name="Joker", cost=4, rarity=1)])])
    dec_b1 = search_mod.solve_shop(st_b1, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12, reroll_draws=2))
    assert not (dec_b1.action == "sell_joker" and dec_b1.index == 5), f"Blocker 1: sb_t must NOT sell sole Verdant Leaf fodder j_egg under v_directors_cut, got {dec_b1}"

    # Blocker 2: IEEE-754 +1 ULP (7 * (1/7 * 0.87) == 0.87 + 1.11e-16 > 0.87) on 100%-skipped $4 paid pack must NOT trigger continuation DP or beat reroll!
    assert sum((1.0 / 7.0) * 0.87 for _ in range(7)) > 0.87
    class _UlpModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.95 if any(j.key == "j_cavendish" for j in s.jokers) else 0.87 for s in states], dtype=np.float32)

    st_b2 = base_state(deck="b_green", ante=4, money=20, stake=3, state_name="SHOP")
    st_b2.reroll_cost = 5
    st_b2.jokers = [make_joker("j_jolly", index=1)]
    st_b2.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3)]
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: [
        (1.0 / 7.0, [{"index": 1, "set": "Default", "rank_id": 2, "suit": "Clubs", "can_select": True}]) for _ in range(7)
    ])
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [
        (0.5, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]),
        (0.5, [ShopItem(index=1, sort_id=0, key="j_egg", set="Joker", name="Egg", cost=4, rarity=1)]),
    ])
    cands_b2 = search_mod._eval_boosters_and_reroll(st_b2, search_mod.V2SolverContext(model=_UlpModel(), n_sim_samples=6, booster_draws=7, reroll_draws=2), dev_rounds=10, j_stay=0.70, j_fight_stay=0.70, dc_sig={}, p_next_stay=0.95)
    b_b2 = next(c for c in cands_b2 if c.decision.action == "buy_booster")
    r_b2 = next(c for c in cands_b2 if c.decision.action == "reroll")
    assert b_b2.j_val <= 0.70 + 1e-8 and r_b2.j_val > b_b2.j_val + 0.03, f"Blocker 2: 100%-skipped $4 pack triggered +1 ULP continuation DP: b={b_b2.j_val:.6f} vs rr={r_b2.j_val:.6f}"

    # Blocker 3a: c_fool hold protection must NOT dump c_fool for $1 on empty shop when $5->$6 sets unl_rr=True
    st_b3 = base_state(deck="b_yellow", ante=3, money=5, stake=3, state_name="SHOP")
    st_b3.jokers = [make_joker("j_jolly", index=1)]
    st_b3.consumables = [ConsumableCard(index=1, sort_id=10, key="c_fool", set="Tarot", name="The Fool", cost=3, sell_cost=1, can_use=False)]
    st_b3.shop_jokers, st_b3.shop_boosters, st_b3.reroll_cost = [], [], 5
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_joker", set="Joker", name="Joker", cost=4, rarity=1)])])
    cdec_b3_empty = search_mod.decide_shop_consumable(st_b3, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, reroll_draws=2))
    assert cdec_b3_empty is None, f"Blocker 3: must NOT dump held c_fool for $1 on empty shop when unl_rr=True, got {cdec_b3_empty}"

    # Residual Blocker: money=4 holding c_fool ($1) + 100%-junk $5 Standard Pack (v_u == jv[si]) must NOT dump c_fool via bare $4->$5 bump!
    st_b3_junk = copy.deepcopy(st_b3)
    st_b3_junk.money, st_b3_junk.reroll_cost = 4, 99
    st_b3_junk.shop_boosters = [ShopItem(index=1, sort_id=205, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=5, choose=1, extra=3)]
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Default", "rank_id": 2, "suit": "Clubs", "can_select": True}])])
    cdec_b3_junk = search_mod.decide_shop_consumable(st_b3_junk, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, booster_draws=2))
    assert cdec_b3_junk is None, f"Residual Blocker: 100%-junk $5 Standard Pack must NOT dump held c_fool via bare $4->$5 bump, got {cdec_b3_junk}"

    # Blocker 3b: same held c_fool STILL sells via br_unls when unlocking a genuinely high-EV $6 booster (even when cands is empty!)
    class _FoolUnlockModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.40 for s in states], dtype=np.float32)
        def score_full(self, states: Any) -> Any:
            return np.array([0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.40 for s, _ in states], dtype=np.float32)

    st_b3_pk = copy.deepcopy(st_b3)
    st_b3_pk.shop_boosters = [ShopItem(index=1, sort_id=201, key="p_buffoon_jumbo_1", set="Booster", name="Jumbo Buffoon Pack", cost=6, choose=1, extra=4)]
    st_b3_pk.reroll_cost = 99
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 0, "can_select": True}])])
    cdec_b3_pk = search_mod.decide_shop_consumable(st_b3_pk, ctx=search_mod.V2SolverContext(model=_FoolUnlockModel(), n_sim_samples=8, booster_draws=2))
    assert cdec_b3_pk is not None and cdec_b3_pk.action == "sell" and cdec_b3_pk.index == 1, f"Blocker 3: held c_fool must still unlock genuinely high-EV $6 pack via br_unls, got {cdec_b3_pk}"

    # Polish: Credit Card debt (-$15 -> -$5 < 0) on terminal A8 still pops c_temperance in shop & picks it in Arcana Pack
    st_cc = base_state(deck="b_yellow", ante=8, money=-15, stake=3, state_name="SHOP")
    st_cc.round, st_cc.blind_on_deck, st_cc.bankrupt_at = 23, "Boss", -20
    st_cc.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 600000}}
    st_cc.jokers = [make_joker("j_credit_card", index=1, sell_cost=1), make_joker("j_egg", index=2, sell_cost=9)]
    st_cc.consumables = [ConsumableCard(index=1, sort_id=10, key="c_temperance", set="Tarot", name="Temperance", can_use=True)]
    ctx_cc = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=12)
    cdec_cc = search_mod.decide_shop_consumable(st_cc, ctx=ctx_cc)
    assert cdec_cc is not None and cdec_cc.action == "use" and cdec_cc.index == 1, f"Credit Card debt (-$15->-$5) must still pop c_temperance, got {cdec_cc}"
    st_cc_pk = copy.copy(st_cc); st_cc_pk.state_name = "ARCANA_PACK"; st_cc_pk.pack_choices_left = 1
    st_cc_pk.pack_cards = [{"index": 1, "sort_id": 1, "key": "c_temperance", "set": "Tarot", "name": "Temperance", "can_select": True}]
    pdec_cc = search_mod.solve_pack(st_cc_pk, ctx=ctx_cc)
    assert pdec_cc.action == "pack_select" and pdec_cc.index == 1, f"Credit Card debt (-$15->-$5) A8 pack must pick c_temperance, got {pdec_cc}"


def test_r10_boss_pool_full_legal_and_voucher_allow_rr0_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """R10 Fixes 1 & 2: full legal _alt_boss_pool on solve_blind_select/tag_boss; v_hone/v_glow_up dev_rounds>0 gate + allow_rr0 symmetry."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # 1. Full legal boss pool includes bl_flint & bl_eye on Ante 4 solve_blind_select (reroll_boss & tag_boss), while shop_batch stays 4/3
    st_bs = base_state(deck="b_yellow", ante=4, money=30, stake=8, state_name="BLIND_SELECT")
    st_bs.round = 11
    st_bs.blind_on_deck = "Boss"
    st_bs.vouchers = ["v_directors_cut"]
    st_bs.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 6000},
        "Big": {"key": "bl_big", "state": "Defeated", "chips_needed": 9000},
        "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 12000},
    }
    st_bs.jokers = [make_joker("j_photograph", index=1, sort_id=1), make_joker("j_hanging_chad", index=2, sort_id=2)]
    seen_rr_bosses: List[str] = []
    orig_abr = search_mod.apply_boss_reroll

    def _spy_abr(s: GameState, alt_b: str) -> Any:
        seen_rr_bosses.append(alt_b)
        return orig_abr(s, alt_b)

    monkeypatch.setattr(search_mod, "apply_boss_reroll", _spy_abr)
    ctx_b = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6)
    search_mod.solve_blind_select(st_bs, ctx=ctx_b)
    assert len(seen_rr_bosses) >= 18 and "bl_flint" in seen_rr_bosses and "bl_eye" in seen_rr_bosses, (
        f"solve_blind_select reroll_boss must evaluate full legal pool incl. bl_flint & bl_eye, got {len(seen_rr_bosses)}: {seen_rr_bosses}"
    )
    tag_boss_keys = [s.blind_choices["Boss"]["key"] for s in search_mod._tag_boss_states(st_bs, "bl_plant")]
    assert len(tag_boss_keys) >= 18 and "bl_flint" in tag_boss_keys and "bl_eye" in tag_boss_keys

    # 2a. dev_rounds == 0 (A8 Boss) NEVER triggers _br_max on v_hone or v_glow_up (even with affordable reroll + Buffoon/Standard packs)
    br_calls: List[Tuple[Tuple[str, ...], int, bool]] = []
    orig_ebr = search_mod._eval_boosters_and_reroll

    def _spy_ebr(s: GameState, *a: Any, **kw: Any) -> Any:
        br_calls.append((tuple(s.vouchers), int(s.money), bool(kw.get("allow_reroll", True))))
        for r in kw.get("shelf_roots", ()):
            br_calls.append((tuple(r[1].vouchers), int(r[1].money), bool(r[7])))
        return orig_ebr(s, *a, **kw)

    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_ebr)
    for vk in ("v_hone", "v_glow_up"):
        br_calls.clear()
        st_a8 = base_state(deck="b_yellow", ante=8, money=35, stake=8, state_name="SHOP")
        st_a8.round, st_a8.blind_on_deck, st_a8.reroll_cost = 23, "Boss", 5
        st_a8.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 400000}}
        st_a8.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
        st_a8.shop_vouchers = [ShopItem(index=1, sort_id=301, key=vk, set="Voucher", name=vk, cost=10)]
        st_a8.shop_boosters = [
            ShopItem(index=1, sort_id=302, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
            ShopItem(index=2, sort_id=303, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3),
        ]
        search_mod.solve_shop(st_a8, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2))
        assert not any(vk in vt for vt, _, _ in br_calls), f"dev_rounds==0 must NEVER expand _br_max for {vk}: {br_calls}"

    # 2b. dev_rounds > 0: v_hone booster trigger restricted to Buffoon/Standard (not Arcana when reroll unaffordable)
    st_h_arc = base_state(deck="b_yellow", ante=4, money=14, stake=3, state_name="SHOP")
    st_h_arc.reroll_cost = 5  # After $10 v_hone -> $4: cannot afford $5 reroll, CAN afford $4 pack!
    st_h_arc.shop_vouchers = [ShopItem(index=1, sort_id=301, key="v_hone", set="Voucher", name="Hone", cost=10)]
    st_h_arc.shop_boosters = [ShopItem(index=1, sort_id=302, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3)]
    ctx_v = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=2, reroll_draws=2)
    br_calls.clear()
    search_mod.solve_shop(st_h_arc, ctx=ctx_v)
    assert not any("v_hone" in vt for vt, _, _ in br_calls), f"v_hone must not trigger _br_max for Arcana-only pack when reroll unaffordable: {br_calls}"
    st_h_buf = copy.deepcopy(st_h_arc)
    st_h_buf.shop_boosters = [ShopItem(index=1, sort_id=302, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    br_calls.clear()
    search_mod.solve_shop(st_h_buf, ctx=ctx_v)
    assert any("v_hone" in vt for vt, _, _ in br_calls), f"v_hone must trigger _br_max for Buffoon pack at dev_rounds>0: {br_calls}"

    # 2c. allow_rr0=False symmetry on v_hone, v_telescope, v_omen_globe, and sb_c
    class _StrongShelfModel(BootstrapValueV0):
        def score_full(self, states: Any) -> Any:
            return np.array([0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.50 for s, _ in states], dtype=np.float32)
        def score_fast(self, states: Any) -> Any:
            return np.array([0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.50 for s in states], dtype=np.float32)

    ctx_sym = search_mod.V2SolverContext(model=_StrongShelfModel(), n_sim_samples=6, booster_draws=2, reroll_draws=2)
    for vk, bkey, bname in (
        ("v_hone", "p_buffoon_normal_1", "Buffoon Pack"),
        ("v_telescope", "p_celestial_normal_1", "Celestial Pack"),
        ("v_omen_globe", "p_arcana_normal_1", "Arcana Pack"),
    ):
        br_calls.clear()
        st_s = base_state(deck="b_yellow", ante=4, money=30, stake=3, state_name="SHOP")
        st_s.reroll_cost = 5
        st_s.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
        st_s.shop_vouchers = [ShopItem(index=1, sort_id=301, key=vk, set="Voucher", name=vk, cost=10)]
        st_s.shop_boosters = [ShopItem(index=1, sort_id=302, key=bkey, set="Booster", name=bname, cost=4, choose=1, extra=2)]
        search_mod.solve_shop(st_s, ctx=ctx_sym)
        v_calls = [(vt, m, ar) for vt, m, ar in br_calls if vk in vt]
        assert v_calls and all(ar is False for _, _, ar in v_calls), f"{vk} with allow_rr0=False must pass allow_reroll=False: {v_calls}"

    # v_telescope & v_omen_globe pass allow_reroll=False even when allow_rr0=True (neither modifies rerolls!)
    for vk, bkey, bname in (("v_telescope", "p_celestial_normal_1", "Celestial Pack"), ("v_omen_globe", "p_arcana_normal_1", "Arcana Pack")):
        br_calls.clear()
        st_no_shelf = base_state(deck="b_yellow", ante=4, money=30, stake=3, state_name="SHOP")
        st_no_shelf.reroll_cost = 5
        st_no_shelf.shop_vouchers = [ShopItem(index=1, sort_id=301, key=vk, set="Voucher", name=vk, cost=10)]
        st_no_shelf.shop_boosters = [ShopItem(index=1, sort_id=302, key=bkey, set="Booster", name=bname, cost=4, choose=1, extra=2)]
        search_mod.solve_shop(st_no_shelf, ctx=ctx_v)
        v_calls = [(vt, m, ar) for vt, m, ar in br_calls if vk in vt]
        assert v_calls and all(ar is False for _, _, ar in v_calls), f"{vk} must ALWAYS pass allow_reroll=False: {v_calls}"

    # sb_c passes allow_reroll=False when allow_rr0=False and base state already affords reroll (unlocks $8 booster only)
    br_calls.clear()
    st_sbc = base_state(deck="b_yellow", ante=4, money=6, stake=3, state_name="SHOP")
    st_sbc.reroll_cost = 5  # base $6 already affords $5 reroll, cannot afford $8 booster; selling $4 egg -> $10 unlocks booster
    st_sbc.jokers = [make_joker("j_egg", index=1, sort_id=1, sell_cost=4)]
    st_sbc.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)]
    st_sbc.shop_boosters = [ShopItem(index=1, sort_id=302, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4)]
    search_mod.solve_shop(st_sbc, ctx=ctx_sym)
    sbc_calls = [(vt, m, ar) for vt, m, ar in br_calls if m == 10]
    assert sbc_calls and all(ar is False for _, _, ar in sbc_calls), f"sb_c with allow_rr0=False & affordable reroll must pass allow_reroll=False: {sbc_calls}"

    # 2d. Review blocker 1: Ante 4 use c_hermit ($20->$34, boosters=[], rr_c=5) must NOT self-suppress allow_reroll;
    #     when another strictly-positive non_persistent item (j_cavendish) is on shelf, allow_reroll becomes False!
    br_calls.clear()
    st_h_solo = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="SHOP")
    st_h_solo.reroll_cost = 5
    st_h_solo.shop_jokers = [ShopItem(index=1, sort_id=303, key="c_hermit", set="Tarot", name="The Hermit", cost=3)]
    st_h_solo.shop_boosters = []
    search_mod.solve_shop(st_h_solo, ctx=ctx_v)
    h_solo_calls = [(vt, m, ar) for vt, m, ar in br_calls if m == 34]
    assert h_solo_calls and all(ar is True for _, _, ar in h_solo_calls), f"Solo c_hermit ($20->$34) must NOT self-suppress allow_reroll: {h_solo_calls}"

    br_calls.clear()
    st_h_cav = copy.deepcopy(st_h_solo)
    st_h_cav.shop_jokers.append(ShopItem(index=2, sort_id=304, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1))
    search_mod.solve_shop(st_h_cav, ctx=ctx_sym)
    h_cav_calls = [(vt, m, ar) for vt, m, ar in br_calls if m == 34]
    assert h_cav_calls and all(ar is False for _, _, ar in h_cav_calls), f"c_hermit alongside strong j_cavendish must pass allow_reroll=False: {h_cav_calls}"

    # 2e. Review blocker 2: Ante 8 Boss j_bootstraps + j_egg ($15) + c_temperance ($3) at $12 must buy_and_use c_temperance
    #     BEFORE selling j_egg, and sb_t must NOT run when allow_rr0=False!
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_triboulet", set="Joker", name="Triboulet", cost=4, rarity=4)])],
    )
    st_boot = base_state(deck="b_yellow", ante=8, money=12, stake=8, state_name="SHOP")
    st_boot.round, st_boot.blind_on_deck, st_boot.reroll_cost = 23, "Boss", 5
    st_boot.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 400000},
    }
    st_boot.hands["Pair"].level, st_boot.hands["Pair"].chips, st_boot.hands["Pair"].mult = 18, 265, 19
    st_boot.jokers = [
        make_joker("j_bootstraps", index=1, sort_id=1, sell_cost=4),
        make_joker("j_photograph", index=2, sort_id=2, sell_cost=4),
        make_joker("j_hanging_chad", index=3, sort_id=3, sell_cost=4),
        make_joker("j_duo", index=4, sort_id=4, sell_cost=4),
        make_joker("j_egg", index=5, sort_id=5, sell_cost=15),
    ]
    st_boot.shop_jokers = [ShopItem(index=1, sort_id=401, key="c_temperance", set="Tarot", name="Temperance", cost=3)]
    st_boot.shop_boosters = []
    br_calls.clear()
    dec_boot = search_mod.solve_shop(st_boot, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16, reroll_draws=4))
    temp_calls = [(vt, m, ar) for vt, m, ar in br_calls if m == 40]
    assert temp_calls and all(ar is True for _, _, ar in temp_calls), f"use c_temperance must NOT self-suppress (even with hold c_temperance): {br_calls}"
    assert not any(m == 27 for _, m, _ in br_calls), f"sb_t must NOT expand selling j_egg ($12->$27) when allow_rr0=False: {br_calls}"
    assert dec_boot.action == "buy_and_use" and dec_boot.reason == "use c_temperance", (
        f"A8 Boss j_bootstraps + j_egg ($15) + c_temperance ($3) at $12 must use c_temperance before selling j_egg, got {dec_boot}"
    )


def test_wave3_gm2_non_full_slot_sell_to_afford_blueprint_repro() -> None:
    """Wave 3 GM-2: 3/5 jokers [Card Sharp ($4), Raised Fist ($3), Splash ($2)] at $5 sells Raised Fist -> buys $8 Blueprint."""
    import numpy as np
    from balatro_ai.solver_v2.search import V2SolverContext, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _BpReproModel(BootstrapValueV0):
        def _v(self, s: GameState) -> float:
            ks = {j.key for j in s.jokers}
            if {"j_card_sharp", "j_blueprint"} <= ks:
                return 0.65
            if "j_blueprint" in ks:
                return 0.40
            if "j_card_sharp" in ks:
                return 0.30
            return 0.15

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._v(s) for s, _ in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([self._v(s) for s in states], dtype=np.float32)

    st = base_state(deck="b_yellow", ante=3, money=5, stake=8, state_name="SHOP")
    st.round, st.joker_slots, st.reroll_cost = 7, 5, 5
    st.jokers = [
        make_joker("j_card_sharp", index=1, sort_id=1, sell_cost=4),
        make_joker("j_raised_fist", index=2, sort_id=2, sell_cost=3),
        make_joker("j_splash", index=3, sort_id=3, sell_cost=2),
    ]
    st.shop_jokers = [ShopItem(index=1, sort_id=501, key="j_blueprint", set="Joker", name="Blueprint", cost=8, rarity=3)]
    st.shop_boosters = [ShopItem(index=1, sort_id=502, key="p_standard_jumbo_1", set="Booster", name="Jumbo Standard Pack", cost=6, choose=1, extra=5)]
    dec = solve_shop(st, ctx=V2SolverContext(model=_BpReproModel(), n_sim_samples=8, booster_draws=4, reroll_draws=4))
    assert dec.action == "sell_joker" and dec.index == 2 and dec.buy_after_sell_key == "j_blueprint", (
        f"Expected atomic sell Raised Fist -> buy j_blueprint, got {dec}"
    )


def test_wave3b_clean_gm2_no_neg_ev_reroll_suppression_and_exact_crn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 3B CleanGM2: (a) negative-EV shelf item + great booster NEVER triggers L355 reroll suppression or beats reroll/booster; (b) Buffoon b_nd==b_draws (not 2*b_draws); (c) special shelf_roots share exact full CRN reuse_d with b_plans."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")

    # (a) Negative-EV shelf item (-0.02, inside old k_gen=2 -0.05 window) + great booster + even better reroll
    class _NegShelfGreatPackModel(BootstrapValueV0):
        def _v(self, s: GameState) -> float:
            ks = {j.key for j in s.jokers}
            v = 0.50
            if "j_abstract" in ks:
                v -= 0.02  # strictly negative EV shelf item
            if "j_cavendish" in ks:
                v += 0.25  # great booster outcome
            if "j_blueprint" in ks:
                v += 0.40  # even better reroll outcome
            return min(0.98, max(0.05, v))

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._v(s) for s, _ in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([self._v(s) for s in states], dtype=np.float32)

    orig_sbo, orig_ssr = search_mod.sample_booster_outcomes, search_mod.sample_shop_refreshes
    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda s, b, n_draws=16: [(1.0 / max(1, n_draws), [{"index": 1, "set": "Joker", "key": "j_cavendish" if i == 0 else "j_splash", "name": "Cavendish" if i == 0 else "Splash", "rarity": 1, "can_select": True}]) for i in range(max(1, n_draws))],
    )
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_blueprint", set="Joker", name="Blueprint", cost=8, rarity=3)])],
    )
    st_neg = base_state(deck="b_yellow", ante=3, money=25, stake=3, state_name="SHOP")
    st_neg.round, st_neg.reroll_cost = 7, 5
    st_neg.hands["Pair"].level, st_neg.hands["Pair"].chips, st_neg.hands["Pair"].mult = 12, 175, 13
    st_neg.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_neg.shop_jokers = [ShopItem(index=1, sort_id=611, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1)]
    st_neg.shop_boosters = [ShopItem(index=1, sort_id=612, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    ctx_neg = search_mod.V2SolverContext(model=_NegShelfGreatPackModel(), n_sim_samples=6, booster_draws=16, reroll_draws=4)
    dec_rr = search_mod.solve_shop(st_neg, ctx=ctx_neg)
    assert dec_rr.action == "reroll", f"Negative-EV shelf item + great booster must NEVER suppress reroll at L355, got {dec_rr}"

    st_neg_norr = copy.deepcopy(st_neg)
    st_neg_norr.reroll_cost = 99
    dec_pk = search_mod.solve_shop(st_neg_norr, ctx=ctx_neg)
    assert dec_pk.action == "buy_booster" and dec_pk.index == 1, f"Negative-EV shelf item must NEVER beat great booster, got {dec_pk}"
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", orig_sbo)
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", orig_ssr)

    # (b) & (c): Buffoon uses exact b_draws=16 (not 32), and special shelf_roots (c_hermit, v_clearance_sale, sell_joker unlock, rental j_chaos, rental j_astronomer) share exact CRN draws!
    pack_calls: List[Tuple[str, int, Any, Any]] = []
    rr_calls: List[Tuple[int, Any, Any]] = []
    orig_spr = search_mod._sample_pack_rows
    orig_srr = search_mod._sample_refresh_rows

    def _spy_spr(s_open: GameState, b: ShopItem, n_draws: int, *a: Any, draws_ovr: Any = None, **kw: Any) -> Any:
        rows, draws = orig_spr(s_open, b, n_draws, *a, draws_ovr=draws_ovr, **kw)
        pack_calls.append((b.key, n_draws, draws_ovr, draws))
        return rows, draws

    def _spy_srr(s_ref: GameState, n_draws: int, *a: Any, draws_ovr: Any = None, **kw: Any) -> Any:
        rows, draws = orig_srr(s_ref, n_draws, *a, draws_ovr=draws_ovr, **kw)
        rr_calls.append((n_draws, draws_ovr, draws))
        return rows, draws

    monkeypatch.setattr(search_mod, "_sample_pack_rows", _spy_spr)
    monkeypatch.setattr(search_mod, "_sample_refresh_rows", _spy_srr)
    ctx_crn = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6, booster_draws=16, reroll_draws=4)

    # c_hermit + v_clearance_sale + rental j_chaos + rental j_astronomer on affordable Buffoon & Celestial packs
    st_crn = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="SHOP")
    st_crn.round, st_crn.reroll_cost = 7, 5
    st_crn.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_crn.shop_jokers = [
        ShopItem(index=1, sort_id=621, key="c_hermit", set="Tarot", name="The Hermit", cost=3),
        ShopItem(index=2, sort_id=622, key="j_chaos", set="Joker", name="Chaos the Clown", cost=1, rarity=1, rental=True),
        ShopItem(index=3, sort_id=623, key="j_astronomer", set="Joker", name="Astronomer", cost=1, rarity=2, rental=True),
    ]
    st_crn.shop_vouchers = [ShopItem(index=1, sort_id=624, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)]
    st_crn.shop_boosters = [
        ShopItem(index=1, sort_id=625, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
        ShopItem(index=2, sort_id=626, key="p_celestial_normal_1", set="Booster", name="Celestial Pack", cost=4, choose=1, extra=3),
    ]
    search_mod.solve_shop(st_crn, ctx=ctx_crn)
    base_buf = next(c for c in pack_calls if c[0] == "p_buffoon_normal_1" and c[2] is None)
    base_cel = next(c for c in pack_calls if c[0] == "p_celestial_normal_1" and c[2] is None)
    assert base_buf[1] == 16 and len(base_buf[3]) == 16, f"Buffoon pack must use b_draws=16 (not 2*b_draws=32), got nd={base_buf[1]}, len={len(base_buf[3])}"
    reused_buf = [c for c in pack_calls if c[0] == "p_buffoon_normal_1" and c[2] is not None]
    reused_cel = [c for c in pack_calls if c[0] == "p_celestial_normal_1" and c[2] is not None]
    assert len(reused_buf) >= 2 and all(c[2] is base_buf[3] and len(c[2]) == 16 for c in reused_buf), (
        f"c_hermit & v_clearance_sale must share exact 16-draw CRN reuse_d with b_plans (no r_cap=10 truncation): {[len(c[2]) for c in reused_buf]}"
    )
    assert len(reused_cel) >= 3 and all(c[2] is base_cel[3] and len(c[2]) == len(base_cel[3]) for c in reused_cel), (
        f"c_hermit, v_clearance_sale, & rental j_astronomer must share exact full CRN reuse_d: {[len(c[2]) for c in reused_cel]} vs {len(base_cel[3])}"
    )
    # Rental j_chaos shares exact CRN rr_draws0 when allow_rr0=True
    pack_calls.clear(); rr_calls.clear()
    st_ch = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="SHOP")
    st_ch.round, st_ch.reroll_cost = 7, 5
    st_ch.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_ch.shop_jokers = [ShopItem(index=1, sort_id=631, key="j_chaos", set="Joker", name="Chaos the Clown", cost=1, rarity=1, rental=True)]
    st_ch.shop_boosters = []
    search_mod.solve_shop(st_ch, ctx=ctx_crn)
    base_rr = next(c for c in rr_calls if c[1] is None)
    reused_rr = [c for c in rr_calls if c[1] is not None]
    assert reused_rr and all(c[1] is base_rr[2] for c in reused_rr), f"Rental j_chaos root must share exact CRN rr_draws0: {len(reused_rr)}"

    # sell_joker unlock root: base $5 affords $4 Buffoon (in crn_b) but not $8 Mega -> sell $4 egg unlocks $8 AND shares exact 16-draw CRN on $4 Buffoon
    pack_calls.clear()
    st_su = base_state(deck="b_yellow", ante=3, money=5, stake=8, state_name="SHOP")
    st_su.round, st_su.reroll_cost = 7, 99
    st_su.jokers = [make_joker("j_jolly", index=1, sort_id=1), make_joker("j_egg", index=2, sort_id=2, sell_cost=4)]
    st_su.shop_boosters = [
        ShopItem(index=1, sort_id=641, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),
        ShopItem(index=2, sort_id=642, key="p_arcana_mega_1", set="Booster", name="Mega Arcana Pack", cost=8, choose=2, extra=5),
    ]
    search_mod.solve_shop(st_su, ctx=ctx_crn)
    su_base_buf = next(c for c in pack_calls if c[0] == "p_buffoon_normal_1" and c[2] is None)
    su_reused_buf = [c for c in pack_calls if c[0] == "p_buffoon_normal_1" and c[2] is not None]
    assert su_reused_buf and all(c[2] is su_base_buf[3] and len(c[2]) == 16 for c in su_reused_buf), (
        f"sell_joker unlock root must share exact 16-draw CRN reuse_d with b_plans: {[len(c[2]) for c in su_reused_buf]}"
    )

    # FAST_SIM=1 fast_caps still caps reuse_d to 4 draws
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    pack_calls.clear()
    search_mod.solve_shop(st_su, ctx=ctx_crn)
    fc_reused = [c for c in pack_calls if c[0] == "p_buffoon_normal_1" and c[2] is not None]
    assert fc_reused and all(len(c[2]) == 4 for c in fc_reused), f"fast_caps must cap reuse_d at 4, got {[len(c[2]) for c in fc_reused]}"


def test_wave3b_clean_gm2_solve_pack_no_uncalibrated_vis_shop_flip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 3B CleanGM2: solve_pack at 4/5 jokers with strong j_acrobat/j_blueprint + outside shelf joker NEVER flips to pack_skip via uncalibrated V_fast, while cash-unlock continuation for remaining boosters stays intact."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # (a) 4/5 jokers with strong pack joker (j_acrobat & j_blueprint) + outside shelf joker whose raw V_fast is massively inflated
    class _UncalibratedVFastModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            vals = []
            for s, _ in pairs:
                ks = {j.key for j in s.jokers}
                if "j_acrobat" in ks or "j_blueprint" in ks:
                    vals.append(0.82)
                elif "j_splash" in ks:
                    vals.append(0.52)
                else:
                    vals.append(0.50)
            return np.array(vals, dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            # Uncalibrated V_fast hallucinates +0.45 for outside j_splash (which only 4/5 pack_skip can buy without swap!)
            return np.array([0.95 if any(j.key == "j_splash" for j in s.jokers) else 0.50 for s in states], dtype=np.float32)

    ctx_u = search_mod.V2SolverContext(model=_UncalibratedVFastModel(), n_sim_samples=8)
    for ante, rnd, pkey, pname, rar in (
        (8, 22, "j_acrobat", "Acrobat", 2),
        (4, 10, "j_blueprint", "Blueprint", 3),
    ):
        st = base_state(deck="b_yellow", ante=ante, money=12, stake=8, state_name="BUFFOON_PACK")
        st.round, st.joker_slots, st.pack_choices_left = rnd, 5, 1
        st.blind_on_deck = "Big"
        st.hands["Pair"].level, st.hands["Pair"].chips, st.hands["Pair"].mult = 14, 205, 15
        st.jokers = [
            make_joker("j_photograph", index=1, sort_id=1),
            make_joker("j_hanging_chad", index=2, sort_id=2),
            make_joker("j_duo", index=3, sort_id=3),
            make_joker("j_cavendish", index=4, sort_id=4),
        ]
        st.pack_cards = [{"index": 1, "set": "Joker", "key": pkey, "name": pname, "rarity": rar, "can_select": True}]
        ctx_u._shop_id = (0, rnd)
        ctx_u._shop_rem_jokers = (ShopItem(index=1, sort_id=701, key="j_splash", set="Joker", name="Splash", cost=3, rarity=1),)
        ctx_u._shop_rem_vouchers = ()
        ctx_u._shop_rem_boosters = ()
        pdec = search_mod.solve_pack(st, ctx=ctx_u)
        assert pdec.action == "pack_select" and pdec.index == 1, (
            f"4/5 solve_pack with strong {pkey} must NEVER flip to pack_skip via uncalibrated V_fast on outside shelf joker, got {pdec}"
        )

    # (b) Cash-unlock continuation in solve_pack (L416-423) for remaining shop booster STILL works!
    class _RemBoosterUnlockModel(BootstrapValueV0):
        def _v(self, s: GameState) -> float:
            return 0.40 + (0.35 if any(j.key == "j_cavendish" for j in s.jokers) else 0.0) + (0.04 if any(c.enhancement == "m_wild" for c in s.full_deck) else 0.0)

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._v(s) for s, _ in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([self._v(s) for s in states], dtype=np.float32)

    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "can_select": True}])],
    )
    st_cu = base_state(deck="b_yellow", ante=3, money=2, stake=8, state_name="ARCANA_PACK")
    st_cu.round, st_cu.pack_choices_left, st_cu.reroll_cost = 7, 1, 99
    st_cu.jokers = [make_joker("j_jolly", index=1, sort_id=1, sell_cost=4)]
    st_cu.hand = [make_card("King", "Spades", index=1, sort_id=st_cu.full_deck[0].sort_id)]
    st_cu.pack_cards = [
        {"index": 1, "set": "Tarot", "key": "c_lovers", "name": "The Lovers", "can_select": True},
        {"index": 2, "set": "Tarot", "key": "c_temperance", "name": "Temperance", "can_select": True},
    ]
    ctx_cu = search_mod.V2SolverContext(model=_RemBoosterUnlockModel(), n_sim_samples=8, booster_draws=2, reroll_draws=2)
    ctx_cu._shop_id = (0, 7)
    ctx_cu._shop_rem_boosters = (ShopItem(index=2, sort_id=702, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2),)
    pdec_cu = search_mod.solve_pack(st_cu, ctx=ctx_cu)
    assert pdec_cu.action == "pack_select" and pdec_cu.index == 2, f"solve_pack cash-unlock continuation must still pick c_temperance to afford remaining $4 Buffoon Pack, got {pdec_cu}"


def test_wave3_gm9_b6_small_big_directors_cut_reservation() -> None:
    """Wave 3 GM-9 B6: A8 Big shop with v_directors_cut & Violet Vessel preserves _boss_rr_min_cash via future Boss-reroll Bellman."""
    import numpy as np
    from balatro_ai.solver_v2.search import V2SolverContext, _eval_j_full_batch, solve_shop
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    class _BossAwareModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            return np.array([min(0.95, 0.70 * float(c.p_boss) + 0.03 * int(s.hands["Pair"].level)) for s, c in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.full(len(states), 0.50, dtype=np.float32)

    st = base_state(deck="b_yellow", ante=8, money=12, stake=8, state_name="SHOP")
    st.round, st.blind_on_deck, st.reroll_cost = 22, "Big", 99
    st.vouchers = ["v_directors_cut"]
    st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"key": "bl_big", "state": "Select", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Upcoming", "chips_needed": 1200000},
    }
    st.hands["Pair"].level, st.hands["Pair"].chips, st.hands["Pair"].mult = 12, 175, 13
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, rental=True),
        make_joker("j_hanging_chad", index=2, sort_id=2, rental=True),
        make_joker("j_duo", index=3, sort_id=3),
        make_joker("j_cavendish", index=4, sort_id=4),
    ]
    st.shop_jokers = [ShopItem(index=1, sort_id=801, key="c_mercury", set="Planet", name="Mercury", cost=3)]
    st.shop_boosters = []
    ctx = V2SolverContext(model=_BossAwareModel(), n_sim_samples=12)
    jf_12, jfi_12, c_12 = _eval_j_full_batch([st], ctx, 12, shop_batch=True)
    assert c_12[0].p_boss < 0.92 and jf_12[0] > jfi_12[0] + 0.05, (
        f"A8 Big with v_directors_cut & Violet Vessel must get future Boss-reroll boost: full={jf_12[0]:.4f} vs fight={jfi_12[0]:.4f}"
    )
    dec = solve_shop(st, ctx=ctx)
    assert dec.action == "next_round", f"A8 Big must protect DC $10 reserve against $3 c_mercury dropping below _boss_rr_min_cash, got {dec}"


def test_wave3_gm10_retcon_k_reroll_and_perkeo_exit_valuation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 3 GM-10: v_retcon k-reroll optimal stopping beats 1-reroll mean; j_perkeo protects sole c_hermit and de-dilutes junk Tarot."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # (a) v_retcon k-reroll Bellman beats 1-reroll v_directors_cut mean on bimodal alt-boss pool
    class _BimodalBossModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            vals = []
            for s, _ in pairs:
                bk = str((s.blind_choices.get("Boss") or {}).get("key") or "")
                vals.append(0.90 if bk == "bl_goad" else (0.10 if bk == "bl_flint" else 0.20))
            return np.array(vals, dtype=np.float32)

    monkeypatch.setattr(search_mod, "_alt_boss_pool", lambda s, cur, cap=None: ["bl_goad", "bl_flint"])
    st_dc = base_state(deck="b_yellow", ante=5, money=35, stake=8, state_name="BLIND_SELECT")
    st_dc.round, st_dc.blind_on_deck = 14, "Boss"
    st_dc.vouchers = ["v_directors_cut"]
    st_dc.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_plant", "name": "The Plant", "state": "Select", "chips_needed": 60000}}
    st_dc.hands["Pair"].level, st_dc.hands["Pair"].chips, st_dc.hands["Pair"].mult = 8, 115, 9
    st_dc.jokers = [make_joker("j_photograph", index=1), make_joker("j_hanging_chad", index=2), make_joker("j_duo", index=3)]
    st_ret = copy.deepcopy(st_dc); st_ret.vouchers = ["v_directors_cut", "v_retcon"]
    ctx_r = search_mod.V2SolverContext(model=_BimodalBossModel(), n_sim_samples=8)
    j_dc, _, _ = search_mod._eval_j_full_batch([st_dc], ctx_r, 8, shop_batch=True)
    j_ret, _, _ = search_mod._eval_j_full_batch([st_ret], ctx_r, 8, shop_batch=True)
    assert j_ret[0] > j_dc[0] + 0.05, f"v_retcon 3-reroll Bellman must strictly exceed 1-reroll DC mean: ret={j_ret[0]:.4f} vs dc={j_dc[0]:.4f}"

    # (b) j_perkeo protects sole c_hermit AND sells junk c_lovers to de-dilute Perkeo RNG
    class _PerkeoCopyModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            return np.array([
                min(0.95, 0.25 + (0.20 if any(j.key == "j_cavendish" for j in s.jokers) else 0.0) + (0.10 if any(j.key == "j_perkeo" for j in s.jokers) else 0.0) + 0.005 * int(s.money) + 0.18 * sum(1 for c in s.consumables if c.key == "c_hermit") + 0.01 * sum(1 for c in s.consumables if c.key != "c_hermit"))
                for s, _ in pairs
            ], dtype=np.float32)

    st_pk1 = base_state(deck="b_yellow", ante=4, money=20, stake=3, state_name="SHOP")
    st_pk1.round, st_pk1.reroll_cost = 10, 99
    st_pk1.jokers = [make_joker("j_perkeo", index=1, sort_id=1), make_joker("j_cavendish", index=2, sort_id=2)]
    st_pk1.consumables = [ConsumableCard(index=1, sort_id=10, key="c_hermit", set="Tarot", name="The Hermit", can_use=True)]
    ctx_pk = search_mod.V2SolverContext(model=_PerkeoCopyModel(), n_sim_samples=8)
    dec_pk1 = search_mod.solve_shop(st_pk1, ctx=ctx_pk)
    assert dec_pk1.action == "next_round", f"j_perkeo must protect sole c_hermit instead of burning it, got {dec_pk1}"

    st_pk2 = copy.deepcopy(st_pk1)
    st_pk2.consumables.append(ConsumableCard(index=2, sort_id=11, key="c_lovers", set="Tarot", name="The Lovers", min_highlighted=1, max_highlighted=1, sell_cost=1))
    dec_pk2 = search_mod.solve_shop(st_pk2, ctx=ctx_pk)
    assert dec_pk2.action == "sell_consumable" and dec_pk2.index == 2, f"j_perkeo must sell junk c_lovers to de-dilute c_hermit copy, got {dec_pk2}"


def test_wave3_gm9_b4_mega_pack_pick2_and_ankh_multi_sell() -> None:
    """Wave 3 GM-9 B4: Mega Spectral c_wraith->c_immolate ordering, Mega Buffoon pair, and c_ankh multi-sell down to 1 carry."""
    import numpy as np
    from balatro_ai.solver_v2.search import V2SolverContext, solve_pack
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # (a) Mega Spectral [c_wraith, c_immolate] picks c_wraith FIRST so c_immolate gives +$20 after $0 reset
    class _CashRareModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            return np.array([min(0.95, 0.25 + 0.15 * len(s.jokers) + 0.015 * int(s.money)) for s, _ in pairs], dtype=np.float32)

    st_wi = base_state(deck="b_yellow", ante=3, money=2, stake=3, state_name="SPECTRAL_PACK")
    st_wi.round, st_wi.pack_choices_left = 7, 2
    st_wi.hand = [make_card(r, "Spades", index=i + 1, sort_id=st_wi.full_deck[i].sort_id) for i, r in enumerate(("2", "3", "4", "5", "6", "7", "8", "9"))]
    st_wi.pack_cards = [
        {"index": 1, "set": "Spectral", "key": "c_wraith", "name": "Wraith", "can_select": True},
        {"index": 2, "set": "Spectral", "key": "c_immolate", "name": "Immolate", "can_select": True},
    ]
    dec_wi = solve_pack(st_wi, ctx=V2SolverContext(model=_CashRareModel(), n_sim_samples=6))
    assert dec_wi.action == "pack_select" and dec_wi.index == 1, f"Mega Spectral [c_wraith, c_immolate] must pick c_wraith first, got {dec_wi}"

    # (b) Mega Buffoon Pick-2 selects one of the synergistic Photo+Chad pair over higher standalone flat joker
    class _PhotoChadPairModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            vals = []
            for s, _ in pairs:
                ks = {j.key for j in s.jokers}
                v = 0.20 + (0.55 if {"j_photograph", "j_hanging_chad"} <= ks else (0.15 if "j_abstract" in ks else 0.05 * len(ks)))
                vals.append(v)
            return np.array(vals, dtype=np.float32)

    st_mb = base_state(deck="b_yellow", ante=3, money=10, stake=3, state_name="BUFFOON_PACK")
    st_mb.round, st_mb.pack_choices_left = 7, 2
    st_mb.pack_cards = [
        {"index": 1, "set": "Joker", "key": "j_abstract", "name": "Abstract Joker", "rarity": 1, "can_select": True},
        {"index": 2, "set": "Joker", "key": "j_photograph", "name": "Photograph", "rarity": 1, "can_select": True},
        {"index": 3, "set": "Joker", "key": "j_hanging_chad", "name": "Hanging Chad", "rarity": 1, "can_select": True},
        {"index": 4, "set": "Joker", "key": "j_splash", "name": "Splash", "rarity": 1, "can_select": True},
    ]
    dec_mb = solve_pack(st_mb, ctx=V2SolverContext(model=_PhotoChadPairModel(), n_sim_samples=6))
    assert dec_mb.action == "pack_select" and dec_mb.index in (2, 3), f"Mega Buffoon must pick Photo/Chad pair, got {dec_mb}"

    # (c) c_ankh multi-sell down to 1 carry (3 non-eternals: Cavendish + 2 junk -> sells junk to isolate Cavendish!)
    class _DoubleCavModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            return np.array([
                0.85 if sum(1 for j in s.jokers if j.key == "j_cavendish") >= 2 else (0.45 if any(j.key == "j_cavendish" for j in s.jokers) else 0.10)
                for s, _ in pairs
            ], dtype=np.float32)

    st_ak = base_state(deck="b_yellow", ante=5, money=15, stake=3, state_name="SPECTRAL_PACK")
    st_ak.round, st_ak.pack_choices_left = 13, 1
    st_ak.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1, sell_cost=4),
        make_joker("j_joker", index=2, sort_id=2, sell_cost=1),
        make_joker("j_splash", index=3, sort_id=3, sell_cost=2),
    ]
    st_ak.pack_cards = [{"index": 1, "set": "Spectral", "key": "c_ankh", "name": "Ankh", "can_select": True}]
    dec_ak = solve_pack(st_ak, ctx=V2SolverContext(model=_DoubleCavModel(), n_sim_samples=8))
    assert dec_ak.action == "sell_joker" and dec_ak.index in (2, 3), f"c_ankh must multi-sell junk joker to isolate j_cavendish, got {dec_ak}"


def test_wave3_review_fixes_1_to_5_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 3A review regressions: #1 no err_map booster inflation, #2 Perishable b_idx & no double-tick, #3 tag_coupon 5/5 swap, #4 dead Small/Big p_next=0 & SELECTING_HAND skip, #5 tag_juggle +3 not +6."""
    import numpy as np
    import balatro_ai.solver_v2.search as search_mod
    from balatro_ai.solver_v2.fast_sim import CombatStats
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    # #1: Photo($5)+Chad($4) at $9 must beat $4 Buffoon Pack (no err_map u2 double-count inflating pack skip->Photo)
    class _PhotoChadNoErrMapModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            out = []
            for s, _ in pairs:
                ks = {j.key for j in s.jokers}
                out.append(0.85 if {"j_photograph", "j_hanging_chad"} <= ks else (0.55 if "j_photograph" in ks else (0.50 if "j_hanging_chad" in ks else 0.35)))
            return np.array(out, dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            out = []
            for s in states:
                ks = {j.key for j in s.jokers}
                out.append(0.75 if {"j_photograph", "j_hanging_chad"} <= ks else (0.45 if "j_photograph" in ks else (0.40 if "j_hanging_chad" in ks else (0.37 if "j_splash" in ks else 0.35))))
            return np.array(out, dtype=np.float32)

    orig_sbo = search_mod.sample_booster_outcomes
    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Joker", "key": "j_splash", "name": "Splash", "rarity": 1, "can_select": True}])],
    )
    st_pc = base_state(deck="b_yellow", ante=3, money=9, stake=8, state_name="SHOP")
    st_pc.round, st_pc.reroll_cost = 7, 99
    st_pc.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_pc.shop_jokers = [
        ShopItem(index=1, sort_id=901, key="j_photograph", set="Joker", name="Photograph", cost=5, rarity=1),
        ShopItem(index=2, sort_id=902, key="j_hanging_chad", set="Joker", name="Hanging Chad", cost=4, rarity=1),
    ]
    st_pc.shop_boosters = [ShopItem(index=1, sort_id=903, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)]
    dec_pc = search_mod.solve_shop(st_pc, ctx=search_mod.V2SolverContext(model=_PhotoChadNoErrMapModel(), n_sim_samples=8, booster_draws=2, reroll_draws=2))
    assert dec_pc.action == "buy_joker" and dec_pc.index in (1, 2), f"Photo+Chad must beat $4 Buffoon Pack (no err_map leak), got {dec_pc}"
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", orig_sbo)

    # #2: Perishable -1 tick in _eval_deferred_tag anchors at scores[b_idx] AND _eval_win_shop does NOT double-tick
    class _PerishTagModel(BootstrapValueV0):
        def _v(self, s: GameState) -> float:
            live = sum(1 for j in s.jokers if not j.debuff)
            return min(0.95, 0.25 + 0.15 * live + (0.10 if any(j.key == "j_cavendish" for j in s.jokers) else 0.0))

        def score_fast(self, states: Any) -> Any:
            return np.array([self._v(s) for s in states], dtype=np.float32)

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._v(s) for s, _ in pairs], dtype=np.float32)

    orig_stj = search_mod.sample_tag_jokers
    seen_tallies: List[Tuple[int, bool]] = []

    def _spy_stj(s: GameState, tag_key: str, **kw: Any) -> List[ShopItem]:
        for j in s.jokers:
            if j.perishable:
                seen_tallies.append((int(j.perish_tally or 0), bool(j.debuff)))
        return [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=0, rarity=1)]

    monkeypatch.setattr(search_mod, "sample_tag_jokers", _spy_stj)
    st_per = base_state(deck="b_yellow", ante=5, money=15, stake=8, state_name="BLIND_SELECT")
    st_per.round, st_per.blind_on_deck = 14, "Boss"
    st_per.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_hook", "state": "Select", "chips_needed": 30000}}
    pj = make_joker("j_jolly", index=1, sort_id=1, perishable=True)
    pj.perish_tally = 1
    st_per.jokers = [pj, make_joker("j_duo", index=2, sort_id=2)]
    ctx_per = search_mod.V2SolverContext(model=_PerishTagModel(), n_sim_samples=6, reroll_draws=4)
    dummy_c = CombatStats(0.95, 40000.0, 50000.0, 2.0, 0.95, 40000.0, 50000.0, 0.5, 0.2, False, 30000.0, 30000.0)
    j_per_tag = search_mod._eval_deferred_tag(st_per, "tag_rare", 1, 0.55, ctx_per, {}, p_sk=0.95, c_sk=dummy_c)
    assert seen_tallies == [(0, True)], f"Big-skip _eval_deferred_tag(c_sk!=None) must tick 1-tally Perishable once: {seen_tallies}"
    assert j_per_tag > 0.55 + 0.15, f"Perishable post-tick base_s=scores[b_idx] must credit tag_rare gain, got {j_per_tag:.4f}"
    seen_tallies.clear()
    st_per_win = copy.deepcopy(st_per)
    st_per_win.tags = ["tag_rare"]
    search_mod._eval_win_shop(st_per_win, 0.55, ctx_per, {})
    assert seen_tallies == [(1, False)], f"_eval_win_shop must NOT double-tick Perishable (c_sk=None): {seen_tallies}"
    monkeypatch.setattr(search_mod, "sample_tag_jokers", orig_stj)

    # #3: tag_coupon evaluates $0 Cavendish swap at 5/5 full slots
    class _CavSwapModel(BootstrapValueV0):
        def _v(self, s: GameState) -> float:
            return 0.85 if any(j.key == "j_cavendish" for j in s.jokers) else 0.40

        def score_fast(self, states: Any) -> Any:
            return np.array([self._v(s) for s in states], dtype=np.float32)

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._v(s) for s, _ in pairs], dtype=np.float32)

    orig_ssr = search_mod.sample_shop_refreshes
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_cavendish", set="Joker", name="Cavendish", cost=4, rarity=1)])])
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Default", "rank_id": 2, "suit": "Clubs", "can_select": True}])])
    st_cp5 = base_state(deck="b_yellow", ante=5, money=0, stake=8, state_name="BLIND_SELECT")
    st_cp5.round, st_cp5.joker_slots = 13, 5
    st_cp5.jokers = [make_joker(k, index=i + 1, sort_id=i + 1) for i, k in enumerate(("j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy"))]
    j_cp5 = search_mod._eval_deferred_tag(st_cp5, "tag_coupon", 1, 0.40, search_mod.V2SolverContext(model=_CavSwapModel(), n_sim_samples=6, booster_draws=4), {}, p_sk=0.95)
    assert j_cp5 > 0.65, f"tag_coupon at 5/5 full slots must evaluate $0 Cavendish swap, got {j_cp5:.4f}"
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", orig_ssr)
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", orig_sbo)

    # #4: Small/Big dead state p_next=0.0 with noisy rc.p_next>0 stays 0.0, and SELECTING_HAND skips future boss-reroll sims
    orig_ec = search_mod.evaluate_combat
    orig_pbr = search_mod._preview_boss_reroll_future
    pbr_calls = 0

    def _spy_pbr(s: GameState, alt_b: str) -> Any:
        nonlocal pbr_calls
        pbr_calls += 1
        return orig_pbr(s, alt_b)

    def _noisy_dead_ec(s: GameState, *a: Any, **kw: Any) -> CombatStats:
        bk = str(((s.blind_choices or {}).get("Boss") or {}).get("key") or "")
        if bk == "bl_final_vessel":
            return CombatStats(0.0, 100.0, 200.0, 0.0, 0.0, 100.0, 200.0, 0.01, 0.01, True, 150000.0, 1200000.0)
        return CombatStats(0.08, 100.0, 200.0, 0.0, 0.90, 500000.0, 600000.0, 0.8, 0.5, False, 150000.0, 400000.0)

    monkeypatch.setattr(search_mod, "_preview_boss_reroll_future", _spy_pbr)
    monkeypatch.setattr(search_mod, "evaluate_combat", _noisy_dead_ec)
    st_dead = base_state(deck="b_yellow", ante=8, money=25, stake=8, state_name="SHOP")
    st_dead.round, st_dead.blind_on_deck, st_dead.vouchers = 22, "Big", ["v_directors_cut"]
    st_dead.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"key": "bl_big", "state": "Select", "chips_needed": 150000}, "Boss": {"key": "bl_final_vessel", "state": "Upcoming", "chips_needed": 1200000}}
    jf_dead, _, _ = search_mod._eval_j_full_batch([st_dead], search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6), 6, shop_batch=True)
    assert pbr_calls > 0 and jf_dead[0] < 1e-4, f"Dead Big state (p_next=0) must NOT receive noisy rc.p_next lift, got {jf_dead[0]:.5f}"
    pbr_calls = 0
    st_inhand = copy.deepcopy(st_dead)
    st_inhand.state_name = "SELECTING_HAND"
    search_mod._eval_j_full_batch([st_inhand], search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=6), 6, shop_batch=True)
    assert pbr_calls == 0, f"SELECTING_HAND must skip future boss-reroll sims, got {pbr_calls}"
    monkeypatch.setattr(search_mod, "evaluate_combat", orig_ec)
    monkeypatch.setattr(search_mod, "_preview_boss_reroll_future", orig_pbr)

    # #5: tag_juggle gives +3 hand size (NOT +6 double-count), and c_sk0 has 0 tag_juggle in tags
    eff_hs_seen: List[Tuple[int, int]] = []

    def _spy_juggle_ec(s: GameState, *a: Any, **kw: Any) -> CombatStats:
        eff_hs_seen.append((int(s.hand_size or 8), s.tags.count("tag_juggle")))
        return orig_ec(s, *a, **kw)

    monkeypatch.setattr(search_mod, "evaluate_combat", _spy_juggle_ec)
    st_jug = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="BLIND_SELECT")
    st_jug.round, st_jug.hand_size, st_jug.blind_on_deck = 7, 8, "Small"
    st_jug.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 2000, "tag_key": "tag_juggle"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 3000},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 4000},
    }
    st_jug.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    search_mod.solve_blind_select(st_jug, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8))
    monkeypatch.setattr(search_mod, "evaluate_combat", orig_ec)
    assert any(hs == 11 and jc == 0 for hs, jc in eff_hs_seen), f"tag_juggle must evaluate hand_size=11 with 0 tag_juggle in tags, saw {eff_hs_seen}"
    assert all(hs + 3 * jc <= 11 for hs, jc in eff_hs_seen), f"tag_juggle must NEVER double-count +6 hand size (>11), saw {eff_hs_seen}"

    # #6a: V_fast(X) > J_full(X) with useless $4 Standard Pack must NOT trigger skip_i / V_fast arbitrage over next_round or buy_joker
    class _FastOverFullArbModel(BootstrapValueV0):
        def score_full(self, pairs: Any) -> Any:
            return np.array([0.42 if any(j.key == "j_abstract" for j in s.jokers) else 0.50 for s, _ in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([0.72 if any(j.key == "j_abstract" for j in s.jokers) else (0.44 if len(s.full_deck) > 52 else 0.45) for s in states], dtype=np.float32)

    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: [(1.0, [{"index": 1, "set": "Default", "rank_id": 2, "suit": "Clubs", "can_select": True}])])
    st_arb = base_state(deck="b_yellow", ante=3, money=12, stake=8, state_name="SHOP")
    st_arb.round, st_arb.reroll_cost = 7, 99
    st_arb.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_arb.shop_jokers = [ShopItem(index=1, sort_id=921, key="j_abstract", set="Joker", name="Abstract Joker", cost=4, rarity=1)]
    st_arb.shop_boosters = [ShopItem(index=1, sort_id=922, key="p_standard_normal_1", set="Booster", name="Standard Pack", cost=4, choose=1, extra=3)]
    dec_arb = search_mod.solve_shop(st_arb, ctx=search_mod.V2SolverContext(model=_FastOverFullArbModel(), n_sim_samples=8, booster_draws=2, reroll_draws=2))
    assert dec_arb.action == "next_round", f"V_fast(X)>J_full(X) with useless $4 Standard Pack must NOT arbitrage buy_booster, got {dec_arb}"

    # #6b: Special shelf_root v_clearance_sale ($10) + Mega Celestial Pack ($8->$6) evaluates Mega Pick-2 cleanly via r_m_list
    class _ClearanceMegaCelModel(BootstrapValueV0):
        def _v(self, s: GameState) -> float:
            lv_sum = int(s.hands["Pair"].level) + int(s.hands["Three of a Kind"].level)
            return min(0.95, 0.30 + (0.04 if "v_clearance_sale" in s.vouchers else 0.0) + 0.06 * (lv_sum - 2) + 0.003 * int(s.money))

        def score_full(self, pairs: Any) -> Any:
            return np.array([self._v(s) for s, _ in pairs], dtype=np.float32)

        def score_fast(self, states: Any) -> Any:
            return np.array([self._v(s) for s in states], dtype=np.float32)

    monkeypatch.setattr(
        search_mod,
        "sample_booster_outcomes",
        lambda s, b, n_draws=16: [(1.0, [
            {"index": 1, "set": "Planet", "key": "c_mercury", "name": "Mercury", "can_select": True},
            {"index": 2, "set": "Planet", "key": "c_venus", "name": "Venus", "can_select": True},
        ])],
    )
    st_mc = base_state(deck="b_yellow", ante=3, money=16, stake=3, state_name="SHOP")
    st_mc.round, st_mc.reroll_cost = 7, 99
    st_mc.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_mc.shop_vouchers = [ShopItem(index=1, sort_id=931, key="v_clearance_sale", set="Voucher", name="Clearance Sale", cost=10)]
    st_mc.shop_boosters = [ShopItem(index=1, sort_id=932, key="p_celestial_mega_1", set="Booster", name="Mega Celestial Pack", cost=8, choose=2, extra=5)]
    dec_mc = search_mod.solve_shop(st_mc, ctx=search_mod.V2SolverContext(model=_ClearanceMegaCelModel(), n_sim_samples=8, booster_draws=2, reroll_draws=2))
    assert dec_mc.action == "buy_voucher" and dec_mc.index == 1, f"v_clearance_sale + Mega Celestial Pack must buy v_clearance_sale first via Mega Pick-2 special root, got {dec_mc}"
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", orig_sbo)








