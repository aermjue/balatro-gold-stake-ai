"""Comprehensive integration tests for V4 solver wiring across env.py, hand_solver.py, runner.py, and run_live_cluster_bench.py."""
from __future__ import annotations

import copy
import importlib.util
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from balatro_ai.client import BridgeError
from balatro_ai.engine.cards import (
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
    ShopItem,
)
from balatro_ai.runner import run_one_game
from balatro_ai.sim.env import HeadlessBalatroClient, run_headless_game
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    A_MAX_V4,
    DEC_CTX_V4,
    encode_decision_and_actions_v4,
    enumerate_macro_actions_v4,
)
from balatro_ai.solver_v4.bellman_combat import (
    compute_blind_shadow_prices,
    shadow_weights_for_hand_solver,
)
from balatro_ai.solver_v4.gpu_server_v4 import CPULiveV4Ensemble
from balatro_ai.solver_v4.net_v4 import BalatroV4Net, save_v4_model
from balatro_ai.solver_v4.search_v4 import V4SearchResult, V4SolverContext
from balatro_ai.tests.conftest import base_state as _conftest_base_state


def _load_bench_module() -> Any:
    bench_path = Path(__file__).resolve().parents[2] / "scripts" / "run_live_cluster_bench.py"
    spec = importlib.util.spec_from_file_location("run_live_cluster_bench_v4_mod", str(bench_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_card(
    idx: int,
    rank: str,
    rank_id: int,
    suit: str,
    base_chips: int,
    *,
    enhancement: str = "none",
    seal: Optional[str] = None,
    edition: Optional[str] = None,
) -> PlayingCard:
    return PlayingCard(
        index=idx,
        sort_id=100 + idx,
        rank=rank,
        rank_id=rank_id,
        suit=suit,
        base_chips=base_chips,
        enhancement=enhancement,
        seal=seal,
        edition=edition,
    )


def _make_base_hands() -> Dict[str, HandInfo]:
    return {
        "High Card": HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=0, visible=True),
        "Pair": HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=5, visible=True),
        "Two Pair": HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=0, visible=True),
        "Three of a Kind": HandInfo(name="Three of a Kind", level=1, chips=30, mult=3, l_chips=20, l_mult=2, played=0, visible=True),
        "Straight": HandInfo(name="Straight", level=1, chips=30, mult=4, l_chips=30, l_mult=3, played=0, visible=True),
        "Flush": HandInfo(name="Flush", level=1, chips=35, mult=4, l_chips=15, l_mult=2, played=0, visible=True),
        "Full House": HandInfo(name="Full House", level=1, chips=40, mult=4, l_chips=25, l_mult=2, played=0, visible=True),
        "Four of a Kind": HandInfo(name="Four of a Kind", level=1, chips=60, mult=7, l_chips=30, l_mult=3, played=0, visible=True),
        "Straight Flush": HandInfo(name="Straight Flush", level=1, chips=100, mult=8, l_chips=40, l_mult=4, played=0, visible=True),
    }


def _make_v4_deep128_net() -> BalatroV4Net:
    net = BalatroV4Net.from_preset("v4_deep128")
    net.eval()
    return net


def _make_scripted_state(
    state_name: str,
    *,
    ante: int = 2,
    rnd: int = 4,
    money: int = 12,
    jokers: Optional[List[JokerCard]] = None,
    joker_slots: int = 5,
    consumables: Optional[List[ConsumableCard]] = None,
    consumable_slots: int = 2,
    shop_jokers: Optional[List[ShopItem]] = None,
    hand: Optional[List[PlayingCard]] = None,
    pack_cards: Optional[List[Dict[str, Any]]] = None,
    vouchers: Optional[List[str]] = None,
    blind_on_deck: str = "Small",
    boss_key: str = "bl_plant",
    boss_name: str = "The Plant",
    blind_key: str = "bl_small",
    blind_name: str = "Small Blind",
    blind_boss: bool = False,
    chips_needed: int = 800,
    won: bool = False,
) -> GameState:
    default_hand = hand if hand is not None else [
        _make_card(1, "Ace", 14, "Spades", 11),
        _make_card(2, "Ace", 14, "Hearts", 11),
        _make_card(3, "7", 7, "Clubs", 7),
        _make_card(4, "5", 5, "Diamonds", 5),
        _make_card(5, "3", 3, "Clubs", 3),
    ]
    st = _conftest_base_state(deck="b_yellow", ante=ante, money=money, stake=8, state_name=state_name)
    st.round = rnd
    st.joker_slots = joker_slots
    st.consumable_slots = consumable_slots
    st.hands_left = 4
    st.discards_left = 2
    st.hand_size = 8
    st.chips = 0.0
    st.won = won
    st.blind_on_deck = blind_on_deck
    st.blind = BlindInfo(name=blind_name, key=blind_key, chips_needed=chips_needed, boss=blind_boss, disabled=False)
    st.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "tag_key": "tag_investment", "chips_needed": 800},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "tag_key": "tag_economy", "chips_needed": 1200},
        "Boss": {"key": boss_key, "name": boss_name, "state": "Upcoming", "tag_key": None, "chips_needed": 1600},
    }
    st.jokers = list(jokers or [])
    st.consumables = list(consumables or [])
    st.shop_jokers = list(shop_jokers or [])
    st.hand = list(default_hand)
    st.full_deck = list(default_hand)
    st.remaining_deck = list(default_hand)
    st.pack_cards = list(pack_cards or [])
    st.pack_choices_left = 1 if pack_cards else 0
    st.vouchers = list(vouchers or [])
    st.hands = _make_base_hands()
    st.raw = {}
    return st


# ---------------------------------------------------------------------------
# 1. Full Gold Stake Headless Games (BootstrapValueV0 + BalatroV4Net v4_deep128)
# ---------------------------------------------------------------------------


def test_run_headless_game_v4_bootstrap_and_deep128(tmp_path: Path) -> None:
    """run_headless_game(..., solver='v4') runs full Gold Stake games cleanly with BootstrapValueV0 and v4_deep128."""
    # (a) BootstrapValueV0 full Gold Stake game with telemetry callback
    boot_captured: List[V4SearchResult] = []
    boot_ctx = V4SolverContext(
        model=BootstrapValueV0(),
        n_sim_samples=4,
        booster_draws=4,
        reroll_draws=4,
        eval_mode=True,
        rng=random.Random(2026),
        on_root_result=lambda res, _st: boot_captured.append(res),
    )
    rec_boot, _ = run_headless_game(
        deck="b_yellow",
        stake=8,
        seed="V4_BOOT_GOLD_01",
        solver="v4",
        solver_ctx=boot_ctx,
        keyed_rng=True,
    )
    assert isinstance(rec_boot["won"], bool)
    assert rec_boot["ante"] >= 1
    assert len(rec_boot["shop_ms"]) >= 1
    assert len(boot_captured) >= 2
    boot_phases = {r.phase for r in boot_captured}
    assert "BLIND_SELECT" in boot_phases
    assert "SHOP" in boot_phases
    for r in boot_captured:
        assert r.dec_ctx.shape == (DEC_CTX_V4,)
        assert r.act_ints.shape == (A_MAX_V4, ACT_INTS_V4)
        assert r.act_nums.shape == (A_MAX_V4, ACT_NUMS_V4)
        assert r.pi_search.shape == (A_MAX_V4,)
        assert r.q_blend.shape == (A_MAX_V4,)
        assert np.all(np.isfinite(r.pi_search))
        assert np.isclose(float(r.pi_search.sum()), 1.0, atol=1e-4)
        assert np.isfinite(r.v_fast) and np.isfinite(r.v_shop) and np.isfinite(r.v_search)
        assert 0 <= r.chosen_slot_idx < len(r.slots)
        assert r.slots[r.chosen_slot_idx].legal

    # (b) BalatroV4Net.from_preset("v4_deep128") full Gold Stake game
    net_d128 = _make_v4_deep128_net()
    net_captured: List[V4SearchResult] = []
    net_ctx = V4SolverContext(
        model=net_d128,
        n_sim_samples=4,
        booster_draws=4,
        reroll_draws=4,
        q_weight=0.25,
        v_shop_leaf_weight=0.50,
        eval_mode=True,
        rng=random.Random(77),
        on_root_result=lambda res, _st: net_captured.append(res),
    )
    rec_net, _ = run_headless_game(
        deck="b_yellow",
        stake=8,
        seed="V4_DEEP128_GOLD_01",
        solver="v4",
        value_model=net_ctx,
        keyed_rng=True,
    )
    assert isinstance(rec_net["won"], bool)
    assert rec_net["ante"] >= 1
    assert len(net_captured) >= 2
    assert "BLIND_SELECT" in {r.phase for r in net_captured}

    # (c) Checkpoint path loading directly in run_headless_game(..., solver="v4", value_model=ckpt_path)
    ckpt = tmp_path / "v4_deep128_smoke.pt"
    save_v4_model(net_d128, ckpt, meta={"preset": "v4_deep128"})
    orig_ctx_cls = V4SolverContext

    class _FastV4Ctx(orig_ctx_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["n_sim_samples"] = 4
            kwargs["booster_draws"] = 4
            kwargs["reroll_draws"] = 4
            super().__init__(*args, **kwargs)

    import balatro_ai.solver_v4.search_v4 as v4_smod

    saved_cls = v4_smod.V4SolverContext
    try:
        v4_smod.V4SolverContext = _FastV4Ctx  # type: ignore[misc]
        rec_ckpt, _ = run_headless_game(
            deck="b_yellow",
            stake=8,
            seed="V4_CKPT_GOLD_01",
            solver="v4",
            value_model=str(ckpt),
        )
    finally:
        v4_smod.V4SolverContext = saved_cls  # type: ignore[misc]
    assert isinstance(rec_ckpt["won"], bool)
    assert rec_ckpt["ante"] >= 1

    # (d) Unsupported solver still raises ValueError
    with pytest.raises(ValueError, match="Unsupported solver"):
        run_headless_game(solver="v99")
    with pytest.raises(ValueError, match="Unsupported solver"):
        run_one_game(HeadlessBalatroClient(seed="BAD_V4"), deck="b_yellow", solver="v99")


# ---------------------------------------------------------------------------
# 2. Execution of ALL 4 New V4 Gold Stake Action Families in env.py & runner.py
# ---------------------------------------------------------------------------


def test_v4_all_four_gold_stake_action_families_env_and_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify env.py and runner.py cleanly execute all 4 V4 Gold Stake action families + Bellman combat hooks."""
    import balatro_ai.runner as runner_mod
    import balatro_ai.sim.env as env_mod
    import balatro_ai.solver_v4.search_v4 as v4_search_mod

    class _FourFamilyClient:
        """Scripted client exercising SHOP swap-buy-and-use, PACK live-hand cons + sell, BLIND_SELECT aux + Small reroll_boss, and SELECTING_HAND Bellman hooks."""

        def __init__(self, inject_live_bridge_errors: bool = False) -> None:
            self.inject_errors = inject_live_bridge_errors
            self.errored_once: set[str] = set()
            self.calls: List[Tuple[str, Any]] = []
            self.stage = "SHOP"
            self.jokers = [
                JokerCard(index=i, sort_id=500 + i, key="j_joker", name="Joker", cost=2, sell_cost=1)
                for i in range(1, 6)
            ]
            self.jokers[0] = JokerCard(index=1, sort_id=501, key="j_diet_cola", name="Diet Cola", cost=6, sell_cost=3)
            self.jokers[1] = JokerCard(index=2, sort_id=502, key="j_luchador", name="Luchador", cost=5, sell_cost=2)
            self.consumables = [
                ConsumableCard(index=1, sort_id=601, key="c_empress", set="Tarot", name="The Empress", cost=3, sell_cost=1, min_highlighted=1, max_highlighted=2),
                ConsumableCard(index=2, sort_id=602, key="c_hermit", set="Tarot", name="The Hermit", cost=3, sell_cost=1, min_highlighted=0, max_highlighted=0),
                ConsumableCard(index=3, sort_id=603, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1, min_highlighted=0, max_highlighted=0),
            ]
            self.shop_jokers = [
                ShopItem(index=1, sort_id=701, key="c_judgement", set="Tarot", name="Judgement", cost=3),
            ]
            self.money = 14
            self.boss_key = "bl_plant"
            self.boss_name = "The Plant"
            self.pack_cards = [{"index": 1, "key": "c_wheel_of_fortune", "set": "Tarot", "name": "Wheel", "can_select": True}]
            self.blind_disabled = False
            self.won = False

        def _reindex(self) -> None:
            for i, j in enumerate(self.jokers, 1):
                j.index = i
            for i, c in enumerate(self.consumables, 1):
                c.index = i
            for i, s in enumerate(self.shop_jokers, 1):
                s.index = i

        def set_speed(self, mode: str) -> None:
            self.calls.append(("set_speed", mode))

        def dismiss_win(self) -> None:
            self.calls.append(("dismiss_win", None))

        def reorder_jokers(self, order: List[int]) -> None:
            self.calls.append(("reorder_jokers", list(order)))

        def start_run(self, deck: str = "b_yellow", stake: int = 8, seed: Optional[str] = None) -> GameState:
            self.calls.append(("start_run", (deck, stake, seed)))
            return self.get_state()

        def get_state(self) -> GameState:
            self._reindex()
            st = _make_scripted_state(
                self.stage,
                money=self.money,
                jokers=copy.deepcopy(self.jokers),
                joker_slots=5,
                consumables=copy.deepcopy(self.consumables),
                consumable_slots=3,
                shop_jokers=copy.deepcopy(self.shop_jokers) if self.stage == "SHOP" else [],
                pack_cards=copy.deepcopy(self.pack_cards) if self.stage == "TAROT_PACK" else [],
                vouchers=["v_directors_cut"],
                blind_on_deck="Small",
                boss_key=self.boss_key,
                boss_name=self.boss_name,
                blind_key="bl_final_leaf" if self.stage == "SELECTING_HAND" else "bl_small",
                blind_name="Verdant Leaf" if self.stage == "SELECTING_HAND" else "Small Blind",
                blind_boss=(self.stage == "SELECTING_HAND"),
                chips_needed=100,
                won=self.won,
            )
            st.blind.disabled = self.blind_disabled
            return st

        def sell_joker(self, index: int) -> GameState:
            self.calls.append(("sell_joker", (self.stage, index)))
            if 1 <= index <= len(self.jokers):
                j = self.jokers.pop(index - 1)
                self.money += j.sell_cost
            return self.get_state()

        def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
            self.calls.append(("buy_card", (self.stage, area, index, buy_and_use)))
            if area == "jokers" and 1 <= index <= len(self.shop_jokers):
                it = self.shop_jokers.pop(index - 1)
                self.money -= it.cost
                if buy_and_use and it.key == "c_judgement":
                    self.jokers.append(JokerCard(index=len(self.jokers) + 1, sort_id=599, key="j_gros_michel", name="Gros Michel", cost=5, sell_cost=2))
            self.stage = "TAROT_PACK"
            return self.get_state()

        def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
            self.calls.append(("use_consumable", (self.stage, index, list(targets) if targets else None)))
            if self.inject_errors and self.stage == "TAROT_PACK" and "pack_use" not in self.errored_once:
                self.errored_once.add("pack_use")
                raise BridgeError("simulated pack use_consumable error")
            if 1 <= index <= len(self.consumables):
                c = self.consumables.pop(index - 1)
                if c.key == "c_hermit":
                    self.money += min(20, max(0, self.money))
            return self.get_state()

        def sell_consumable(self, index: int) -> GameState:
            self.calls.append(("sell_consumable", (self.stage, index)))
            if 1 <= index <= len(self.consumables):
                c = self.consumables.pop(index - 1)
                self.money += c.sell_cost
            return self.get_state()

        def pack_skip(self) -> GameState:
            self.calls.append(("pack_skip", self.stage))
            self.stage = "BLIND_SELECT"
            return self.get_state()

        def reroll_boss(self) -> GameState:
            self.calls.append(("reroll_boss", self.stage))
            self.money -= 10
            self.boss_key = "bl_hook"
            self.boss_name = "The Hook"
            return self.get_state()

        def select_blind(self) -> GameState:
            self.calls.append(("select_blind", self.stage))
            self.stage = "SELECTING_HAND"
            return self.get_state()

        def play(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
            self.calls.append(("play", list(cards)))
            self.won = True
            return self.get_state()

        def next_round(self) -> GameState:
            self.calls.append(("next_round", self.stage))
            self.stage = "BLIND_SELECT"
            return self.get_state()

    def _run_scenario(mode: str) -> Tuple[_FourFamilyClient, List[Dict[str, float]], List[str]]:
        hooks_called: List[str] = []
        sw_seen: List[Dict[str, float]] = []
        client = _FourFamilyClient(inject_live_bridge_errors=(mode == "runner"))

        # Family 1: SHOP full-slot swap-buy-and-use (sell joker 5 -> buy_and_use c_judgement)
        def _fake_shop(st: GameState, ctx: Any = None, shop_actions_taken: int = 0) -> ShopDecision:
            dec = ShopDecision("sell_joker", "", 5, "swap j_joker->c_judgement", 701, "c_judgement")
            setattr(dec, "buy_after_sell_use", True)
            return dec

        # Family 2: PACK live-hand use_held_cons (with targets!) -> sell_joker -> sell_held_cons -> pack_skip
        pack_seq = iter([
            ConsumableAction("use_consumable", 1, [1, 2], "pack use c_empress"),
            ConsumableAction("sell_joker", 4, reason="pack edition-target sell"),
            ConsumableAction("sell_consumable", 2, reason="pack sell c_mercury"),
            ConsumableAction("pack_skip", reason="done"),
        ])

        def _fake_pack(st: GameState, ctx: Any = None) -> ConsumableAction:
            return next(pack_seq, ConsumableAction("pack_skip", reason="fallback"))

        # Family 3: BLIND_SELECT Small blind sell_joker (Diet Cola) -> use_held_cons -> reroll_boss -> select_blind
        blind_seq = iter([
            ConsumableAction("sell_joker", 1, reason="blind sell j_diet_cola"),
            ConsumableAction("use_consumable", 1, None, "blind use c_hermit"),
            BlindDecision("reroll_boss", "reroll bl_plant on Small"),
            BlindDecision("select_blind", "select Small"),
        ])

        def _fake_blind(st: GameState, ctx: Any = None) -> Any:
            return next(blind_seq, BlindDecision("select_blind", "fallback"))

        # Family 4: SELECTING_HAND V4 Bellman combat hooks + shadow_weights -> solve_hand
        luch_done = {"v": False}
        vl_done = {"v": False}
        cons_done = {"v": False}

        def _fake_luch(st: GameState, ctx: Any = None) -> Optional[int]:
            hooks_called.append("luchador")
            if not luch_done["v"]:
                luch_done["v"] = True
                return 1
            return None

        def _fake_vl(st: GameState, ctx: Any = None) -> Optional[int]:
            hooks_called.append("verdant_leaf")
            if not vl_done["v"]:
                vl_done["v"] = True
                return 1
            return None

        def _fake_in_round_cons(st: GameState, ctx: Any = None) -> Optional[ConsumableAction]:
            hooks_called.append("in_round_cons")
            if not cons_done["v"] and st.consumables:
                cons_done["v"] = True
                return ConsumableAction("sell", 1, reason="unblock")
            return None

        real_solve_hand = solve_hand

        def _spy_solve_hand(st: GameState, shadow_weights: Optional[Dict[str, float]] = None) -> Any:
            assert shadow_weights is not None, f"{mode}: solve_hand must receive V4 shadow_weights!"
            sw_seen.append(dict(shadow_weights))
            return real_solve_hand(st, shadow_weights=shadow_weights)

        monkeypatch.setattr(v4_search_mod, "solve_shop", _fake_shop)
        monkeypatch.setattr(v4_search_mod, "solve_pack", _fake_pack)
        monkeypatch.setattr(v4_search_mod, "solve_blind_select", _fake_blind)
        monkeypatch.setattr(v4_search_mod, "choose_luchador_sell", _fake_luch)
        monkeypatch.setattr(v4_search_mod, "choose_verdant_leaf_sell", _fake_vl)
        monkeypatch.setattr(v4_search_mod, "decide_in_round_consumable", _fake_in_round_cons)

        if mode == "env":
            monkeypatch.setattr(env_mod, "HeadlessBalatroClient", lambda *a, **kw: client)
            monkeypatch.setattr(env_mod, "solve_hand", _spy_solve_hand)
            rec, _ = run_headless_game(deck="b_yellow", stake=8, seed="V4_4FAM_ENV", solver="v4")
        else:
            monkeypatch.setattr(runner_mod, "solve_hand", _spy_solve_hand)
            rec = run_one_game(client, deck="b_yellow", stake=8, verbose=False, seed="V4_4FAM_RUN", solver="v4")

        assert rec["won"] is True
        return client, sw_seen, hooks_called

    expected_sw_keys = {
        "end_w",
        "blue_seal_val",
        "gold_card_val",
        "purple_seal_val",
        "mult_val",
        "chips_val",
        "xmult_val",
        "glass_break_cost",
        "deck_trim_val",
    }

    for mode in ("env", "runner"):
        cli, sw_seen, hooks_called = _run_scenario(mode)
        # Family 1: SHOP full-slot swap-buy-and-use
        assert ("sell_joker", ("SHOP", 5)) in cli.calls
        assert ("buy_card", ("SHOP", "jokers", 1, True)) in cli.calls
        # Family 2: PACK live-hand use_consumable (with targets!) + sell_joker + sell_consumable
        assert ("use_consumable", ("TAROT_PACK", 1, [1, 2])) in cli.calls
        assert ("sell_joker", ("TAROT_PACK", 4)) in cli.calls
        assert ("sell_consumable", ("TAROT_PACK", 2)) in cli.calls
        # Family 3: BLIND_SELECT Small blind sell_joker + use_consumable + reroll_boss
        assert ("sell_joker", ("BLIND_SELECT", 1)) in cli.calls
        assert ("use_consumable", ("BLIND_SELECT", 1, None)) in cli.calls
        assert ("reroll_boss", "BLIND_SELECT") in cli.calls
        assert cli.boss_key == "bl_hook"
        # Family 4: V4 Bellman in-round hooks + shadow_weights passed to solve_hand
        assert "luchador" in hooks_called
        assert "verdant_leaf" in hooks_called
        assert "in_round_cons" in hooks_called
        assert len(sw_seen) >= 1
        assert expected_sw_keys.issubset(sw_seen[0].keys())


# ---------------------------------------------------------------------------
# 3. solve_hand shadow_weights: Bit-Identical None + Blue/Gold/Scaling/2-Hand Stall
# ---------------------------------------------------------------------------


def test_solve_hand_shadow_weights_bit_identical_when_none() -> None:
    """solve_hand(state) and solve_hand(state, shadow_weights=None) are 100% bit-identical across Phase 1 & Phase 2."""
    states: List[GameState] = []

    # State A: Phase 1 lethal with Blue Seal + Gold card + Green Joker
    hand_a = [
        _make_card(1, "Ace", 14, "Spades", 11),
        _make_card(2, "Ace", 14, "Hearts", 11),
        _make_card(3, "9", 9, "Clubs", 9, seal="Blue"),
        _make_card(4, "8", 8, "Diamonds", 8, enhancement="m_gold"),
        _make_card(5, "4", 4, "Clubs", 4),
        _make_card(6, "3", 3, "Diamonds", 3),
        _make_card(7, "2", 2, "Spades", 2),
        _make_card(8, "5", 5, "Hearts", 5),
    ]
    rem_a = [_make_card(10 + i, "6", 6, "Spades", 6) for i in range(6)]
    st_a = _make_scripted_state(
        "SELECTING_HAND",
        ante=3,
        rnd=7,
        money=12,
        jokers=[JokerCard(index=1, sort_id=1, key="j_green_joker", name="Green Joker", ability={"mult": 18.0})],
        hand=hand_a,
        chips_needed=400,
    )
    st_a.remaining_deck = rem_a
    st_a.full_deck = hand_a + rem_a
    states.append(st_a)

    # State B: Phase 2 non-lethal rollout (2-hand clear)
    st_b = copy.deepcopy(st_a)
    st_b.blind.chips_needed = 1400
    st_b.hands_left = 3
    st_b.discards_left = 1
    states.append(st_b)

    # State C: Real headless Ante 1 hand
    c = HeadlessBalatroClient(seed="SW_BIT_IDENT_99")
    s_live = c.start_run(deck="b_yellow", stake=8, seed="SW_BIT_IDENT_99")
    s_live = c.select_blind()
    states.append(s_live)

    for st in states:
        d_default = solve_hand(st)
        d_none = solve_hand(st, shadow_weights=None)
        assert d_default == d_none


def test_solve_hand_shadow_weights_modulates_blue_seal_gold_scaling_and_2hand_stall() -> None:
    """Non-None shadow_weights cleanly modulates Phase 1b Blue Seal dig, Phase 1c scaling stall, and Phase 2 safe 2-hand farming."""
    # (a) Phase 1b Blue Seal dig modulation on guaranteed 1-hand lethal (Green Joker discard penalty vs Blue Seal value)
    hand_1b = [
        _make_card(1, "Ace", 14, "Spades", 11),
        _make_card(2, "Ace", 14, "Hearts", 11),
        _make_card(3, "7", 7, "Clubs", 7),
        _make_card(4, "6", 6, "Diamonds", 6),
        _make_card(5, "5", 5, "Clubs", 5),
        _make_card(6, "4", 4, "Diamonds", 4),
        _make_card(7, "3", 3, "Spades", 3),
    ]
    rem_1b = [
        _make_card(20, "10", 10, "Spades", 10, seal="Blue"),
        _make_card(21, "9", 9, "Clubs", 9, enhancement="m_gold"),
        _make_card(22, "8", 8, "Hearts", 8),
        _make_card(23, "2", 2, "Diamonds", 2),
        _make_card(24, "2", 2, "Clubs", 2),
    ]
    st_1b = _make_scripted_state(
        "SELECTING_HAND",
        ante=4,
        rnd=10,
        money=20,
        jokers=[JokerCard(index=1, sort_id=1, key="j_green_joker", name="Green Joker", ability={"mult": 25.0})],
        hand=hand_1b,
        chips_needed=500,
    )
    st_1b.hands_left = 1
    st_1b.discards_left = 1
    st_1b.remaining_deck = rem_1b
    st_1b.full_deck = hand_1b + rem_1b

    sw_high_blue = {
        "end_w": 0.02,
        "blue_seal_val": 20.0,
        "gold_card_val": 6.0,
        "purple_seal_val": 5.0,
        "mult_val": 0.5,
        "chips_val": 0.1,
        "xmult_val": 10.0,
        "glass_break_cost": 4.0,
        "deck_trim_val": 1.0,
    }
    sw_zero_blue = {
        "end_w": 0.02,
        "blue_seal_val": 0.0,
        "gold_card_val": 0.0,
        "purple_seal_val": 0.0,
        "mult_val": 10.0,
        "chips_val": 0.1,
        "xmult_val": 10.0,
        "glass_break_cost": 4.0,
        "deck_trim_val": 0.0,
    }
    d_dig = solve_hand(st_1b, shadow_weights=sw_high_blue)
    d_kill = solve_hand(st_1b, shadow_weights=sw_zero_blue)
    assert d_dig.action == "discard", f"Expected Blue Seal dig discard, got {d_dig}"
    assert d_kill.action == "play", f"Expected immediate lethal play, got {d_kill}"

    # (b) Phase 1c scaling stall modulation (Green Joker +1 mult vs $1 hand bonus)
    st_1c = copy.deepcopy(st_1b)
    st_1c.hands_left = 2
    st_1c.discards_left = 0
    st_1c.remaining_deck = [_make_card(30 + i, "2", 2, "Spades", 2) for i in range(6)]
    st_1c.full_deck = st_1c.hand + st_1c.remaining_deck
    st_1c.blind.chips_needed = 750  # Pair of Aces (32*27=864) is lethal; single low card (8*26=208) safely stalls!

    sw_high_mult = dict(sw_zero_blue, mult_val=10.0)
    sw_low_mult = dict(sw_zero_blue, mult_val=0.1)
    d_stall = solve_hand(st_1c, shadow_weights=sw_high_mult)
    d_fast = solve_hand(st_1c, shadow_weights=sw_low_mult)
    assert d_stall.action == "play" and "stall/farm" in d_stall.reason, f"Expected safe 1c stall, got {d_stall}"
    assert d_fast.action == "play" and "lethal" in d_fast.reason, f"Expected immediate lethal play, got {d_fast}"

    # (c) Phase 2 safe 2-hand stalling/farming (not 1-hand lethal, clear_p >= 0.995, hands_left >= 2)
    hand_p2 = [
        _make_card(1, "Ace", 14, "Spades", 11),
        _make_card(2, "Ace", 14, "Hearts", 11),
        _make_card(3, "King", 13, "Clubs", 10),
        _make_card(4, "King", 13, "Diamonds", 10),
        _make_card(5, "Queen", 12, "Spades", 10),
        _make_card(6, "Queen", 12, "Hearts", 10),
        _make_card(7, "4", 4, "Clubs", 4),
        _make_card(8, "3", 3, "Diamonds", 3),
    ]
    rem_p2 = [
        _make_card(40, "10", 10, "Spades", 10),
        _make_card(41, "10", 10, "Hearts", 10),
        _make_card(42, "9", 9, "Clubs", 9),
        _make_card(43, "9", 9, "Diamonds", 9),
        _make_card(44, "8", 8, "Spades", 8),
        _make_card(45, "8", 8, "Hearts", 8),
    ]
    # Green Joker (+20 mult): Two Pair scores ~1280 (not 1-hand lethal vs 2100); 2x Two Pair clears in 2 hands;
    # stalling with High Card 3 (~170) then 2x Two Pair clears safely in 3 hands (clear_p == 1.0 >= 0.995) for +1 extra Green Mult!
    st_p2 = _make_scripted_state(
        "SELECTING_HAND",
        ante=3,
        rnd=7,
        money=25,
        jokers=[JokerCard(index=1, sort_id=1, key="j_green_joker", name="Green Joker", ability={"mult": 20.0})],
        hand=hand_p2,
        chips_needed=2100,
    )
    st_p2.hands_left = 3
    st_p2.discards_left = 0
    st_p2.remaining_deck = rem_p2
    st_p2.full_deck = hand_p2 + rem_p2

    d_p2_farm = solve_hand(st_p2, shadow_weights=sw_high_mult)
    d_p2_rush = solve_hand(st_p2, shadow_weights=sw_low_mult)
    assert d_p2_farm.action == "play" and d_p2_rush.action == "play"
    assert d_p2_farm.expected_score < d_p2_rush.expected_score, (
        f"Expected safe 2-hand stall play under high mult_val ({d_p2_farm}) to score less than fast rush ({d_p2_rush})"
    )

    # (d) Live end-to-end bellman_combat.shadow_weights_for_hand_solver -> solve_hand smoke check
    ctx_v4 = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=4)
    sw_live = shadow_weights_for_hand_solver(compute_blind_shadow_prices(st_p2, ctx_v4))
    assert sw_live["end_w"] > 0.0
    d_live = solve_hand(st_p2, shadow_weights=sw_live)
    assert d_live.action == "play"

    st_a8 = copy.deepcopy(st_p2)
    st_a8.ante = 8
    st_a8.blind.boss = True
    sw_term = shadow_weights_for_hand_solver(compute_blind_shadow_prices(st_a8, ctx_v4))
    assert sw_term["end_w"] == 0.0 and sw_term["blue_seal_val"] == 0.0
    d_term = solve_hand(st_a8, shadow_weights=sw_term)
    assert d_term.action == "play"


# ---------------------------------------------------------------------------
# 4. runner.py & run_live_cluster_bench.py V4 CLI, Context, Ensemble & Summary
# ---------------------------------------------------------------------------


def test_runner_v4_cli_and_ckpt_wiring(tmp_path: Path) -> None:
    """runner.run_one_game accepts solver='v4', q_weight, v_shop_leaf_weight, checkpoint path, and solver_ctx."""
    net = _make_v4_deep128_net()
    ckpt = tmp_path / "v4_runner_smoke.pt"
    save_v4_model(net, ckpt, meta={"tag": "runner_test"})

    seen_phases: List[str] = []
    ctx = V4SolverContext(
        model=net,
        n_sim_samples=4,
        booster_draws=4,
        reroll_draws=4,
        q_weight=0.30,
        v_shop_leaf_weight=0.45,
        eval_mode=True,
        on_root_result=lambda res, _st: seen_phases.append(res.phase),
    )
    rec = run_one_game(
        HeadlessBalatroClient(seed="RUNNER_V4_CTX_01"),
        deck="b_yellow",
        stake=8,
        speed_mode="turbo",
        verbose=False,
        seed="RUNNER_V4_CTX_01",
        solver="v4",
        solver_ctx=ctx,
        q_weight=0.30,
        v_shop_leaf_weight=0.45,
    )
    assert isinstance(rec["won"], bool)
    assert rec["ante"] >= 1
    assert "BLIND_SELECT" in seen_phases

    # Verify runner.py CLI flags include --solver v4, --q-weight (default 0.25), --v-shop-leaf-weight (default 0.50)
    runner_src = (Path(__file__).resolve().parents[1] / "runner.py").read_text(encoding="utf-8")
    assert '"v4"' in runner_src
    assert "--q-weight" in runner_src
    assert "--v-shop-leaf-weight" in runner_src


def test_run_live_cluster_bench_v4_cli_ctx_ensemble_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_live_cluster_bench.py parses --solver v4 flags, builds V4SolverContext, resolves V4 ckpts into CPULiveV4Ensemble, and logs summary['v4_config']."""
    bench = _load_bench_module()
    parser = bench._build_parser()
    out_dir = tmp_path / "bench_v4_out"

    # (a) Default V4 CLI args
    args_def = parser.parse_args(["--solver", "v4", "--out-dir", str(out_dir)])
    assert args_def.solver == "v4"
    assert args_def.q_weight == pytest.approx(0.25)
    assert args_def.v_shop_leaf_weight == pytest.approx(0.50)

    # (b) Explicit V4 CLI args with --gpu-server
    args = parser.parse_args(
        [
            "--solver",
            "v4",
            "--gpu-server",
            "--games",
            "40",
            "--speed",
            "20",
            "--q-weight",
            "0.35",
            "--v-shop-leaf-weight",
            "0.60",
            "--pol-weight",
            "0.02",
            "--q-temp",
            "0.025",
            "--value-model",
            "v4_dummy.pt",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert args.solver == "v4"
    assert args.gpu_server is True
    assert args.total_games == 40
    assert args.speed == "20x"
    assert args.q_weight == pytest.approx(0.35)
    assert args.v_shop_leaf_weight == pytest.approx(0.60)
    assert args.pol_weight == pytest.approx(0.02)
    assert args.q_temp == pytest.approx(0.025)

    # (c) _make_game_value_model builds a configured eval_mode=True V4SolverContext
    net = _make_v4_deep128_net()
    ctx = bench._make_game_value_model(
        net,
        solver="v4",
        n_sim_samples=12,
        booster_draws=10,
        reroll_draws=14,
        pol_weight=0.02,
        q_temp=0.025,
        q_weight=0.35,
        v_shop_leaf_weight=0.60,
    )
    assert isinstance(ctx, V4SolverContext)
    assert ctx.model is net
    assert ctx.eval_mode is True
    assert ctx.n_sim_samples == 12
    assert ctx.booster_draws == 10
    assert ctx.reroll_draws == 14
    assert ctx.q_weight == pytest.approx(0.35)
    assert ctx.v_shop_leaf_weight == pytest.approx(0.60)
    assert ctx.pol_weight == pytest.approx(0.02)
    assert ctx.q_temp == pytest.approx(0.025)

    # Verify V1/V2 backward compatibility untouched
    sentinel = object()
    assert bench._make_game_value_model(sentinel, solver="v1") is sentinel
    assert bench._make_game_value_model(sentinel, solver="v2") is sentinel

    # (d) Bare V4 checkpoint resolution under balatro_ai/solver_v4/checkpoints/ + CPULiveV4Ensemble loading
    fake_repo = tmp_path / "fake_repo"
    v4_ckpt_dir = fake_repo / "balatro_ai" / "solver_v4" / "checkpoints"
    v4_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt1 = v4_ckpt_dir / "v4_m1.pt"
    ckpt2 = v4_ckpt_dir / "v4_m2.pt"
    save_v4_model(net, ckpt1)
    save_v4_model(_make_v4_deep128_net(), ckpt2)

    monkeypatch.setattr(bench, "REPO_ROOT", fake_repo)
    assert bench._resolve_ckpt_path("v4_m1.pt") == ckpt1

    m_single = bench._load_live_v4_model("v4_m1.pt", device="cpu")
    assert isinstance(m_single, CPULiveV4Ensemble)
    assert m_single.n_models == 1

    m_ens = bench._load_live_v4_model("v4_m1.pt,v4_m2.pt@L-0.25", device="cpu")
    assert isinstance(m_ens, CPULiveV4Ensemble)
    assert m_ens.n_models == 2
    assert m_ens.ucb_beta == pytest.approx(-0.25)
    assert m_ens.lcb_mode == "logit"

    st0 = HeadlessBalatroClient(seed="V4_ENS_CHECK", keyed_rng=True).start_run(deck="b_yellow", stake=8, seed="V4_ENS_CHECK")
    slots = enumerate_macro_actions_v4(st0, phase="BLIND_SELECT")
    dc, ai, an = encode_decision_and_actions_v4(st0, slots, phase="BLIND_SELECT")
    pl, qp, vf, vs, vc = m_ens.score_policy_q_value([st0], dc[None], ai[None], an[None])
    assert pl.shape == (1, A_MAX_V4) and qp.shape == (1, A_MAX_V4)
    assert vf.shape == (1,) and vs.shape == (1,) and vc.shape == (1,)
    assert np.all(np.isfinite(pl)) and np.all(np.isfinite(qp)) and np.all(np.isfinite(vf))

    # (e) Verify RTX4090V4Server & GPUWorkerProxyV4Model references and summary["v4_config"] emission
    bench_src = (Path(__file__).resolve().parents[2] / "scripts" / "run_live_cluster_bench.py").read_text(encoding="utf-8")
    assert "RTX4090V4Server" in bench_src
    assert "GPUWorkerProxyV4Model" in bench_src
    assert "CPULiveV4Ensemble" in bench_src
    assert '"solver_v4" / "checkpoints"' in bench_src

    class _FakeFut:
        def __init__(self, res: Dict[str, Any]) -> None:
            self._res = res

        def result(self) -> Dict[str, Any]:
            return self._res

    class _FakeExecutor:
        def __init__(self, max_workers: int = 1) -> None:
            self.max_workers = max_workers

        def __enter__(self) -> "_FakeExecutor":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def submit(self, fn: Any, *a: Any, **kw: Any) -> _FakeFut:
            assert kw["q_weight"] == pytest.approx(0.35)
            assert kw["v_shop_leaf_weight"] == pytest.approx(0.60)
            return _FakeFut(
                {
                    "worker_id": 1,
                    "port": 12346,
                    "bridge_errors": 0,
                    "results": [
                        {
                            "worker_id": 1,
                            "game_index": 1,
                            "won": True,
                            "ante": 8,
                            "round": 24,
                            "money": 42,
                            "shop_ms": [12.5],
                        }
                    ],
                }
            )

    monkeypatch.setattr(bench, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(bench, "as_completed", lambda futs: list(futs))
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_live_cluster_bench.py",
            "--workers",
            "1",
            "--games",
            "1",
            "--solver",
            "v4",
            "--q-weight",
            "0.35",
            "--v-shop-leaf-weight",
            "0.60",
            "--pol-weight",
            "0.02",
            "--q-temp",
            "0.025",
            "--fresh",
            "--out-dir",
            str(out_dir),
        ],
    )
    rc = bench.main()
    assert rc == 0
    summary = json.loads((out_dir / "summary_1_runs.json").read_text(encoding="utf-8"))
    assert summary["solver"] == "v4"
    assert summary["v4_config"] == {
        "q_weight": pytest.approx(0.35),
        "pol_weight": pytest.approx(0.02),
        "v_shop_leaf_weight": pytest.approx(0.60),
        "q_temp": pytest.approx(0.025),
    }


def test_real_headless_client_v4_gold_stake_actions_and_gold_card_shadow_weights() -> None:
    """Exercise all 4 new V4 Gold Stake action types directly on real HeadlessBalatroClient + Gold-card shadow_weights modulation."""
    # (a) Real HeadlessBalatroClient: Small Blind BLIND_SELECT sell_joker (Diet Cola -> tag_double), use_consumable (Hermit), sell_consumable, reroll_boss
    cli = HeadlessBalatroClient(seed="REAL_V4_ACT_01", keyed_rng=True)
    st = cli.start_run(deck="b_yellow", stake=8, seed="REAL_V4_ACT_01")
    assert st.state_name == "BLIND_SELECT" and st.blind_on_deck == "Small"
    cli._vouchers.append("v_directors_cut")
    cli._add_joker("j_diet_cola")
    cli._add_consumable("c_hermit")
    cli._add_consumable("c_mercury")
    cli._money = 8
    st = cli.get_state()
    old_boss = (st.blind_choices.get("Boss") or {}).get("key")

    st = cli.sell_joker(1)  # Diet Cola -> tag_double + sell cash
    assert "tag_double" in st.tags and st.state_name == "BLIND_SELECT"
    st = cli.use_consumable(1)  # Hermit doubles money -> unlocks $10 Boss reroll on Small Blind!
    assert st.money >= 10 and st.state_name == "BLIND_SELECT"
    st = cli.sell_consumable(1)  # Sell Mercury in BLIND_SELECT
    assert len(st.consumables) == 0 and st.state_name == "BLIND_SELECT"
    st = cli.reroll_boss()  # Small Blind legal reroll_boss!
    assert st.state_name == "BLIND_SELECT" and st.blind_on_deck == "Small"
    assert st.boss_rerolled is True
    assert (st.blind_choices.get("Boss") or {}).get("key") != old_boss

    # (b) Real HeadlessBalatroClient: SHOP full-slot swap-buy-and-use (5/5 jokers + c_judgement)
    cli._state_name = "SHOP"
    cli._jokers.clear()
    for _ in range(5):
        cli._add_joker("j_joker")
    cli._money = 10
    cli._shop_jokers = [ShopItem(index=1, sort_id=9991, key="c_judgement", set="Tarot", name="Judgement", cost=3)]
    st_sh = cli.get_state()
    assert len(st_sh.jokers) == 5 and st_sh.joker_slots == 5
    st_sh = cli.sell_joker(1)
    assert len(st_sh.jokers) == 4
    st_sh = cli.buy_card("jokers", 1, buy_and_use=True)
    assert len(st_sh.jokers) == 5 and len(st_sh.shop_jokers) == 0

    # (c) Real HeadlessBalatroClient: TAROT_PACK live-hand use_held_cons (with targets) + sell_held_cons
    cli._add_consumable("c_devil")
    cli._add_consumable("c_mercury")
    cli._open_booster("p_arcana_normal_1")
    st_pk = cli.get_state()
    assert "PACK" in st_pk.state_name and len(st_pk.hand) >= 1
    st_pk = cli.use_consumable(1, targets=[1])
    assert st_pk.hand[0].enhancement == "m_gold" and "PACK" in st_pk.state_name
    st_pk = cli.sell_consumable(1)
    assert len(st_pk.consumables) == 0 and "PACK" in st_pk.state_name

    # (d) Gold-card modulation in solve_hand Phase 1 lethal:
    # Two lethal Pairs: Pair of Aces (no Gold) vs Pair of Gold Kings; high gold_card_val holds Gold Kings!
    hand_g = [
        _make_card(1, "King", 13, "Spades", 10, enhancement="m_gold"),
        _make_card(2, "King", 13, "Hearts", 10, enhancement="m_gold"),
        _make_card(3, "Ace", 14, "Clubs", 11),
        _make_card(4, "Ace", 14, "Diamonds", 11),
        _make_card(5, "4", 4, "Spades", 4),
    ]
    st_g = _make_scripted_state(
        "SELECTING_HAND",
        ante=2,
        rnd=5,
        money=10,
        jokers=[JokerCard(index=1, sort_id=1, key="j_joker", name="Joker", ability={"mult": 40.0})],
        hand=hand_g,
        chips_needed=400,
    )
    st_g.hands_left = 1
    st_g.discards_left = 0
    sw_gold = {
        "end_w": 0.02,
        "blue_seal_val": 0.0,
        "gold_card_val": 10.0,
        "purple_seal_val": 0.0,
        "mult_val": 0.0,
        "chips_val": 0.0,
        "xmult_val": 0.0,
        "glass_break_cost": 4.0,
        "deck_trim_val": 0.0,
    }
    d_gold = solve_hand(st_g, shadow_weights=sw_gold)
    assert d_gold.action == "play"
    assert set(d_gold.card_indices) == {3, 4}, f"Expected lethal Pair of Aces holding both Gold Kings, got {d_gold}"


# ---------------------------------------------------------------------------
# 5. Blocking #1/#2 & Runner Cleanup Regression Tests
# ---------------------------------------------------------------------------


def test_fast_rollout_ctx_invoked_and_fc0_fc1_parity_with_shadow_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_FastRolloutCtx runs at full Cython speed when shadow_weights is passed and matches FC=0 Python bit-closely."""
    import balatro_ai.solver.hand_rollout as hr_mod
    from balatro_ai.solver.hand_candidates import _screen_candidate_plays
    from balatro_ai.solver.joker_order import fast_scoring_joker_order

    assert hr_mod._FastRolloutCtx is not None, "_FastRolloutCtx must be built and importable"

    # Build a rich non-lethal 3-hand scenario with Blue Seal, Gold, Purple Seal, Glass, Lucky Cat, Green Joker, and v_telescope
    hand = [
        _make_card(1, "Ace", 14, "Spades", 11, enhancement="m_lucky"),
        _make_card(2, "Ace", 14, "Hearts", 11),
        _make_card(3, "King", 13, "Clubs", 10, enhancement="m_glass"),
        _make_card(4, "King", 13, "Diamonds", 10),
        _make_card(5, "9", 9, "Clubs", 9, seal="Blue"),
        _make_card(6, "8", 8, "Diamonds", 8, enhancement="m_gold"),
        _make_card(7, "4", 4, "Spades", 4, seal="Purple"),
        _make_card(8, "3", 3, "Hearts", 3),
    ]
    rem = [
        _make_card(20, "Queen", 12, "Spades", 10, enhancement="m_gold"),
        _make_card(21, "Queen", 12, "Hearts", 10),
        _make_card(22, "10", 10, "Clubs", 10, enhancement="m_lucky"),
        _make_card(23, "10", 10, "Diamonds", 10),
        _make_card(24, "7", 7, "Spades", 7, seal="Blue"),
        _make_card(25, "6", 6, "Hearts", 6, seal="Purple"),
        _make_card(26, "5", 5, "Clubs", 5),
        _make_card(27, "2", 2, "Diamonds", 2),
    ]
    st = _make_scripted_state(
        "SELECTING_HAND",
        ante=3,
        rnd=7,
        money=18,
        jokers=[
            JokerCard(index=1, sort_id=1, key="j_green_joker", name="Green Joker", ability={"mult": 18.0}),
            JokerCard(index=2, sort_id=2, key="j_lucky_cat", name="Lucky Cat", ability={"x_mult": 1.25, "extra": 0.25}),
        ],
        hand=hand,
        vouchers=["v_telescope"],
        chips_needed=11000,
    )
    st.hands_left = 3
    st.discards_left = 1
    st.probabilities_normal = 15.0  # makes Lucky (+20 mult & +$20) and Glass (1/4) 100% deterministic across Py/C RNGs
    st.remaining_deck = rem
    st.full_deck = hand + rem
    st.hands["Pair"].played = 5
    st.hands["High Card"].played = 4

    sw = {
        "end_w": 0.025,
        "blue_seal_val": 14.0,
        "gold_card_val": 5.5,
        "purple_seal_val": 6.0,
        "mult_val": 4.5,
        "chips_val": 0.6,
        "xmult_val": 32.0,
        "glass_break_cost": 7.0,
        "deck_trim_val": 2.0,
    }

    # (a) Assert _FastRolloutCtx IS actually instantiated during solve_hand(st, shadow_weights=sw)
    orig_ctx = hr_mod._FastRolloutCtx
    ctx_calls = {"n": 0}

    def _spy_ctx(*a: Any, **kw: Any) -> Any:
        ctx_calls["n"] += 1
        return orig_ctx(*a, **kw)

    monkeypatch.setattr(hr_mod, "_FastRolloutCtx", _spy_ctx)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    d_fc1 = solve_hand(st, shadow_weights=sw)
    assert ctx_calls["n"] > 0, "Expected _FastRolloutCtx to be invoked when shadow_weights is provided!"
    monkeypatch.setattr(hr_mod, "_FastRolloutCtx", orig_ctx)

    # (b) Assert FC=0 == FC=1 parity across both play and discard rollouts (and negative glass_break_cost!)
    opt_j = fast_scoring_joker_order(st)
    plays = _screen_candidate_plays(st, float(st.blind.chips_needed), "Pair")
    shufs = hr_mod._build_crn_shuffles(st, 12, allow_fast_cap=False)
    pack = hr_mod._pack_crn_shuffles(shufs)

    for sw_case in (sw, dict(sw, glass_break_cost=-8.0)):
        for p_tup in plays[:4]:
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
            r_c = hr_mod._rollout_remaining_blind(
                st, "play", p_tup, None, shufs, "Pair", opt_j, packed_shuffles=pack, shadow_weights=sw_case
            )
            monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
            r_p = hr_mod._rollout_remaining_blind(
                st, "play", p_tup, None, shufs, "Pair", opt_j, packed_shuffles=None, shadow_weights=sw_case
            )
            for idx_m in range(5):
                assert r_c[idx_m] == pytest.approx(r_p[idx_m], rel=1e-6, abs=1e-6), (
                    f"Play FC=1 vs FC=0 mismatch on metric {idx_m}: C={r_c} vs Py={r_p}"
                )

        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
        rd_c = hr_mod._rollout_remaining_blind(
            st, "discard", None, (6, 7), shufs, "Pair", opt_j, packed_shuffles=pack, shadow_weights=sw_case
        )
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
        rd_p = hr_mod._rollout_remaining_blind(
            st, "discard", None, (6, 7), shufs, "Pair", opt_j, packed_shuffles=None, shadow_weights=sw_case
        )
        for idx_m in range(5):
            assert rd_c[idx_m] == pytest.approx(rd_p[idx_m], rel=1e-6, abs=1e-6), (
                f"Discard FC=1 vs FC=0 mismatch on metric {idx_m}: C={rd_c} vs Py={rd_p}"
            )

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    d_fc0 = solve_hand(st, shadow_weights=sw)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    assert d_fc1 == d_fc0, f"solve_hand FC=1 ({d_fc1}) != FC=0 ({d_fc0}) under shadow_weights"


def test_phase2_shadow_weights_telescope_protection_and_stage2_k24_refinement() -> None:
    """Phase 2 shadow_weights protects v_telescope primary hand and always triggers Stage-2 K=24 on high-utility stalls."""
    import balatro_ai.solver.hand_solver as hs_mod

    hand_p2 = [
        _make_card(1, "Ace", 14, "Spades", 11),
        _make_card(2, "Ace", 14, "Hearts", 11),
        _make_card(3, "King", 13, "Clubs", 10),
        _make_card(4, "King", 13, "Diamonds", 10),
        _make_card(5, "Queen", 12, "Spades", 10),
        _make_card(6, "Queen", 12, "Hearts", 10),
        _make_card(7, "4", 4, "Clubs", 4),
        _make_card(8, "3", 3, "Diamonds", 3),
    ]
    rem_p2 = [
        _make_card(40, "10", 10, "Spades", 10),
        _make_card(41, "10", 10, "Hearts", 10),
        _make_card(42, "9", 9, "Clubs", 9),
        _make_card(43, "9", 9, "Diamonds", 9),
        _make_card(44, "8", 8, "Spades", 8),
        _make_card(45, "8", 8, "Hearts", 8),
    ]
    st = _make_scripted_state(
        "SELECTING_HAND",
        ante=3,
        rnd=7,
        money=25,
        jokers=[JokerCard(index=1, sort_id=1, key="j_green_joker", name="Green Joker", ability={"mult": 20.0})],
        hand=hand_p2,
        chips_needed=2100,
    )
    st.hands_left = 3
    st.discards_left = 0
    st.remaining_deck = rem_p2
    st.full_deck = hand_p2 + rem_p2

    sw_high_mult = {
        "end_w": 0.02,
        "blue_seal_val": 10.0,
        "gold_card_val": 3.0,
        "purple_seal_val": 4.0,
        "mult_val": 10.0,
        "chips_val": 0.1,
        "xmult_val": 10.0,
        "glass_break_cost": 4.0,
        "deck_trim_val": 0.0,
    }

    # (a) Without v_telescope: safe 2-hand High Card stall wins with large util margin (>> 0.015),
    # and Stage-2 K=24 MUST still fire to strictly verify the low-scoring stall!
    d_stall = solve_hand(st, shadow_weights=sw_high_mult)
    assert d_stall.action == "play" and d_stall.hand_name == "High Card", f"Expected High Card stall, got {d_stall}"
    assert hs_mod.last_rollout_k == 24, f"Expected Stage-2 K=24 verification on safe stall, got K={hs_mod.last_rollout_k}"

    # (b) With v_telescope and High Card 1 play away from tying primary hand Pair (Pair=5, High Card=4):
    # playing High Card would ruin Telescope's guaranteed Pair Planet, so Phase 2 MUST protect Pair instead!
    st_tel = copy.deepcopy(st)
    st_tel.vouchers = ["v_telescope"]
    st_tel.hands["Pair"].played = 5
    st_tel.hands["High Card"].played = 4
    st_tel.hands["Two Pair"].played = 0
    d_tel = solve_hand(st_tel, shadow_weights=sw_high_mult)
    assert d_tel.action == "play"
    assert d_tel.hand_name != "High Card", f"Expected v_telescope protection to block High Card overtake, got {d_tel}"


def test_runner_real_solve_pack_bridge_error_recovers_to_pack_select_and_cleanups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real V4 solve_pack recovers from PACK use_consumable BridgeError to pack_select (not pack_skip), plus runner skip/shop cleanup checks."""
    import balatro_ai.runner as runner_mod

    # (a) Real solve_pack recovery: PACK has held c_trance (use_consumable raises BridgeError once) + strong pack card c_mercury.
    # After _mask_aux_failures masks c_trance (can_use=False, min_highlighted=99), real solve_pack MUST choose pack_select (NOT pack_skip)!
    class _RealPackRecoveryClient:
        def __init__(self) -> None:
            self.calls: List[Tuple[str, Any]] = []
            self.stage = "TAROT_PACK"
            self.won = False
            self.money = 12
            self.consumables = [
                ConsumableCard(
                    index=1,
                    sort_id=801,
                    key="c_trance",
                    set="Spectral",
                    name="Trance",
                    cost=4,
                    sell_cost=2,
                    min_highlighted=1,
                    max_highlighted=1,
                    can_use=True,
                ),
            ]
            self.pack_cards = [
                {"index": 1, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True, "can_use": True},
            ]
            self.shop_cons = [
                ConsumableCard(
                    index=1,
                    sort_id=802,
                    key="c_venus",
                    set="Planet",
                    name="Venus",
                    cost=3,
                    sell_cost=1,
                    min_highlighted=0,
                    max_highlighted=0,
                    can_use=True,
                ),
            ]
            self.blind_on_deck = "Small"
            self.skip_reroll_errored = False

        def set_speed(self, mode: str) -> None:
            self.calls.append(("set_speed", mode))

        def dismiss_win(self) -> None:
            self.calls.append(("dismiss_win", None))

        def reorder_jokers(self, order: List[int]) -> None:
            self.calls.append(("reorder_jokers", list(order)))

        def start_run(self, deck: str = "b_yellow", stake: int = 8, seed: Optional[str] = None) -> GameState:
            return self.get_state()

        def get_state(self) -> GameState:
            st = _make_scripted_state(
                self.stage,
                ante=2,
                rnd=4,
                money=self.money,
                jokers=[JokerCard(index=1, sort_id=501, key="j_joker", name="Joker", cost=2, sell_cost=1)],
                consumables=copy.deepcopy(self.consumables if self.stage == "TAROT_PACK" else self.shop_cons),
                pack_cards=copy.deepcopy(self.pack_cards) if self.stage == "TAROT_PACK" else [],
                vouchers=["v_directors_cut"],
                blind_on_deck=self.blind_on_deck,
                won=self.won,
            )
            st.hands["Pair"].played = 10
            return st

        def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
            self.calls.append(("use_consumable", (self.stage, index, targets)))
            if self.stage == "TAROT_PACK":
                raise BridgeError("simulated live pack use_consumable failure")
            return self.get_state()

        def sell_consumable(self, index: int) -> GameState:
            self.calls.append(("sell_consumable", (self.stage, index)))
            raise BridgeError("simulated live sell_consumable failure")

        def pack_select(self, index: int, targets: Optional[List[int]] = None) -> GameState:
            self.calls.append(("pack_select", (index, targets)))
            self.won = True
            return self.get_state()

        def pack_skip(self) -> GameState:
            self.calls.append(("pack_skip", None))
            self.won = True
            return self.get_state()

    cli = _RealPackRecoveryClient()
    ctx = V4SolverContext(model=BootstrapValueV0(), n_sim_samples=4, booster_draws=4, reroll_draws=4, eval_mode=True)
    rec = run_one_game(cli, deck="b_yellow", stake=8, verbose=False, seed="V4_PACK_REC_01", solver="v4", solver_ctx=ctx)
    assert rec["won"] is True
    assert any(c[0] == "use_consumable" for c in cli.calls), f"Expected real solve_pack to attempt live-hand c_trance first, calls={cli.calls}"
    assert any(c[0] == "pack_select" for c in cli.calls), f"Expected recovery to pack_select instead of pack_skip, calls={cli.calls}"
    assert not any(c[0] == "pack_skip" for c in cli.calls), f"Unexpected pack_skip on recoverable pack, calls={cli.calls}"

    # (b) Minor #2: _mask_shop_failures masks shop_failed_cons_sell cleanly
    st_sh = _make_scripted_state(
        "SHOP",
        consumables=[
            ConsumableCard(index=1, sort_id=901, key="c_mercury", set="Planet", name="Mercury", cost=3, sell_cost=1),
            ConsumableCard(index=2, sort_id=902, key="c_venus", set="Planet", name="Venus", cost=3, sell_cost=1),
        ],
    )
    masked_sh = runner_mod._mask_shop_failures(st_sh, set(), set(), {(901, "c_mercury")})
    assert [c.key for c in masked_sh.consumables] == ["c_venus"]

    # (c) Minor #1: skip_blind (Small -> Big) clears blind_failed_reroll so Big Blind can still reroll_boss
    import balatro_ai.solver_v4.search_v4 as v4_smod

    class _SkipClearClient:
        def __init__(self) -> None:
            self.calls: List[str] = []
            self.slot = "Small"
            self.reroll_tries = 0
            self.won = False

        def set_speed(self, mode: str) -> None:
            return None

        def dismiss_win(self) -> None:
            return None

        def start_run(self, deck: str = "b_yellow", stake: int = 8, seed: Optional[str] = None) -> GameState:
            return self.get_state()

        def get_state(self) -> GameState:
            return _make_scripted_state(
                "BLIND_SELECT",
                money=20,
                vouchers=["v_directors_cut"],
                blind_on_deck=self.slot,
                won=self.won,
            )

        def reroll_boss(self) -> GameState:
            self.calls.append(f"reroll_boss:{self.slot}")
            self.reroll_tries += 1
            if self.slot == "Small":
                raise BridgeError("transient Small reroll_boss error")
            self.won = True
            return self.get_state()

        def skip_blind(self) -> GameState:
            self.calls.append(f"skip_blind:{self.slot}")
            self.slot = "Big"
            return self.get_state()

        def select_blind(self) -> GameState:
            self.calls.append(f"select_blind:{self.slot}")
            self.won = True
            return self.get_state()

    bs_seq = iter([
        BlindDecision("reroll_boss", "try on Small -> fails"),
        BlindDecision("skip_blind", "skip Small -> Big"),
        BlindDecision("reroll_boss", "retry on Big -> succeeds because cleared!"),
    ])
    monkeypatch.setattr(v4_smod, "solve_blind_select", lambda st, ctx=None: next(bs_seq, BlindDecision("select_blind", "fb")))
    cli_sk = _SkipClearClient()
    rec_sk = run_one_game(cli_sk, deck="b_yellow", stake=8, verbose=False, seed="V4_SKIP_CLR", solver="v4")
    assert rec_sk["won"] is True
    assert cli_sk.calls == ["reroll_boss:Small", "skip_blind:Small", "reroll_boss:Big"]


