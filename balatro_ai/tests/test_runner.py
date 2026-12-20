"""Offline mock-client integration tests for runner.py, wire schema, and audit/parity tools."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

import balatro_ai.runner as runner_mod
from balatro_ai.client import BridgeError
from balatro_ai.engine.cards import (
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    JokerCard,
    PlayingCard,
)
from balatro_ai.engine.scorer import score_hand
from balatro_ai.solver.deck_sim import _synth_standard_deck
from balatro_ai.tools.audit_scorer import audit_traces
from balatro_ai.tools.parity_ci import check_live_trace_blind_targets, check_scorer_parity


def _make_card(
    idx: int,
    rank: str,
    suit: str,
    *,
    enhancement: str = "none",
    forced_selection: bool = False,
) -> PlayingCard:
    r_map = {
        "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
        "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
    }
    rid = r_map[rank]
    bchips = 11 if rid == 14 else (10 if rid >= 10 else rid)
    return PlayingCard(
        index=idx,
        sort_id=idx,
        rank=rank,
        rank_id=rid,
        suit=suit,
        base_chips=bchips,
        enhancement=enhancement,
        forced_selection=forced_selection,
    )


def _make_state(
    state_name: str = "BLIND_SELECT",
    *,
    deck: str = "b_yellow",
    stake: int = 3,
    ante: int = 1,
    round_num: int = 1,
    money: int = 14,
) -> GameState:
    hands = {
        "High Card": HandInfo("High Card", True, 1, 5, 1, 10, 1),
        "Pair": HandInfo("Pair", True, 1, 10, 2, 15, 1),
        "Two Pair": HandInfo("Two Pair", True, 1, 20, 2, 20, 1),
        "Three of a Kind": HandInfo("Three of a Kind", True, 1, 30, 3, 20, 2),
        "Straight": HandInfo("Straight", True, 1, 30, 4, 30, 3),
        "Flush": HandInfo("Flush", True, 1, 35, 4, 15, 2),
        "Full House": HandInfo("Full House", True, 1, 40, 4, 25, 2),
        "Four of a Kind": HandInfo("Four of a Kind", True, 1, 60, 7, 30, 3),
        "Straight Flush": HandInfo("Straight Flush", True, 1, 100, 8, 40, 4),
    }
    full_deck = _synth_standard_deck(deck)
    return GameState(
        raw={},
        state=1,
        state_name=state_name,
        stage=2,
        ready=True,
        profile=3,
        profile_name="AI_BOT",
        profile_streak=0,
        profile_best_streak=0,
        won=False,
        game_over=False,
        seeded=False,
        deck=deck,
        stake=stake,
        ante=ante,
        round=round_num,
        money=money,
        bankrupt_at=0,
        interest_cap=25,
        interest_amount=1,
        skips=0,
        probabilities_normal=1.0,
        tarots_used=0,
        starting_deck_size=52,
        chips=0.0,
        round_eval_dollars=0,
        hands_left=4,
        discards_left=3,
        hands_played=0,
        discards_used=0,
        jokers_purchased=0,
        hand_size=8,
        joker_slots=5,
        consumable_slots=2,
        blind_on_deck="Small",
        boss_rerolled=False,
        blind=BlindInfo(key="bl_small", name="Small Blind", chips_needed=300),
        blind_choices={
            "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 300},
            "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 450},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 600},
        },
        hand=[],
        jokers=[],
        consumables=[],
        hands=hands,
        hands_played_this_round=[],
        vouchers=[],
        tags=[],
        targets={},
        shop_jokers=[],
        shop_vouchers=[],
        shop_boosters=[],
        reroll_cost=5,
        free_rerolls=0,
        pack_cards=[],
        pack_choices_left=0,
        pack_type="",
        remaining_deck=list(full_deck),
        full_deck=full_deck,
        base_hands=4,
        base_discards=3,
    )


class _ScriptedMockClient:
    """In-memory mock of BalatroClient recording calls and invoking state callbacks."""

    def __init__(self, initial_state: GameState) -> None:
        self.state = initial_state
        self.calls: List[tuple[str, Any]] = []
        self.handlers: Dict[str, Callable[..., GameState]] = {}

    def set_speed(self, mode: str = "turbo", speed: Optional[float] = None) -> None:
        self.calls.append(("set_speed", mode))

    def start_run(self, deck: str = "b_yellow", stake: int = 3, seed: Optional[str] = None) -> GameState:
        self.calls.append(("start_run", (deck, stake, seed)))
        return self.state

    def get_state(self) -> GameState:
        self.calls.append(("get_state", None))
        return self.state

    def wait_ready(self, **kwargs: Any) -> GameState:
        self.calls.append(("wait_ready", kwargs))
        return self.state

    def dismiss_win(self) -> None:
        self.calls.append(("dismiss_win", None))

    def _dispatch(self, action: str, *args: Any) -> GameState:
        self.calls.append((action, args))
        if action in self.handlers:
            self.state = self.handlers[action](self.state, *args)
        return self.state

    def select_blind(self) -> GameState:
        return self._dispatch("select_blind")

    def skip_blind(self) -> GameState:
        return self._dispatch("skip_blind")

    def reroll_boss(self) -> GameState:
        return self._dispatch("reroll_boss")

    def reorder_jokers(self, order: List[int]) -> None:
        self.calls.append(("reorder_jokers", list(order)))
        if "reorder_jokers" in self.handlers:
            self.state = self.handlers["reorder_jokers"](self.state, order)

    def play(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        return self._dispatch("play", list(cards), joker_order)

    def discard(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        return self._dispatch("discard", list(cards), joker_order)

    def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
        return self._dispatch("use_consumable", index, targets)

    def sell_joker(self, index: int) -> GameState:
        return self._dispatch("sell_joker", index)

    def sell_consumable(self, index: int) -> GameState:
        return self._dispatch("sell_consumable", index)

    def cash_out(self) -> GameState:
        return self._dispatch("cash_out")

    def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
        return self._dispatch("buy_card", area, index, buy_and_use)

    def reroll_shop(self) -> GameState:
        return self._dispatch("reroll_shop")

    def next_round(self) -> GameState:
        return self._dispatch("next_round")

    def pack_select(self, index: int, targets: Optional[List[int]] = None) -> GameState:
        return self._dispatch("pack_select", index, targets)

    def pack_skip(self) -> GameState:
        return self._dispatch("pack_skip")


def test_runner_smods_booster_opened_and_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_one_game must dispatch SMODS_BOOSTER_OPENED into solve_pack and dismiss win cleanly."""
    monkeypatch.setattr(runner_mod, "TRACE_DIR", tmp_path)

    st0 = _make_state("SMODS_BOOSTER_OPENED", ante=1, money=10)
    st0.pack_type = "BUFFOON_PACK"
    st0.pack_choices_left = 1
    st0.pack_cards = [
        {"index": 1, "key": "j_cavendish", "set": "Joker", "name": "Cavendish", "rarity": 1, "cost": 4, "ability": {"extra": {"Xmult": 3}}, "can_select": True},
        {"index": 2, "key": "j_joker", "set": "Joker", "name": "Joker", "rarity": 1, "cost": 2, "ability": {"mult": 4}, "can_select": True},
    ]

    client = _ScriptedMockClient(st0)

    def _on_pack_select(st: GameState, idx: int, targets: Optional[List[int]]) -> GameState:
        nxt = copy.copy(st)
        nxt.won = True
        nxt.state_name = "ROUND_EVAL"
        nxt.jokers = [JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1)]
        return nxt

    client.handlers["pack_select"] = _on_pack_select
    client.handlers["pack_skip"] = _on_pack_select

    rec = runner_mod.run_one_game(client, deck="b_yellow", stake=3, verbose=False)
    assert rec["won"] is True
    assert any(name == "pack_select" for name, _ in client.calls)
    assert any(name == "dismiss_win" for name, _ in client.calls)


def test_runner_cerulean_bell_consumable_bridge_error_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If use_consumable raises BridgeError on Cerulean Bell, runner must recover and continue to play."""
    monkeypatch.setattr(runner_mod, "TRACE_DIR", tmp_path)

    st0 = _make_state("SELECTING_HAND", ante=8, round_num=24, money=10)
    st0.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=100, boss=True)
    st0.hand = [
        _make_card(1, "Ace", "Spades", forced_selection=True),
        _make_card(2, "Ace", "Hearts"),
        _make_card(3, "7", "Clubs"),
        _make_card(4, "4", "Diamonds"),
    ]
    st0.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True),
    ]

    # Force a consumable attempt to test runner's BridgeError recovery specifically
    cons_calls = {"n": 0}

    def _mock_cons_dec(st: GameState) -> Any:
        if cons_calls["n"] == 0:
            cons_calls["n"] += 1
            return runner_mod.decide_in_round_consumable.__annotations__ and type(
                "ConsAct", (), {"action": "use", "index": 1, "targets": [2], "reason": "test c_justice"}
            )()
        return None

    monkeypatch.setattr(runner_mod, "decide_in_round_consumable", _mock_cons_dec)

    client = _ScriptedMockClient(st0)

    def _on_use_cons(st: GameState, idx: int, targets: Optional[List[int]]) -> GameState:
        raise BridgeError("Cannot use consumable with 2 cards highlighted on Cerulean Bell")

    def _on_play(st: GameState, cards: List[int], joker_order: Optional[List[int]]) -> GameState:
        nxt = copy.copy(st)
        nxt.won = True
        nxt.state_name = "ROUND_EVAL"
        nxt.chips = 200.0
        return nxt

    client.handlers["use_consumable"] = _on_use_cons
    client.handlers["play"] = _on_play

    rec = runner_mod.run_one_game(client, deck="b_yellow", stake=3, verbose=False)
    assert rec["won"] is True
    assert any(name == "use_consumable" for name, _ in client.calls)
    assert any(name == "play" for name, _ in client.calls)


def test_runner_amber_acorn_reorder_and_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_one_game caches known jokers, reorders hidden Amber Acorn slots, filters after play, and wins."""
    monkeypatch.setattr(runner_mod, "TRACE_DIR", tmp_path)

    j_bp = JokerCard(index=1, sort_id=101, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5)
    j_cav = JokerCard(index=2, sort_id=102, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3}})
    j_jim = JokerCard(index=3, sort_id=103, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 4})

    st0 = _make_state("BLIND_SELECT", ante=8, round_num=23, money=12)
    st0.blind_on_deck = "Boss"
    st0.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 500},
    }
    st0.jokers = [j_bp, j_cav, j_jim]

    # Hidden shuffled order on blind entry: [Jimbo, Blueprint, Cavendish]
    true_hidden = [
        JokerCard(index=1, sort_id=103, key="", name="", rarity=1, sell_cost=2, hidden=True),
        JokerCard(index=2, sort_id=101, key="", name="", rarity=3, sell_cost=5, hidden=True),
        JokerCard(index=3, sort_id=102, key="", name="", rarity=1, sell_cost=2, hidden=True),
    ]
    true_real = [copy.copy(j_jim), copy.copy(j_bp), copy.copy(j_cav)]

    client = _ScriptedMockClient(st0)

    def _on_select_blind(st: GameState) -> GameState:
        nxt = _make_state("SELECTING_HAND", ante=8, round_num=24, money=12)
        nxt.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=500, boss=True)
        nxt.jokers = [copy.copy(j) for j in true_hidden]
        nxt.hand = [
            _make_card(1, "Ace", "Spades"),
            _make_card(2, "Ace", "Hearts"),
            _make_card(3, "7", "Clubs"),
            _make_card(4, "4", "Diamonds"),
        ]
        return nxt

    def _on_reorder(st: GameState, order: List[int]) -> GameState:
        nonlocal true_real
        true_real = [true_real[i - 1] for i in order]
        nxt = copy.copy(st)
        nxt.jokers = [copy.copy(st.jokers[i - 1]) for i in order]
        for idx, (hj, rj) in enumerate(zip(nxt.jokers, true_real), start=1):
            hj.index = idx
            rj.index = idx
        return nxt

    play_count = {"n": 0}

    def _on_play(st: GameState, cards: List[int], joker_order: Optional[List[int]]) -> GameState:
        play_count["n"] += 1
        played = [st.hand[i - 1] for i in cards]
        cset = set(cards)
        held = [c for c in st.hand if c.index not in cset]
        res = score_hand(st, played, held, true_real)
        nxt = copy.copy(st)
        nxt.chips = st.chips + float(res.min_score)
        nxt.hands_left = st.hands_left - 1
        if nxt.chips >= st.blind.chips_needed or play_count["n"] >= 2:
            nxt.won = True
            nxt.state_name = "ROUND_EVAL"
        return nxt

    client.handlers["select_blind"] = _on_select_blind
    client.handlers["reorder_jokers"] = _on_reorder
    client.handlers["play"] = _on_play

    rec = runner_mod.run_one_game(client, deck="b_yellow", stake=3, verbose=False)
    assert rec["won"] is True
    assert len(rec["jokers"]) == 3
    assert any(name == "play" for name, _ in client.calls)


def test_runner_crash_trace_on_bridge_error_and_step_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BridgeError and step_guard >= 1500 must both write a crash trace before raising."""
    monkeypatch.setattr(runner_mod, "TRACE_DIR", tmp_path)

    # 1. Crash trace on BridgeError
    st_err = _make_state("BLIND_SELECT", ante=2, round_num=4, money=18)
    c_err = _ScriptedMockClient(st_err)

    def _fail_select(st: GameState) -> GameState:
        raise BridgeError("simulated socket disconnect")

    c_err.handlers["select_blind"] = _fail_select
    with pytest.raises(BridgeError, match="simulated socket disconnect"):
        runner_mod.run_one_game(c_err, deck="b_yellow", stake=3, verbose=False)
    err_logs = list(tmp_path.glob("*.log"))
    assert len(err_logs) == 1
    assert "select_blind" in err_logs[0].read_text(encoding="utf-8")

    # 2. Crash trace on step_guard >= 1500
    loop_dir = tmp_path / "loop"
    loop_dir.mkdir()
    monkeypatch.setattr(runner_mod, "TRACE_DIR", loop_dir)
    st_loop = _make_state("ROUND_EVAL", ante=3, round_num=7, money=25)
    c_loop = _ScriptedMockClient(st_loop)
    c_loop.handlers["cash_out"] = lambda st: st
    with pytest.raises(BridgeError, match="1500"):
        runner_mod.run_one_game(c_loop, deck="b_yellow", stake=3, verbose=False)
    loop_logs = list(loop_dir.glob("*.log"))
    assert len(loop_logs) == 1


def test_runner_score_check_and_audit_parity_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SCORE_CHECK trace emission, audit_scorer (SCORE_CHECK + legacy), and parity_ci contracts."""
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    monkeypatch.setattr(runner_mod, "TRACE_DIR", trace_dir)

    # 1. run_one_game emits SCORE_CHECK line on deterministic play and passes audit_traces
    st0 = _make_state("SELECTING_HAND", ante=1, round_num=1, money=14)
    st0.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300)
    st0.hand = [
        _make_card(1, "Ace", "Spades"),
        _make_card(2, "Ace", "Hearts"),
        _make_card(3, "7", "Clubs"),
        _make_card(4, "4", "Diamonds"),
    ]
    client = _ScriptedMockClient(st0)
    step = {"n": 0}

    def _on_play(st: GameState, cards: List[int], joker_order: Optional[List[int]]) -> GameState:
        step["n"] += 1
        played = [st.hand[i - 1] for i in cards]
        cset = set(cards)
        held = [c for c in st.hand if c.index not in cset]
        pred = score_hand(st, played, held)
        nxt = copy.copy(st)
        nxt.chips = st.chips + float(pred.min_score)
        nxt.hands_left = st.hands_left - 1
        if step["n"] >= 2:
            nxt.game_over = True
            nxt.state_name = "GAME_OVER"
        return nxt

    def _on_discard(st: GameState, cards: List[int], joker_order: Optional[List[int]]) -> GameState:
        nxt = copy.copy(st)
        nxt.discards_left = max(0, st.discards_left - 1)
        return nxt

    client.handlers["play"] = _on_play
    client.handlers["discard"] = _on_discard
    rec = runner_mod.run_one_game(client, deck="b_yellow", stake=3, verbose=False)
    assert rec["won"] is False

    written = Path(rec["trace_path"]).read_text(encoding="utf-8")
    assert "SCORE_CHECK " in written and "det=1 " in written

    total_sc, mis_sc = audit_traces(str(trace_dir))
    assert total_sc >= 1 and mis_sc == []

    # 2. SCORE_CHECK catches det=1 mismatches including min == 0
    sc_bad_dir = tmp_path / "sc_bad"
    sc_bad_dir.mkdir()
    (sc_bad_dir / "loss_20261211_120000_b_yellow_s3_A1_R1_Small_Blind.log").write_text(
        "=== LOSS TRACE: b_yellow Stake 3 ===\n"
        "--- Chronological Trace ---\n"
        "[A1 R1 Small Blind] SCORE_CHECK hand=Pair det=1 min=64 exp=64 max=64 actual=64\n"
        "[A1 R1 Small Blind] SCORE_CHECK hand=Pair det=1 min=0 exp=0 max=0 actual=40\n",
        encoding="utf-8",
    )
    tot_b, mis_b = audit_traces(str(sc_bad_dir))
    assert tot_b == 2 and len(mis_b) == 1

    # 3. Legacy trace without SCORE_CHECK: shop "The Magician" must NOT skip plays; pred=0 mismatch is caught
    leg_dir = tmp_path / "legacy"
    leg_dir.mkdir()
    (leg_dir / "loss_20261211_120000_b_yellow_s3_A1_R1_Small_Blind.log").write_text(
        "=== LOSS TRACE: b_yellow Stake 3 ===\n"
        "--- Chronological Trace ---\n"
        "[A1 R1 SHOP] $14 | Owned=[] | OfferJokers=[\"(c_magician, $3, 'Tarot')\"]\n"
        "[A1 R2 Big Blind] H=4 D=3 chips=0/450 -> play cards=['AceS', 'AceH'] (rollout play Pair (exp=64/450))\n"
        "[A1 R2 Big Blind] H=3 D=3 chips=64/450 -> play cards=['KingS', 'KingH'] (rollout play Pair (exp=0/450))\n"
        "[A1 R2 Big Blind] H=2 D=3 chips=124/450 -> play cards=['2S'] (lethal (High Card min=400 >= 326))\n",
        encoding="utf-8",
    )
    tot_l, mis_l = audit_traces(str(leg_dir))
    assert tot_l == 2 and len(mis_l) == 1

    # 4. parity_ci empty-dir failure when allow_empty=False, pass when allow_empty=True
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ok_s_empty, _ = check_scorer_parity(str(empty_dir))
    assert ok_s_empty is False
    ok_s_allow, _ = check_scorer_parity(str(empty_dir), allow_empty=True)
    assert ok_s_allow is True

    ok_b_empty, chk_b_empty, _ = check_live_trace_blind_targets(str(empty_dir))
    assert ok_b_empty is False and chk_b_empty == 0

    # 5. parity_ci dynamic Stake 3 blind-target check
    s3_dir = tmp_path / "stake3"
    s3_dir.mkdir()
    (s3_dir / "loss_20261211_120000_b_yellow_s3_A2_R3_The_Arm.log").write_text(
        "=== LOSS TRACE: b_yellow Stake 3 ===\n"
        "[A1 R0 BLIND] Small(300) Boss=The Pillar $14 pwr=500 p8=1000 -> select_blind (play Small)\n"
        "[A2 R3 BLIND] Small(900) Boss=The Arm $20 pwr=1200 p8=3000 -> select_blind (play Small)\n",
        encoding="utf-8",
    )
    ok_s3, chk_s3, mis_s3 = check_live_trace_blind_targets(str(s3_dir))
    assert ok_s3 is True and chk_s3 == 2 and mis_s3 == 0

    (s3_dir / "loss_20261211_120001_b_yellow_s3_A2_R3_bad.log").write_text(
        "=== LOSS TRACE: b_yellow Stake 3 ===\n"
        "[A2 R3 BLIND] Small(999) Boss=The Arm $20 pwr=1200 p8=3000 -> select_blind (play Small)\n",
        encoding="utf-8",
    )
    ok_s3_bad, chk_s3_bad, mis_s3_bad = check_live_trace_blind_targets(str(s3_dir))
    assert ok_s3_bad is False and chk_s3_bad == 3 and mis_s3_bad == 1


def test_golden_lua_json_game_state_from_dict() -> None:
    """Verify GameState.from_dict against a golden Lua bot_bridge.lua serialize_state payload."""
    lua_payload: Dict[str, Any] = {
        "state": 1,
        "state_name": "SELECTING_HAND",
        "stage": 2,
        "ready": True,
        "profile": 3,
        "profile_name": "AI_BOT",
        "profile_streak": 4,
        "profile_best_streak": 7,
        "won": False,
        "game_over": False,
        "seeded": False,
        "deck": "b_yellow",
        "stake": 3,
        "ante": 4,
        "round": 11,
        "money": 34,
        "bankrupt_at": 0,
        "interest_cap": 25,
        "interest_amount": 1,
        "skips": 1,
        "probabilities_normal": 2.0,
        "tarots_used": 6,
        "ecto_minus": 1,
        "starting_deck_size": 52,
        "chips": 1250,
        "round_eval_dollars": 0,
        "hands_left": 3,
        "discards_left": 2,
        "hands_played": 1,
        "total_hands_played": 21,
        "discards_used": 1,
        "jokers_purchased": 5,
        "base_hands": 4,
        "base_discards": 3,
        "hand_size": 8,
        "joker_slots": 5,
        "consumable_slots": 2,
        "blind_on_deck": "Boss",
        "boss_rerolled": False,
        "blind": {
            "key": "bl_pillar",
            "name": "The Pillar",
            "chips_needed": 16000,
            "mult": 2,
            "disabled": False,
            "triggered": False,
            "hands_sub": 0,
            "discards_sub": 0,
            "debuff": {},
            "boss": True,
            "only_hand": None,
        },
        "blind_choices": {
            "Small": {"key": "bl_small", "name": "Small Blind", "state": "Defeated", "chips_needed": 8000},
            "Big": {"key": "bl_big", "name": "Big Blind", "state": "Defeated", "chips_needed": 12000},
            "Boss": {"key": "bl_pillar", "name": "The Pillar", "state": "Current", "chips_needed": 16000},
        },
        "hand": [
            {
                "index": 1,
                "sort_id": 1001,
                "hidden": False,
                "rank": "Ace",
                "rank_id": 14,
                "suit": "Spades",
                "base_chips": 11,
                "bonus_chips": 0,
                "enhancement": "m_glass",
                "edition": "polychrome",
                "seal": "Red",
                "debuff": False,
                "highlighted": True,
                "forced_selection": True,
                "played_this_ante": True,
            }
        ],
        "jokers": [
            {
                "index": 1,
                "sort_id": 2001,
                "hidden": False,
                "key": "j_todo_list",
                "name": "To Do List",
                "rarity": 1,
                "cost": 4,
                "sell_cost": 2,
                "edition": None,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "debuff": False,
                "can_sell": True,
                "ability": {"to_do_poker_hand": "Pair", "extra": {"dollars": 4}},
            }
        ],
        "consumables": [
            {
                "index": 1,
                "sort_id": 3001,
                "key": "c_justice",
                "set": "Tarot",
                "name": "Justice",
                "cost": 3,
                "sell_cost": 1,
                "min_highlighted": 1,
                "max_highlighted": 1,
                "can_use": True,
            }
        ],
        "hands": {
            "Pair": {"visible": True, "level": 4, "chips": 55, "mult": 5, "l_chips": 15, "l_mult": 1, "played": 14, "played_this_round": 1},
        },
        "hands_played_this_round": ["Pair"],
        "vouchers": ["v_seed_money"],
        "tags": ["tag_double"],
        "current_round_targets": {
            "mail_rank": "Ace",
            "mail_rank_id": 14,
            "to_do_hand": "Pair",
            "most_played_poker_hand": "Pair",
        },
        "shop": {
            "jokers": [{"index": 1, "sort_id": 4001, "key": "j_blueprint", "set": "Joker", "name": "Blueprint", "cost": 10, "rarity": 3}],
            "vouchers": [{"index": 1, "sort_id": 4002, "key": "v_grabber", "set": "Voucher", "name": "Grabber", "cost": 10}],
            "boosters": [{"index": 1, "sort_id": 4003, "key": "p_arcana_mega_1", "set": "Booster", "name": "Mega Arcana Pack", "cost": 8, "choose": 2, "extra": 5}],
            "reroll_cost": 5,
            "free_rerolls": 1,
        },
        "pack": {
            "cards": [{"index": 1, "key": "c_mercury", "set": "Planet", "name": "Mercury", "can_select": True}],
            "choices_left": 1,
            "type": "SMODS_BOOSTER_OPENED",
        },
        "remaining_deck": [
            {"rank": "King", "rank_id": 13, "suit": "Hearts", "base_chips": 10, "enhancement": "none", "played_this_ante": True},
        ],
        "full_deck": [
            {"rank": "King", "rank_id": 13, "suit": "Hearts", "base_chips": 10, "enhancement": "none", "played_this_ante": True},
            {"rank": "Ace", "rank_id": 14, "suit": "Spades", "base_chips": 11, "enhancement": "m_glass", "played_this_ante": False},
        ],
    }

    st = GameState.from_dict(lua_payload)
    assert st.stake == 3
    assert st.base_hands == 4
    assert st.base_discards == 3
    assert st.total_hands_played == 21
    assert st.hand[0].played_this_ante is True
    assert st.hand[0].forced_selection is True
    assert st.remaining_deck[0].played_this_ante is True
    assert st.full_deck[1].played_this_ante is False
    assert st.get_todo_hand() == "Pair"
    assert st.shop_jokers[0].key == "j_blueprint"
    assert st.shop_boosters[0].choose == 2
    assert st.free_rerolls == 1
    assert st.pack_type == "SMODS_BOOSTER_OPENED"


def test_runner_wave1d_v2_dispatch_and_bridge_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1D: runner V2 dispatch for BLIND_SELECT/SELECTING_HAND/SHOP/PACK + BridgeError blacklist recovery."""
    from balatro_ai.engine.cards import ShopItem
    import balatro_ai.solver.joker_order as joker_order_mod
    import balatro_ai.solver_v2.search as v2_search_mod
    from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision

    monkeypatch.setattr(runner_mod, "TRACE_DIR", tmp_path)

    # 1. _maybe_reorder_utility keeps j_ceremonial rightmost even when utility_joker_order returns an order
    st_dag = _make_state("BLIND_SELECT", ante=2, round_num=3, money=10)
    st_dag.jokers = [
        JokerCard(index=1, sort_id=1, key="j_ceremonial", name="Ceremonial Dagger"),
        JokerCard(index=2, sort_id=2, key="j_blueprint", name="Blueprint"),
        JokerCard(index=3, sort_id=3, key="j_burglar", name="Burglar"),
    ]
    c_dag = _ScriptedMockClient(st_dag)
    monkeypatch.setattr(runner_mod, "utility_joker_order", lambda st, tk: [1, 2, 3])
    runner_mod._maybe_reorder_utility(c_dag, st_dag, ["j_burglar"])
    assert ("reorder_jokers", [2, 3, 1]) in c_dag.calls

    # 2. BLIND_SELECT (choose_blind_select_joker_order) -> SELECTING_HAND (v2 luchador + in-round sell_consumable) -> PACK (sell/use consumable) -> SHOP (merged cons + BridgeError blacklist + swap buy_and_use)
    st0 = _make_state("BLIND_SELECT", ante=4, round_num=10, money=20)
    st0.blind_on_deck = "Boss"
    st0.blind_choices = {
        "Small": {"state": "Defeated"},
        "Big": {"state": "Defeated"},
        "Boss": {"key": "bl_wall", "name": "The Wall", "state": "Select", "chips_needed": 1000},
    }
    st0.jokers = [
        JokerCard(index=1, sort_id=10, key="j_luchador", name="Luchador", sell_cost=2),
        JokerCard(index=2, sort_id=11, key="j_burnt", name="Burnt Joker", sell_cost=4),
        JokerCard(index=3, sort_id=12, key="j_blueprint", name="Blueprint", sell_cost=5),
    ]
    st0.joker_slots = 3
    st0.consumables = [
        ConsumableCard(index=1, sort_id=201, key="c_lovers", set="Tarot", name="The Lovers", can_use=True),
    ]

    client = _ScriptedMockClient(st0)
    seen_dagger_fn = {"callable": False}
    burnt_reordered = {"n": 0}
    in_round_cons_step = {"n": 0}
    pack_step = {"n": 0}
    shop_step = {"n": 0}
    seen_shop_actions_taken: List[int] = []
    pre_shop_cons_called = {"n": 0}

    def _mock_bs_order(st: GameState, dagger_eval_fn: Any = None) -> Optional[List[int]]:
        seen_dagger_fn["callable"] = callable(dagger_eval_fn)
        return [3, 2, 1]

    monkeypatch.setattr(joker_order_mod, "choose_blind_select_joker_order", _mock_bs_order, raising=False)
    monkeypatch.setattr(joker_order_mod, "choose_discard_joker_order", lambda *_a, **_kw: None, raising=False)
    monkeypatch.setattr(v2_search_mod, "solve_blind_select", lambda st, ctx=None: BlindDecision("select_blind", "play"))
    # V2 Luchador returns None -> MUST NOT fall back to V1 _find_luchador_sell_index on The Wall!
    monkeypatch.setattr(v2_search_mod, "choose_luchador_sell", lambda st, ctx=None: None, raising=False)
    monkeypatch.setattr(v2_search_mod, "choose_verdant_leaf_sell", lambda st, ctx=None: None)
    monkeypatch.setattr(v2_search_mod, "_SHOP_CONS_MERGED", True, raising=False)

    def _mock_in_round_cons(st: GameState, ctx: Any = None) -> Optional[ConsumableAction]:
        in_round_cons_step["n"] += 1
        if in_round_cons_step["n"] == 1:
            return ConsumableAction("sell", 1, reason="free slot for blue seal")
        return None

    def _mock_pre_shop_cons(st: GameState, ctx: Any = None) -> Optional[ConsumableAction]:
        pre_shop_cons_called["n"] += 1
        return ConsumableAction("use", 1, reason="should be skipped when merged")

    def _mock_solve_pack(st: GameState, ctx: Any = None) -> ConsumableAction:
        pack_step["n"] += 1
        if pack_step["n"] == 1:
            return ConsumableAction("sell_consumable", 1, reason="free slot for emperor")
        if pack_step["n"] == 2:
            return ConsumableAction("use_consumable", 1, targets=[1], reason="use held tarot")
        return ConsumableAction("pack_select", 1, reason="pick emperor")

    def _mock_solve_shop(st: GameState, ctx: Any = None, shop_actions_taken: int = 0) -> ShopDecision:
        shop_step["n"] += 1
        seen_shop_actions_taken.append(shop_actions_taken)
        if shop_step["n"] == 1:
            return ShopDecision("use_consumable", "", 1, "use c_hermit")
        if shop_step["n"] == 2:
            return ShopDecision("sell_consumable", "", 1, "sell junk")
        if shop_step["n"] == 3:
            # First buy_and_use will fail with BridgeError and get blacklisted
            return ShopDecision("buy_and_use", "jokers", 1, "use c_wheel")
        if shop_step["n"] == 4:
            # Failed item (sort_id=301) must have been masked out of st.shop_jokers
            assert all(it.sort_id != 301 for it in st.shop_jokers)
            dec = ShopDecision("sell_joker", "", 1, "swap for c_ankh", 302, "c_ankh")
            dec.buy_after_sell_use = True  # type: ignore[attr-defined]
            return dec
        return ShopDecision("next_round", reason="done")

    monkeypatch.setattr(v2_search_mod, "decide_in_round_consumable", _mock_in_round_cons)
    monkeypatch.setattr(v2_search_mod, "decide_shop_consumable", _mock_pre_shop_cons)
    monkeypatch.setattr(v2_search_mod, "solve_pack", _mock_solve_pack)
    monkeypatch.setattr(v2_search_mod, "solve_shop", _mock_solve_shop)

    def _on_select_blind(st: GameState) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.state_name = "SELECTING_HAND"
        nxt.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=1000, boss=True)
        nxt.hand = [_make_card(1, "Ace", "Spades"), _make_card(2, "Ace", "Hearts")]
        nxt.discards_used = 0
        nxt.discards_left = 2
        return nxt

    def _on_sell_cons(st: GameState, idx: int) -> GameState:
        nxt = copy.deepcopy(st)
        if nxt.consumables:
            nxt.consumables.pop(0)
        return nxt

    def _on_use_cons(st: GameState, idx: int, targets: Optional[List[int]]) -> GameState:
        nxt = copy.deepcopy(st)
        if nxt.state_name == "SHOP":
            # Succeed on SHOP use_consumable
            nxt.consumables.pop(0)
            nxt.money += 10
        elif nxt.consumables:
            nxt.consumables.pop(0)
        return nxt

    def _on_discard(st: GameState, cards: List[int], joker_order: Optional[List[int]]) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.discards_left = max(0, nxt.discards_left - 1)
        nxt.discards_used += 1
        return nxt

    def _on_play(st: GameState, cards: List[int], joker_order: Optional[List[int]]) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.state_name = "ARCANA_PACK"
        nxt.pack_choices_left = 1
        nxt.pack_cards = [{"index": 1, "key": "c_emperor", "set": "Tarot", "name": "The Emperor", "can_select": True}]
        nxt.consumables = [
            ConsumableCard(index=1, sort_id=202, key="c_fool", set="Tarot", name="The Fool", can_use=True),
            ConsumableCard(index=2, sort_id=203, key="c_hermit", set="Tarot", name="The Hermit", can_use=True),
        ]
        return nxt

    def _on_pack_select(st: GameState, idx: int, targets: Optional[List[int]]) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.state_name = "SHOP"
        nxt.pack_cards = []
        nxt.pack_choices_left = 0
        nxt.consumables = [
            ConsumableCard(index=1, sort_id=210, key="c_hermit", set="Tarot", name="The Hermit", can_use=True),
            ConsumableCard(index=2, sort_id=211, key="c_lovers", set="Tarot", name="The Lovers", can_use=True),
        ]
        nxt.shop_jokers = [
            ShopItem(index=1, sort_id=301, key="c_wheel_of_fortune", set="Tarot", name="Wheel", cost=3, can_buy_and_use=True),
            ShopItem(index=2, sort_id=302, key="c_ankh", set="Spectral", name="Ankh", cost=4, can_buy_and_use=True),
        ]
        return nxt

    def _on_buy_card(st: GameState, area: str, idx: int, buy_and_use: bool) -> GameState:
        if idx == 1 and buy_and_use:
            raise BridgeError("simulated check_use rejection on c_wheel_of_fortune")
        nxt = copy.deepcopy(st)
        if idx == 2 and buy_and_use:
            nxt.won = True
        return nxt

    def _on_sell_joker(st: GameState, idx: int) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.jokers.pop(idx - 1)
        return nxt

    def _on_reorder(st: GameState, order: List[int]) -> GameState:
        if st.state_name == "SELECTING_HAND":
            burnt_reordered["n"] += 1
        return st

    client.handlers["select_blind"] = _on_select_blind
    client.handlers["sell_consumable"] = _on_sell_cons
    client.handlers["use_consumable"] = _on_use_cons
    client.handlers["discard"] = _on_discard
    client.handlers["play"] = _on_play
    client.handlers["pack_select"] = _on_pack_select
    client.handlers["buy_card"] = _on_buy_card
    client.handlers["sell_joker"] = _on_sell_joker
    client.handlers["reorder_jokers"] = _on_reorder

    rec = runner_mod.run_one_game(client, deck="b_yellow", stake=8, verbose=False, solver="v2")
    assert rec["won"] is True
    assert seen_dagger_fn["callable"] is True
    assert ("reorder_jokers", [3, 2, 1]) in client.calls
    assert burnt_reordered["n"] == 0, "Eager j_burnt reorder must be skipped when choose_discard_joker_order exists"
    assert pre_shop_cons_called["n"] == 0, "decide_shop_consumable must be skipped when _SHOP_CONS_MERGED is True"
    assert not any(name == "pack_skip" for name, _ in client.calls), "PACK sell/use_consumable must NOT fall into pack_skip"
    # Luchador was NOT sold in SELECTING_HAND (the only sell_joker happened in SHOP swap)
    assert sum(1 for name, _ in client.calls if name == "sell_joker") == 1
    # In-round sell + PACK sell + SHOP sell = 3 sell_consumable calls
    assert sum(1 for name, _ in client.calls if name == "sell_consumable") == 3
    # SHOP use_consumable and sell_consumable did NOT increment policy_shop_actions: [0, 0, 0, 1]
    assert seen_shop_actions_taken[:4] == [0, 0, 0, 1]
    # Failed buy_and_use(1) recovered cleanly and swap_complete buy_and_use(2) succeeded
    assert ("buy_card", ("jokers", 1, True)) in client.calls
    assert ("buy_card", ("jokers", 2, True)) in client.calls

    # 3. SHOP use_consumable BridgeError blacklist prevents repeat loop + pre-Wave-3 cdec sell_joker dispatch
    st_err = _make_state("SHOP", ante=3, round_num=6, money=15)
    st_err.jokers = [
        JokerCard(index=1, sort_id=50, key="j_joker", name="Joker", sell_cost=2),
        JokerCard(index=2, sort_id=51, key="j_cavendish", name="Cavendish", sell_cost=3),
    ]
    st_err.consumables = [
        ConsumableCard(index=1, sort_id=601, key="c_ankh", set="Spectral", name="Ankh", can_use=True),
    ]
    c_err = _ScriptedMockClient(st_err)
    cons_pre_n = {"n": 0}
    shop_err_n = {"n": 0}
    use_err_calls = {"n": 0}

    monkeypatch.setattr(v2_search_mod, "_SHOP_CONS_MERGED", False, raising=False)

    def _pre_sell_joker(st: GameState, ctx: Any = None) -> Optional[ConsumableAction]:
        cons_pre_n["n"] += 1
        if cons_pre_n["n"] == 1:
            return ConsumableAction("sell_joker", 1, reason="prep c_ankh")
        return None

    def _shop_loop_use(st: GameState, ctx: Any = None, shop_actions_taken: int = 0) -> ShopDecision:
        shop_err_n["n"] += 1
        # Deliberately keep returning use_consumable(1) even after BridgeError to verify blacklist breaks loop!
        return ShopDecision("use_consumable", "", 1, "use c_ankh")

    def _fail_use_cons(st: GameState, idx: int, targets: Optional[List[int]]) -> GameState:
        use_err_calls["n"] += 1
        raise BridgeError("blocked c_ankh")

    def _err_sell_joker(st: GameState, idx: int) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.jokers.pop(idx - 1)
        return nxt

    def _err_next_round(st: GameState) -> GameState:
        nxt = copy.deepcopy(st)
        nxt.won = True
        return nxt

    c_err.handlers["sell_joker"] = _err_sell_joker
    c_err.handlers["use_consumable"] = _fail_use_cons
    c_err.handlers["next_round"] = _err_next_round
    monkeypatch.setattr(v2_search_mod, "decide_shop_consumable", _pre_sell_joker)
    monkeypatch.setattr(v2_search_mod, "solve_shop", _shop_loop_use)

    rec_err = runner_mod.run_one_game(c_err, deck="b_yellow", stake=8, verbose=False, solver="v2")
    assert rec_err["won"] is True
    assert ("sell_joker", (1,)) in c_err.calls
    assert use_err_calls["n"] == 1, "Blacklisted consumable must NOT be retried after BridgeError"
    assert ("next_round", ()) in c_err.calls
