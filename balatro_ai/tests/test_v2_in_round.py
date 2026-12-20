"""Unit tests for Wave 2B: solver_v2/in_round.py (optimal stopping, seal-unblock sell, Pure-Bellman j_luchador)."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any, List, Set

import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState
from balatro_ai.solver_v2 import in_round as in_round_mod
from balatro_ai.solver_v2 import search as search_mod
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v2.in_round import (
    choose_luchador_sell,
    choose_verdant_leaf_sell,
    decide_in_round_consumable,
)
from balatro_ai.solver_v2.search import V2SolverContext
from balatro_ai.solver_v2.value_model import BootstrapValueV0
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {"balatro_ai.solver", "balatro_ai.train"}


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


def _ctx(n_samples: int = 16) -> V2SolverContext:
    return V2SolverContext(model=BootstrapValueV0(), n_sim_samples=n_samples)


def test_in_round_loc_and_zero_forbidden_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard CI rules: in_round.py <= 120 LOC, zero solver/train imports, and late search_mod lookup intercepts."""
    path = _REPO_ROOT / "balatro_ai/solver_v2/in_round.py"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 120, f"in_round.py LOC {len(lines)} > 120 hard cap"

    mods = _imported_modules(path)
    for mod in mods:
        for bad in _FORBIDDEN_IMPORTS:
            assert mod != bad and not mod.startswith(bad + "."), (
                f"Forbidden import {mod!r} found in in_round.py"
            )

    # Verify late attribute lookup via search_mod intercepts both decide_in_round_consumable and choose_luchador_sell
    calls: List[int] = []

    def _fake_batch(states: Any, ctx: Any, n_eff: int, **kwargs: Any) -> Any:
        calls.append(len(states))
        stub = CombatStats(1.0, 1000.0, 1000.0, 2.0, 1.0, 1000.0, 1000.0, 1.0, 0.5, False, 500.0, 1000.0)
        vals = [0.9 if idx == 1 else 0.2 for idx in range(len(states))]
        return vals, vals, [stub for _ in states]

    monkeypatch.setattr(search_mod, "_eval_j_full_batch", _fake_batch)

    st = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=10000, mult=2.0, boss=True, disabled=False)
    st.jokers = [make_joker("j_luchador", index=1, sell_cost=2)]
    assert choose_luchador_sell(st, ctx=_ctx()) == 1
    assert calls == [2]

    st.consumables = [ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury", can_use=True)]
    act = decide_in_round_consumable(st, ctx=_ctx())
    assert act is not None and act.action == "use" and act.index == 1
    assert len(calls) == 2


def test_in_round_sell_unblock_blue_seal_and_guards() -> None:
    """Blue Seal unblock sells off-build c_mars & junk c_lovers, refuses to sell c_death/c_mercury/Negative."""
    ctx = _ctx()
    st = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st.round = 7
    st.hands_left = 4
    st.discards_left = 0
    st.consumable_slots = 2
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    st.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=st.full_deck[0].sort_id),
        make_card("Ace", "Hearts", index=2, sort_id=st.full_deck[1].sort_id),
        make_card("King", "Spades", seal="Blue", index=3, sort_id=st.full_deck[2].sort_id),
        make_card("7", "Clubs", index=4, sort_id=st.full_deck[3].sort_id),
        make_card("2", "Diamonds", index=5, sort_id=st.full_deck[4].sort_id),
    ]
    st.full_deck[2].seal = "Blue"

    # 1. Full slots with off-build c_mars -> sells c_mars to unblock Blue Seal
    st_mars = copy.deepcopy(st)
    st_mars.consumables = [
        ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True),
        ConsumableCard(index=2, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True),
    ]
    act_m = decide_in_round_consumable(st_mars, ctx=ctx)
    assert act_m is not None and act_m.action == "sell" and act_m.index == 1 and "unblock" in act_m.reason

    # 2. Full slots with [c_justice, c_mars] -> sells c_mars (index 2), preserves c_justice
    st_jm = copy.deepcopy(st)
    st_jm.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=True),
        ConsumableCard(index=2, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True),
    ]
    act_jm = decide_in_round_consumable(st_jm, ctx=ctx)
    assert act_jm is not None and act_jm.action == "sell" and act_jm.index == 2

    # 3. Full slots with [c_lovers, c_lovers] (with existing enhanced cards so $1 > Wild) -> sells c_lovers to unblock Blue Seal
    st_lov = copy.deepcopy(st)
    for k in range(6, 10):
        st_lov.full_deck[k].enhancement = "m_bonus"
    st_lov.consumables = [
        ConsumableCard(index=1, key="c_lovers", set="Tarot", name="The Lovers", sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=True),
        ConsumableCard(index=2, key="c_lovers", set="Tarot", name="The Lovers", sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    act_lov = decide_in_round_consumable(st_lov, ctx=ctx)
    assert act_lov is not None and act_lov.action == "sell" and "c_lovers" in act_lov.reason

    # 4. Full slots with on-build c_mercury -> USES c_mercury instead of selling it
    st_merc = copy.deepcopy(st)
    st_merc.consumables = [
        ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury", sell_cost=1, can_use=True),
        ConsumableCard(index=2, key="c_mercury", set="Planet", name="Mercury", sell_cost=1, can_use=True),
    ]
    act_merc = decide_in_round_consumable(st_merc, ctx=ctx)
    assert act_merc is not None and act_merc.action == "use" and act_merc.index == 1

    # 5. Full slots with c_death -> NEVER sells c_death (uses it to copy Blue Seal instead)
    st_d = copy.deepcopy(st)
    st_d.consumable_slots = 1
    st_d.consumables = [
        ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    act_d = decide_in_round_consumable(st_d, ctx=ctx)
    assert act_d is not None and act_d.action == "use" and act_d.targets and act_d.targets[1] == 3

    # 6. Guard #1: Negative consumable is NEVER sold (selling shrinks consumable_slots by -1, freeing 0 slots)
    st_neg = copy.deepcopy(st)
    st_neg.consumable_slots = 1
    st_neg.consumables = [
        ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", edition="negative", sell_cost=1, can_use=True),
    ]
    act_neg = decide_in_round_consumable(st_neg, ctx=ctx)
    assert act_neg is None or act_neg.action != "sell"

    st_neg_mix = copy.deepcopy(st)
    st_neg_mix.consumable_slots = 2
    st_neg_mix.consumables = [
        ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", edition="negative", sell_cost=1, can_use=True),
        ConsumableCard(index=2, key="c_mars", set="Planet", name="Mars", edition=None, sell_cost=1, can_use=True),
    ]
    act_nm = decide_in_round_consumable(st_neg_mix, ctx=ctx)
    assert act_nm is not None and act_nm.action == "sell" and act_nm.index == 2

    # 7. Debuffed Blue Seal does NOT trigger unblock sell
    st_deb = copy.deepcopy(st_mars)
    st_deb.hand[2].debuff = True
    act_deb = decide_in_round_consumable(st_deb, ctx=ctx)
    assert act_deb is None or act_deb.action != "sell"

    # 8. Observatory + Blue Seal still sells off-build c_mars to spawn primary Planet
    st_obs = copy.deepcopy(st_mars)
    st_obs.vouchers = ["v_observatory"]
    act_obs = decide_in_round_consumable(st_obs, ctx=ctx)
    assert act_obs is not None and act_obs.action == "sell" and act_obs.index == 1


def test_in_round_sell_unblock_purple_vagabond_sixth_campfire() -> None:
    """In-round sell unblocks Purple Seal, Vagabond ($3+$1 ok vs $4+$1 blocked), Sixth Sense, and Campfire."""
    ctx = _ctx()
    base = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    base.round = 7
    base.hands_left = 4
    base.discards_left = 1
    base.consumable_slots = 1
    base.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    base.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
    base.hand = [
        make_card("Ace", "Spades", index=1, sort_id=base.full_deck[0].sort_id),
        make_card("Ace", "Hearts", index=2, sort_id=base.full_deck[1].sort_id),
        make_card("7", "Clubs", index=3, sort_id=base.full_deck[2].sort_id),
        make_card("5", "Diamonds", index=4, sort_id=base.full_deck[3].sort_id),
        make_card("2", "Spades", index=5, sort_id=base.full_deck[4].sort_id),
    ]
    mars = ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True)

    # 1. Purple Seal unblock: sells c_mars when discards_left > 0; skipped when discards_left == 0; refuses c_death
    st_purp = copy.deepcopy(base)
    st_purp.hand[4].seal = "Purple"
    st_purp.full_deck[4].seal = "Purple"
    st_purp.consumables = [copy.copy(mars)]
    act_p = decide_in_round_consumable(st_purp, ctx=ctx)
    assert act_p is not None and act_p.action == "sell" and act_p.index == 1

    st_purp0 = copy.deepcopy(st_purp)
    st_purp0.discards_left = 0
    act_p0 = decide_in_round_consumable(st_purp0, ctx=ctx)
    assert act_p0 is None or act_p0.action != "sell"

    st_purp_d = copy.deepcopy(st_purp)
    st_purp_d.remaining_deck = [
        make_card("King", "Spades", enhancement="m_steel", seal="Blue", sort_id=9001),
        make_card("3", "Hearts", sort_id=9003),
    ]
    st_purp_d.full_deck.extend(copy.deepcopy(st_purp_d.remaining_deck))
    st_purp_d.consumables = [
        ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    assert decide_in_round_consumable(st_purp_d, ctx=ctx) is None, "Must NOT sell c_death for Purple Seal random Tarot"

    # 2. Vagabond: $3 + $1 <= $4 sells c_mars; $4 + $1 > $4 blocks sell (Guard #2)
    st_vag3 = copy.deepcopy(base)
    st_vag3.money = 3
    st_vag3.discards_left = 0
    st_vag3.jokers = [make_joker("j_vagabond", index=1), make_joker("j_jolly", index=2), make_joker("j_cavendish", index=3)]
    st_vag3.consumables = [copy.copy(mars)]
    act_v3 = decide_in_round_consumable(st_vag3, ctx=ctx)
    assert act_v3 is not None and act_v3.action == "sell" and act_v3.index == 1

    st_vag4_unusable = copy.deepcopy(st_vag3)
    st_vag4_unusable.money = 4
    st_vag4_unusable.joker_slots = 3
    st_vag4_unusable.consumables = [
        ConsumableCard(index=1, key="c_judgement", set="Tarot", name="Judgement", sell_cost=1, can_use=False),
    ]
    assert decide_in_round_consumable(st_vag4_unusable, ctx=ctx) is None, "Guard #2 must block $4+$1 > $4 Vagabond sell"

    st_vag4_mars = copy.deepcopy(st_vag3)
    st_vag4_mars.money = 4
    act_v4m = decide_in_round_consumable(st_vag4_mars, ctx=ctx)
    assert act_v4m is None or act_v4m.action != "sell", f"Must NEVER sell at $4 with Vagabond-only, got {act_v4m}"

    st_vag3_death = copy.deepcopy(st_vag3)
    st_vag3_death.remaining_deck = [
        make_card("King", "Spades", enhancement="m_steel", seal="Blue", sort_id=9002),
        make_card("4", "Diamonds", sort_id=9004),
    ]
    st_vag3_death.full_deck.extend(copy.deepcopy(st_vag3_death.remaining_deck))
    st_vag3_death.discards_left = 1
    st_vag3_death.consumables = [
        ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", sell_cost=1, min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    assert decide_in_round_consumable(st_vag3_death, ctx=ctx) is None, "Must NOT sell c_death to unblock Vagabond"

    # 3. Sixth Sense: hands_played == 0 + non-stone 6 sells c_mars; blocked if hands_played > 0 or 6 is Stone
    st_six = copy.deepcopy(base)
    st_six.hands_played = 0
    st_six.discards_left = 0
    st_six.jokers = [make_joker("j_sixth_sense", index=1), make_joker("j_jolly", index=2), make_joker("j_cavendish", index=3)]
    st_six.hand[3] = make_card("6", "Diamonds", index=4, sort_id=st_six.full_deck[3].sort_id)
    st_six.consumables = [copy.copy(mars)]
    act_s = decide_in_round_consumable(st_six, ctx=ctx)
    assert act_s is not None and act_s.action == "sell" and act_s.index == 1

    st_six_p1 = copy.deepcopy(st_six)
    st_six_p1.hands_played = 1
    act_s1 = decide_in_round_consumable(st_six_p1, ctx=ctx)
    assert act_s1 is None or act_s1.action != "sell"

    st_six_stone = copy.deepcopy(st_six)
    st_six_stone.hand[3].enhancement = "m_stone"
    act_ss = decide_in_round_consumable(st_six_stone, ctx=ctx)
    assert act_ss is None or act_ss.action != "sell"

    # 4. Campfire: sells c_mars when p_b < 0.90; holds when blind is already won (p_b >= 0.90)
    st_cf_easy = copy.deepcopy(base)
    st_cf_easy.discards_left = 0
    st_cf_easy.jokers = [make_joker("j_campfire", index=1, ability={"x_mult": 1.0}), make_joker("j_jolly", index=2), make_joker("j_cavendish", index=3)]
    st_cf_easy.consumables = [copy.copy(mars)]
    act_cfe = decide_in_round_consumable(st_cf_easy, ctx=ctx)
    assert act_cfe is None or act_cfe.action != "sell"

    st_cf_tight = copy.deepcopy(st_cf_easy)
    st_cf_tight.hands_left = 1
    st_cf_tight.hands["Pair"].level = 4
    st_cf_tight.hands["Pair"].chips = 55
    st_cf_tight.hands["Pair"].mult = 5
    # With Campfire 1.0x, Pair of Aces + Jolly + Cavendish = (55+22)*(5+8)*3 = 3003; at 1.25x = 3753
    st_cf_tight.blind = BlindInfo(key="bl_boss", name="The Hook", chips_needed=3400, mult=2.0, boss=True)
    act_cf = decide_in_round_consumable(st_cf_tight, ctx=ctx)
    assert act_cf is not None and act_cf.action == "sell" and act_cf.index == 1


def test_in_round_optimal_stopping_and_empty_hand_guards() -> None:
    """Empty-hand guards block c_immolate (<=5) & c_hanged_man (<=targets); optimal stopping holds on plain Turn-1."""
    ctx = _ctx()

    # 1. c_immolate blocked when len(hand) <= 5 (empty-hand crash guard), allowed when len(hand) >= 6
    st_imm = base_state(deck="b_yellow", ante=2, money=5, stake=8, state_name="SELECTING_HAND")
    st_imm.round = 4
    st_imm.hands_left = 4
    st_imm.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_imm.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
    st_imm.hand = [
        make_card(r, s, index=k + 1, sort_id=st_imm.full_deck[k].sort_id)
        for k, (r, s) in enumerate((("Ace", "Spades"), ("Ace", "Hearts"), ("7", "Clubs"), ("5", "Diamonds"), ("2", "Clubs")))
    ]
    st_imm.consumables = [ConsumableCard(index=1, key="c_immolate", set="Spectral", name="Immolate", can_use=True)]
    assert decide_in_round_consumable(st_imm, ctx=ctx) is None, "c_immolate with len(hand) == 5 must be blocked"

    st_imm6 = copy.deepcopy(st_imm)
    st_imm6.hand.append(make_card("3", "Hearts", index=6, sort_id=st_imm6.full_deck[5].sort_id))
    act_imm6 = decide_in_round_consumable(st_imm6, ctx=ctx)
    assert act_imm6 is not None and act_imm6.action == "use" and act_imm6.index == 1

    # 2. c_hanged_man blocked when len(hand) <= len(targets)
    st_hm = copy.deepcopy(st_imm)
    st_hm.hand = st_hm.hand[:2]
    st_hm.consumables = [
        ConsumableCard(index=1, key="c_hanged_man", set="Tarot", name="The Hanged Man", min_highlighted=1, max_highlighted=2, can_use=True),
    ]
    assert decide_in_round_consumable(st_hm, ctx=ctx) is None, "c_hanged_man must not destroy entire hand"

    # 3. Optimal stopping holds c_chariot on Turn-1 plain hand when Baron Blue-Seal King sits in remaining_deck
    st_opt = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_opt.round = 10
    st_opt.hands_left = 4
    st_opt.discards_left = 2
    st_opt.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=400, mult=1.0, boss=False)
    st_opt.jokers = [make_joker("j_baron", index=1), make_joker("j_jolly", index=2), make_joker("j_cavendish", index=3)]
    st_opt.hand = [
        make_card("Ace", "Spades", index=1, sort_id=st_opt.full_deck[0].sort_id),
        make_card("Ace", "Hearts", index=2, sort_id=st_opt.full_deck[1].sort_id),
        make_card("7", "Clubs", index=3, sort_id=st_opt.full_deck[2].sort_id),
        make_card("5", "Diamonds", index=4, sort_id=st_opt.full_deck[3].sort_id),
        make_card("3", "Clubs", index=5, sort_id=st_opt.full_deck[4].sort_id),
    ]
    st_opt.remaining_deck = [
        make_card("King", "Spades", seal="Blue", sort_id=95001),
        make_card("King", "Hearts", seal="Blue", sort_id=95002),
        make_card("4", "Spades", sort_id=95003),
        make_card("6", "Hearts", sort_id=95004),
    ]
    st_opt.full_deck.extend(copy.deepcopy(st_opt.remaining_deck))
    st_opt.consumables = [
        ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_opt, ctx=ctx) is None, "c_chariot must wait for Baron Blue-Seal King in remaining_deck"

    # Once the Blue-Seal Baron King is drawn into hand, c_chariot fires immediately on it
    st_opt_drawn = copy.deepcopy(st_opt)
    st_opt_drawn.hand[2] = make_card("King", "Spades", seal="Blue", index=3, sort_id=95001)
    st_opt_drawn.remaining_deck = st_opt_drawn.remaining_deck[2:]
    act_cd = decide_in_round_consumable(st_opt_drawn, ctx=ctx)
    assert act_cd is not None and act_cd.action == "use" and act_cd.targets == [3]

    # 4. c_justice holds on easy Small Blind (p_b == 1.0, 1/2 slots)
    st_j_easy = copy.deepcopy(st_opt)
    st_j_easy.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_j_easy, ctx=ctx) is None


def test_choose_luchador_sell_pure_bellman(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure-Bellman choose_luchador_sell keeps on won A3 Boss, sells on lethal Vessel/Plant/Needle, guards edge cases."""
    ctx = _ctx()

    # 1. Won Ante 3 Boss (p_next == 1.0) -> KEEPS j_luchador for future lethal Bosses
    for money in (10, 25):
        st_win = base_state(deck="b_yellow", ante=3, money=money, stake=8, state_name="SELECTING_HAND")
        st_win.round = 9
        st_win.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=1000, mult=2.0, boss=True, disabled=False)
        st_win.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_hook", "state": "Current", "chips_needed": 1000}}
        st_win.jokers = [
            make_joker("j_jolly", index=1),
            make_joker("j_cavendish", index=2),
            make_joker("j_luchador", index=3, sell_cost=2),
        ]
        assert choose_luchador_sell(st_win, ctx=ctx) is None, f"Must keep j_luchador on won A3 Boss (money={money})"

    # 2. Lethal Ante 8 Violet Vessel -> SELLS j_luchador immediately (returns 1-based index 5)
    st_vv = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_vv.round = 24
    st_vv.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True, disabled=False)
    st_vv.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "state": "Current", "chips_needed": 1200000}}
    st_vv.hands["Pair"].level = 12
    st_vv.hands["Pair"].chips = 175
    st_vv.hands["Pair"].mult = 13
    st_vv.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_duo", index=3),
        make_joker("j_cavendish", index=4),
        make_joker("j_luchador", index=5, sell_cost=2),
    ]
    assert choose_luchador_sell(st_vv, ctx=ctx) == 5

    # 3. Lethal Ante 4 The Plant (debuffed faces) -> SELLS j_luchador immediately (index 4)
    st_pl = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_pl.round = 12
    st_pl.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=20000, mult=2.0, boss=True, disabled=False)
    st_pl.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_plant", "state": "Current", "chips_needed": 20000}}
    st_pl.hands["Pair"].level = 5
    st_pl.hands["Pair"].chips = 70
    st_pl.hands["Pair"].mult = 6
    for c in st_pl.full_deck:
        if c.rank_id in (11, 12, 13):
            c.debuff = True
    st_pl.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_smiley", index=3),
        make_joker("j_luchador", index=4, sell_cost=2),
    ]
    assert choose_luchador_sell(st_pl, ctx=ctx) == 4

    # 4. Lethal Ante 4 The Needle (1 hand vs 4 restored) -> SELLS j_luchador immediately
    st_nd = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_nd.round = 12
    st_nd.base_hands = 4
    st_nd.hands_left = 1
    st_nd.blind = BlindInfo(key="bl_needle", name="The Needle", chips_needed=12000, mult=1.0, boss=True, disabled=False)
    st_nd.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_needle", "state": "Current", "chips_needed": 12000}}
    st_nd.hands["Pair"].level = 4
    st_nd.hands["Pair"].chips = 55
    st_nd.hands["Pair"].mult = 5
    st_nd.jokers = [
        make_joker("j_jolly", index=1),
        make_joker("j_duo", index=2),
        make_joker("j_cavendish", index=3),
        make_joker("j_luchador", index=4, sell_cost=2),
    ]
    assert choose_luchador_sell(st_nd, ctx=ctx) == 4

    # 5. Guards: non-Boss, already-disabled Boss, debuffed j_luchador, Eternal j_luchador, unknown hidden Acorn
    st_nb = copy.deepcopy(st_pl)
    st_nb.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=20000, mult=1.0, boss=False, disabled=False)
    assert choose_luchador_sell(st_nb, ctx=ctx) is None

    st_dis = copy.deepcopy(st_pl)
    st_dis.blind.disabled = True
    assert choose_luchador_sell(st_dis, ctx=ctx) is None

    st_deb = copy.deepcopy(st_pl)
    st_deb.jokers[3].debuff = True
    assert choose_luchador_sell(st_deb, ctx=ctx) is None

    st_et = copy.deepcopy(st_pl)
    st_et.jokers[3].eternal = True
    st_et.jokers[3].can_sell = False
    assert choose_luchador_sell(st_et, ctx=ctx) is None

    st_acorn_unk = copy.deepcopy(st_vv)
    st_acorn_unk.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=400000, mult=2.0, boss=True, disabled=False)
    st_acorn_unk.jokers[4].hidden = True
    st_acorn_unk.jokers[4].key = ""
    assert choose_luchador_sell(st_acorn_unk, ctx=ctx) is None

    # 6. Verify st_keep passed into _eval_j_full_batch disables can_sell on j_luchador while s_sell disables blind
    seen_states: List[GameState] = []

    def _capture(states: Any, c: Any, n: int, **kw: Any) -> Any:
        seen_states.extend(states)
        stub = CombatStats(0.5, 100.0, 100.0, 0.0, 0.5, 100.0, 100.0, 0.5, 0.2, False, 100.0, 100.0)
        return [0.1, 0.9], [0.1, 0.9], [stub, stub]

    monkeypatch.setattr(search_mod, "_eval_j_full_batch", _capture)
    assert choose_luchador_sell(st_pl, ctx=ctx) == 4
    assert len(seen_states) == 2
    assert seen_states[0].jokers[3].can_sell is False, "st_keep must suppress fast_sim auto-sell on j_luchador"
    assert seen_states[1].blind.disabled is True, "s_sell must disable the active Boss Blind"


def test_choose_verdant_leaf_sell_preserved() -> None:
    """Smoke check that choose_verdant_leaf_sell remains intact in in_round.py."""
    ctx = _ctx()
    st_vl = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_vl.round = 24
    st_vl.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=400000, mult=2.0, boss=True, disabled=False)
    st_vl.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_leaf", "state": "Current", "chips_needed": 400000}}
    for c in st_vl.full_deck:
        c.debuff = True
    st_vl.hands["Pair"].level = 12
    st_vl.hands["Pair"].chips = 175
    st_vl.hands["Pair"].mult = 13
    st_vl.jokers = [
        make_joker("j_photograph", index=1, eternal=True, can_sell=False),
        make_joker("j_hanging_chad", index=2, eternal=True, can_sell=False),
        make_joker("j_duo", index=3, eternal=True, can_sell=False),
        make_joker("j_cavendish", index=4, eternal=True, can_sell=False),
        make_joker("j_joker", index=5, eternal=False, can_sell=True, sell_cost=1),
    ]
    assert choose_verdant_leaf_sell(st_vl, ctx=ctx) == 5



def test_mid_combat_boss_reroll_not_hallucinated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #1 regression: in-round Luchador & consumables use j_fights and strip sig_cache['_rr'], never mid-combat reroll."""
    ctx = _ctx()

    # 1A. Real BootstrapValueV0: lethal A8 Violet Vessel + v_retcon + $20 MUST still sell j_luchador
    st_vv = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_vv.round = 24
    st_vv.vouchers = ["v_retcon"]
    st_vv.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True, disabled=False)
    st_vv.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "state": "Current", "chips_needed": 1200000}}
    st_vv.hands["Pair"].level = 12
    st_vv.hands["Pair"].chips = 175
    st_vv.hands["Pair"].mult = 13
    st_vv.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_duo", index=3),
        make_joker("j_cavendish", index=4),
        make_joker("j_luchador", index=5, sell_cost=2),
    ]
    assert choose_luchador_sell(st_vv, ctx=ctx) == 5, "v_retcon must NOT hallucinate mid-combat Boss reroll and block Luchador"

    # 1B. Real BootstrapValueV0: tight A8 Violet Vessel + v_directors_cut + $20 MUST still fire c_justice
    st_j = copy.deepcopy(st_vv)
    st_j.vouchers = ["v_directors_cut"]
    st_j.jokers[4] = make_joker("j_jolly", index=5)
    st_j.blind.chips_needed = 600000
    st_j.blind_choices["Boss"]["chips_needed"] = 600000
    st_j.hand = [make_card("King", "Spades", index=i + 1, sort_id=st_j.full_deck[i].sort_id) for i in range(8)]
    st_j.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
    act_j = decide_in_round_consumable(st_j, ctx=ctx)
    assert act_j is not None and act_j.action == "use" and act_j.index == 1

    # 1C. Direct mock proving j_full != j_fights selects j_fights and strips sc['_rr'] before _eff_p
    eff_p_rr_seen: List[bool] = []
    orig_eff_p = search_mod._eff_p

    def _spy_eff_p(states: Any, jv: Any, combs: Any, sc: Any) -> Any:
        eff_p_rr_seen.append("_rr" in sc)
        return orig_eff_p(states, jv, combs, sc)

    def _divergent_batch(states: Any, c: Any, n: int, **kw: Any) -> Any:
        if (sc := kw.get("sig_cache")) is not None:
            sc["_rr"] = {"dummy": (0.99, "bl_hook")}
        stub = CombatStats(0.10, 100.0, 100.0, 0.0, 0.10, 100.0, 100.0, 0.5, 0.2, False, 1000.0, 1000.0)
        j_full = [0.95 if idx == 0 else 0.40 for idx in range(len(states))]
        j_fights = [0.05 if idx == 0 else 0.85 for idx in range(len(states))]
        return j_full, j_fights, [stub for _ in states]

    monkeypatch.setattr(search_mod, "_eval_j_full_batch", _divergent_batch)
    monkeypatch.setattr(search_mod, "_eff_p", _spy_eff_p)

    assert choose_luchador_sell(st_vv, ctx=ctx) == 5
    act_div = decide_in_round_consumable(st_j, ctx=ctx)
    assert act_div is not None and act_div.action == "use" and act_div.index == 1
    assert eff_p_rr_seen == [False], "sig_cache['_rr'] must be popped before _eff_p in decide_in_round_consumable"


def test_wait_skipped_targeted_consumables_not_sold_for_unblock() -> None:
    """Bug #2 regression: ANY wait-skipped targeted consumable (c_chariot, c_trance, etc.) must NOT be sold for $1 unblock."""
    ctx = _ctx()
    st = base_state(deck="b_yellow", ante=4, money=10, stake=8, state_name="SELECTING_HAND")
    st.round = 10
    st.hands_left = 4
    st.discards_left = 2
    st.consumable_slots = 1
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    st.jokers = [make_joker("j_baron", index=1), make_joker("j_jolly", index=2), make_joker("j_cavendish", index=3)]
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=st.full_deck[0].sort_id),
        make_card("Ace", "Hearts", index=2, sort_id=st.full_deck[1].sort_id),
        make_card("7", "Clubs", index=3, sort_id=st.full_deck[2].sort_id),
        make_card("6", "Diamonds", index=4, sort_id=st.full_deck[3].sort_id),
        make_card("3", "Clubs", seal="Purple", index=5, sort_id=st.full_deck[4].sort_id),
    ]
    st.full_deck[4].seal = "Purple"
    st.remaining_deck = [
        make_card("King", "Spades", seal="Blue", sort_id=96001),
        make_card("King", "Hearts", enhancement="m_steel", sort_id=96002),
        make_card("4", "Spades", sort_id=96003),
    ]
    st.full_deck.extend(copy.deepcopy(st.remaining_deck))

    # c_chariot waiting for Baron Blue-Seal King in remaining_deck must NOT be sold on Purple Seal OR Sixth Sense unblock
    st_ch_p = copy.deepcopy(st)
    st_ch_p.consumables = [
        ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", sell_cost=1, min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_ch_p, ctx=ctx) is None, "Wait-skipped c_chariot must NOT be sold for Purple Seal"

    st_ch_six = copy.deepcopy(st_ch_p)
    st_ch_six.hands_played = 0
    st_ch_six.jokers.append(make_joker("j_sixth_sense", index=4))
    assert decide_in_round_consumable(st_ch_six, ctx=ctx) is None, "Wait-skipped c_chariot must NOT be sold for Sixth Sense"

    # c_trance waiting for Steel Baron King in remaining_deck must NOT be sold for Purple Seal / Sixth Sense
    st_tr_six = copy.deepcopy(st_ch_six)
    st_tr_six.consumables = [
        ConsumableCard(index=1, key="c_trance", set="Spectral", name="Trance", sell_cost=2, min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_tr_six, ctx=ctx) is None, "Wait-skipped c_trance must NOT be sold for unblock"


def test_luchador_skips_hidden_amber_acorn_even_if_key_present() -> None:
    """Bug #3 regression: hidden j_luchador on Amber Acorn is strictly skipped even when j.key == 'j_luchador'."""
    ctx = _ctx()
    st_ac = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_ac.round = 24
    st_ac.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=400000, mult=2.0, boss=True, disabled=False)
    st_ac.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_acorn", "state": "Current", "chips_needed": 400000}}
    luch = make_joker("j_luchador", index=1, sell_cost=2)
    luch.hidden = True
    st_ac.jokers = [luch, make_joker("j_jolly", index=2)]
    assert choose_luchador_sell(st_ac, ctx=ctx) is None, "Hidden j_luchador must NEVER be sold blindly on Amber Acorn"


def test_campfire_survival_sell_at_non_full_slots() -> None:
    """Bug #4 regression: Campfire survival sell works at non-full consumable slots when p_b < 0.90, holds when p_b >= 0.90."""
    ctx = _ctx()
    st = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st.round = 9
    st.hands_left = 1
    st.discards_left = 0
    st.consumable_slots = 2  # Non-full! Only 1 held consumable
    st.hands["Pair"].level = 4
    st.hands["Pair"].chips = 55
    st.hands["Pair"].mult = 5
    st.jokers = [
        make_joker("j_campfire", index=1, ability={"x_mult": 1.0}),
        make_joker("j_jolly", index=2),
        make_joker("j_cavendish", index=3),
    ]
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=st.full_deck[0].sort_id),
        make_card("Ace", "Hearts", index=2, sort_id=st.full_deck[1].sort_id),
        make_card("7", "Clubs", index=3, sort_id=st.full_deck[2].sort_id),
        make_card("5", "Diamonds", index=4, sort_id=st.full_deck[3].sort_id),
        make_card("2", "Spades", index=5, sort_id=st.full_deck[4].sort_id),
    ]
    st.consumables = [ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", sell_cost=1, can_use=True)]

    # Tight blind (p_b < 0.90, non-full 1/2 slots) -> MUST sell c_mars for Campfire +0.25x survival
    st_tight = copy.deepcopy(st)
    st_tight.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=3400, mult=2.0, boss=True)
    act_t = decide_in_round_consumable(st_tight, ctx=ctx)
    assert act_t is not None and act_t.action == "sell" and act_t.index == 1

    # Easy blind (p_b >= 0.90, non-full 1/2 slots) -> MUST NOT sell
    st_easy = copy.deepcopy(st)
    st_easy.hands_left = 4
    st_easy.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    act_e = decide_in_round_consumable(st_easy, ctx=ctx)
    assert act_e is None or act_e.action != "sell"


def test_perkeo_negative_chariot_preserved_under_blue_seal() -> None:
    """Bug #5 regression: Negative c_chariot under j_perkeo + Blue Seal frees 0 slots and MUST be kept; Normal c_chariot fires."""
    ctx = _ctx()
    st = base_state(deck="b_yellow", ante=2, money=20, stake=3, state_name="SELECTING_HAND")
    st.round = 5
    st.hands_left = 4
    st.discards_left = 0
    st.consumable_slots = 1
    st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=150, mult=1.0, boss=False)
    st.jokers = [make_joker("j_cavendish", index=1, sort_id=1), make_joker("j_perkeo", index=2, sort_id=2)]
    for k in range(10, 16):
        st.full_deck[k].enhancement = "m_steel"
    st.hand = [
        make_card("King", "Spades", index=1, sort_id=st.full_deck[0].sort_id),
        make_card("King", "Hearts", index=2, sort_id=st.full_deck[1].sort_id),
        make_card("5", "Clubs", index=3, sort_id=st.full_deck[2].sort_id),
        make_card("4", "Diamonds", index=4, sort_id=st.full_deck[3].sort_id),
        make_card("3", "Clubs", seal="Blue", index=5, sort_id=st.full_deck[4].sort_id),
    ]
    st.full_deck[4].seal = "Blue"

    # Negative c_chariot shrinks consumable_slots by -1 on use (frees 0 slots!) -> MUST keep for j_perkeo
    st_neg = copy.deepcopy(st)
    st_neg.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_chariot", set="Tarot", name="The Chariot", edition="negative", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    assert decide_in_round_consumable(st_neg, ctx=ctx) is None, "Must NOT burn Negative c_chariot under j_perkeo + Blue Seal"

    # Normal c_chariot frees 1 slot for the held Blue Seal -> MUST fire
    st_norm = copy.deepcopy(st)
    st_norm.consumables = [
        ConsumableCard(index=1, sort_id=1, key="c_chariot", set="Tarot", name="The Chariot", edition=None, min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    act_n = decide_in_round_consumable(st_norm, ctx=ctx)
    assert act_n is not None and act_n.action == "use" and act_n.index == 1


def test_blue_unblock_caps_mime_levels_by_open_slots_and_stopping_bypasses() -> None:
    """Bug #6 polish: Blue Seal Mime level-up caps at open consumable slots; optimal-stopping bypass gates fire cleanly."""
    ctx = _ctx()

    # 1. Minor polish #6: 1 open slot with n_mime=2 caps Pair level-up & Constellation scaling at +1 (not +3)
    st_m = base_state(deck="b_yellow", ante=3, money=10, stake=8, state_name="SELECTING_HAND")
    st_m.consumable_slots = 2
    st_m.consumables = [ConsumableCard(index=1, key="c_mars", set="Planet", name="Mars", can_use=True)]
    st_m.jokers = [make_joker("j_constellation", index=1, ability={"x_mult": 1.0})]
    sp1 = in_round_mod._unblock_spawn(st_m, "blue", "Pair", n_mime=2)
    assert sp1.hands["Pair"].level == st_m.hands["Pair"].level + 1
    assert sp1.jokers[0].ability["x_mult"] == pytest.approx(1.1, abs=1e-6)

    # With 2 open slots and n_mime=2 -> caps at 2
    st_m2 = copy.deepcopy(st_m)
    st_m2.consumables = []
    sp2 = in_round_mod._unblock_spawn(st_m2, "blue", "Pair", n_mime=2)
    assert sp2.hands["Pair"].level == st_m2.hands["Pair"].level + 2
    assert sp2.jokers[0].ability["x_mult"] == pytest.approx(1.2, abs=1e-6)

    # 2. Optimal-stopping bypass gates (even when Baron Blue-Seal King sits in remaining_deck!)
    st_bp = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_bp.round = 10
    st_bp.hands_left = 4
    st_bp.discards_left = 2
    st_bp.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=400, mult=1.0, boss=False)
    st_bp.jokers = [make_joker("j_baron", index=1), make_joker("j_jolly", index=2), make_joker("j_cavendish", index=3)]
    st_bp.hand = [
        make_card("Ace", "Spades", index=1, sort_id=st_bp.full_deck[0].sort_id),
        make_card("Ace", "Hearts", index=2, sort_id=st_bp.full_deck[1].sort_id),
        make_card("7", "Clubs", index=3, sort_id=st_bp.full_deck[2].sort_id),
        make_card("5", "Diamonds", index=4, sort_id=st_bp.full_deck[3].sort_id),
        make_card("3", "Clubs", index=5, sort_id=st_bp.full_deck[4].sort_id),
    ]
    st_bp.remaining_deck = [
        make_card("King", "Spades", seal="Blue", sort_id=97001),
        make_card("King", "Hearts", seal="Blue", sort_id=97002),
        make_card("4", "Spades", sort_id=97003),
    ]
    st_bp.full_deck.extend(copy.deepcopy(st_bp.remaining_deck))
    st_bp.consumables = [
        ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    # Baseline: holds (none of the bypass gates active)
    assert decide_in_round_consumable(st_bp, ctx=ctx) is None

    # Bypass (a): last hand + 0 discards holds for next blind when ante < 8 with open consumable slot,
    # and bypasses wait to fire c_chariot when consumable slots are full (or ante >= 8).
    st_last = copy.deepcopy(st_bp)
    st_last.hands_left = 1
    st_last.discards_left = 0
    assert decide_in_round_consumable(st_last, ctx=ctx) is None
    st_last_full = copy.deepcopy(st_last)
    st_last_full.consumable_slots = 1
    act_last = decide_in_round_consumable(st_last_full, ctx=ctx)
    assert act_last is not None and act_last.action == "use" and act_last.index == 1

    # Bypass (b): immediate lethal (imm_base < rem and imm_nxt >= rem) -> bypasses wait and fires c_chariot
    # Pair of Aces + Jolly + Cavendish = (10+22)*(2+8)*3 = 960; with 1 held Steel = 32*(2*1.5 + 8)*3 = 1056
    st_leth = copy.deepcopy(st_bp)
    st_leth.blind.chips_needed = 1000
    act_leth = decide_in_round_consumable(st_leth, ctx=ctx)
    assert act_leth is not None and act_leth.action == "use" and act_leth.index == 1

    # Bypass (c): low survival probability (p_b < 0.90) still waits while discards/hands remain (Wave 13 Bug #1a),
    # and bypasses cross-blind wait to fire c_chariot on immediate survival (hands_left == 1 and discards_left == 0).
    st_lowp = copy.deepcopy(st_bp)
    st_lowp.hands_left = 2
    st_lowp.discards_left = 1
    st_lowp.blind = BlindInfo(key="bl_boss", name="The Hook", chips_needed=2400, mult=2.0, boss=True)
    assert decide_in_round_consumable(st_lowp, ctx=ctx) is None, "Must still wait for Baron Blue-Seal Kings while discards/hands remain"
    st_lowp_surv = copy.deepcopy(st_lowp)
    st_lowp_surv.hands_left = 1
    st_lowp_surv.discards_left = 0
    act_lowp = decide_in_round_consumable(st_lowp_surv, ctx=ctx)
    assert act_lowp is not None and act_lowp.action == "use" and act_lowp.index == 1
