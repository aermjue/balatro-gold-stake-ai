"""Wave 13 Pure-Physics In-Round Consumable & Targeting Regression Tests (Bugs #1, #2-transitions, #5, #6)."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any, List, Set

import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState
from balatro_ai.solver_v2 import search as search_mod
from balatro_ai.solver_v2.fast_sim import CombatStats, best_hand_imm_score
from balatro_ai.solver_v2.in_round import decide_in_round_consumable
from balatro_ai.solver_v2.search import V2SolverContext
from balatro_ai.solver_v2.transitions import (
    _card_copy_q,
    _enh_target_q,
    apply_use_held_consumable,
    pick_best_consumable_targets,
    pick_in_round_targets,
    should_hold_in_round_tarot,
)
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


def test_w13_ci_loc_and_zero_forbidden_imports() -> None:
    """Hard CI constraints: in_round.py <= 120 LOC, solver_v2/*.py <= 3500 LOC, zero forbidden imports."""
    v2_dir = _REPO_ROOT / "balatro_ai/solver_v2"
    in_round_lines = (v2_dir / "in_round.py").read_text(encoding="utf-8").splitlines()
    assert len(in_round_lines) <= 120, f"in_round.py LOC {len(in_round_lines)} > 120 hard cap"

    total_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in v2_dir.glob("*.py"))
    assert total_loc <= 3500, f"solver_v2/*.py total LOC {total_loc} > 3500 hard cap"

    for fname in ("in_round.py", "transitions.py"):
        for mod in _imported_modules(v2_dir / fname):
            for bad in _FORBIDDEN_IMPORTS:
                assert mod != bad and not mod.startswith(bad + "."), (
                    f"Forbidden import {mod!r} found in solver_v2/{fname}"
                )


def test_bug1a_no_premature_burn_before_discards_on_close_boss() -> None:
    """Bug #1(a): p_b < 0.90 no longer disables wait-for-better-target while discards/hands remain (G8BLD_0036 Crimson Heart c_death)."""
    ctx = _ctx()

    # 1. G8BLD_0036-style A8 Crimson Heart: p_b < 0.90, H=4, D=2, holding c_death.
    # Hand has plain cards + a dead A8 Boss Blue Seal 2C; remaining_deck has a Polychrome Glass Red-Seal King.
    st = base_state(deck="b_yellow", ante=8, money=15, stake=8, state_name="SELECTING_HAND")
    st.round = 24
    st.hands_left = 4
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=400000, mult=2.0, boss=True)
    st.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_heart", "state": "Current", "chips_needed": 400000}}
    st.hands["Pair"].level = 10
    st.hands["Pair"].chips = 145
    st.hands["Pair"].mult = 11
    st.jokers = [
        make_joker("j_photograph", index=1),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_duo", index=3),
        make_joker("j_jolly", index=4),
        make_joker("j_joker", index=5, debuff=True),
    ]
    st.hand = [
        make_card("2", "Clubs", seal="Blue", index=1, sort_id=101),
        make_card("5", "Diamonds", index=2, sort_id=102),
        make_card("7", "Hearts", index=3, sort_id=103),
        make_card("8", "Spades", index=4, sort_id=104),
        make_card("9", "Clubs", index=5, sort_id=105),
        make_card("9", "Diamonds", index=6, sort_id=106),
        make_card("3", "Hearts", index=7, sort_id=107),
        make_card("4", "Spades", index=8, sort_id=108),
    ]
    glass_poly_king = make_card("King", "Spades", enhancement="m_glass", edition="polychrome", seal="Red", sort_id=901)
    st.remaining_deck = [glass_poly_king] + [make_card("6", "Clubs", sort_id=200 + k) for k in range(12)]
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    st.consumables = [
        ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    assert decide_in_round_consumable(st, ctx=ctx) is None, "Must hold c_death before discards when Polychrome Glass Red-Seal King is in remaining_deck"

    # Once the Polychrome Glass Red-Seal King is drawn into hand, c_death fires immediately to copy it!
    st_drawn = copy.deepcopy(st)
    st_drawn.hand[7] = make_card("King", "Spades", enhancement="m_glass", edition="polychrome", seal="Red", index=8, sort_id=901)
    st_drawn.remaining_deck = st_drawn.remaining_deck[1:]
    st_drawn.full_deck = list(st_drawn.hand) + list(st_drawn.remaining_deck)
    act_drawn = decide_in_round_consumable(st_drawn, ctx=ctx)
    assert act_drawn is not None and act_drawn.action == "use" and act_drawn.targets and act_drawn.targets[1] == 8

    # 2. Close Boss with c_justice / c_empress / c_heirophant holds before discards when Red Seal Face card sits in remaining_deck
    for ckey, mh, xh in (("c_justice", 1, 1), ("c_empress", 1, 2), ("c_heirophant", 1, 2)):
        st_c = copy.deepcopy(st)
        st_c.remaining_deck = [make_card("King", "Spades", edition="polychrome", seal="Red", sort_id=902)] + [
            make_card("6", "Clubs", sort_id=250 + k) for k in range(10)
        ]
        st_c.full_deck = list(st_c.hand) + list(st_c.remaining_deck)
        st_c.consumables = [
            ConsumableCard(index=1, key=ckey, set="Tarot", name=ckey, min_highlighted=mh, max_highlighted=xh, can_use=True),
        ]
        assert decide_in_round_consumable(st_c, ctx=ctx) is None, f"Close Boss with discards left must hold {ckey} for Red-Seal Polychrome King"

    # 3. Immediate survival (H=1, D=0) MUST bypass wait and fire c_justice even if better card sits in remaining_deck
    st_surv = copy.deepcopy(st)
    st_surv.hands_left = 1
    st_surv.discards_left = 0
    st_surv.blind.chips_needed = 100000
    st_surv.blind_choices["Boss"]["chips_needed"] = 100000
    st_surv.hand[0] = make_card("King", "Spades", index=1, sort_id=101)
    st_surv.hand[1] = make_card("King", "Hearts", index=2, sort_id=102)
    st_surv.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True),
    ]
    act_surv = decide_in_round_consumable(st_surv, ctx=ctx)
    assert act_surv is not None and act_surv.action == "use" and act_surv.index == 1

    # 4. Immediate one-shot lethal (imm_base < rem and imm_nxt >= rem) MUST fire immediately even with H=4, D=2!
    imm0, _, _ = best_hand_imm_score(st_surv)
    st_leth = copy.deepcopy(st_surv)
    st_leth.hands_left = 4
    st_leth.discards_left = 2
    st_leth.blind.chips_needed = int(imm0 * 5.0)
    st_leth.blind_choices["Boss"]["chips_needed"] = int(imm0 * 5.0)
    act_leth = decide_in_round_consumable(st_leth, ctx=ctx)
    assert act_leth is not None and act_leth.action == "use" and act_leth.index == 1


def test_bug1b_keep_consumable_baseline_justice_vs_permanent_tarots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #1(b) calibrated: c_justice compares against keep-baseline jv[0]; permanent deck-upgrade tarots compare against pop_i so V_cond option value does not paralyze upgrades."""
    ctx = _ctx()
    seen_flat: List[List[GameState]] = []

    def _spy_batch(states: Any, c: Any, n: int, **kw: Any) -> Any:
        seen_flat.append(list(states))
        stub = CombatStats(0.99, 1000.0, 1000.0, 2.0, 0.50, 500.0, 500.0, 0.8, 0.3, False, 500.0, 2000.0)
        vals = [0.75 if idx == 0 else (0.40 if len(s.consumables) == 0 and s.tarots_used == states[0].tarots_used else 0.60) for idx, s in enumerate(states)]
        return vals, vals, [stub for _ in states]

    monkeypatch.setattr(search_mod, "_eval_j_full_batch", _spy_batch)

    def _mk_st(ckey: str, mh: int, xh: int) -> GameState:
        st = base_state(deck="b_yellow", ante=6, money=20, stake=8, state_name="SELECTING_HAND")
        st.hands_left = 4
        st.discards_left = 0
        st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
        st.jokers = [make_joker("j_jolly", index=1), make_joker("j_cavendish", index=2)]
        st.hand = [
            make_card("Ace", "Spades", index=1, sort_id=st.full_deck[0].sort_id),
            make_card("Ace", "Hearts", index=2, sort_id=st.full_deck[1].sort_id),
            make_card("King", "Clubs", index=3, sort_id=st.full_deck[2].sort_id),
            make_card("7", "Diamonds", index=4, sort_id=st.full_deck[3].sort_id),
            make_card("2", "Spades", index=5, sort_id=st.full_deck[4].sort_id),
        ]
        st.remaining_deck = []
        st.consumables = [
            ConsumableCard(index=1, key=ckey, set="Tarot", name=ckey, min_highlighted=mh, max_highlighted=xh, can_use=True),
        ]
        return st

    # c_justice uses keep-baseline jv[0] -> holds when jv[0]=0.75 > use=0.60
    st_j = _mk_st("c_justice", 1, 1)
    assert decide_in_round_consumable(st_j, ctx=ctx) is None
    assert seen_flat and all(not (len(s.consumables) == 0 and s.tarots_used == st_j.tarots_used) for s in seen_flat[0][1:])

    # Permanent deck-upgrade tarots compare against pop_i (0.40) -> fire when use=0.60 > 0.40
    for ckey, mh, xh in (("c_empress", 1, 2), ("c_heirophant", 1, 2), ("c_death", 2, 2), ("c_chariot", 1, 1)):
        seen_flat.clear()
        st_u = _mk_st(ckey, mh, xh)
        act = decide_in_round_consumable(st_u, ctx=ctx)
        assert act is not None and act.action == "use", f"{ckey} should upgrade deck when use=0.60 > pop_i=0.40, got {act}"


def test_bug1c_acrobat_and_dusk_final_hand_amplification() -> None:
    """Bug #1(c): j_acrobat (3x/9x) and j_dusk hold scoring-buff tarots on H>1 unless one-shot lethal or debuffed (G8BLD_0123)."""
    ctx = _ctx()

    # G8BLD_0123-style A8 Violet Vessel (1.2M) with Blueprint + Acrobat (9x strictly on H==1) or Blueprint + Dusk (retrigger H==1)
    def _make_vv_state(amp_key: str, hands_left: int, amp_debuff: bool = False, chips: float = 0.0, chips_needed: int = 1200000) -> GameState:
        st = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
        st.round = 24
        st.hands_left = hands_left
        st.discards_left = 0
        st.chips = chips
        st.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=chips_needed, mult=6.0, boss=True)
        st.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "state": "Current", "chips_needed": chips_needed}}
        st.hands["Pair"].level = 12
        st.hands["Pair"].chips = 175
        st.hands["Pair"].mult = 13
        st.jokers = [
            make_joker("j_blueprint", index=1),
            make_joker(amp_key, index=2, debuff=amp_debuff),
            make_joker("j_photograph", index=3),
            make_joker("j_duo", index=4),
            make_joker("j_cavendish", index=5),
        ]
        st.hand = [
            make_card("King", "Spades", index=1, sort_id=st.full_deck[0].sort_id),
            make_card("King", "Hearts", index=2, sort_id=st.full_deck[1].sort_id),
            make_card("Queen", "Clubs", index=3, sort_id=st.full_deck[2].sort_id),
            make_card("7", "Diamonds", index=4, sort_id=st.full_deck[3].sort_id),
            make_card("3", "Spades", index=5, sort_id=st.full_deck[4].sort_id),
        ]
        st.full_deck[0] = copy.copy(st.hand[0])
        st.full_deck[1] = copy.copy(st.hand[1])
        st.remaining_deck = []
        return st

    for amp_key in ("j_acrobat", "j_dusk"):
        # 1. H=4 (or H=2) with undebuffed Acrobat/Dusk: MUST hold c_justice, c_heirophant, c_empress, c_magician, and scoring c_death!
        for ckey, mh, xh in (
            ("c_justice", 1, 1),
            ("c_heirophant", 1, 2),
            ("c_empress", 1, 2),
            ("c_magician", 1, 2),
            ("c_death", 2, 2),
        ):
            st_h4 = _make_vv_state(amp_key, hands_left=4)
            if ckey == "c_death":
                st_h4.hand[0] = make_card("King", "Spades", enhancement="m_glass", edition="polychrome", index=1, sort_id=st_h4.full_deck[0].sort_id)
                st_h4.full_deck[0] = copy.copy(st_h4.hand[0])
            st_h4.consumables = [ConsumableCard(index=1, key=ckey, set="Tarot", name=ckey, min_highlighted=mh, max_highlighted=xh, can_use=True)]
            assert decide_in_round_consumable(st_h4, ctx=ctx) is None, f"{amp_key} H=4 must hold {ckey} for final hand H=1"

        # 2. H=1 (final hand!): Acrobat (9x) / Dusk (retrigger) IS active now -> MUST FIRE c_justice to flip Violet Vessel!
        st_h1 = _make_vv_state(amp_key, hands_left=1)
        imm_h1, _, _ = best_hand_imm_score(st_h1)
        st_h1.chips = float(max(0, 1200000 - int(imm_h1 * 1.45)))
        st_h1.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
        act_h1 = decide_in_round_consumable(st_h1, ctx=ctx)
        assert act_h1 is not None and act_h1.action == "use" and act_h1.index == 1, f"{amp_key} H=1 must fire c_justice"

        # 3. Debuffed Acrobat/Dusk on H=4 (tight target so c_justice meaningfully lifts survival) -> NOT active -> MUST FIRE c_justice!
        st_deb = _make_vv_state(amp_key, hands_left=4, amp_debuff=True, chips_needed=200000)
        st_deb.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
        act_deb = decide_in_round_consumable(st_deb, ctx=ctx)
        assert act_deb is not None and act_deb.action == "use" and act_deb.index == 1, f"Debuffed {amp_key} must NOT block c_justice"

        # 4. One-shot lethal on H=4 (imm_base < rem and imm_nxt >= rem) -> MUST FIRE immediately!
        st_leth = _make_vv_state(amp_key, hands_left=4)
        imm0, _, _ = best_hand_imm_score(st_leth)
        st_leth.blind.chips_needed = int(imm0 * 1.5)
        st_leth.blind_choices["Boss"]["chips_needed"] = int(imm0 * 1.5)
        st_leth.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice", min_highlighted=1, max_highlighted=1, can_use=True)]
        act_leth = decide_in_round_consumable(st_leth, ctx=ctx)
        assert act_leth is not None and act_leth.action == "use" and act_leth.index == 1, f"One-shot lethal on H=4 must fire with {amp_key}"

        # 5. Held-in-hand Steel (c_chariot) persists across H=4..H=1 -> NOT blocked by Acrobat/Dusk!
        st_ch = _make_vv_state(amp_key, hands_left=4, chips_needed=220000)
        st_ch.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True)]
        act_ch = decide_in_round_consumable(st_ch, ctx=ctx)
        assert act_ch is not None and act_ch.action == "use" and act_ch.index == 1, f"c_chariot Steel stays in hand through H=1 and must fire with {amp_key}"


def test_bug2_ante8_zero_horizon_and_raised_fist_targeting() -> None:
    """Bug #2 (transitions): A8 Boss / horizon==0 zeros Blue/Gold future bonuses; j_raised_fist flips Steel/Gold to high-rank held cards."""
    # 1. Ante 8 Boss (horizon == 0): Blue Seal & Gold Seal / Gold card future bonuses == 0
    st_a8b = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_a8b.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
    st_a8b.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "state": "Current", "chips_needed": 1200000}}

    c_blue2 = make_card("2", "Clubs", seal="Blue", index=1, sort_id=1)
    c_gold2 = make_card("2", "Diamonds", enhancement="m_gold", seal="Gold", index=2, sort_id=2)
    c_glass_k = make_card("King", "Spades", enhancement="m_glass", index=3, sort_id=3)
    c_red_5 = make_card("5", "Hearts", seal="Red", index=4, sort_id=4)
    c_plain_3 = make_card("3", "Spades", index=5, sort_id=5)

    # _card_copy_q: Glass King and Red Seal 5 crush Blue Seal 2 and Gold-Seal Gold 2 on A8 Boss
    assert _card_copy_q(c_glass_k, st_a8b, "Pair", "Spades") > _card_copy_q(c_blue2, st_a8b, "Pair", "Spades") + 20.0
    assert _card_copy_q(c_red_5, st_a8b, "Pair", "Spades") > _card_copy_q(c_gold2, st_a8b, "Pair", "Spades") + 20.0
    assert _card_copy_q(c_blue2, st_a8b, "Pair", "Spades") == pytest.approx(_card_copy_q(make_card("2", "Clubs"), st_a8b, "Pair", "Spades"), abs=1e-6)
    assert _card_copy_q(c_gold2, st_a8b, "Pair", "Spades") == pytest.approx(_card_copy_q(make_card("2", "Diamonds"), st_a8b, "Pair", "Spades"), abs=1e-6)

    # Ante 8 Small Shop (horizon == 2, even with stale blind.boss=True from A7 Boss) STILL values Blue Seal!
    st_a8s = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SHOP")
    st_a8s.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=100000, mult=2.0, boss=True)
    st_a8s.blind_on_deck = "Small"
    st_a8s.blind_choices = {"Small": {"state": "Select"}, "Big": {"state": "Upcoming"}, "Boss": {"key": "bl_final_vessel", "state": "Upcoming"}}
    assert _card_copy_q(c_blue2, st_a8s, "Pair", "Spades") > _card_copy_q(c_glass_k, st_a8s, "Pair", "Spades") + 30.0

    # c_death on A8 Boss copies Glass King (3), NOT Blue Seal 2C (1)
    st_a8b.hand = [c_blue2, c_gold2, c_glass_k, c_red_5, c_plain_3]
    assert pick_best_consumable_targets(st_a8b, "c_death", st_a8b.hand)[1] == 3

    # c_chariot & c_devil on A8 Boss prefer Red Seal (4) over Blue Seal (1) when both held
    st_a8b.hand = [
        make_card("Ace", "Spades", index=1, sort_id=10),
        make_card("Ace", "Hearts", index=2, sort_id=11),
        make_card("4", "Clubs", seal="Blue", index=3, sort_id=12),
        make_card("5", "Diamonds", seal="Red", index=4, sort_id=13),
    ]
    assert pick_in_round_targets(st_a8b, "c_chariot", [0, 1], [0, 1], 1000.0, 50000.0) == [[4]]
    assert pick_in_round_targets(st_a8b, "c_devil", [0, 1], [0, 1], 1000.0, 50000.0) == [[4]]

    # 2. j_raised_fist (undebuffed) flips c_chariot & c_devil rank preference from low-rank to high-rank held card!
    st_rf = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SELECTING_HAND")
    st_rf.hand = [
        make_card("8", "Spades", index=1, sort_id=21),
        make_card("8", "Hearts", index=2, sort_id=22),
        make_card("2", "Clubs", index=3, sort_id=23),
        make_card("Ace", "Diamonds", index=4, sort_id=24),
    ]
    # Without j_raised_fist: prefers low-rank 2C (index 3)
    assert pick_in_round_targets(st_rf, "c_chariot", [0, 1], [0, 1], 500.0, 2000.0) == [[3]]
    assert pick_in_round_targets(st_rf, "c_devil", [0, 1], [0, 1], 500.0, 2000.0) == [[3]]
    assert _enh_target_q(st_rf.hand[2], "c_chariot", st_rf, "Pair", "Spades", {}, {}) > _enh_target_q(st_rf.hand[3], "c_chariot", st_rf, "Pair", "Spades", {}, {})

    # With undebuffed j_raised_fist: flips to high-rank Ace (index 4) so Steel stays in hand alongside Raised Fist!
    st_rf.jokers = [make_joker("j_raised_fist", index=1, debuff=False)]
    assert pick_in_round_targets(st_rf, "c_chariot", [0, 1], [0, 1], 500.0, 2000.0) == [[4]]
    assert pick_in_round_targets(st_rf, "c_devil", [0, 1], [0, 1], 500.0, 2000.0) == [[4]]
    assert _enh_target_q(st_rf.hand[3], "c_chariot", st_rf, "Pair", "Spades", {}, {}) > _enh_target_q(st_rf.hand[2], "c_chariot", st_rf, "Pair", "Spades", {}, {})

    # With debuffed j_raised_fist: reverts to low-rank 2C (index 3)
    st_rf_deb = copy.deepcopy(st_rf)
    st_rf_deb.jokers[0].debuff = True
    assert pick_in_round_targets(st_rf_deb, "c_chariot", [0, 1], [0, 1], 500.0, 2000.0) == [[3]]


def test_bug5_multi_target_enhancement_tarots_and_justice_unenhanced_pref() -> None:
    """Bug #5: max_h=2 tarots keep 2 targets when only 1 card is unenhanced; c_justice prefers enhancement=='none' over m_bonus/m_mult."""
    st = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SELECTING_HAND")

    # 1. Pair of Kings [King0(none), King1(m_bonus)] + Steel/Glass held cards -> c_empress/c_heirophant/c_magician pick BOTH Kings!
    st.hand = [
        make_card("King", "Spades", enhancement="none", index=1, sort_id=1),
        make_card("King", "Hearts", enhancement="m_bonus", index=2, sort_id=2),
        make_card("7", "Clubs", enhancement="m_steel", index=3, sort_id=3),
        make_card("5", "Diamonds", enhancement="m_glass", index=4, sort_id=4),
    ]
    for ckey in ("c_empress", "c_magician"):
        t_best = pick_best_consumable_targets(st, ckey, st.hand)
        assert t_best == [1, 2], f"pick_best_consumable_targets({ckey}) must pick both non-Steel/Glass Kings [1, 2], got {t_best}"
        t_ir = pick_in_round_targets(st, ckey, [0, 1], [0, 1], 1000.0, 5000.0)
        assert [1, 2] in t_ir, f"pick_in_round_targets({ckey}) must include both scoring Kings [1, 2], got {t_ir}"

    # c_heirophant with [King0(none), King1(m_mult)] -> picks BOTH Kings [1, 2]
    st_h = copy.deepcopy(st)
    st_h.hand[1].enhancement = "m_mult"
    assert pick_best_consumable_targets(st_h, "c_heirophant", st_h.hand) == [1, 2]
    assert [1, 2] in pick_in_round_targets(st_h, "c_heirophant", [0, 1], [0, 1], 1000.0, 5000.0)

    # When 2 unenhanced scoring cards exist alongside 1 m_bonus scoring card, pick the 2 unenhanced ones first!
    st_3 = copy.deepcopy(st)
    st_3.hand = [
        make_card("King", "Spades", enhancement="m_bonus", index=1, sort_id=1),
        make_card("King", "Hearts", enhancement="none", index=2, sort_id=2),
        make_card("King", "Clubs", enhancement="none", index=3, sort_id=3),
    ]
    assert set(pick_best_consumable_targets(st_3, "c_empress", st_3.hand)) == {2, 3}
    t_ir3 = pick_in_round_targets(st_3, "c_empress", [0, 1, 2], [0, 1, 2], 1000.0, 5000.0)
    assert any(set(ts) == {2, 3} for ts in t_ir3)

    # Never overwrites m_glass or m_steel just to fill 2nd target
    st_prot = copy.deepcopy(st)
    st_prot.hand = [
        make_card("King", "Spades", enhancement="none", index=1, sort_id=1),
        make_card("King", "Hearts", enhancement="m_glass", index=2, sort_id=2),
    ]
    assert pick_best_consumable_targets(st_prot, "c_empress", st_prot.hand) == [1]
    assert pick_in_round_targets(st_prot, "c_empress", [0, 1], [0, 1], 1000.0, 5000.0) == [[1]]

    # 2. c_justice prefers enhancement=='none' over overwriting m_bonus or m_mult (both with and without j_hanging_chad!)
    for enh in ("m_bonus", "m_mult"):
        for jks in ([], [make_joker("j_hanging_chad", index=1)]):
            st_j = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SELECTING_HAND")
            st_j.jokers = jks
            st_j.hand = [
                make_card("King", "Spades", enhancement=enh, index=1, sort_id=1),
                make_card("King", "Hearts", enhancement="none", index=2, sort_id=2),
                make_card("4", "Clubs", index=3, sort_id=3),
            ]
            t_j = pick_in_round_targets(st_j, "c_justice", [0, 1], [0, 1], 1000.0, 5000.0)
            assert t_j == [[2]], f"c_justice must prefer plain King [2] over {enh} King [1] (jokers={[j.key for j in jks]}), got {t_j}"


def test_bug6_suit_rank_death_debuff_refresh_and_debuffed_suit_targets() -> None:
    """Bug #6: Suit Tarots target debuffed cards on suit bosses when un-debuffing; _apply_consumable_effect refreshes debuff."""
    ctx = _ctx()

    # 1. Suit Boss (bl_club, bl_goad, bl_head, bl_window): Suit Tarot targets debuffed cards & refreshes c.debuff = False!
    boss_cases = (
        ("bl_club", "Clubs", "c_sun", "Hearts"),
        ("bl_goad", "Spades", "c_star", "Diamonds"),
        ("bl_head", "Hearts", "c_world", "Spades"),
        ("bl_window", "Diamonds", "c_moon", "Clubs"),
    )
    for bkey, bad_suit, tarot_key, good_suit in boss_cases:
        st = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SELECTING_HAND")
        st.blind = BlindInfo(key=bkey, name=bkey, chips_needed=20000, mult=2.0, debuff={"suit": bad_suit}, boss=True)
        st.hand = [
            make_card("Ace", good_suit, index=1, sort_id=1, debuff=False),
            make_card("King", good_suit, index=2, sort_id=2, debuff=False),
            make_card("Queen", good_suit, index=3, sort_id=3, debuff=False),
            make_card("Jack", bad_suit, index=4, sort_id=4, debuff=True),
            make_card("10", bad_suit, index=5, sort_id=5, debuff=True),
        ]
        st.full_deck = list(st.hand)
        st.consumables = [ConsumableCard(index=1, key=tarot_key, set="Tarot", name=tarot_key, min_highlighted=1, max_highlighted=3, can_use=True)]

        t_opts = pick_in_round_targets(st, tarot_key, [0], [0], 100.0, 20000.0)
        assert any(set(ts) == {4, 5} for ts in t_opts), f"{tarot_key} on {bkey} must target debuffed {bad_suit} cards [4, 5] to complete un-debuffed Flush, got {t_opts}"

        nxt = apply_use_held_consumable(st, 0, [4, 5])
        assert nxt is not None
        assert nxt.hand[3].suit == good_suit and nxt.hand[3].debuff is False
        assert nxt.hand[4].suit == good_suit and nxt.hand[4].debuff is False
        assert nxt.full_deck[3].debuff is False and nxt.full_deck[4].debuff is False
        # Virtual combat preview must see the newly un-debuffed Flush!
        imm_before, _, _ = best_hand_imm_score(st)
        imm_after, _, _ = best_hand_imm_score(nxt)
        assert imm_after > imm_before * 4.0, f"{tarot_key} on {bkey} must dramatically boost virtual preview score ({imm_before} -> {imm_after})"

    # 2. Smeared Joker on bl_head (Hearts + Diamonds BOTH debuffed): c_star (Diamonds) keeps debuff=True, c_world (Spades) clears debuff=False!
    st_sm = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SELECTING_HAND")
    st_sm.blind = BlindInfo(key="bl_head", name="The Head", chips_needed=20000, mult=2.0, debuff={"suit": "Hearts"}, boss=True)
    st_sm.jokers = [make_joker("j_smeared", index=1)]
    st_sm.hand = [
        make_card("King", "Hearts", index=1, sort_id=1, debuff=True),
        make_card("Queen", "Spades", index=2, sort_id=2, debuff=False),
    ]
    st_sm.full_deck = list(st_sm.hand)
    st_sm.consumables = [
        ConsumableCard(index=1, key="c_star", set="Tarot", name="The Star", min_highlighted=1, max_highlighted=3, can_use=True),
        ConsumableCard(index=2, key="c_world", set="Tarot", name="The World", min_highlighted=1, max_highlighted=3, can_use=True),
    ]
    nxt_star = apply_use_held_consumable(st_sm, 0, [1])
    assert nxt_star is not None and nxt_star.hand[0].suit == "Diamonds" and nxt_star.hand[0].debuff is True
    nxt_world = apply_use_held_consumable(st_sm, 1, [1])
    assert nxt_world is not None and nxt_world.hand[0].suit == "Spades" and nxt_world.hand[0].debuff is False

    # 3. The Plant (bl_plant): c_strength King->Ace un-debuffs without j_pareidolia, stays debuffed WITH j_pareidolia; 10->Jack becomes debuffed!
    st_pl = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SELECTING_HAND")
    st_pl.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=20000, mult=2.0, boss=True)
    st_pl.hand = [
        make_card("King", "Spades", index=1, sort_id=1, debuff=True),
        make_card("10", "Hearts", index=2, sort_id=2, debuff=False),
        make_card("Ace", "Clubs", index=3, sort_id=3, debuff=False),
    ]
    st_pl.full_deck = list(st_pl.hand)
    st_pl.consumables = [
        ConsumableCard(index=1, key="c_strength", set="Tarot", name="Strength", min_highlighted=1, max_highlighted=2, can_use=True),
        ConsumableCard(index=2, key="c_death", set="Tarot", name="Death", min_highlighted=2, max_highlighted=2, can_use=True),
    ]
    nxt_str = apply_use_held_consumable(st_pl, 0, [1, 2])
    assert nxt_str is not None
    assert nxt_str.hand[0].rank == "Ace" and nxt_str.hand[0].debuff is False, "King->Ace on The Plant must clear debuff"
    assert nxt_str.hand[1].rank == "Jack" and nxt_str.hand[1].debuff is True, "10->Jack on The Plant must set debuff"

    # c_death on The Plant: overwriting debuffed King with Ace clears debuff; overwriting 10 with debuffed King sets debuff
    nxt_d_un = apply_use_held_consumable(st_pl, 1, [1, 3])
    assert nxt_d_un is not None and nxt_d_un.hand[0].rank == "Ace" and nxt_d_un.hand[0].debuff is False
    nxt_d_deb = apply_use_held_consumable(st_pl, 1, [2, 1])
    assert nxt_d_deb is not None and nxt_d_deb.hand[1].rank == "King" and nxt_d_deb.hand[1].debuff is True

    # With undebuffed j_pareidolia: King->Ace and c_death onto Ace MUST stay debuffed on The Plant!
    st_par = copy.deepcopy(st_pl)
    st_par.jokers = [make_joker("j_pareidolia", index=1)]
    st_par.hand[2].debuff = True
    st_par.full_deck[2].debuff = True
    nxt_str_par = apply_use_held_consumable(st_par, 0, [1])
    assert nxt_str_par is not None and nxt_str_par.hand[0].rank == "Ace" and nxt_str_par.hand[0].debuff is True
    nxt_d_par = apply_use_held_consumable(st_par, 1, [1, 3])
    assert nxt_d_par is not None and nxt_d_par.hand[0].rank == "Ace" and nxt_d_par.hand[0].debuff is True

    # 4. End-to-end decide_in_round_consumable: fires c_sun on bl_club to un-debuff 2 Clubs and win with Hearts Flush!
    st_e2e = base_state(deck="b_yellow", ante=5, money=20, stake=8, state_name="SELECTING_HAND")
    st_e2e.hands_left = 1
    st_e2e.discards_left = 0
    st_e2e.blind = BlindInfo(key="bl_club", name="The Club", chips_needed=2500, mult=2.0, debuff={"suit": "Clubs"}, boss=True)
    st_e2e.hands["Flush"].level = 5
    st_e2e.hands["Flush"].chips = 95
    st_e2e.hands["Flush"].mult = 12
    st_e2e.jokers = [make_joker("j_tribe", index=1)]
    st_e2e.hand = [
        make_card("Ace", "Hearts", index=1, sort_id=1, debuff=False),
        make_card("King", "Hearts", index=2, sort_id=2, debuff=False),
        make_card("Queen", "Hearts", index=3, sort_id=3, debuff=False),
        make_card("Jack", "Clubs", index=4, sort_id=4, debuff=True),
        make_card("9", "Clubs", index=5, sort_id=5, debuff=True),
    ]
    st_e2e.remaining_deck = []
    st_e2e.full_deck = list(st_e2e.hand)
    st_e2e.consumables = [ConsumableCard(index=1, key="c_sun", set="Tarot", name="The Sun", min_highlighted=1, max_highlighted=3, can_use=True)]
    act_e2e = decide_in_round_consumable(st_e2e, ctx=ctx)
    assert act_e2e is not None and act_e2e.action == "use" and act_e2e.targets and set(act_e2e.targets) == {4, 5}


def test_review_blocking3_suit_tarot_undebuff_not_blocked_by_wait_gate() -> None:
    """W12-Rev Blocking #3: Suit Tarot un-debuffing debuffed hand cards on Suit Bosses is never blocked by wait gate."""
    from balatro_ai.solver_v2.transitions import should_wait_for_better_target

    ctx = _ctx()
    st = base_state(deck="b_yellow", ante=6, money=20, stake=8, state_name="SELECTING_HAND")
    st.hands_left = 4
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_club", name="The Club", chips_needed=28000, mult=2.0, debuff={"suit": "Clubs"}, boss=True)
    st.hands["Flush"].level = 6
    st.hands["Flush"].chips = 110
    st.hands["Flush"].mult = 14
    st.jokers = [make_joker("j_tribe", index=1), make_joker("j_cavendish", index=2)]
    st.hand = [
        make_card("Ace", "Hearts", index=1, sort_id=1, debuff=False),
        make_card("King", "Hearts", index=2, sort_id=2, debuff=False),
        make_card("Queen", "Hearts", index=3, sort_id=3, debuff=False),
        make_card("Jack", "Clubs", index=4, sort_id=4, debuff=True),
        make_card("9", "Clubs", index=5, sort_id=5, debuff=True),
    ]
    # High-value live Diamond sits in remaining_deck (would beat plain Club in _card_copy_q without un-debuff fix)
    st.remaining_deck = [
        make_card("King", "Diamonds", edition="polychrome", seal="Red", sort_id=901, debuff=False),
        make_card("4", "Diamonds", sort_id=902, debuff=False),
        make_card("5", "Spades", sort_id=903, debuff=False),
    ]
    st.full_deck = list(st.hand) + list(st.remaining_deck)
    st.consumables = [ConsumableCard(index=1, key="c_sun", set="Tarot", name="The Sun", min_highlighted=1, max_highlighted=3, can_use=True)]

    # 1. should_hold_in_round_tarot MUST NOT block un-debuffing debuffed Clubs [4, 5] when p_b < 0.90 (even non-lethal!)
    assert should_hold_in_round_tarot(st, "c_sun", [4, 5], [0], [0], 200.0, 12000.0, 28000.0, p_b=0.55) is False

    # 2. should_wait_for_better_target gives debuffed targets the un-debuff bonus over plain non-debuffed cards
    st_plain_rem = copy.deepcopy(st)
    st_plain_rem.remaining_deck = [make_card("Ace", "Diamonds", sort_id=910 + k, debuff=False) for k in range(8)]
    assert should_wait_for_better_target(st_plain_rem, "c_sun", [4, 5], [0]) is False

    # 3. End-to-end decide_in_round_consumable fires c_sun on {4, 5} even with H=4, D=2 and non-lethal imm_nxt < rem
    act = decide_in_round_consumable(st, ctx=ctx)
    assert act is not None and act.action == "use" and act.targets and set(act.targets) == {4, 5}, f"Expected c_sun un-debuff on {{4, 5}}, got {act}"


def test_review_blocking4_debuffed_remaining_deck_never_triggers_within_blind_wait() -> None:
    """W12-Rev Blocking #4: debuffed cards in remaining_deck never falsely trigger within-blind wait; cross-blind intact."""
    from balatro_ai.solver_v2.transitions import should_wait_for_better_target

    # 1. The Plant (bl_plant): debuffed Polychrome Glass Red-Seal King in remaining_deck must NOT cause wait!
    st_pl = base_state(deck="b_yellow", ante=6, money=20, stake=8, state_name="SELECTING_HAND")
    st_pl.hands_left = 4
    st_pl.discards_left = 2
    st_pl.blind = BlindInfo(key="bl_plant", name="The Plant", chips_needed=100000, mult=2.0, boss=True)
    st_pl.jokers = [make_joker("j_baron", index=1), make_joker("j_photograph", index=2), make_joker("j_duo", index=3)]
    st_pl.hand = [
        make_card("9", "Spades", index=1, sort_id=1),
        make_card("9", "Hearts", index=2, sort_id=2),
        make_card("8", "Clubs", index=3, sort_id=3),
        make_card("7", "Diamonds", index=4, sort_id=4),
        make_card("2", "Clubs", index=5, sort_id=5),
    ]
    deb_king = make_card("King", "Spades", enhancement="none", edition="polychrome", seal="Red", sort_id=901, debuff=True)
    deb_blue_king = make_card("King", "Hearts", enhancement="none", seal="Blue", sort_id=902, debuff=True)
    filler_ranks = ("3", "4", "5", "6", "7", "8", "10")
    st_pl.remaining_deck = [deb_king, deb_blue_king] + [
        make_card(r, "Diamonds" if k % 2 == 0 else "Clubs", sort_id=200 + k) for k, r in enumerate(filler_ranks)
    ]
    st_pl.full_deck = list(st_pl.hand) + list(st_pl.remaining_deck)

    # A/B causal check: if the Kings were NOT debuffed, within-blind wait WOULD trigger for c_justice / c_chariot / c_death
    st_live_ctrl = copy.deepcopy(st_pl)
    st_live_ctrl.remaining_deck[0].debuff = False
    st_live_ctrl.remaining_deck[1].debuff = False
    assert should_hold_in_round_tarot(st_live_ctrl, "c_justice", [1], [0, 1], [0, 1], 5000.0, 10000.0, 100000.0, p_b=0.40) is True
    assert should_hold_in_round_tarot(st_live_ctrl, "c_chariot", [5], [0, 1], [0, 1], 5000.0, 7500.0, 100000.0, p_b=0.40) is True
    assert should_hold_in_round_tarot(st_live_ctrl, "c_death", [5, 1], [0, 1], [0, 1], 5000.0, 7000.0, 100000.0, p_b=0.40) is True

    # With debuff=True on both Kings: NONE of the tarots falsely wait to draw debuffed cards!
    assert should_hold_in_round_tarot(st_pl, "c_justice", [1], [0, 1], [0, 1], 5000.0, 10000.0, 100000.0, p_b=0.40) is False
    assert should_hold_in_round_tarot(st_pl, "c_empress", [1, 2], [0, 1], [0, 1], 5000.0, 8000.0, 100000.0, p_b=0.40) is False
    assert should_hold_in_round_tarot(st_pl, "c_heirophant", [1, 2], [0, 1], [0, 1], 5000.0, 8000.0, 100000.0, p_b=0.40) is False
    assert should_hold_in_round_tarot(st_pl, "c_chariot", [5], [0, 1], [0, 1], 5000.0, 7500.0, 100000.0, p_b=0.40) is False
    assert should_hold_in_round_tarot(st_pl, "c_death", [5, 1], [0, 1], [0, 1], 5000.0, 7000.0, 100000.0, p_b=0.40) is False
    assert should_wait_for_better_target(st_pl, "c_death", [5, 1], [0, 1]) is False
    assert should_wait_for_better_target(st_pl, "c_chariot", [5], [0, 1]) is False

    # 2. Suit Boss (bl_head) & The Pillar (bl_pillar): debuffed super-cards in remaining_deck do NOT trigger wait
    for bkey, bname in (("bl_head", "The Head"), ("bl_pillar", "The Pillar")):
        st_b = copy.deepcopy(st_pl)
        st_b.blind = BlindInfo(key=bkey, name=bname, chips_needed=100000, mult=2.0, boss=True)
        assert should_hold_in_round_tarot(st_b, "c_justice", [1], [0, 1], [0, 1], 5000.0, 10000.0, 100000.0, p_b=0.40) is False
        assert should_hold_in_round_tarot(st_b, "c_death", [5, 1], [0, 1], [0, 1], 5000.0, 7000.0, 100000.0, p_b=0.40) is False

    # 3. Verdant Leaf (ALL remaining_deck debuffed): p_b < 0.90 does NOT wait; cross-blind (H=1, D=0, p_b >= 0.90, ante < 8) STILL waits!
    st_leaf = copy.deepcopy(st_pl)
    st_leaf.blind = BlindInfo(key="bl_final_leaf", name="Verdant Leaf", chips_needed=100000, mult=2.0, boss=True)
    for c in st_leaf.remaining_deck:
        c.debuff = True
    st_leaf.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot", min_highlighted=1, max_highlighted=1, can_use=True)]
    st_leaf.consumable_slots = 2
    assert should_hold_in_round_tarot(st_leaf, "c_chariot", [5], [0, 1], [0, 1], 5000.0, 7500.0, 100000.0, p_b=0.40) is False
    st_leaf_cb = copy.deepcopy(st_leaf)
    st_leaf_cb.hands_left = 1
    st_leaf_cb.discards_left = 0
    assert should_hold_in_round_tarot(st_leaf_cb, "c_chariot", [5], [0, 1], [0, 1], 100000.0, 100000.0, 100000.0, p_b=0.98) is True


def test_review_medium5_death_acrobat_dusk_held_polychrome_steel() -> None:
    """W12-Rev Medium #5: c_death cloning held Polychrome Steel King is NOT delayed by j_acrobat/j_dusk on H>1."""
    ctx = _ctx()
    for amp_key in ("j_acrobat", "j_dusk"):
        st = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
        st.hands_left = 4
        st.discards_left = 0
        st.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=1200000, mult=6.0, boss=True)
        st.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_vessel", "state": "Current", "chips_needed": 1200000}}
        st.hands["Pair"].level = 12
        st.hands["Pair"].chips = 175
        st.hands["Pair"].mult = 13
        st.jokers = [
            make_joker("j_blueprint", index=1),
            make_joker(amp_key, index=2),
            make_joker("j_baron", index=3),
            make_joker("j_duo", index=4),
            make_joker("j_cavendish", index=5),
        ]
        st.hand = [
            make_card("Ace", "Spades", index=1, sort_id=1),
            make_card("Ace", "Hearts", index=2, sort_id=2),
            make_card("King", "Spades", enhancement="m_steel", edition="polychrome", index=3, sort_id=3),
            make_card("2", "Clubs", index=4, sort_id=4),
            make_card("4", "Diamonds", index=5, sort_id=5),
        ]
        st.remaining_deck = []
        st.full_deck = list(st.hand) + [make_card("6", "Clubs", sort_id=50 + k) for k in range(15)]
        st.consumables = [ConsumableCard(index=1, key="c_death", set="Tarot", name="Death", min_highlighted=2, max_highlighted=2, can_use=True)]

        # Held Polychrome Steel King (index 3, not in best_sc_pi=[0,1]) MUST NOT be held until H=1!
        assert should_hold_in_round_tarot(st, "c_death", [4, 3], [0, 1], [0, 1], 50000.0, 100000.0, 1200000.0, p_b=0.50) is False
        act = decide_in_round_consumable(st, ctx=ctx)
        assert act is not None and act.action == "use" and act.targets and act.targets[1] == 3

        # Non-Steel Polychrome King (enhancement='none') MUST STILL be held until H=1!
        st_ns = copy.deepcopy(st)
        st_ns.hand[2].enhancement = "none"
        assert should_hold_in_round_tarot(st_ns, "c_death", [4, 3], [0, 1], [0, 1], 50000.0, 100000.0, 1200000.0, p_b=0.50) is True


def test_review_medium6_fin_hand_buff_wait_skips_locked_eye_and_mouth() -> None:
    """W12-Rev Medium #6: _FIN_HAND_BUFF_TAROTS pre-discard wait skips ph when locked on bl_eye or banned on bl_mouth."""
    st = base_state(deck="b_yellow", ante=6, money=20, stake=8, state_name="SELECTING_HAND")
    st.hands_left = 3
    st.discards_left = 2
    st.hands["Flush"].level = 10
    st.hands["Flush"].chips = 170
    st.hands["Flush"].mult = 22
    st.jokers = [make_joker("j_tribe", index=1)]
    # Hand only makes Pair of Aces (weaker than primary hand Flush); remaining_deck has plain non-Spades so only ph-wait triggers
    st.hand = [
        make_card("Ace", "Spades", index=1, sort_id=1),
        make_card("Ace", "Hearts", index=2, sort_id=2),
        make_card("7", "Clubs", index=3, sort_id=3),
        make_card("5", "Diamonds", index=4, sort_id=4),
        make_card("2", "Hearts", index=5, sort_id=5),
    ]
    st.remaining_deck = [make_card("4", "Hearts", sort_id=200 + k) for k in range(8)]
    st.full_deck = list(st.hand) + [make_card("3", "Spades", sort_id=300 + k) for k in range(20)]

    # 1. Unlocked blind: holds c_justice / c_empress / c_heirophant before discards because Pair < primary Flush
    st.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=100000, mult=2.0, boss=True)
    for ckey, ts in (("c_justice", [1]), ("c_empress", [1, 2]), ("c_heirophant", [1, 2])):
        assert should_hold_in_round_tarot(st, ckey, ts, [0, 1], [0, 1], 1000.0, 2000.0, 100000.0, p_b=0.40) is True

    # 2. The Eye (bl_eye) with Flush already in hands_played_this_round -> skips waiting for locked Flush!
    st_eye1 = copy.deepcopy(st)
    st_eye1.hands_played_this_round = ["Flush"]
    for ckey, ts in (("c_justice", [1]), ("c_empress", [1, 2]), ("c_heirophant", [1, 2])):
        assert should_hold_in_round_tarot(st_eye1, ckey, ts, [0, 1], [0, 1], 1000.0, 2000.0, 100000.0, p_b=0.40) is False

    # 3. The Eye (bl_eye) with state.hands["Flush"].played_this_round > 0 -> skips waiting for locked Flush!
    st_eye2 = copy.deepcopy(st)
    st_eye2.hands["Flush"].played_this_round = 1
    assert should_hold_in_round_tarot(st_eye2, "c_justice", [1], [0, 1], [0, 1], 1000.0, 2000.0, 100000.0, p_b=0.40) is False

    # 4. The Mouth (bl_mouth) locked to Pair (only_hand != Flush) -> skips waiting for banned Flush!
    st_mouth_p = copy.deepcopy(st)
    st_mouth_p.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=100000, mult=2.0, boss=True, only_hand="Pair")
    for ckey, ts in (("c_justice", [1]), ("c_empress", [1, 2]), ("c_heirophant", [1, 2])):
        assert should_hold_in_round_tarot(st_mouth_p, ckey, ts, [0, 1], [0, 1], 1000.0, 2000.0, 100000.0, p_b=0.40) is False

    # 5. The Mouth (bl_mouth) locked to Flush (only_hand == ph) -> STILL waits to draw Flush!
    st_mouth_f = copy.deepcopy(st)
    st_mouth_f.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=100000, mult=2.0, boss=True, only_hand="Flush")
    assert should_hold_in_round_tarot(st_mouth_f, "c_justice", [1], [0, 1], [0, 1], 1000.0, 2000.0, 100000.0, p_b=0.40) is True


def test_review_medium7_ante8_gold_seal_cash_scaler_parity() -> None:
    """W12-Rev Medium #7: Ante 8 Boss retains Gold Seal value ONLY with non-perished j_bull/j_bootstraps; Blue & m_gold stay 0."""
    st_a8 = base_state(deck="b_yellow", ante=8, money=20, stake=8, state_name="SELECTING_HAND")
    st_a8.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=400000, mult=2.0, boss=True)
    st_a8.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Defeated"}, "Boss": {"key": "bl_final_heart", "state": "Current", "chips_needed": 400000}}

    c_plain = make_card("5", "Spades", index=1, sort_id=1)
    c_gold_seal = make_card("5", "Spades", seal="Gold", index=2, sort_id=2)
    c_blue_seal = make_card("5", "Spades", seal="Blue", index=3, sort_id=3)
    c_gold_card = make_card("5", "Spades", enhancement="m_gold", index=4, sort_id=4)

    # 1. No cash scaler: Gold Seal, Blue Seal, and m_gold all == plain card (0 bonus)
    assert _card_copy_q(c_gold_seal, st_a8, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_a8, "Pair", "Spades"), abs=1e-6)
    assert _card_copy_q(c_blue_seal, st_a8, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_a8, "Pair", "Spades"), abs=1e-6)
    assert _card_copy_q(c_gold_card, st_a8, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_a8, "Pair", "Spades"), abs=1e-6)

    # 2. Live j_bull and live j_bootstraps: Gold Seal retains full value; Blue Seal & m_gold remain 0.0!
    for jk in ("j_bull", "j_bootstraps"):
        st_cs = copy.deepcopy(st_a8)
        st_cs.jokers = [make_joker(jk, index=1, debuff=False)]
        assert _card_copy_q(c_gold_seal, st_cs, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_cs, "Pair", "Spades") + 26.0, abs=1e-6)
        assert _card_copy_q(c_blue_seal, st_cs, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_cs, "Pair", "Spades"), abs=1e-6)
        assert _card_copy_q(c_gold_card, st_cs, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_cs, "Pair", "Spades"), abs=1e-6)
        # Played enh prefers Gold Seal (+18), held c_chariot avoids Gold Seal (-15)
        assert _enh_target_q(c_gold_seal, "c_empress", st_cs, "Pair", "Spades", {}, {}) > _enh_target_q(c_plain, "c_empress", st_cs, "Pair", "Spades", {}, {}) + 15.0
        assert _enh_target_q(c_gold_seal, "c_chariot", st_cs, "Pair", "Spades", {}, {}) < _enh_target_q(c_plain, "c_chariot", st_cs, "Pair", "Spades", {}, {}) - 10.0
        # c_death overwrites plain/Blue-Seal 2C instead of live Gold Seal 2C!
        st_cs.hand = [
            make_card("2", "Clubs", seal="Gold", index=1, sort_id=10),
            make_card("2", "Diamonds", seal="Blue", index=2, sort_id=11),
            make_card("King", "Spades", enhancement="m_glass", index=3, sort_id=12),
        ]
        assert pick_best_consumable_targets(st_cs, "c_death", st_cs.hand) == [2, 3]

    # 3. Crimson Heart temporary debuff (non-perished) on j_bull STILL retains Gold Seal value!
    st_ch_deb = copy.deepcopy(st_a8)
    st_ch_deb.jokers = [make_joker("j_bull", index=1, debuff=True, perishable=False)]
    assert _card_copy_q(c_gold_seal, st_ch_deb, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_ch_deb, "Pair", "Spades") + 26.0, abs=1e-6)

    # 4. Permanently perished (perishable=True, perish_tally=0, debuff=True) j_bull drops Gold Seal back to 0.0!
    st_per = copy.deepcopy(st_a8)
    j_dead = make_joker("j_bull", index=1, debuff=True, perishable=True)
    j_dead.perish_tally = 0
    st_per.jokers = [j_dead]
    assert _card_copy_q(c_gold_seal, st_per, "Pair", "Spades") == pytest.approx(_card_copy_q(c_plain, st_per, "Pair", "Spades"), abs=1e-6)

