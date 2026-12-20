"""Regression and performance tests for V2 Task 3 combat fixes and _fast_core rollout acceleration."""
from __future__ import annotations

import random
import time
from typing import Dict, List, Tuple

import pytest

from balatro_ai.engine.cards import BlindInfo, GameState, HandInfo, PlayingCard
from balatro_ai.solver import hand_solver
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.tests.conftest import _card, base_state, make_card, make_joker


def _build_60_mid_late_states() -> List[GameState]:
    """Construct 60 diverse realistic Ante 3-8 SELECTING_HAND states for throughput & stability tests."""
    rng = random.Random(20261213)
    states: List[GameState] = []
    suits = ("Spades", "Hearts", "Clubs", "Diamonds")
    ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")

    archetypes: List[Tuple[str, List[str]]] = [
        ("Pair", ["j_blueprint", "j_photograph", "j_hanging_chad", "j_supernova", "j_duo"]),
        ("Pair", ["j_brainstorm", "j_card_sharp", "j_green_joker", "j_square", "j_cavendish"]),
        ("Flush", ["j_tribe", "j_bloodstone", "j_crafty", "j_blueprint", "j_lusty_joker"]),
        ("Straight", ["j_runner", "j_order", "j_shortcut", "j_brainstorm", "j_card_sharp"]),
        ("Pair", ["j_blackboard", "j_seeing_double", "j_jolly", "j_acrobat", "j_blue_joker"]),
        ("Two Pair", ["j_trousers", "j_mad", "j_clever", "j_hanging_chad", "j_constellation"]),
        ("High Card", ["j_baron", "j_mime", "j_blueprint", "j_stuntman", "j_steel_joker"]),
        ("Pair", ["j_ride_the_bus", "j_half", "j_hologram", "j_ramen", "j_banner"]),
        ("Flush", ["j_ancient", "j_smeared", "j_dusk", "j_photograph", "j_hanging_chad"]),
        ("Pair", ["j_burnt", "j_square", "j_brainstorm", "j_jolly", "j_seeing_double"]),
    ]
    blinds: List[Tuple[str, str, float, bool]] = [
        ("bl_small", "Small Blind", 1.0, False),
        ("bl_big", "Big Blind", 1.5, False),
        ("bl_wall", "The Wall", 4.0, True),
        ("bl_hook", "The Hook", 2.0, True),
        ("bl_mark", "The Mark", 2.0, True),
        ("bl_fish", "The Fish", 2.0, True),
        ("bl_eye", "The Eye", 2.0, True),
        ("bl_mouth", "The Mouth", 2.0, True),
        ("bl_tooth", "The Tooth", 2.0, True),
        ("bl_serpent", "The Serpent", 2.0, True),
        ("bl_flint", "The Flint", 2.0, True),
        ("bl_final_vessel", "Violet Vessel", 6.0, True),
        ("bl_final_heart", "Crimson Heart", 2.0, True),
        ("bl_final_bell", "Cerulean Bell", 2.0, True),
        ("bl_psychic", "The Psychic", 2.0, True),
    ]
    ante_base = {3: 2600, 4: 8000, 5: 20000, 6: 36000, 7: 60000, 8: 100000}

    for i in range(60):
        ante = 3 + (i % 6)
        arch_hand, joker_keys = archetypes[i % len(archetypes)]
        bkey, bname, bmult, is_boss = blinds[i % len(blinds)]
        if ante < 8 and bkey.startswith("bl_final_"):
            bkey, bname, bmult, is_boss = ("bl_wall", "The Wall", 4.0, True)

        st = base_state(deck="b_yellow" if i % 4 != 3 else "b_plasma", ante=ante, money=rng.randint(4, 48), stake=3)
        st.round = (ante - 1) * 3 + (3 if is_boss else (1 if bkey == "bl_small" else 2))
        st.hands_left = 1 if (i % 9 == 8) else rng.randint(2, 4)
        st.discards_left = rng.randint(0, 3)
        st.hands_played = rng.randint(0, 2)
        st.discards_used = rng.randint(0, 2)

        target = int(ante_base[ante] * bmult)
        st.chips = float(int(target * rng.uniform(0.0, 0.55)))
        st.blind = BlindInfo(
            key=bkey,
            name=bname,
            chips_needed=target,
            mult=bmult,
            boss=is_boss,
            only_hand=arch_hand if (bkey == "bl_mouth" and st.hands_played > 0) else None,
        )
        if bkey == "bl_eye" and st.hands_played > 0:
            st.hands["High Card"].played_this_round = 1

        # Scale primary hand level realistically for Ante 3-8
        lv = min(14, ante + rng.randint(1, 5))
        hinfo = st.hands[arch_hand]
        hinfo.level = lv
        hinfo.chips = hinfo.chips + (lv - 1) * hinfo.l_chips
        hinfo.mult = hinfo.mult + (lv - 1) * hinfo.l_mult
        hinfo.played = ante * 4 + rng.randint(2, 10)
        if arch_hand != "Pair":
            pinfo = st.hands["Pair"]
            pinfo.level = max(2, lv // 2)
            pinfo.chips = 10 + (pinfo.level - 1) * 15
            pinfo.mult = 2 + (pinfo.level - 1) * 1
            pinfo.played = ante * 2

        n_j = 4 if i % 5 == 0 else 5
        j_list = []
        for ji, jk in enumerate(joker_keys[:n_j]):
            ab = None
            if jk == "j_square":
                ab = {"extra": {"chips": 40 + ante * 12, "chip_mod": 4}}
            elif jk == "j_runner":
                ab = {"extra": {"chips": 45 + ante * 15, "chip_mod": 15}}
            elif jk == "j_green_joker":
                ab = {"mult": 10 + ante * 4}
            elif jk == "j_ride_the_bus":
                ab = {"mult": 12 + ante * 4}
            elif jk == "j_trousers":
                ab = {"mult": 12 + ante * 4}
            elif jk == "j_constellation":
                ab = {"x_mult": round(1.2 + ante * 0.2, 2), "extra": 0.1}
            elif jk == "j_hologram":
                ab = {"x_mult": round(1.5 + ante * 0.25, 2), "extra": 0.25}
            elif jk == "j_ramen":
                ab = {"x_mult": 1.85}
            elif jk == "j_steel_joker":
                ab = {"extra": 0.2, "x_mult": 1.6}
            j_list.append(make_joker(jk, index=ji + 1, ability=ab))
        st.jokers = j_list
        st.targets = {
            "ancient_suit": suits[i % 4],
            "mail_rank": ranks[i % len(ranks)],
            "most_played_poker_hand": arch_hand,
        }

        deck_pool = list(st.full_deck)
        for ci in range(min(6, len(deck_pool))):
            deck_pool[ci].enhancement = ("m_steel", "m_glass", "m_mult", "m_bonus", "m_lucky", "m_gold")[ci % 6]
        rng.shuffle(deck_pool)
        hand_cards: List[PlayingCard] = []
        for hi, c in enumerate(deck_pool[:8]):
            hc = PlayingCard(
                index=hi + 1,
                sort_id=hi + 1,
                rank=c.rank,
                rank_id=c.rank_id,
                suit=c.suit,
                base_chips=c.base_chips,
                bonus_chips=c.bonus_chips,
                enhancement=c.enhancement,
                edition=c.edition,
                seal=c.seal,
                hidden=(bkey == "bl_house" or (bkey == "bl_mark" and c.rank_id in (11, 12, 13)) or (bkey == "bl_fish" and hi < 2)),
                forced_selection=(bkey == "bl_final_bell" and hi == 0),
            )
            hand_cards.append(hc)
        st.hand = hand_cards
        st.remaining_deck = deck_pool[8 : 8 + rng.randint(18, 34)]
        states.append(st)
    return states


def test_no_high_card_waste_when_discards_remain_a4_wall(monkeypatch: pytest.MonkeyPatch) -> None:
    """[G49 A4 R12 The Wall] Must discard to draw Pair+Club instead of burning a hand on <10% High Card."""
    for fast_sim in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_sim)
        rng = random.Random(0)
        st = base_state(deck="b_yellow", ante=4, money=11, stake=3)
        st.round = 12
        st.chips = 23520
        st.hands_left = 2
        st.discards_left = 2
        st.hands_played = 2
        st.discards_used = 1
        st.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=32000, mult=4.0, boss=True)
        st.hands["High Card"] = HandInfo(name="High Card", level=4, chips=35, mult=4, l_chips=10, l_mult=1, played=5, visible=True)
        st.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=25, visible=True)
        st.jokers = [
            make_joker("j_square", index=1, ability={"extra": {"chips": 72, "chip_mod": 4}}),
            make_joker("j_brainstorm", index=2),
            make_joker("j_burnt", index=3),
            make_joker("j_jolly", index=4),
            make_joker("j_seeing_double", index=5),
        ]
        st.hand = [
            _card(1, "King", "Diamonds"),
            _card(2, "Jack", "Diamonds"),
            _card(3, "7", "Diamonds"),
            _card(4, "2", "Diamonds"),
            _card(5, "Queen", "Hearts"),
            _card(6, "9", "Spades"),
            _card(7, "5", "Hearts"),
            _card(8, "4", "Clubs"),
        ]
        rem = [
            c for c in st.full_deck
            if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st.hand)
        ]
        rng.shuffle(rem)
        st.remaining_deck = rem[:28]

        dec = solve_hand(st)
        assert dec.action == "discard", (
            f"FAST_SIM={fast_sim}: A4 R12 The Wall with D=2 and <10% High Card MUST discard to dig Pair+Club! Got {dec}"
        )


def test_adaptive_rollout_increases_samples_on_tight_boss(monkeypatch: pytest.MonkeyPatch) -> None:
    """In live/eval mode (BALATRO_AI_FAST_SIM=0), tight/Boss states expand CRN rollout K to >= 24 on top candidates."""
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")
    monkeypatch.delenv("BALATRO_AI_RL_FAST", raising=False)

    rng = random.Random(0)
    st = base_state(deck="b_yellow", ante=4, money=11, stake=3)
    st.round = 12
    st.chips = 23520
    st.hands_left = 2
    st.discards_left = 2
    st.hands_played = 2
    st.discards_used = 1
    st.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=32000, mult=4.0, boss=True)
    st.hands["High Card"] = HandInfo(name="High Card", level=4, chips=35, mult=4, l_chips=10, l_mult=1, played=5, visible=True)
    st.hands["Pair"] = HandInfo(name="Pair", level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=25, visible=True)
    st.jokers = [
        make_joker("j_square", index=1, ability={"extra": {"chips": 72, "chip_mod": 4}}),
        make_joker("j_brainstorm", index=2),
        make_joker("j_burnt", index=3),
        make_joker("j_jolly", index=4),
        make_joker("j_seeing_double", index=5),
    ]
    st.hand = [
        _card(1, "King", "Diamonds"),
        _card(2, "Jack", "Diamonds"),
        _card(3, "7", "Diamonds"),
        _card(4, "2", "Diamonds"),
        _card(5, "Queen", "Hearts"),
        _card(6, "9", "Spades"),
        _card(7, "5", "Hearts"),
        _card(8, "4", "Clubs"),
    ]
    rem = [
        c for c in st.full_deck
        if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st.hand)
    ]
    rng.shuffle(rem)
    st.remaining_deck = rem[:28]

    orig_rollout = hand_solver._rollout_remaining_blind
    cand_samples: Dict[Tuple[str, Tuple[int, ...]], int] = {}

    def _spy_rollout(*args, **kwargs):
        action_type = args[1]
        play_tuple = args[2]
        discard_idxs = args[3]
        shuffles = args[4]
        key = (action_type, play_tuple[0] if action_type == "play" else tuple(discard_idxs))
        cand_samples[key] = cand_samples.get(key, 0) + len(shuffles)
        return orig_rollout(*args, **kwargs)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _spy_rollout)
    dec = solve_hand(st)
    assert dec.action == "discard"
    assert hasattr(hand_solver, "last_rollout_k"), "hand_solver must expose last_rollout_k diagnostic hook"
    assert hand_solver.last_rollout_k >= 24, f"Expected adaptive rollout K >= 24 on tight Boss, got {hand_solver.last_rollout_k}"
    assert max(cand_samples.values(), default=0) >= 24, (
        f"Top candidates must be evaluated with >= 24 CRN samples, got max={max(cand_samples.values(), default=0)}"
    )


def test_solve_hand_fast_throughput_with_fast_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mean solve_hand latency across 60 mid/late-game hands must be < 20ms (FAST_SIM=1) and < 60ms (FAST_SIM=0)."""
    states = _build_60_mid_late_states()
    assert len(states) == 60

    monkeypatch.delenv("BALATRO_AI_RL_FAST", raising=False)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")

    # Warmup
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    for s in states[:3]:
        solve_hand(s)

    t0 = time.perf_counter()
    for s in states:
        dec = solve_hand(s)
        assert dec.action in ("play", "discard") and dec.card_indices
    fast_ms = (time.perf_counter() - t0) * 1000.0 / len(states)

    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "0")
    t1 = time.perf_counter()
    for s in states:
        dec = solve_hand(s)
        assert dec.action in ("play", "discard") and dec.card_indices
    eval_ms = (time.perf_counter() - t1) * 1000.0 / len(states)

    assert fast_ms < 20.0, f"FAST_SIM=1 mean solve_hand latency {fast_ms:.2f}ms/hand exceeds 20.0ms target!"
    assert eval_ms < 60.0, f"FAST_SIM=0 mean solve_hand latency {eval_ms:.2f}ms/hand exceeds 60.0ms target!"


def test_stage2_sample_idx_offset_parity_crimson_heart(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split Stage-1 + Stage-2 rollout with sample_idx_offset must match contiguous K=24 rollout (including Crimson Heart)."""
    import math
    from balatro_ai.solver.archetype import infer_primary_hand_and_suit
    from balatro_ai.solver.hand_candidates import _effective_eval_state, _screen_candidate_plays
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.joker_order import fast_scoring_joker_order

    st = base_state(deck="b_yellow", ante=8, money=12, stake=3)
    st.round = 24
    st.hands_left = 3
    st.discards_left = 2
    st.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=120000, mult=2.0, boss=True)
    st.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=24, visible=True)
    st.jokers = [
        make_joker("j_photograph", index=1, debuff=True),
        make_joker("j_hanging_chad", index=2),
        make_joker("j_bloodstone", index=3),
        make_joker("j_cavendish", index=4),
        make_joker("j_supernova", index=5),
    ]
    st.hand = [
        _card(1, "King", "Hearts"),
        _card(2, "King", "Spades"),
        _card(3, "9", "Hearts"),
        _card(4, "7", "Hearts"),
        _card(5, "5", "Hearts"),
        _card(6, "4", "Clubs"),
        _card(7, "3", "Diamonds"),
        _card(8, "2", "Spades"),
    ]
    rem = [
        c for c in st.full_deck
        if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st.hand)
    ]
    random.Random(17).shuffle(rem)
    st.remaining_deck = rem[:26]

    es, _ = _effective_eval_state(st)
    ph, _ = infer_primary_hand_and_suit(es)
    jok = fast_scoring_joker_order(es)
    plays = _screen_candidate_plays(es, 120000.0, ph)
    p0 = plays[0]
    sh24 = _build_crn_shuffles(es, 24, allow_fast_cap=False)
    sh1 = sh24[:12]
    sh2 = sh24[12:]

    for mode in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", mode)
        p24 = _pack_crn_shuffles(sh24) if mode == "1" else None
        p1 = _pack_crn_shuffles(sh1) if mode == "1" else None
        p2 = _pack_crn_shuffles(sh2) if mode == "1" else None

        for act, ptup, dc in (("play", p0, None), ("discard", None, (5, 6, 7))):
            full_r = _rollout_remaining_blind(es, act, ptup, dc, sh24, ph, jok, packed_shuffles=p24)
            r1 = _rollout_remaining_blind(es, act, ptup, dc, sh1, ph, jok, packed_shuffles=p1, sample_idx_offset=0)
            r2_off = _rollout_remaining_blind(es, act, ptup, dc, sh2, ph, jok, packed_shuffles=p2, sample_idx_offset=12)
            r2_zero = _rollout_remaining_blind(es, act, ptup, dc, sh2, ph, jok, packed_shuffles=p2, sample_idx_offset=0)

            comb = (
                0.5 * (r1[0] + r2_off[0]),
                0.5 * (r1[1] + r2_off[1]),
                0.5 * (r1[2] + r2_off[2]),
                max(r1[3], r2_off[3]),
                0.5 * (r1[4] + r2_off[4]),
            )
            for idx_m in range(5):
                assert math.isclose(comb[idx_m], full_r[idx_m], rel_tol=1e-12, abs_tol=1e-12), (
                    f"mode={mode} act={act} metric={idx_m}: split+offset {comb[idx_m]} != contiguous {full_r[idx_m]}"
                )
            assert r2_off != r2_zero, (
                f"mode={mode} act={act}: sample_idx_offset=12 unexpectedly matched offset=0 on Crimson Heart"
            )


def test_high_card_guard_exempts_crimson_heart_and_safe_hc_build() -> None:
    """_is_guarded_sub10_high_card must exempt Crimson Heart (H>=2) and safe High Card builds (H>=2, clear>=99%)."""
    from balatro_ai.engine.scorer import ScoreResult
    from balatro_ai.solver.hand_solver import _is_guarded_sub10_high_card

    cards = [_card(1, "Ace", "Spades")]
    res_clean = ScoreResult(hand_name="High Card", expected_score=400.0, min_score=400.0, max_score=400.0)
    res_rtb_reset = ScoreResult(
        hand_name="High Card", expected_score=400.0, min_score=400.0, max_score=400.0, resets_ride_the_bus=True
    )

    # 1. Crimson Heart rotation exemption at hands_left == 2
    st_ch = base_state(deck="b_yellow", ante=8, money=10, stake=3)
    st_ch.hands_left = 2
    st_ch.discards_left = 2
    st_ch.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=200000, boss=True)
    st_ch.jokers = [make_joker("j_photograph", index=1, debuff=True), make_joker("j_duo", index=2)]
    assert not _is_guarded_sub10_high_card(
        st_ch, cards, res_clean, 0.45, 10000.0, "Pair", 6000.0, has_draw_pool=True
    )
    # Crimson Heart at hands_left == 1 stays guarded
    st_ch.hands_left = 1
    assert _is_guarded_sub10_high_card(
        st_ch, cards, res_clean, 0.45, 10000.0, "Pair", 6000.0, has_draw_pool=True
    )
    # Same H=2 parameters on Small Blind stay guarded
    st_ch.hands_left = 2
    st_ch.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=10000, boss=False)
    assert _is_guarded_sub10_high_card(
        st_ch, cards, res_clean, 0.45, 10000.0, "Pair", 6000.0, has_draw_pool=True
    )

    # 2. Safe primary_hand == "High Card" build at hands_left == 2 and clear_p >= 0.99
    st_hc = base_state(deck="b_yellow", ante=5, money=15, stake=3)
    st_hc.hands_left = 2
    st_hc.discards_left = 1
    st_hc.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=10000, boss=False)
    st_hc.jokers = [make_joker("j_green_joker", index=1, ability={"mult": 15}), make_joker("j_banner", index=2)]
    assert not _is_guarded_sub10_high_card(
        st_hc, cards, res_clean, 0.99, 10000.0, "High Card", 0.0, has_draw_pool=True
    )
    # Unsafe High Card (< 0.99) stays guarded
    assert _is_guarded_sub10_high_card(
        st_hc, cards, res_clean, 0.90, 10000.0, "High Card", 0.0, has_draw_pool=True
    )
    # Safe High Card that resets Ride the Bus stays guarded
    st_hc.jokers.append(make_joker("j_ride_the_bus", index=3, ability={"mult": 20}))
    assert _is_guarded_sub10_high_card(
        st_hc, cards, res_rtb_reset, 1.0, 10000.0, "High Card", 0.0, has_draw_pool=True
    )
    assert not _is_guarded_sub10_high_card(
        st_hc, cards, res_clean, 1.0, 10000.0, "High Card", 0.0, has_draw_pool=True
    )


def test_fast_rollout_ctx_bounds_checks() -> None:
    """FastShufflePack & FastRolloutCtx must validate bounds/nulls cleanly instead of UB under boundscheck=False."""
    from balatro_ai.engine._fast_core import FastRolloutCtx, FastShufflePack
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles

    st = base_state(deck="b_yellow", ante=4, money=10, stake=3)
    st.hands_left = 2
    st.discards_left = 1
    st.jokers = [make_joker("j_jolly", index=1), make_joker("j_banner", index=2)]
    st.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "King", "Hearts"),
        _card(3, "Queen", "Clubs"),
        _card(4, "Jack", "Diamonds"),
        _card(5, "9", "Spades"),
    ]
    shuffles = _build_crn_shuffles(st, 4, allow_fast_cap=False)
    pack = FastShufflePack(shuffles)
    ctx = FastRolloutCtx(st, st.jokers, "Pair", False, 0, 0, 0, 0, -1, False)
    n_pile0 = len(shuffles[0][0])

    with pytest.raises(ValueError):
        FastShufflePack(None)

    for bad_s in (-1, 4):
        with pytest.raises(IndexError):
            ctx.run_followup_sample(
                bad_s, False, pack, 0, st.hand, set(), st.money, 0, 0, -1, None, None, st.jokers,
                0.0, 1, 1, 0, 0.0, 0.0, 0.0,
            )

    for bad_d in (-1, n_pile0 + 1):
        with pytest.raises(IndexError):
            ctx.run_followup_sample(
                0, False, pack, bad_d, st.hand, set(), st.money, 0, 0, -1, None, None, st.jokers,
                0.0, 1, 1, 0, 0.0, 0.0, 0.0,
            )

    with pytest.raises(ValueError):
        ctx.run_followup_sample(
            0, False, pack, 0, st.hand, set(), st.money, 0, 0, -1, None, None, st.jokers[:1],
            0.0, 1, 1, 0, 0.0, 0.0, 0.0,
        )

    with pytest.raises(ValueError):
        ctx.run_followup_sample(
            0, False, None, 0, st.hand, set(), st.money, 0, 0, -1, None, None, st.jokers,
            0.0, 1, 1, 0, 0.0, 0.0, 0.0,
        )

    for bad_kw in (
        {"pack": None},
        {"step0_draw_target": -1},
        {"sim_jokers_py": st.jokers[:1]},
    ):
        kwargs = {
            "action_is_discard": True,
            "pack": pack,
            "kept_mask": 0x1F,
            "step0_draw_target": 0,
            "st_money": st.money,
            "st_hands_played": 0,
            "st_total_hands_played": 0,
            "st_only_hand_id": -1,
            "mod_hand_name": None,
            "mod_hand_info": None,
            "sim_jokers_py": st.jokers,
            "cur_chips": 0.0,
            "hl": 2,
            "dl": 0,
            "disc_used": 1,
            "side_val": 0.0,
            "win_only_dol_val": 0.0,
            "trash_hand_pen": 0.0,
            "step0_first_hit": 0.0,
        }
        kwargs.update(bad_kw)
        with pytest.raises(ValueError):
            ctx.run_batch_step0_invariant(**kwargs)


def test_task9_b1_straight_draw_with_crazy_and_v500_0096_flush_tiebreak(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 9 B1 regression: j_crazy generates Straight draw with 4 jokers in A2; V500_0096 picks Flush=264 over Two Pair=104."""
    from balatro_ai.solver.hand_candidates import _candidate_discards, _keep_value

    # 1. V500_0031 (A2 R4): 4 jokers including j_crazy -> Straight draw discard (keep 9,J,Q,K) is generated
    st31 = base_state(deck="b_yellow", ante=2, money=10, stake=3)
    st31.round = 4
    st31.hands_left = 4
    st31.discards_left = 3
    st31.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=900, mult=1.0, boss=False)
    st31.jokers = [
        make_joker("j_egg", index=1),
        make_joker("j_golden", index=2),
        make_joker("j_seeing_double", index=3),
        make_joker("j_crazy", index=4),
    ]
    st31.hand = [
        _card(1, "Queen", "Spades"),
        _card(2, "King", "Spades"),
        _card(3, "9", "Spades"),
        _card(4, "2", "Diamonds"),
        _card(5, "6", "Diamonds"),
        _card(6, "Jack", "Spades"),
        _card(7, "5", "Hearts"),
        _card(8, "Queen", "Clubs"),
    ]
    cands31 = _candidate_discards(st31, primary_hand="Pair")
    assert any(set(dc) == {3, 4, 6, 7} for dc in cands31), f"Expected 4-card Straight draw discard with j_crazy, got {cands31}"

    # 2. Ante <= 2 suit-mult joker boosts _keep_value and enables 3-card Flush draw discards
    st_fl = base_state(deck="b_yellow", ante=1, money=10, stake=3)
    st_fl.hands_left = 4
    st_fl.discards_left = 3
    st_fl.jokers = [make_joker("j_greedy_joker", index=1)]
    c_dia = _card(1, "7", "Diamonds")
    c_clb = _card(2, "7", "Clubs")
    assert _keep_value(c_dia, st_fl) >= _keep_value(c_clb, st_fl) + 2.4

    # 3. V500_0096 (A1 R2 Big Blind): solve_hand picks Flush=264 over Two Pair=104 (both cp=1.0)
    for fast_flag in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        st96 = base_state(deck="b_yellow", ante=1, money=10, stake=3)
        st96.round = 2
        st96.hands_left = 4
        st96.discards_left = 3
        st96.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=450, mult=1.5, boss=False)
        st96.jokers = [make_joker("j_rocket", index=1), make_joker("j_greedy_joker", index=2)]
        st96.hand = [
            _card(1, "8", "Hearts"),
            _card(2, "6", "Hearts"),
            _card(3, "4", "Diamonds"),
            _card(4, "King", "Hearts"),
            _card(5, "King", "Spades"),
            _card(6, "5", "Hearts"),
            _card(7, "2", "Hearts"),
            _card(8, "6", "Clubs"),
        ]
        st96.remaining_deck = [
            c for c in st96.full_deck if not any(c.rank == h.rank and c.suit == h.suit for h in st96.hand)
        ]
        dec96 = solve_hand(st96)
        assert dec96.action == "play" and dec96.hand_name == "Flush" and dec96.expected_score >= 260.0, (
            f"FAST_SIM={fast_flag}: V500_0096 R2 must play Flush=264 over Two Pair=104, got {dec96}"
        )


def test_v500_0338_backup_pair_not_dumped_as_kicker(monkeypatch: pytest.MonkeyPatch) -> None:
    """[V500_0338 A4 R15 The Wall H=2 D=1] Must NOT throw 4H or 4C from backup Pair 4H+4C as a non-scoring kicker."""
    from balatro_ai.solver.hand_candidates import _screen_candidate_plays

    for fast_flag in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        rng = random.Random(338)
        st = base_state(deck="b_yellow", ante=4, money=15, stake=3)
        st.round = 15
        st.chips = 5890.0
        st.hands_left = 2
        st.discards_left = 1
        st.hands_played = 1
        st.discards_used = 2
        st.tarots_used = 7
        st.blind = BlindInfo(key="bl_wall", name="The Wall", chips_needed=32000, mult=4.0, boss=True)
        st.hands["Pair"] = HandInfo(
            name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=24, played_this_round=1, visible=True
        )
        st.jokers = [
            make_joker("j_supernova", index=1, edition="negative"),
            make_joker("j_fortune_teller", index=2, edition="foil"),
            make_joker("j_card_sharp", index=3),
            make_joker("j_acrobat", index=4),
        ]
        st.hand = [
            _card(1, "5", "Spades"),
            _card(2, "5", "Clubs"),
            _card(3, "4", "Hearts"),
            _card(4, "4", "Clubs"),
            _card(5, "10", "Diamonds"),
            _card(6, "Queen", "Clubs"),
            _card(7, "9", "Spades"),
            _card(8, "Jack", "Hearts"),
        ]
        st.full_deck = list(st.full_deck) + [make_card("5", "Hearts", index=53)]
        rem = [
            c for c in st.full_deck
            if not any(c.rank == h.rank and c.suit == h.suit for h in st.hand)
        ]
        rng.shuffle(rem)
        st.remaining_deck = rem[:35]

        screened = _screen_candidate_plays(st, 32000.0 - 5890.0, "Pair")
        for idxs, _cards, _jo, res in screened:
            if res.hand_name == "Pair":
                sc_ids = {id(c) for c in res.scoring_cards}
                dumped_4 = [i for i in idxs if i in (2, 3) and id(st.hand[i]) not in sc_ids]
                assert not dumped_4, (
                    f"FAST_SIM={fast_flag}: _screen_candidate_plays leaked backup-Pair 4H/4C as non-scoring kicker in {idxs}"
                )

        dec = solve_hand(st)
        assert dec.action == "play" and dec.hand_name == "Pair", (
            f"FAST_SIM={fast_flag}: expected Pair play on V500_0338 H=2, got {dec}"
        )
        assert 3 not in dec.card_indices and 4 not in dec.card_indices, (
            f"FAST_SIM={fast_flag}: V500_0338 must keep backup Pair 4H+4C intact (indices 3,4), got {dec.card_indices}"
        )


def test_v500_0328_j_half_brick_5_card_cycle_dig(monkeypatch: pytest.MonkeyPatch) -> None:
    """[V500_0328 A7 The Ox H=4 D=0] j_half + j_duo + 2 Steel + 5 unpaired junk must cycle-dig all 5 non-Steel cards."""
    from balatro_ai.solver.hand_candidates import _screen_candidate_plays

    for fast_flag in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        st = base_state(deck="b_yellow", ante=7, money=12, stake=3)
        st.round = 21
        st.chips = 62426.0
        st.hands_left = 4
        st.discards_left = 0
        st.hands_played = 3
        st.discards_used = 0
        st.blind = BlindInfo(key="bl_ox", name="The Ox", chips_needed=120000, mult=2.0, boss=True)
        st.hands["Pair"] = HandInfo(name="Pair", level=11, chips=160, mult=12, l_chips=15, l_mult=1, played=35, visible=True)
        st.hands["High Card"] = HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=2, visible=True)
        st.targets = {"most_played_poker_hand": "Pair"}
        st.jokers = [
            make_joker("j_half", index=1),
            make_joker("j_duo", index=2),
            make_joker("j_burglar", index=3),
            make_joker("j_cavendish", index=4),
        ]
        # 2 Steel cards (indices 1, 2 in 1-based) + 5 unpaired non-Steel junk cards (indices 3..7)
        st.hand = [
            _card(1, "King", "Hearts", enhancement="m_steel"),
            _card(2, "Queen", "Spades", enhancement="m_steel"),
            _card(3, "Ace", "Clubs"),
            _card(4, "Jack", "Diamonds"),
            _card(5, "9", "Hearts"),
            _card(6, "7", "Spades"),
            _card(7, "4", "Clubs"),
        ]
        # Mid-blind remaining deck: earlier hands already consumed most junk ranks (A/J/9/7/4), leaving dense pairs in unseen ranks
        junk_ranks = {"Ace", "Jack", "9", "7", "4"}
        st.remaining_deck = [
            c for c in st.full_deck
            if not any(c.rank == h.rank and c.suit == h.suit for h in st.hand)
            and (c.rank not in junk_ranks or c.suit == "Hearts")
        ]

        rem_chips = 120000.0 - 62426.0
        screened = _screen_candidate_plays(st, rem_chips, "Pair")
        assert any(p[0] == (2, 3, 4, 5, 6) for p in screened), (
            f"FAST_SIM={fast_flag}: _screen_candidate_plays missing 5-card non-Steel brick cycle-dig (2,3,4,5,6); got {[p[0] for p in screened]}"
        )

        dec = solve_hand(st)
        assert dec.action == "play" and len(dec.card_indices) == 5, (
            f"FAST_SIM={fast_flag}: V500_0328 brick hand with D=0 H=4 must play 5-card cycle-dig, got {dec}"
        )
        assert 1 not in dec.card_indices and 2 not in dec.card_indices, (
            f"FAST_SIM={fast_flag}: 5-card brick cycle-dig must keep both Steel cards (1,2) in hand, got {dec.card_indices}"
        )


def test_wave3a_prunes_dominated_weakness_discards_and_preserves_exceptions() -> None:
    """Wave-3A Item 2A: prune dominated suit-blind by_weakness[:2,3] while preserving pair/high-keep/Ramen/Serpent/short-deck."""
    from balatro_ai.solver.hand_candidates import _candidate_discards

    def _make_unpaired_state() -> GameState:
        st = base_state(deck="b_yellow", ante=4, money=12, stake=3)
        st.hands_left = 3
        st.discards_left = 2
        st.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=10000, mult=1.0, boss=False)
        st.jokers = [make_joker("j_joker", index=1)]
        # 8 distinct unpaired low-value cards across 4 suits (2 of each suit -> no 3-suit flush draw or 4-card straight draw)
        st.hand = [
            _card(1, "2", "Spades"),
            _card(2, "3", "Hearts"),
            _card(3, "5", "Clubs"),
            _card(4, "7", "Diamonds"),
            _card(5, "9", "Spades"),
            _card(6, "Jack", "Hearts"),
            _card(7, "Queen", "Clubs"),
            _card(8, "Ace", "Diamonds"),
        ]
        st.remaining_deck = [
            c for c in st.full_deck
            if not any(c.rank == h.rank and c.suit == h.suit for h in st.hand)
        ]
        return st

    # 1. Dominated [:2] and [:3] are pruned on 8 plain unpaired cards with full deck
    st_plain = _make_unpaired_state()
    cands_plain = _candidate_discards(st_plain, "Pair")
    assert (0, 1) not in cands_plain and (0, 1, 2) not in cands_plain, f"Dominated [:2]/[:3] must be pruned, got {cands_plain}"
    assert (0, 1, 2, 3) in cands_plain and (0, 1, 2, 3, 4) in cands_plain

    # 2. Preserved when by_weakness[2] is paired (2 junk + 3 pairs)
    st_pair = _make_unpaired_state()
    st_pair.hand = [
        _card(1, "2", "Spades"),
        _card(2, "3", "Hearts"),
        _card(3, "6", "Clubs"),
        _card(4, "6", "Diamonds"),
        _card(5, "9", "Spades"),
        _card(6, "9", "Hearts"),
        _card(7, "King", "Clubs"),
        _card(8, "King", "Diamonds"),
    ]
    cands_pair = _candidate_discards(st_pair, "Pair")
    assert (0, 1) in cands_pair, f"by_weakness[:2] must be preserved when by_weakness[2] is paired; got {cands_pair}"

    # 3. Preserved when by_weakness[2] has keep_value >= 4.0 (Steel card)
    st_steel = _make_unpaired_state()
    for ci in range(2, 8):
        st_steel.hand[ci].enhancement = "m_steel"
    cands_steel = _candidate_discards(st_steel, "Pair")
    assert (0, 1) in cands_steel, f"by_weakness[:2] must be preserved when by_weakness[2] is Steel; got {cands_steel}"

    # 4. Preserved with j_ramen
    st_ramen = _make_unpaired_state()
    st_ramen.jokers = [make_joker("j_ramen", index=1, ability={"x_mult": 1.9})]
    cands_ramen = _candidate_discards(st_ramen, "Pair")
    assert (0, 1) in cands_ramen and (0, 1, 2) in cands_ramen

    # 5. On The Serpent (always draws 3 cards), plain multi-card discards are strictly dominated by 1-card discards (Wave 13)
    st_serp = _make_unpaired_state()
    st_serp.blind = BlindInfo(key="bl_serpent", name="The Serpent", chips_needed=10000, mult=2.0, boss=True)
    cands_serp = _candidate_discards(st_serp, "Pair")
    assert (0,) in cands_serp and all(len(c) == 1 for c in cands_serp)

    # 6. Preserved when remaining_deck has fewer than max_d (5) cards
    st_short = _make_unpaired_state()
    st_short.remaining_deck = st_short.remaining_deck[:3]
    cands_short = _candidate_discards(st_short, "Pair")
    assert (0, 1) in cands_short and (0, 1, 2) in cands_short


def test_wave3a_rank_rollout_key_continuous_tier_no_cliff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3A Item 2B: continuous tier removes 2.0 cliff at clear_p>=0.999 while keeping +0.025 certainty bonus & A8/H1 guards."""

    def _setup_two_action_state(*, ante: int, hands_left: int, boss: bool) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=12, stake=3)
        st.hands_left = hands_left
        st.discards_left = 1
        st.blind = BlindInfo(
            key="bl_final_vessel" if (ante == 8 and boss) else "bl_big",
            name="Violet Vessel" if (ante == 8 and boss) else "Big Blind",
            chips_needed=50000,
            mult=6.0 if (ante == 8 and boss) else 1.5,
            boss=boss,
        )
        st.jokers = [make_joker("j_joker", index=1)]
        st.hand = [
            _card(1, "Ace", "Spades"),
            _card(2, "Ace", "Hearts"),
            _card(3, "9", "Clubs"),
            _card(4, "7", "Diamonds"),
            _card(5, "5", "Spades"),
            _card(6, "3", "Hearts"),
        ]
        st.remaining_deck = [
            c for c in st.full_deck
            if not any(c.rank == h.rank and c.suit == h.suit for h in st.hand)
        ]
        return st

    # 1. Ante 5 H=2: penalized clear_p=1.0 (util=0.88, pen_gap=0.12) must LOSE to clean clear_p=0.98 (util=0.98)
    #    (old tier=2.0 cliff would wrongly pick the penalized 1.0 play over clean 0.98 discard!)
    st_cliff = _setup_two_action_state(ante=5, hands_left=2, boss=False)

    def _mock_rollout_cliff(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "play":
            return (0.88, 1.0, 52000.0, 12000.0, 0.0)
        return (0.98, 0.98, 55000.0, 18000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_rollout_cliff)
    dec_cliff = solve_hand(st_cliff)
    assert dec_cliff.action == "discard", (
        f"Continuous tier must let clean clear=0.98 (eff=0.98) beat penalized clear=1.0 (eff=0.925), got {dec_cliff}"
    )

    # 2. Ante 5 H=2: clean certainty clear_p=1.0 (util=1.00 -> eff=1.025) beats clear_p=0.98 (util=1.00 -> eff=1.00)
    def _mock_rollout_cert(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "play":
            return (1.00, 1.0, 52000.0, 12000.0, 0.0)
        return (1.00, 0.98, 55000.0, 18000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_rollout_cert)
    dec_cert = solve_hand(st_cliff)
    assert dec_cert.action == "play", (
        f"Clean clear=1.0 must receive +0.025 certainty bonus over clear=0.98, got {dec_cert}"
    )

    # 3. Ante 8 Final Boss (is_ante8_final_rk): survival tier 10.0 UNCHANGED -> clear=1.0 beats clear=0.98 even with low util
    st_a8 = _setup_two_action_state(ante=8, hands_left=2, boss=True)

    def _mock_rollout_a8(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "play":
            return (0.80, 1.0, 52000.0, 12000.0, 0.0)
        return (1.00, 0.98, 55000.0, 18000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_rollout_a8)
    dec_a8 = solve_hand(st_a8)
    assert dec_a8.action == "play", f"Ante 8 Final Boss must preserve survival tier 10.0 for clear=1.0, got {dec_a8}"

    # 4. hands_left == 1: survival tier 10.0 UNCHANGED -> clear=0.995 beats clear=0.98
    st_h1 = _setup_two_action_state(ante=5, hands_left=1, boss=False)

    def _mock_rollout_h1(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "discard":
            return (0.80, 0.995, 52000.0, 52000.0, 0.0)
        return (1.00, 0.98, 55000.0, 55000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_rollout_h1)
    dec_h1 = solve_hand(st_h1)
    assert dec_h1.action == "discard", f"H=1 must preserve survival tier 10.0 for clear>=0.99, got {dec_h1}"


def test_wave3a_prelethal_blue_seal_dig_steel_fallback_and_trading_guard() -> None:
    """Wave-3A Item 4: unblock pre-lethal Blue Seal dig on non-trash cards + Steel fallback Guard A + j_trading Guard B."""
    # 1. Unblocked dig: non-trash Foil/Bonus/Face cards (keep_value > 2.0) are discarded while Blue Seal & Gold are protected
    st_dig = base_state(deck="b_yellow", ante=3, money=12, stake=3)
    st_dig.hands_left = 1
    st_dig.discards_left = 1
    st_dig.discards_used = 1
    st_dig.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=200, mult=1.0, boss=False)
    st_dig.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_dig.jokers = [make_joker("j_photograph", index=1)]
    st_dig.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs", edition="foil"),          # keep_value > 2.0 (Photo face + foil) -> NOW eligible for dig!
        _card(4, "Queen", "Diamonds", enhancement="m_bonus"), # keep_value > 2.0 -> eligible!
        _card(5, "Jack", "Spades", seal="Red"),             # keep_value > 2.0 -> eligible!
        _card(6, "5", "Clubs", enhancement="m_gold"),       # non-debuffed Gold -> MUST BE PROTECTED!
        _card(7, "4", "Hearts", seal="Blue"),               # Blue Seal -> MUST BE PROTECTED!
    ]
    st_dig.remaining_deck = [_card(99, "8", "Spades", seal="Blue")] + list(st_dig.full_deck[:15])
    dec_dig = solve_hand(st_dig)
    assert dec_dig.action == "discard" and "Blue Seal" in dec_dig.reason, f"Expected pre-lethal Blue Seal dig, got {dec_dig}"
    assert set(dec_dig.card_indices) == {3, 4, 5}, f"Must dig Foil/Bonus/Red cards (3,4,5) and protect Gold(6) & Blue(7), got {dec_dig.card_indices}"

    # 2. Safety Guard A: Steel card needed for lethal -> first try with Steel fails, retries non_lh without Steel!
    #    Pair Lv4 (55+22=77 chips, 5 mult): without Steel = 77*5 = 385; with 1 Steel = 77*(5*1.5=7.5) = 577.5
    st_stl = base_state(deck="b_yellow", ante=3, money=12, stake=3)
    st_stl.hands_left = 1
    st_stl.discards_left = 1
    st_stl.discards_used = 1
    st_stl.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=500, mult=1.0, boss=False)
    st_stl.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_stl.jokers = []
    st_stl.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs", enhancement="m_steel"),    # REQUIRED for lethal (577 >= 500 > 385)!
        _card(4, "Queen", "Diamonds", edition="polychrome"), # non-lethal-held, keep_value > 2.0
        _card(5, "7", "Spades", enhancement="m_glass"),      # non-lethal-held, keep_value > 2.0
    ]
    st_stl.remaining_deck = [_card(99, "8", "Spades", seal="Blue")] + list(st_stl.full_deck[:15])
    dec_stl = solve_hand(st_stl)
    assert dec_stl.action == "discard" and "Blue Seal" in dec_stl.reason, f"Expected Guard A non_lh retry dig, got {dec_stl}"
    assert set(dec_stl.card_indices) == {4, 5} and 3 not in dec_stl.card_indices, (
        f"Guard A must keep Steel(3) for lethal and discard only non-lethal-held (4,5), got {dec_stl.card_indices}"
    )

    # 3. Safety Guard B: j_trading with discards_used==0 and len(dig_idxs)==1 must NOT destroy a Polychrome card
    #    (even when reduced to len==1 via Steel fallback!)
    st_tc = base_state(deck="b_yellow", ante=3, money=12, stake=3)
    st_tc.hands_left = 1
    st_tc.discards_left = 1
    st_tc.discards_used = 0
    st_tc.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=500, mult=1.0, boss=False)
    st_tc.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_tc.jokers = [make_joker("j_trading", index=1)]
    st_tc.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs", enhancement="m_steel"),    # required for lethal -> Guard A drops it
        _card(4, "Queen", "Diamonds", edition="polychrome"), # only remaining card -> len==1 Polychrome!
    ]
    st_tc.remaining_deck = [_card(99, "8", "Spades", seal="Blue")] + list(st_tc.full_deck[:15])
    dec_tc = solve_hand(st_tc)
    assert dec_tc.action == "play", (
        f"Guard B must block 1-card Trading Card dig on Polychrome card (4) and play lethal instead, got {dec_tc}"
    )

    # Contrast: plain trash single card IS safely allowed with j_trading
    st_tc_ok = base_state(deck="b_yellow", ante=3, money=12, stake=3)
    st_tc_ok.hands_left = 1
    st_tc_ok.discards_left = 1
    st_tc_ok.discards_used = 0
    st_tc_ok.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=500, mult=1.0, boss=False)
    st_tc_ok.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=10, visible=True)
    st_tc_ok.jokers = [make_joker("j_trading", index=1)]
    st_tc_ok.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs", enhancement="m_steel"),
        _card(4, "2", "Diamonds"),  # plain trash
    ]
    st_tc_ok.remaining_deck = [_card(99, "8", "Spades", seal="Blue")] + list(st_tc_ok.full_deck[:15])
    dec_tc_ok = solve_hand(st_tc_ok)
    assert dec_tc_ok.action == "discard" and dec_tc_ok.card_indices == [4], (
        f"Plain trash single card must still be eligible with j_trading, got {dec_tc_ok}"
    )


def test_wave3a_d0_straight_cycle_water_and_j_order_pair_discard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-3A Item 5: dL=0 A5 The Water j_order Straight-cycle play + Shortcut/FourFingers/Bell + A5 j_order Pair discard."""
    from balatro_ai.solver.hand_candidates import _candidate_discards, _screen_candidate_plays

    # 1. A5 The Water (dL=0, H=4) + j_order + j_runner: open-ended 6-7-8-9 draw + Pair of 2s + Q + A
    for fast_flag in ("0", "1"):
        monkeypatch.setenv("BALATRO_AI_FAST_SIM", fast_flag)
        st_w = base_state(deck="b_yellow", ante=5, money=14, stake=3)
        st_w.hands_left = 4
        st_w.discards_left = 0
        st_w.blind = BlindInfo(key="bl_water", name="The Water", chips_needed=18000, mult=2.0, boss=True)
        st_w.hands["Straight"] = HandInfo(name="Straight", level=4, chips=120, mult=13, l_chips=30, l_mult=3, played=15, visible=True)
        st_w.jokers = [
            make_joker("j_order", index=1),
            make_joker("j_runner", index=2, ability={"extra": {"chips": 90, "chip_mod": 15}}),
            make_joker("j_abstract", index=3),
        ]
        st_w.hand = [
            _card(1, "6", "Spades"),
            _card(2, "7", "Hearts"),
            _card(3, "8", "Diamonds"),
            _card(4, "9", "Clubs"),
            _card(5, "2", "Spades"),
            _card(6, "2", "Hearts"),
            _card(7, "Queen", "Clubs"),
            _card(8, "Ace", "Diamonds"),
        ]
        st_w.remaining_deck = [
            c for c in st_w.full_deck
            if not any(c.rank == h.rank and c.suit == h.suit for h in st_w.hand)
        ]
        scr_w = _screen_candidate_plays(st_w, 18000.0, "Straight")
        assert any(p[0] == (4, 5, 6, 7) for p in scr_w), (
            f"FAST_SIM={fast_flag}: A5 The Water j_order must include 4-card off-card Straight-cycle (4,5,6,7), got {[p[0] for p in scr_w]}"
        )
        dec_w = solve_hand(st_w)
        assert dec_w.action == "play" and set(dec_w.card_indices).isdisjoint({1, 2, 3, 4}), (
            f"FAST_SIM={fast_flag}: A5 The Water j_order must cycle off-cards keeping 6-7-8-9 intact, got {dec_w}"
        )

    # 2. Shortcut gap-2 chain (4, 6, 8, 10) + Four Fingers req_w=3 (7, 8, 9 vs non-adjacent 7, 9, 11) + Cerulean Bell forced card
    st_sc = base_state(deck="b_yellow", ante=5, money=10, stake=3)
    st_sc.hands_left = 3
    st_sc.discards_left = 0
    st_sc.blind = BlindInfo(key="bl_water", name="The Water", chips_needed=15000, mult=2.0, boss=True)
    st_sc.jokers = [make_joker("j_shortcut", index=1), make_joker("j_order", index=2)]
    st_sc.hand = [
        _card(1, "4", "Spades"),
        _card(2, "6", "Hearts"),
        _card(3, "8", "Diamonds"),
        _card(4, "10", "Clubs"),
        _card(5, "Ace", "Spades"),
        _card(6, "Ace", "Hearts"),
        _card(7, "King", "Clubs"),
        _card(8, "King", "Diamonds"),
    ]
    st_sc.remaining_deck = [c for c in st_sc.full_deck if not any(c.rank == h.rank and c.suit == h.suit for h in st_sc.hand)]
    scr_sc = _screen_candidate_plays(st_sc, 15000.0, "Straight")
    assert any(p[0] == (4, 5, 6, 7) for p in scr_sc), f"Shortcut gap-2 chain (4,6,8,10) cycle play missing: {[p[0] for p in scr_sc]}"

    st_ff = base_state(deck="b_yellow", ante=5, money=10, stake=3)
    st_ff.hands_left = 3
    st_ff.discards_left = 0
    st_ff.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=15000, mult=2.0, boss=True)
    st_ff.jokers = [make_joker("j_four_fingers", index=1), make_joker("j_order", index=2)]
    st_ff.hand = [
        _card(1, "7", "Spades"),
        _card(2, "8", "Hearts"),
        _card(3, "9", "Diamonds"),
        _card(4, "2", "Clubs"),
        _card(5, "3", "Spades"),
        _card(6, "King", "Hearts"),
        _card(7, "Ace", "Clubs"),
        _card(8, "Ace", "Diamonds"),
    ]
    st_ff.hand[3].forced_selection = True  # Cerulean Bell forced card!
    st_ff.remaining_deck = [c for c in st_ff.full_deck if not any(c.rank == h.rank and c.suit == h.suit for h in st_ff.hand)]
    scr_ff = _screen_candidate_plays(st_ff, 15000.0, "Straight")
    assert any(p[0] == (3, 4, 5, 6, 7) for p in scr_ff), (
        f"Four Fingers req_w=3 + Cerulean Bell must include forced card (3) in 5-card off-card dump (3,4,5,6,7), got {[p[0] for p in scr_ff]}"
    )

    # 3. Item 5B: A5 j_order discard WITH a Pair in hand (unblocked in Ante >= 4 even when all_paired_idxs non-empty!)
    st_ord5 = base_state(deck="b_yellow", ante=5, money=14, stake=3)
    st_ord5.hands_left = 3
    st_ord5.discards_left = 2
    st_ord5.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=24000, mult=1.5, boss=False)
    st_ord5.jokers = [
        make_joker("j_order", index=1),
        make_joker("j_runner", index=2, ability={"extra": {"chips": 120, "chip_mod": 15}}),
        make_joker("j_abstract", index=3),
    ]
    st_ord5.hand = [
        _card(1, "6", "Spades"),
        _card(2, "7", "Hearts"),
        _card(3, "8", "Diamonds"),
        _card(4, "9", "Clubs"),
        _card(5, "2", "Spades"),
        _card(6, "2", "Hearts"),
        _card(7, "King", "Clubs"),
        _card(8, "Ace", "Diamonds"),
    ]
    st_ord5.remaining_deck = [
        c for c in st_ord5.full_deck
        if not any(c.rank == h.rank and c.suit == h.suit for h in st_ord5.hand)
    ]
    dc_ord5 = _candidate_discards(st_ord5, "Pair")
    assert (4, 5, 6, 7) in dc_ord5, (
        f"A5 j_order with Pair (2S,2H) must emit Straight-draw discard (4,5,6,7) keeping 6-7-8-9; got {dc_ord5}"
    )
    dec_ord5 = solve_hand(st_ord5)
    assert dec_ord5.action == "discard" and set(dec_ord5.card_indices) == {5, 6, 7, 8}, (
        f"A5 j_order with weak Pair vs 24k blind must discard (5,6,7,8) to draw Straight, got {dec_ord5}"
    )


def test_wave4a_ride_the_bus_hidden_face_risk_fish_and_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-4A Fix 3: Probabilistic hypergeometric Ride-the-Bus face-card risk on hidden scored cards (The Fish / The Mark / Pareidolia / Abandoned)."""
    import copy

    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_candidates import _rtb_hidden_face_prob

    def _hid(idx: int) -> PlayingCard:
        return PlayingCard(index=idx, sort_id=idx, hidden=True, rank=None, rank_id=0, suit=None, base_chips=0)

    # 1. G8BLD_0010 repro: A5 The Fish, j_ride_the_bus (+45m) + j_splash, dL=2, hand=[4D, ??, ??, ??, ??, ??, ??, ??]
    for h_left in (2, 3):
        st_fish = base_state(deck="b_yellow", ante=5, money=25, stake=8)
        st_fish.hands_left = h_left
        st_fish.discards_left = 2
        st_fish.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=35000, mult=2.0, boss=True)
        st_fish.hands["High Card"] = HandInfo(name="High Card", level=3, chips=25, mult=3, l_chips=10, l_mult=1, played=10, visible=True)
        st_fish.hands["Pair"] = HandInfo(name="Pair", level=5, chips=70, mult=6, l_chips=15, l_mult=1, played=25, visible=True)
        st_fish.jokers = [
            make_joker("j_ride_the_bus", index=1, ability={"mult": 45.0, "extra": 1.0}),
            make_joker("j_splash", index=2),
            make_joker("j_square", index=3, ability={"extra": {"chips": 120, "chip_mod": 4}}),
            make_joker("j_cavendish", index=4, ability={"extra": {"Xmult": 3}}),
        ]
        st_fish.hand = [_card(1, "4", "Diamonds")] + [_hid(i) for i in range(2, 9)]
        # Full deck = 52 standard; remaining_deck has 36 cards including 9 face cards -> 15 unseen cards contain 3 face cards
        st_fish.remaining_deck = [
            c for c in st_fish.full_deck
            if not (c.rank == "4" and c.suit == "Diamonds")
        ][:36]

        res_4d = score_hand(st_fish, [st_fish.hand[0]], st_fish.hand[1:], st_fish.jokers)
        res_4d_hid4 = score_hand(st_fish, st_fish.hand[:5], st_fish.hand[5:], st_fish.jokers)
        assert _rtb_hidden_face_prob(st_fish, [st_fish.hand[0]], res_4d) == 0.0
        p_hid4 = _rtb_hidden_face_prob(st_fish, st_fish.hand[:5], res_4d_hid4)
        assert p_hid4 > 0.50, f"Playing 4 hidden cards with j_splash on The Fish must carry >50% RTB reset risk, got {p_hid4:.3f}"

        dec_fish = solve_hand(st_fish)
        if dec_fish.action == "play":
            assert all(not st_fish.hand[idx - 1].hidden for idx in dec_fish.card_indices), (
                f"hL={h_left} A5 The Fish with RTB(+45m)+Splash+dL=2 must NEVER play hidden cards! Got {dec_fish}"
            )

    # 2. Lethal fast-path guard: when BOTH [4D] and [4D, ??, ??, ??, ??] clear remaining chips,
    #    [4D] MUST beat [4D, ??, ??, ??, ??] even with j_hiker rewarding extra scoring cards!
    st_leth = base_state(deck="b_yellow", ante=5, money=25, stake=8)
    st_leth.hands_left = 2
    st_leth.discards_left = 2
    st_leth.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=10000, mult=2.0, boss=True)
    st_leth.jokers = [
        make_joker("j_ride_the_bus", index=1, ability={"mult": 45.0, "extra": 1.0}),
        make_joker("j_splash", index=2),
        make_joker("j_hiker", index=3),
        make_joker("j_stuntman", index=4, ability={"extra": {"chip_mod": 250}}),
    ]
    st_leth.hand = [_card(1, "4", "Diamonds")] + [_hid(i) for i in range(2, 9)]
    st_leth.remaining_deck = [c for c in st_leth.full_deck if not (c.rank == "4" and c.suit == "Diamonds")][:36]
    dec_leth = solve_hand(st_leth)
    assert dec_leth.action == "play" and dec_leth.card_indices == [1], (
        f"Safe lethal [4D] must beat risky [4D ?? ?? ?? ??] on The Fish with RTB(+45m)+Splash+Hiker! Got {dec_leth}"
    )

    # 3. All-hidden hand on The Fish with dL=2 & RTB(+45m): must NOT take fake-lethal hidden play; must discard!
    st_allh = copy.copy(st_leth)
    st_allh.hand = [_hid(i) for i in range(1, 9)]
    st_allh.remaining_deck = list(st_leth.full_deck[:36])
    dec_allh = solve_hand(st_allh)
    assert dec_allh.action == "discard", (
        f"All-hidden hand on The Fish with dL=2 and RTB(+45m) must discard to reveal safe face-up cards! Got {dec_allh}"
    )

    # 4. Exact edge cases: The Mark (100% face), Pareidolia (100% face), Abandoned Deck (0% face, no false positive)
    st_mk = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_mk.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=35000, mult=2.0, boss=True)
    st_mk.jokers = [make_joker("j_ride_the_bus", index=1, ability={"mult": 30.0}), make_joker("j_splash", index=2)]
    st_mk.hand = [_card(1, "4", "Diamonds"), _card(2, "4", "Hearts"), _hid(3)]
    res_mk = score_hand(st_mk, st_mk.hand[:3], [], st_mk.jokers)
    assert _rtb_hidden_face_prob(st_mk, st_mk.hand[:3], res_mk) == 1.0

    st_par = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_par.blind = BlindInfo(key="bl_wheel", name="The Wheel", chips_needed=35000, mult=2.0, boss=True)
    st_par.jokers = [
        make_joker("j_ride_the_bus", index=1, ability={"mult": 30.0}),
        make_joker("j_splash", index=2),
        make_joker("j_pareidolia", index=3),
    ]
    st_par.hand = [_card(1, "4", "Diamonds"), _hid(2)]
    res_par = score_hand(st_par, st_par.hand[:2], [], st_par.jokers)
    assert _rtb_hidden_face_prob(st_par, st_par.hand[:2], res_par) == 1.0

    st_ab = base_state(deck="b_abandoned", ante=5, money=20, stake=8)
    st_ab.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=35000, mult=2.0, boss=True)
    st_ab.jokers = [make_joker("j_ride_the_bus", index=1, ability={"mult": 30.0}), make_joker("j_splash", index=2)]
    st_ab.full_deck = [c for c in st_ab.full_deck if c.rank_id not in (11, 12, 13)]
    st_ab.hand = [_card(1, "4", "Diamonds"), _hid(2), _hid(3)]
    st_ab.remaining_deck = list(st_ab.full_deck[:25])
    res_ab = score_hand(st_ab, st_ab.hand[:3], [], st_ab.jokers)
    assert _rtb_hidden_face_prob(st_ab, st_ab.hand[:3], res_ab) == 0.0


def test_wave5a_p1_obelisk_bellman_continuation_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5A P1: Continuous Bellman continuation protects Obelisk (G8BLD_0025 A6 The Fish 3.80x), frees A8 Boss, keeps H=1 survival, and generalizes peak hands."""
    import copy
    import math

    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_candidates import _candidate_discards
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _rollout_remaining_blind

    def _make_g8bld_0025_state(*, ante: int = 6, boss: bool = True, hands_left: int = 4, discards_left: int = 2) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=16, stake=8)
        st.hands_left = hands_left
        st.discards_left = discards_left
        st.chips = 0
        st.blind = BlindInfo(
            key="bl_final_vessel" if (ante == 8 and boss) else ("bl_fish" if boss else "bl_big"),
            name="Violet Vessel" if (ante == 8 and boss) else ("The Fish" if boss else "Big Blind"),
            chips_needed=90000,
            mult=2.0,
            boss=boss,
        )
        st.hands["Pair"] = HandInfo(name="Pair", level=12, chips=175, mult=13, l_chips=15, l_mult=1, played=22, visible=True)
        st.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=8, visible=True)
        st.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=5, visible=True)
        st.hands["Three of a Kind"] = HandInfo(name="Three of a Kind", level=3, chips=70, mult=7, l_chips=20, l_mult=2, played=3, visible=True)
        st.jokers = [
            make_joker("j_stuntman", index=1, ability={"extra": {"chip_mod": 250}}),
            make_joker("j_green_joker", index=2, ability={"mult": 20.0}),
            make_joker("j_obelisk", index=3, ability={"x_mult": 3.8, "extra": 0.2}),
            make_joker("j_duo", index=4, ability={"Xmult": 2.0, "type": "Pair"}),
            make_joker("j_cavendish", index=5, ability={"extra": {"Xmult": 3.0}}),
        ]
        st.hand = [
            _card(1, "Ace", "Spades"),
            _card(2, "Ace", "Hearts"),
            _card(3, "10", "Clubs"),
            _card(4, "9", "Diamonds"),
            _card(5, "8", "Spades"),
            _card(6, "6", "Hearts"),
            _card(7, "4", "Clubs"),
            _card(8, "2", "Diamonds"),
        ]
        st.remaining_deck = [
            c for c in st.full_deck
            if not any(c.rank == hc.rank and c.suit == hc.suit for hc in st.hand)
        ]
        return st

    # Sanity-check scenario calibration: Pair is a 1-hand resetting lethal (>=90k), High Card is a 2-hand non-resetting clear (<90k)
    st_fish = _make_g8bld_0025_state(ante=6, boss=True, hands_left=4, discards_left=2)
    res_pair = score_hand(st_fish, st_fish.hand[:2], st_fish.hand[2:], st_fish.jokers)
    res_hc = score_hand(st_fish, [st_fish.hand[0]], st_fish.hand[1:], st_fish.jokers)
    assert res_pair.resets_obelisk is True and res_pair.min_score >= 90000, f"Expected resetting lethal Pair, got {res_pair}"
    assert res_hc.resets_obelisk is False and 50000 <= res_hc.min_score < 90000, f"Expected 2-hand non-resetting High Card, got {res_hc}"

    # 1. G8BLD_0025 Hand 1 (A6 The Fish, Obelisk 3.80x): MUST protect Obelisk instead of snap-taking 1-hand resetting lethal Pair!
    decs_fish = []
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec = solve_hand(st_fish)
        decs_fish.append((dec.action, dec.card_indices, dec.hand_name))
        assert not (dec.action == "play" and dec.hand_name == "Pair"), (
            f"FC={fc_val} A6 The Fish Hand 1 with 3.80x Obelisk must NOT reset Obelisk on 1-hand lethal Pair! Got {dec}"
        )
    assert decs_fish[0] == decs_fish[1], f"G8BLD_0025 FC=1 vs FC=0 mismatch: {decs_fish}"

    # Verify exact Bellman continuation factor on resetting lethal trajectory: cont_mult = 1 / (1 + 0.35 * ln(3.8) * (2/3))
    expected_cont = 1.0 / (1.0 + 0.35 * math.log(3.8) * (2.0 / 3.0))
    shufs_ob = _build_crn_shuffles(st_fish, 8)
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        _, cp_rst, _, _, _ = _rollout_remaining_blind(
            st_fish, "play", ((0, 1), st_fish.hand[:2], None, res_pair), None, shufs_ob, "High Card", st_fish.jokers
        )
        assert cp_rst == pytest.approx(expected_cont, abs=1e-9), f"FC={fc_val} expected cont_mult={expected_cont:.6f}, got {cp_rst:.6f}"

    # 2. Ante 8 Boss: Obelisk reset is FREE (ob_horizon == 0.0) -> immediately takes 1-hand resetting lethal Pair!
    st_a8 = _make_g8bld_0025_state(ante=8, boss=True, hands_left=4, discards_left=2)
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_a8 = solve_hand(st_a8)
        assert dec_a8.action == "play" and dec_a8.hand_name == "Pair", (
            f"FC={fc_val} Ante 8 Boss must freely take 1-hand resetting lethal Pair! Got {dec_a8}"
        )

    # 3. H=1 survival fallback: MUST take resetting lethal Pair (0.76 > 0.0) over dying (both dL=0 and bricked dL=1),
    #    while dL=1 with guaranteed non-resetting Two Pair outs smartly discards to preserve Obelisk (1.0 > 0.76)!
    st_h1_d0 = _make_g8bld_0025_state(ante=6, boss=True, hands_left=1, discards_left=0)
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_h1_0 = solve_hand(st_h1_d0)
        assert dec_h1_0.action == "play" and dec_h1_0.hand_name == "Pair", (
            f"FC={fc_val} H=1 dL=0 survival fallback must take resetting lethal Pair (0.76 > 0.0) over dying! Got {dec_h1_0}"
        )

    st_h1_d1_dead = _make_g8bld_0025_state(ante=6, boss=True, hands_left=1, discards_left=1)
    # Bricked remaining deck: 1 singleton King (no Two Pair/Trips/Straight/Flush possible -> non-resetting can't clear)
    st_h1_d1_dead.remaining_deck = [_card(20, "King", "Spades")]
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_h1_dead = solve_hand(st_h1_d1_dead)
        assert dec_h1_dead.action == "play" and dec_h1_dead.hand_name == "Pair", (
            f"FC={fc_val} H=1 dL=1 bricked deck must take resetting lethal Pair (0.76 > 0.0) over dying! Got {dec_h1_dead}"
        )

    st_h1_d1_live = _make_g8bld_0025_state(ante=6, boss=True, hands_left=1, discards_left=1)
    st_h1_d1_live.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("3", "Spades"), ("5", "Hearts"), ("7", "Clubs"), ("2", "Spades"), ("3", "Hearts"), ("5", "Clubs"),
    ])]
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_h1_live = solve_hand(st_h1_d1_live)
        assert dec_h1_live.action == "discard", (
            f"FC={fc_val} H=1 dL=1 with guaranteed non-resetting Two Pair outs must discard to preserve Obelisk! Got {dec_h1_live}"
        )

    # 4. Generalized obelisk_peak_hands: when Flush is the Obelisk peak hand, _candidate_discards must NOT force off-suit Flush-only draws
    st_fl_ob = copy.copy(st_fish)
    st_fl_ob.hands = dict(st_fish.hands)
    st_fl_ob.hands["Flush"] = HandInfo(name="Flush", level=6, chips=110, mult=14, l_chips=15, l_mult=2, played=25, visible=True)
    st_fl_ob.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=6, visible=True)
    st_fl_ob.hand = [
        _card(1, "Ace", "Hearts"),
        _card(2, "King", "Hearts"),
        _card(3, "10", "Hearts"),
        _card(4, "7", "Hearts"),
        _card(5, "Ace", "Spades"),
        _card(6, "King", "Clubs"),
        _card(7, "4", "Diamonds"),
        _card(8, "2", "Clubs"),
    ]
    dc_fl_ob = _candidate_discards(st_fl_ob, primary_hand="Flush")
    # Off-suit indices are (4, 5, 6, 7) [0-based]; must NOT force pure Flush-chasing discard (4, 5, 6, 7) when Flush is peak!
    assert (4, 5, 6, 7) not in dc_fl_ob, f"Flush peak hand must not force resetting Flush draw discard (4,5,6,7); got {dc_fl_ob}"


def test_wave5a_p2_held_steel_retention_and_the_mark_fog_of_war(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-5A P2: Held-Steel multi-hand retention discount + The Mark fog-of-war discard parity (G8BLD_0003) with FC=1 == FC=0."""
    from balatro_ai.solver.hand_candidates import _candidate_discards, _fast_best_play_on_sim_hand, _keep_value

    def _hid(idx: int) -> PlayingCard:
        return PlayingCard(index=idx, sort_id=idx, hidden=True, rank=None, rank_id=0, suit=None, base_chips=0)

    def _make_g8bld_0003_state(*, hands_left: int = 3, discards_left: int = 1, is_mark: bool = True, chips_needed: int = 70000) -> GameState:
        st = base_state(deck="b_yellow", ante=6, money=12, stake=8)
        st.hands_left = hands_left
        st.discards_left = discards_left
        st.chips = 0
        st.blind = BlindInfo(
            key="bl_mark" if is_mark else "bl_small",
            name="The Mark" if is_mark else "Small Blind",
            chips_needed=chips_needed,
            mult=2.0 if is_mark else 1.0,
            boss=is_mark,
        )
        st.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=24, visible=True)
        st.hands["High Card"] = HandInfo(name="High Card", level=2, chips=15, mult=2, l_chips=10, l_mult=1, played=4, visible=True)
        st.jokers = [
            make_joker("j_blue_joker", index=1, ability={"extra": 2}),
            make_joker("j_green_joker", index=2, ability={"mult": 24.0}),
            make_joker("j_abstract", index=3),
            make_joker("j_duo", index=4, ability={"Xmult": 2.0, "type": "Pair"}),
        ]
        st.hand = [
            _card(1, "Ace", "Spades", enhancement="m_steel"),
            _card(2, "Ace", "Hearts", enhancement="m_steel"),
            _card(3, "9", "Clubs"),
            _card(4, "7", "Diamonds"),
            _card(5, "5", "Spades"),
            _card(6, "2", "Hearts"),
            _hid(7) if is_mark else _card(7, "10", "Diamonds"),
            _hid(8) if is_mark else _card(8, "4", "Clubs"),
        ]
        # Remaining deck rich in 9/7/5/10 non-face cards so discarding [??, ??, junk] hits a clean Pair backed by 2.25x held Steel!
        st.remaining_deck = [
            _card(20 + i, r, s)
            for i, (r, s) in enumerate([
                ("9", "Hearts"), ("9", "Spades"), ("9", "Diamonds"),
                ("7", "Spades"), ("7", "Hearts"), ("7", "Clubs"),
                ("5", "Hearts"), ("5", "Diamonds"), ("5", "Clubs"),
                ("10", "Spades"), ("10", "Hearts"), ("10", "Clubs"),
                ("8", "Spades"), ("8", "Hearts"), ("8", "Diamonds"), ("8", "Clubs"),
                ("6", "Spades"), ("6", "Hearts"), ("6", "Diamonds"), ("6", "Clubs"),
                ("3", "Spades"), ("3", "Hearts"), ("3", "Diamonds"), ("3", "Clubs"),
            ])
        ]
        st.full_deck = list(st.hand[:6]) + [
            _card(90, "Jack", "Spades"), _card(91, "Queen", "Hearts"),
            _card(92, "King", "Clubs"), _card(93, "Jack", "Diamonds"),
        ] + list(st.remaining_deck)
        return st

    st_mk = _make_g8bld_0003_state(hands_left=3, discards_left=1, is_mark=True, chips_needed=70000)

    # 1. On The Mark without face synergy, hidden face-down card keep_value is 0.1
    #    (strictly < 0.5 so ?? still sorts first in discard/cycle ordering, while strictly > 0.0 so lethal _tie_cycle never stuffs ??)
    assert _keep_value(st_mk.hand[6], st_mk) == pytest.approx(0.1)

    # 2. _candidate_discards emits hidden + visible-junk discard while protecting both Steel Aces (indices 0, 1)
    d_cands = _candidate_discards(st_mk, primary_hand="Pair")
    assert any({6, 7}.issubset(set(dc)) and len(dc) == 5 and 0 not in dc and 1 not in dc for dc in d_cands), (
        f"The Mark must emit 5-card hidden+junk discard preserving Steel Aces (0,1); got {d_cands}"
    )

    # 3. G8BLD_0003 solve_hand: MUST discard to preserve Steel Aces (not burn Steel Pair or play hidden trash!), FC=1 == FC=0
    decs_mk = []
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec = solve_hand(st_mk)
        decs_mk.append((dec.action, dec.card_indices, dec.hand_name))
        assert dec.action == "discard", f"FC={fc_val} G8BLD_0003 with dL=1 and 2 Steel Aces + [?? ??] must discard! Got {dec}"
        assert 1 not in dec.card_indices and 2 not in dec.card_indices, (
            f"FC={fc_val} G8BLD_0003 discard must preserve both Steel Aces (1,2)! Got {dec}"
        )
    assert decs_mk[0] == decs_mk[1], f"G8BLD_0003 FC=1 vs FC=0 mismatch: {decs_mk}"

    # 4. Held-Steel multi-hand retention discount at dL=0, hL=3 preserves Steel Aces in follow-up play selection
    #    (with j_mime: steel_x=2.25, softened 0.18 divisor=2.4625 -> non-Steel High Card Lv6 holding 2xSteel beats discounted Steel Pair),
    #    while near-lethal (>= 0.65 * remaining_needed at hL>=2), hL=1, or lethal allows freely playing Steel Pair (divisor == 1.0)
    st_d0 = _make_g8bld_0003_state(hands_left=3, discards_left=0, is_mark=False, chips_needed=70000)
    st_d0.hands["High Card"] = HandInfo(name="High Card", level=6, chips=55, mult=6, l_chips=10, l_mult=1, played=8, visible=True)
    st_d0.jokers.append(make_joker("j_mime", index=5))
    p_hold, _, _ = _fast_best_play_on_sim_hand(st_d0, st_d0.hand, st_d0.jokers, 70000.0, "Pair")
    assert not any(c.is_steel for c in p_hold), (
        f"Non-lethal dL=0 hL=3 follow-up must preserve Steel Aces instead of burning Steel Pair! Played {[c.index for c in p_hold]}"
    )

    # 4b. Near-lethal exemption (>= 0.65 * remaining_needed at hL=2) never sabotages a 2-hand clear (G8VAL_0086/0055)
    st_d0_nl = _make_g8bld_0003_state(hands_left=2, discards_left=0, is_mark=False, chips_needed=25000)
    st_d0_nl.hands["High Card"] = HandInfo(name="High Card", level=6, chips=55, mult=6, l_chips=10, l_mult=1, played=8, visible=True)
    st_d0_nl.jokers.append(make_joker("j_mime", index=5))
    p_nl, _, _ = _fast_best_play_on_sim_hand(st_d0_nl, st_d0_nl.hand, st_d0_nl.jokers, 25000.0, "Pair")
    assert any(c.is_steel for c in p_nl), (
        f"Near-lethal (>=0.65 remaining) at hL=2 must exempt Steel retention discount! Played {[c.index for c in p_nl]}"
    )

    # 4c. Clean pair 3-kicker cycle padding (cand_5) when groups[0] has Steel/HV at dL=0 preserves 5-card draw (G8VAL_0086/0055)
    st_d0_cln = _make_g8bld_0003_state(hands_left=3, discards_left=0, is_mark=False, chips_needed=70000)
    st_d0_cln.hand = [
        _card(1, "Ace", "Spades", enhancement="m_steel"),
        _card(2, "Ace", "Hearts", enhancement="m_steel"),
        _card(3, "9", "Clubs"),
        _card(4, "9", "Diamonds"),
        _card(5, "7", "Spades"),
        _card(6, "5", "Hearts"),
        _card(7, "2", "Clubs"),
        _card(8, "10", "Diamonds"),
    ]
    p_cln, _, res_cln = _fast_best_play_on_sim_hand(st_d0_cln, st_d0_cln.hand, st_d0_cln.jokers, 70000.0, "Pair")
    assert res_cln.hand_name == "Pair" and not any(c.is_steel for c in p_cln) and len(p_cln) == 5, (
        f"dL=0 Steel Pair + Clean Pair + kickers must emit 5-card clean Pair cycle play preserving Steel Aces! Got {[c.index for c in p_cln]} ({res_cln.hand_name})"
    )

    st_d0_h1 = _make_g8bld_0003_state(hands_left=1, discards_left=0, is_mark=False, chips_needed=70000)
    st_d0_h1.hands["High Card"] = HandInfo(name="High Card", level=6, chips=55, mult=6, l_chips=10, l_mult=1, played=8, visible=True)
    st_d0_h1.jokers.append(make_joker("j_mime", index=5))
    p_h1, _, _ = _fast_best_play_on_sim_hand(st_d0_h1, st_d0_h1.hand, st_d0_h1.jokers, 70000.0, "Pair")
    assert any(c.is_steel for c in p_h1), (
        f"On final hand (hL=1), Steel retention divisor must be 1.0 so Steel Pair is played freely! Played {[c.index for c in p_h1]}"
    )

    st_d0_leth = _make_g8bld_0003_state(hands_left=3, discards_left=0, is_mark=False, chips_needed=15000)
    st_d0_leth.hands["High Card"] = HandInfo(name="High Card", level=6, chips=55, mult=6, l_chips=10, l_mult=1, played=8, visible=True)
    st_d0_leth.jokers.append(make_joker("j_mime", index=5))
    p_leth, _, _ = _fast_best_play_on_sim_hand(st_d0_leth, st_d0_leth.hand, st_d0_leth.jokers, 15000.0, "Pair")
    assert any(c.is_steel for c in p_leth), (
        f"On lethal play, Steel retention divisor must be 1.0 so Steel Pair wins immediately! Played {[c.index for c in p_leth]}"
    )

    # 5. G8VAL_0012 (Bug 2): On The Mark without face synergy, guaranteed lethal visible Pair MUST NOT stuff ?? cards!
    st_leth_mk = _make_g8bld_0003_state(hands_left=3, discards_left=1, is_mark=True, chips_needed=8000)
    st_leth_mk.hand = [
        _card(1, "Ace", "Spades"),
        _card(2, "Ace", "Hearts"),
        _card(3, "9", "Clubs"),
        _card(4, "7", "Diamonds"),
        _card(5, "5", "Spades"),
        _card(6, "2", "Hearts"),
        _hid(7),
        _hid(8),
    ]
    for fc_val in ("1", "0"):
        monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", fc_val)
        dec_lm = solve_hand(st_leth_mk)
        assert dec_lm.action == "play" and set(dec_lm.card_indices) == {1, 2}, (
            f"FC={fc_val} G8VAL_0012 lethal The Mark Pair must play ONLY visible [1, 2] without stuffing ?? (7, 8)! Got {dec_lm}"
        )

    # 6. G8VAL_0032 (Bug 3): On The Mark with live face synergy (j_hanging_chad + j_scary_face),
    #    playing 1-3 hidden face cards with dL>0 and add0 < step0_pace*0.70 must NOT incur trash_pen_p=0.28!
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind

    def _make_g8val_0032_state(*, with_face_syn: bool) -> GameState:
        st_s = base_state(deck="b_yellow", ante=5, money=10, stake=8)
        st_s.hands_left = 4
        st_s.discards_left = 2
        st_s.chips = 0
        st_s.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=50000, mult=2.0, boss=True)
        st_s.hands["High Card"] = HandInfo(name="High Card", level=3, chips=25, mult=3, l_chips=10, l_mult=1, played=12, visible=True)
        st_s.hands["Pair"] = HandInfo(name="Pair", level=10, chips=145, mult=11, l_chips=15, l_mult=1, played=25, visible=True)
        st_s.jokers = [
            make_joker("j_hanging_chad", index=1, ability={"extra": 2}),
            make_joker("j_scary_face", index=2, ability={"extra": 30})
            if with_face_syn
            else make_joker("j_blue_joker", index=2, ability={"extra": 2}),
            make_joker("j_green_joker", index=3, ability={"mult": 25.0}),
            make_joker("j_duo", index=4, ability={"Xmult": 2.0, "type": "Pair"}),
            make_joker("j_cavendish", index=5, ability={"extra": {"Xmult": 3.0}}),
        ]
        st_s.hand = [
            _hid(1),
            _card(2, "9", "Clubs"),
            _card(3, "9", "Diamonds"),
            _card(4, "7", "Spades"),
            _card(5, "7", "Hearts"),
            _card(6, "5", "Clubs"),
            _card(7, "2", "Diamonds"),
            _card(8, "8", "Spades"),
        ]
        st_s.remaining_deck = [
            _card(20 + i, r, s)
            for i, (r, s) in enumerate([
                ("10", "Hearts"), ("10", "Spades"), ("9", "Hearts"), ("9", "Spades"),
                ("8", "Hearts"), ("8", "Clubs"), ("7", "Diamonds"), ("7", "Clubs"),
                ("6", "Spades"), ("6", "Hearts"), ("5", "Hearts"), ("5", "Diamonds"),
                ("4", "Spades"), ("4", "Diamonds"), ("3", "Hearts"), ("3", "Spades"),
            ])
        ]
        st_s.full_deck = list(st_s.hand[1:]) + [
            _card(90, "King", "Spades"), _card(91, "Queen", "Hearts"), _card(92, "Jack", "Clubs"),
        ] + list(st_s.remaining_deck)
        return st_s

    st_syn = _make_g8val_0032_state(with_face_syn=True)
    res_syn0 = score_hand(st_syn, [st_syn.hand[0]], st_syn.hand[1:], st_syn.jokers)
    st_syn.blind.chips_needed = int(res_syn0.expected_score * 6.0)
    assert res_syn0.expected_score < (st_syn.blind.chips_needed / 4.0) * 0.70

    st_nosyn = _make_g8val_0032_state(with_face_syn=False)
    res_nosyn0 = score_hand(st_nosyn, [st_nosyn.hand[0]], st_nosyn.hand[1:], st_nosyn.jokers)
    st_nosyn.blind.chips_needed = int(res_nosyn0.expected_score * 6.0)
    assert res_nosyn0.expected_score < (st_nosyn.blind.chips_needed / 4.0) * 0.70

    shufs_syn = _build_crn_shuffles(st_syn, 8)
    pack_syn = _pack_crn_shuffles(shufs_syn)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_syn_c = _rollout_remaining_blind(st_syn, "play", ((0,), [st_syn.hand[0]], None, res_syn0), None, shufs_syn, "Pair", st_syn.jokers, packed_shuffles=pack_syn)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_syn_p = _rollout_remaining_blind(st_syn, "play", ((0,), [st_syn.hand[0]], None, res_syn0), None, shufs_syn, "Pair", st_syn.jokers, packed_shuffles=None)
    for k_i in range(5):
        assert r_syn_c[k_i] == pytest.approx(r_syn_p[k_i], abs=1e-9), f"G8VAL_0032 FC=1 ({r_syn_c[k_i]}) != FC=0 ({r_syn_p[k_i]})"

    shufs_ns = _build_crn_shuffles(st_nosyn, 8)
    pack_ns = _pack_crn_shuffles(shufs_ns)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_ns_c = _rollout_remaining_blind(st_nosyn, "play", ((0,), [st_nosyn.hand[0]], None, res_nosyn0), None, shufs_ns, "Pair", st_nosyn.jokers, packed_shuffles=pack_ns)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_ns_p = _rollout_remaining_blind(st_nosyn, "play", ((0,), [st_nosyn.hand[0]], None, res_nosyn0), None, shufs_ns, "Pair", st_nosyn.jokers, packed_shuffles=None)
    for k_i in range(5):
        assert r_ns_c[k_i] == pytest.approx(r_ns_p[k_i], abs=1e-9), f"G8VAL_0032 nosyn FC=1 ({r_ns_c[k_i]}) != FC=0 ({r_ns_p[k_i]})"
    # Wave 17 Batch B: CRN rollout already evaluates bl_mark with exact rank-sort inference (hid_map),
    # so both twins clear 100% without the legacy 0.28 trash_pen_p over-penalty.
    assert r_syn_c[1] == pytest.approx(1.0, abs=1e-9) and r_ns_c[1] == pytest.approx(1.0, abs=1e-9), (
        f"Both G8VAL_0032 twins must clear 100%; got syn={r_syn_c[1]}, nosyn={r_ns_c[1]}"
    )
    assert r_syn_c[0] >= 0.95 and r_ns_c[0] >= 0.95, (
        f"G8VAL_0032 bl_mark twins must not incur legacy 0.28 trash_pen_p over-penalty! "
        f"Got syn_util={r_syn_c[0]:.4f}, nosyn_util={r_ns_c[0]:.4f}"
    )


def test_w1b_baseball_debuffed_uncommon_ordering_crimson_heart(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix #5 (6fe5a6b6): j_baseball triggers x1.5 on debuffed Uncommon jokers in 1.0.1o, so ordering MUST place debuffed Uncommons after +mult jokers."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.joker_order import _est_joker_xmult, _is_xmult_joker, fast_scoring_joker_order, optimize_play_and_joker_order

    st = base_state(deck="b_yellow", ante=8, money=15, stake=8)
    st.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, mult=2.0, boss=True)
    st.hand_size = 8
    st.hands_left = 3
    st.discards_left = 1
    j_hiker_deb = JokerCard(index=1, key="j_hiker", name="Hiker", rarity=2, sell_cost=3, ability={}, debuff=True)
    j_green = JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 60.0})
    j_baseball = JokerCard(index=3, key="j_baseball", name="Baseball Card", rarity=3, sell_cost=4, ability={"extra": 1.5})
    j_mime_deb = JokerCard(index=4, key="j_mime", name="Mime", rarity=2, sell_cost=3, ability={}, debuff=True)
    st.jokers = [j_hiker_deb, j_green, j_baseball, j_mime_deb]

    assert _is_xmult_joker(j_hiker_deb, has_baseball=True, copyable_only=False) is True
    assert _is_xmult_joker(j_hiker_deb, has_baseball=True, copyable_only=True) is False
    assert _est_joker_xmult(j_hiker_deb, st, has_baseball=True, copyable_only=False) == pytest.approx(1.5)

    ordered = fast_scoring_joker_order(st)
    keys_ord = [j.key for j in ordered]
    assert keys_ord.index("j_green_joker") < keys_ord.index("j_hiker"), f"Debuffed Uncommon must follow +mult joker: {keys_ord}"
    assert keys_ord.index("j_green_joker") < keys_ord.index("j_mime"), f"Debuffed Uncommon must follow +mult joker: {keys_ord}"

    played = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    held = [_card(3, "9", "Clubs"), _card(4, "7", "Diamonds"), _card(5, "5", "Spades"), _card(6, "2", "Hearts")]
    st.hand = played + held
    st.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("King", "Spades"), ("Queen", "Hearts"), ("Jack", "Clubs"), ("10", "Diamonds"),
        ("8", "Spades"), ("6", "Hearts"), ("4", "Clubs"), ("3", "Diamonds"),
    ])]
    st.full_deck = list(st.hand) + list(st.remaining_deck)

    buggy_order = [j_hiker_deb, j_mime_deb, j_green, j_baseball]
    buggy_res = score_hand(st, played, held, buggy_order)
    fixed_res = score_hand(st, played, held, ordered)
    _, opt_ord, opt_res = optimize_play_and_joker_order(st, played, held)
    assert fixed_res.expected_score > buggy_res.expected_score * 1.9, (
        f"Expected >1.9x score gain over buggy Crimson Heart Baseball order: fixed={fixed_res.expected_score}, buggy={buggy_res.expected_score}"
    )
    assert opt_res.expected_score == pytest.approx(fixed_res.expected_score)
    assert opt_ord is not None and opt_ord.index(2) < opt_ord.index(1) and opt_ord.index(2) < opt_ord.index(4)

    # Bit-exact FC=1 == FC=0 rollout parity on Crimson Heart with j_baseball + debuffed Uncommon + Blueprint
    st.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, sell_cost=5, ability={}),
        j_hiker_deb,
        j_green,
        j_baseball,
    ]
    shufs = _build_crn_shuffles(st, 8)
    pack = _pack_crn_shuffles(shufs)
    opt_j = fast_scoring_joker_order(st)
    r0 = score_hand(st, [st.hand[0]], st.hand[1:], opt_j)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    rc = _rollout_remaining_blind(st, "play", ((0,), [st.hand[0]], None, r0), None, shufs, "Pair", opt_j, packed_shuffles=pack)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    rp = _rollout_remaining_blind(st, "play", ((0,), [st.hand[0]], None, r0), None, shufs, "Pair", opt_j, packed_shuffles=None)
    for k_i in range(5):
        assert rc[k_i] == pytest.approx(rp[k_i], abs=1e-9)


def test_w1b_track1_consumable_slots_mime_perishable_phase1b_and_hold_subsets() -> None:
    """Track #1: exact c_slots_rem (no negative double-count), debuffed Blue Seal, perishable Mime/Blueprint, Phase-2 lethal Mime safety, Ramen/Delayed Grat, Flush/Straight off_safe."""
    import copy

    from balatro_ai.engine.cards import ConsumableCard, JokerCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_candidates import _candidate_discards, _consumable_slots_rem, _lethal_side_value
    from balatro_ai.solver.hand_rollout import _choose_followup_discard, _score_terminal_trajectory
    from balatro_ai.solver.hand_solver import _best_safe_mime_joker_order, solve_hand
    from balatro_ai.solver.joker_order import _count_joker_key_copies, utility_joker_order

    # 1. c_slots_rem == 0 (both 2/2 full AND 3/3 with 1 Perkeo negative consumable)
    st_full = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_full.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=200, mult=1.0, boss=False)
    st_full.consumable_slots = 3
    st_full.consumables = [
        ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury"),
        ConsumableCard(index=2, key="c_venus", set="Planet", name="Venus"),
        ConsumableCard(index=3, key="c_pluto", set="Planet", name="Pluto", edition="negative"),
    ]
    assert _consumable_slots_rem(st_full) == 0

    played_a = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    held_blue = [_card(3, "7", "Clubs", seal="Blue"), _card(4, "5", "Diamonds")]
    held_plain = [_card(3, "7", "Clubs"), _card(4, "5", "Diamonds")]
    st_full.jokers = [
        JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=2, key="j_mime", name="Mime", rarity=2, ability={}),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, ability={}),
    ]
    res_f = score_hand(st_full, played_a, held_blue, st_full.jokers)
    assert _lethal_side_value(st_full, played_a, held_blue, res_f, "Pair") == pytest.approx(
        _lethal_side_value(st_full, played_a, held_plain, res_f, "Pair")
    )
    _, _, u_full_b = _score_terminal_trajectory(
        st_full, 300.0, 0.0, 200.0, 200.0, 2, 1, 1.0, 0.0, 0.0, 0.0, held_blue, set(), False, 50.0, False,
        c_slots_rem=0, mime_reps=2, last_hand_name="Pair", primary_hand="Pair",
    )
    _, _, u_full_p = _score_terminal_trajectory(
        st_full, 300.0, 0.0, 200.0, 200.0, 2, 1, 1.0, 0.0, 0.0, 0.0, held_plain, set(), False, 50.0, False,
        c_slots_rem=0, mime_reps=2, last_hand_name="Pair", primary_hand="Pair",
    )
    assert u_full_b == pytest.approx(u_full_p)
    assert _best_safe_mime_joker_order(
        st_full, played_a, held_blue, [1, 2, 3], res_f, 200.0, "Pair", acorn_hidden=False, is_ante8_final=False
    ) is None

    # 2. Crystal Ball (consumable_slots=3, 0 held) vs normal (consumable_slots=2) with 1 Blue Seal + Mime + Blueprint
    st_cb = copy.deepcopy(st_full)
    st_cb.consumables = []
    st_cb.consumable_slots = 3
    st_cb.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, ability={}),
        JokerCard(index=2, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_mime", name="Mime", rarity=2, ability={}),
    ]
    res_cb = score_hand(st_cb, played_a, held_blue, st_cb.jokers)
    swap_cb3 = _best_safe_mime_joker_order(
        st_cb, played_a, held_blue, [1, 2, 3], res_cb, 100.0, "Pair", acorn_hidden=False, is_ante8_final=False
    )
    assert swap_cb3 is not None, "Crystal Ball (3 slots) MUST swap Blueprint onto Mime for 3 Blue Seal triggers!"
    st_cb.consumable_slots = 2
    swap_cb2 = _best_safe_mime_joker_order(
        st_cb, played_a, held_blue, [1, 2, 3], res_cb, 100.0, "Pair", acorn_hidden=False, is_ante8_final=False
    )
    assert swap_cb2 is None, "2 slots with 1 Blue Seal + Mime already fills 2/2 slots without swapping Blueprint!"

    # 3. 2 Purple Seals in hand with c_slots_rem == 1 -> Phase 1b discards ONLY 1 Purple Seal
    st_p2 = base_state(deck="b_yellow", ante=3, money=10, stake=8)
    st_p2.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=150, mult=1.0, boss=False)
    st_p2.hands_left = 4
    st_p2.discards_left = 2
    st_p2.consumable_slots = 2
    st_p2.consumables = [ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury")]
    st_p2.jokers = [JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 8, "type": "Pair"})]
    st_p2.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "3", "Clubs", seal="Purple"), _card(4, "4", "Diamonds", seal="Purple"),
        _card(5, "7", "Clubs"), _card(6, "8", "Diamonds"),
    ]
    st_p2.remaining_deck = [_card(20, "2", "Spades"), _card(21, "5", "Hearts")]
    st_p2.full_deck = list(st_p2.hand) + list(st_p2.remaining_deck)
    dec_p2 = solve_hand(st_p2)
    assert dec_p2.action == "discard" and len(dec_p2.card_indices) == 1 and dec_p2.card_indices[0] in (3, 4)

    # 4. Perishable tally <= 1 Mime/Blueprint trap + Brainstorm slot-0 protection
    j_bp_exp = JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3, perishable=True, perish_tally=1)
    j_mime_live = JokerCard(index=2, key="j_mime", name="Mime", rarity=2)
    j_bs_live = JokerCard(index=3, key="j_brainstorm", name="Brainstorm", rarity=3)
    j_mime_exp = JokerCard(index=4, key="j_mime", name="Mime", rarity=2, perishable=True, perish_tally=1)
    assert _count_joker_key_copies([j_mime_exp, j_bs_live], "j_mime", exclude_expiring=True) == 0
    st_per = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_per.jokers = [j_bp_exp, j_mime_live, j_bs_live]
    u_ord = utility_joker_order(st_per, "j_mime", exclude_expiring=True)
    assert u_ord is not None and u_ord[0] == 2, f"Fresh Mime must be at slot 0 so fresh Brainstorm copies it (not expiring BP): {u_ord}"
    ordered_per = [st_per.jokers[i - 1] for i in u_ord]
    assert _count_joker_key_copies(ordered_per, "j_mime", exclude_expiring=True) == 2

    # 5. Phase-2 lethal Mime swap safety: (a) blocked if min_score drops < remaining, (b) blocked on stochastic Bloodstone, (c) split fallback moves 1 of 2 copiers
    st_ms = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_ms.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=1000, mult=1.5, boss=False)
    st_ms.consumable_slots = 3
    st_ms.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=3, key="j_mime", name="Mime", rarity=2),
        JokerCard(index=4, key="j_brainstorm", name="Brainstorm", rarity=3),
    ]
    held_gold = [_card(3, "7", "Clubs", enhancement="m_gold"), _card(4, "5", "Diamonds")]
    opt_cav_ord = [1, 2, 3, 4]  # slot0=BP->Cav, slot1=Cav, slot3=BS->BP->Cav -> 3x^3 = 27x
    res_cav = score_hand(st_ms, played_a, held_gold, [st_ms.jokers[i - 1] for i in opt_cav_ord])
    # 9x (1/3 of 27x, split fallback) passes, 3x (1/9 of 27x, all_mime) FAILS!
    split_rem = float(res_cav.min_score) * 0.25
    swap_split = _best_safe_mime_joker_order(
        st_ms, played_a, held_gold, opt_cav_ord, res_cav, split_rem, "Pair", acorn_hidden=False, is_ante8_final=False
    )
    assert swap_split is not None, "Split fallback must move 1 Blueprint to Mime while keeping Brainstorm on Cavendish!"
    assert swap_split[1].min_score >= split_rem
    assert _count_joker_key_copies([st_ms.jokers[i - 1] for i in swap_split[0]], "j_mime", exclude_expiring=True) == 2

    # When even 1 copier moved breaks lethal, MUST NOT swap
    hard_rem = float(res_cav.min_score) - 1.0
    assert _best_safe_mime_joker_order(
        st_ms, played_a, held_gold, opt_cav_ord, res_cav, hard_rem, "Pair", acorn_hidden=False, is_ante8_final=False
    ) is None

    # Stochastic Bloodstone (min_score < remaining <= expected_score) MUST NOT swap
    st_bs = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_bs.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
        JokerCard(index=3, key="j_mime", name="Mime", rarity=2),
    ]
    played_h = [_card(1, "Ace", "Hearts"), _card(2, "Ace", "Hearts")]
    res_bs = score_hand(st_bs, played_h, held_gold, st_bs.jokers)
    assert res_bs.min_score < res_bs.expected_score
    mid_rem = 0.5 * (res_bs.min_score + res_bs.expected_score)
    assert _best_safe_mime_joker_order(
        st_bs, played_h, held_gold, [1, 2, 3], res_bs, mid_rem, "Pair", acorn_hidden=False, is_ante8_final=False
    ) is None

    # 6. Debuffed Blue Seal produces 0 value & is NOT protected in _choose_followup_discard
    st_db = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_db.blind = BlindInfo(key="bl_club", name="The Club", chips_needed=200, mult=2.0, boss=True, debuff={"suit": "Clubs"})
    deb_blue = _card(3, "7", "Clubs", seal="Blue")
    deb_blue.debuff = True
    deb_plain = _card(3, "7", "Clubs")
    deb_plain.debuff = True
    res_db = score_hand(st_db, played_a, [deb_blue], [])
    assert _lethal_side_value(st_db, played_a, [deb_blue], res_db, "Pair") == pytest.approx(
        _lethal_side_value(st_db, played_a, [deb_plain], res_db, "Pair")
    )
    fd_hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        deb_blue, _card(4, "5", "Diamonds"), _card(5, "6", "Hearts"),
    ]
    drop_db = _choose_followup_discard(
        fd_hand, set(), [], st_db, 2, 100.0, False, False, False, False, "", "Clubs",
        False, False, False, False, None, need_now=500.0, primary_hand="Pair", disc_used=1, c_slots_rem=2,
    )
    assert any(c is deb_blue for c in drop_db), "Debuffed Blue Seal must NOT be protected in follow-up discard!"

    # 7. Delayed Gratification (discards_used==0 blocks vs >=1 unlocks), Ramen (1.80 allows 1-card Purple, blocks dig; 1.05 blocks all), Green Deck small-deck Gold dig
    st_dg = copy.deepcopy(st_p2)
    st_dg.jokers.append(JokerCard(index=2, key="j_delayed_grat", name="Delayed Gratification", rarity=1))
    st_dg.discards_used = 0
    assert solve_hand(st_dg).action == "play"
    st_dg.discards_used = 1
    assert solve_hand(st_dg).action == "discard"

    st_rm = copy.deepcopy(st_p2)
    st_rm.jokers.append(JokerCard(index=2, key="j_ramen", name="Ramen", rarity=2, ability={"x_mult": 1.80}))
    assert solve_hand(st_rm).action == "discard", "Ramen 1.80x should allow 1-card Purple econ_disc before lethal"
    st_rm.jokers[-1].ability["x_mult"] = 1.05
    assert solve_hand(st_rm).action == "play", "Ramen <= 1.06x MUST block econ_disc to prevent self-destruction!"
    # Even when Yorick is also live, Ramen <= 1.06x MUST still block self-destructive discard!
    st_rm_yor = copy.deepcopy(st_rm)
    st_rm_yor.jokers.append(JokerCard(index=3, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 2.0, "extra": {"xmult": 1.0, "discards": 23}}))
    assert solve_hand(st_rm_yor).action == "play", "Ramen <= 1.06x + Yorick MUST still block self-destructive econ_disc!"
    # Ramen 1.80x blocks speculative want_free_dig
    st_rm_dig = copy.deepcopy(st_rm)
    st_rm_dig.jokers[-1].ability["x_mult"] = 1.80
    st_rm_dig.hand[2].seal = None
    st_rm_dig.hand[3].seal = None
    st_rm_dig.remaining_deck = [_card(20, "2", "Spades", seal="Blue"), _card(21, "5", "Hearts", enhancement="m_gold")]
    assert solve_hand(st_rm_dig).action == "play", "Ramen must block speculative want_free_dig!"

    st_gd = copy.deepcopy(st_rm_dig)
    st_gd.deck = "b_green"
    st_gd.jokers = [JokerCard(index=1, key="j_jolly", name="Jolly", rarity=1, ability={"t_mult": 8, "type": "Pair"})]
    st_gd.consumables = [ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury"), ConsumableCard(index=2, key="c_venus", set="Planet", name="Venus")]
    st_gd.remaining_deck = [_card(20, "5", "Hearts", enhancement="m_gold")] * 6
    assert solve_hand(st_gd).action == "discard", "Green Deck with <=12 cards in remaining_deck must allow Gold dig!"

    # 8. Flush & Straight off-suit/off-rank hold subsets (`off_safe` / `drop_safe`)
    st_fl = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_fl.hands["Flush"].level = 6
    st_fl.hands["Flush"].played = 20
    st_fl.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Spades"), _card(3, "10", "Spades"), _card(4, "7", "Spades"),
        _card(5, "2", "Hearts", seal="Blue"), _card(6, "3", "Clubs"), _card(7, "4", "Diamonds"), _card(8, "6", "Hearts"),
    ]
    dc_fl = _candidate_discards(st_fl, primary_hand="Flush")
    assert (4, 5, 6, 7) in dc_fl and (5, 6, 7) in dc_fl, f"Flush must emit both full 4-card off and 3-card off_safe holding Blue Seal: {dc_fl}"

    st_sr = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_sr.hands["Straight"].level = 6
    st_sr.hands["Straight"].played = 20
    st_sr.jokers = [JokerCard(index=1, key="j_order", name="The Order", rarity=3, ability={"Xmult": 3.0, "type": "Straight"})]
    st_sr.hand = [
        _card(1, "10", "Spades"), _card(2, "9", "Hearts"), _card(3, "8", "Clubs"), _card(4, "7", "Diamonds"),
        _card(5, "2", "Hearts", enhancement="m_steel"), _card(6, "3", "Clubs"), _card(7, "4", "Diamonds"), _card(8, "Ace", "Spades"),
    ]
    dc_sr = _candidate_discards(st_sr, primary_hand="Straight")
    assert (4, 5, 6, 7) in dc_sr and (5, 6, 7) in dc_sr, f"Straight must emit both full 4-card drop and 3-card drop_safe holding Steel: {dc_sr}"


def test_w1b_track2_rtb_bellman_boss_mechanics_and_house_kicker_caution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track #2 + 082213 House ?? kicker caution:
    - RTB continuous Bellman protection (mid-run >=18, A8 free, H=1 D=1 lethal never thrown away, small RTB <18, single lethal penalty, followup parity)
    - Eye / Mouth / Hook / Fish / Psychic key hardening
    - The House / The Fish / The Wheel face-down ?? kicker protection (Pair/3oak filtered; High Card Flush/brick cycling preserved)
    """
    import copy
    import math

    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_candidates import _candidate_discards, _lethal_side_value, _screen_candidate_plays
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.hand_solver import solve_hand

    # 1. RTB Continuous Bellman Protection
    st_rtb = base_state(deck="b_yellow", ante=5, money=15, stake=8)
    st_rtb.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=12000, mult=1.5, boss=False)
    st_rtb.hand_size = 8
    st_rtb.hands_left = 4
    st_rtb.discards_left = 2
    st_rtb.hands["Pair"] = HandInfo(name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20)
    st_rtb.jokers = [
        JokerCard(index=1, key="j_stuntman", name="Stuntman", rarity=3, ability={"extra": {"chip_mod": 250}}),
        JokerCard(index=2, key="j_ride_the_bus", name="Ride the Bus", rarity=1, ability={"mult": 30.0}),
        JokerCard(index=3, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2}),
        JokerCard(index=4, key="j_hanging_chad", name="Hanging Chad", rarity=1),
        JokerCard(index=5, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_rtb.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Hearts"),
        _card(3, "5", "Clubs"), _card(4, "5", "Diamonds"),
        _card(5, "9", "Spades"), _card(6, "8", "Hearts"),
        _card(7, "4", "Clubs"), _card(8, "2", "Diamonds"),
    ]
    st_rtb.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("9", "Hearts"), ("8", "Clubs"), ("4", "Spades"), ("2", "Clubs"),
        ("6", "Spades"), ("6", "Hearts"), ("7", "Diamonds"), ("7", "Clubs"),
        ("3", "Spades"), ("3", "Hearts"), ("10", "Spades"), ("10", "Hearts"),
    ])]
    st_rtb.full_deck = list(st_rtb.hand) + list(st_rtb.remaining_deck)

    res_kp = score_hand(st_rtb, st_rtb.hand[:2], st_rtb.hand[2:], st_rtb.jokers)
    res_5p = score_hand(st_rtb, st_rtb.hand[2:4], st_rtb.hand[:2] + st_rtb.hand[4:], st_rtb.jokers)
    # Set target so King Pair (Photograph 2x) is 1-shot lethal while 5 Pair clears safely in 2 hands
    st_rtb.blind.chips_needed = int(res_5p.min_score * 1.45)
    assert res_kp.min_score >= st_rtb.blind.chips_needed and res_kp.resets_ride_the_bus
    assert res_5p.min_score < st_rtb.blind.chips_needed and not res_5p.resets_ride_the_bus

    # Rollout clear_p on resetting lethal MUST equal cont_mult = 1 / (1 + 0.08 * log1p(30/8) * 1.0) with FC=1 == FC=0
    shufs_rtb = _build_crn_shuffles(st_rtb, 10)
    pack_rtb = _pack_crn_shuffles(shufs_rtb)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    r_kp_c = _rollout_remaining_blind(st_rtb, "play", ((0, 1), st_rtb.hand[:2], None, res_kp), None, shufs_rtb, "Pair", st_rtb.jokers, packed_shuffles=pack_rtb)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    r_kp_p = _rollout_remaining_blind(st_rtb, "play", ((0, 1), st_rtb.hand[:2], None, res_kp), None, shufs_rtb, "Pair", st_rtb.jokers, packed_shuffles=None)
    exp_cm = 1.0 / (1.0 + 0.08 * math.log1p(30.0 / 8.0) * 1.0)
    assert r_kp_c[1] == pytest.approx(exp_cm, abs=1e-9)
    for k_i in range(5):
        assert r_kp_c[k_i] == pytest.approx(r_kp_p[k_i], abs=1e-9)

    # Mid-run A5 Big Blind: MUST NOT snap resetting King Pair!
    dec_mid = solve_hand(st_rtb)
    assert not (dec_mid.action == "play" and (1 in dec_mid.card_indices or 2 in dec_mid.card_indices)), (
        f"Mid-run RTB +30m MUST protect RTB over resetting King Pair! Got {dec_mid}"
    )

    # Ante 8 Boss free (ob_horizon=0.0): MUST snap resetting King Pair immediately!
    st_a8 = copy.deepcopy(st_rtb)
    st_a8.ante = 8
    st_a8.blind.boss = True
    st_a8.blind.key = "bl_final_vessel"
    st_a8.blind.name = "Violet Vessel"
    dec_a8 = solve_hand(st_a8)
    assert dec_a8.action == "play" and set(dec_a8.card_indices) == {1, 2}

    # _lethal_side_value: visible RTB reset must be penalized ONCE on A1-7 (not double-counted via _rtb_hidden_face_prob) and 0 on A8 Boss!
    res_kp_clean = copy.copy(res_kp)
    res_kp_clean.resets_ride_the_bus = False
    sv_a5_rst = _lethal_side_value(st_rtb, st_rtb.hand[:2], st_rtb.hand[2:], res_kp, "Pair")
    sv_a5_cln = _lethal_side_value(st_rtb, st_rtb.hand[:2], st_rtb.hand[2:], res_kp_clean, "Pair")
    assert (sv_a5_cln - sv_a5_rst) == pytest.approx(30.0 * 18.0 + 45.0, abs=1e-9)
    sv_a8_rst = _lethal_side_value(st_a8, st_a8.hand[:2], st_a8.hand[2:], res_kp, "Pair")
    sv_a8_cln = _lethal_side_value(st_a8, st_a8.hand[:2], st_a8.hand[2:], res_kp_clean, "Pair")
    assert sv_a8_rst == pytest.approx(sv_a8_cln, abs=1e-9)

    # H=1 D=0, H=1 D=1 (bricked deck), AND H=1 D=1 (rich deck): MUST NEVER risk instant death on H=1 by throwing away guaranteed lethal!
    st_h1 = copy.deepcopy(st_rtb)
    st_h1.hands_left = 1
    st_h1.discards_left = 0
    assert set(solve_hand(st_h1).card_indices) == {1, 2}
    st_h1_brick = copy.deepcopy(st_h1)
    st_h1_brick.discards_left = 1
    st_h1_brick.remaining_deck = [_card(30, "3", "Spades"), _card(31, "7", "Hearts"), _card(32, "10", "Clubs")]
    dec_h1_b = solve_hand(st_h1_brick)
    assert dec_h1_b.action == "play" and set(dec_h1_b.card_indices) == {1, 2}
    st_h1_rich = copy.deepcopy(st_rtb)
    st_h1_rich.hands_left = 1
    st_h1_rich.discards_left = 1
    dec_h1_r = solve_hand(st_h1_rich)
    assert dec_h1_r.action == "play" and set(dec_h1_r.card_indices) == {1, 2}, (
        f"H=1 D=1 must NEVER discard away a guaranteed lethal just to protect RTB! Got {dec_h1_r}"
    )

    # Sub-threshold RTB (+14m < 18.0): does NOT invoke cont_mult (clear_p stays 1.0) and takes guaranteed 1-hand lethal
    st_sm_rtb = copy.deepcopy(st_rtb)
    st_sm_rtb.jokers[1].ability["mult"] = 14.0
    res_kp_sm = score_hand(st_sm_rtb, st_sm_rtb.hand[:2], st_sm_rtb.hand[2:], st_sm_rtb.jokers)
    res_5p_sm = score_hand(st_sm_rtb, st_sm_rtb.hand[2:4], st_sm_rtb.hand[:2] + st_sm_rtb.hand[4:], st_sm_rtb.jokers)
    st_sm_rtb.blind.chips_needed = int(res_5p_sm.min_score * 1.45)
    assert res_kp_sm.min_score >= st_sm_rtb.blind.chips_needed and res_5p_sm.min_score < st_sm_rtb.blind.chips_needed
    r_sm_c = _rollout_remaining_blind(st_sm_rtb, "play", ((0, 1), st_sm_rtb.hand[:2], None, res_kp_sm), None, shufs_rtb, "Pair", st_sm_rtb.jokers)
    assert r_sm_c[1] == pytest.approx(1.0, abs=1e-9)
    dec_sm = solve_hand(st_sm_rtb)
    assert dec_sm.action == "play" and set(dec_sm.card_indices) == {1, 2}, (
        f"RTB +14m (<18.0 threshold) must take guaranteed 1-hand lethal instead of stalling! Got {dec_sm}"
    )

    # 2. The Eye: unlocks Flush & drop_except_top once Pair played; suppresses Flush once Flush played
    st_eye = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_eye.blind = BlindInfo(key="bl_eye", name="The Eye", chips_needed=18000, mult=2.0, boss=True)
    st_eye.hands_left = 3
    st_eye.discards_left = 2
    st_eye.hands["Pair"].played_this_round = 1
    st_eye.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "Ace", "Spades"),
        _card(3, "10", "Hearts"), _card(4, "7", "Hearts"), _card(5, "4", "Hearts"),
        _card(6, "9", "Clubs"), _card(7, "6", "Diamonds"), _card(8, "2", "Spades"),
    ]
    dc_eye1 = _candidate_discards(st_eye, primary_hand="Pair")
    assert (1, 5, 6, 7) in dc_eye1, f"The Eye after Pair played must unlock 4-Heart Flush draw discard: {dc_eye1}"
    st_eye.hands["Flush"].played_this_round = 1
    dc_eye2 = _candidate_discards(st_eye, primary_hand="Pair")
    assert (1, 5, 6, 7) not in dc_eye2, f"The Eye after Flush played must suppress Flush draw discard: {dc_eye2}"

    # 3. The Mouth: locked to Pair suppresses Flush/Straight draws even Ante<=2; locked to 3oak emits pair-preserving cycle
    st_mp = base_state(deck="b_yellow", ante=2, money=10, stake=8)
    st_mp.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=2000, mult=2.0, boss=True, only_hand="Pair")
    st_mp.hands_left = 3
    st_mp.discards_left = 2
    st_mp.hand = [
        _card(1, "Ace", "Hearts"), _card(2, "King", "Hearts"), _card(3, "10", "Hearts"), _card(4, "7", "Hearts"),
        _card(5, "5", "Spades"), _card(6, "5", "Clubs"), _card(7, "3", "Diamonds"), _card(8, "2", "Spades"),
    ]
    dc_mp = _candidate_discards(st_mp, primary_hand="Flush")
    assert (4, 5, 6, 7) not in dc_mp, f"Mouth locked to Pair must suppress Flush draw discard: {dc_mp}"

    # 4. The Hook: holding Steel + Blue Seal prefers clean 2-card Pair (6 held -> 4/6 survival) over bloated 5-card Pair+trash
    st_hk = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_hk.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=30000, mult=2.0, boss=True)
    st_hk.hands_left = 4
    st_hk.discards_left = 0
    st_hk.hands["Pair"] = HandInfo(name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=20)
    st_hk.jokers = [
        JokerCard(index=1, key="j_mime", name="Mime", rarity=2),
        JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 24.0}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_hk.hand = [
        _card(1, "10", "Spades"), _card(2, "10", "Hearts"),
        _card(3, "King", "Clubs", enhancement="m_steel"), _card(4, "Queen", "Diamonds", seal="Blue"),
        _card(5, "8", "Spades"), _card(6, "6", "Hearts"), _card(7, "4", "Clubs"), _card(8, "2", "Diamonds"),
    ]
    st_hk.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("9", "Spades"), ("9", "Hearts"), ("7", "Clubs"), ("7", "Diamonds"),
        ("5", "Spades"), ("5", "Hearts"), ("3", "Clubs"), ("3", "Diamonds"),
    ])]
    st_hk.full_deck = list(st_hk.hand) + list(st_hk.remaining_deck)
    scr_hk = _screen_candidate_plays(st_hk, 30000.0, "Pair")
    assert len(scr_hk[0][0]) == 2, f"The Hook with held Steel+Blue must rank clean 2-card Pair #1, got {scr_hk[0][0]}"
    dec_hk = solve_hand(st_hk)
    assert dec_hk.action == "play" and len(dec_hk.card_indices) == 2, f"The Hook must play clean 2-card Pair to protect held Steel+Blue, got {dec_hk}"

    # 5. The Fish turn-1 repro (083113: j_order + j_brainstorm, H=4 D=2, 3-card Straight draw + Pair -> front-loads discard!)
    st_f0 = base_state(deck="b_yellow", ante=4, money=12, stake=8)
    st_f0.blind = BlindInfo(key="bl_fish", name="The Fish", chips_needed=18000, mult=2.0, boss=True)
    st_f0.hands_left = 4
    st_f0.discards_left = 2
    st_f0.hands["Straight"] = HandInfo(name="Straight", visible=True, level=4, chips=120, mult=13, l_chips=30, l_mult=3, played=12)
    st_f0.jokers = [
        JokerCard(index=1, key="j_order", name="The Order", rarity=3, ability={"Xmult": 3.0, "type": "Straight"}),
        JokerCard(index=2, key="j_brainstorm", name="Brainstorm", rarity=3),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
    ]
    st_f0.hand = [
        _card(1, "10", "Spades"), _card(2, "9", "Hearts"), _card(3, "8", "Clubs"),
        _card(4, "4", "Spades"), _card(5, "4", "Hearts"),
        _card(6, "2", "Clubs"), _card(7, "2", "Diamonds"), _card(8, "Ace", "Diamonds"),
    ]
    st_f0.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("Jack", "Spades"), ("Jack", "Hearts"), ("Jack", "Clubs"),
        ("7", "Spades"), ("7", "Hearts"), ("7", "Diamonds"),
        ("Queen", "Spades"), ("6", "Clubs"), ("6", "Diamonds"), ("5", "Spades"),
    ])]
    st_f0.full_deck = list(st_f0.hand) + list(st_f0.remaining_deck)
    dc_f0 = _candidate_discards(st_f0, primary_hand="Pair")
    assert (3, 4, 5, 6, 7) in dc_f0, f"j_order must unlock 3-card Straight draw discard: {dc_f0}"
    dec_f0 = solve_hand(st_f0)
    assert dec_f0.action == "discard", f"A4 The Fish with j_order+Brainstorm MUST front-load discard before drawing face-down! Got {dec_f0}"

    # 6. The Psychic key-only hardening (name="" still enforces 5 cards)
    st_psy = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_psy.blind = BlindInfo(key="bl_psychic", name="", chips_needed=5000, mult=2.0, boss=True)
    st_psy.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "9", "Clubs"), _card(4, "7", "Diamonds"), _card(5, "5", "Spades"), _card(6, "2", "Hearts"),
    ]
    scr_psy = _screen_candidate_plays(st_psy, 5000.0, "Pair")
    assert all(len(p[0]) == 5 for p in scr_psy), "bl_psychic key alone MUST enforce 5-card plays!"

    # 7. The House / The Fish face-down ?? kicker protection (082213:198-199)
    st_h8 = base_state(deck="b_yellow", ante=4, money=2, stake=8)
    st_h8.blind = BlindInfo(key="bl_house", name="The House", chips_needed=18000, mult=2.0, boss=True)
    st_h8.hands_left = 2
    st_h8.discards_left = 0
    st_h8.hands["Pair"] = HandInfo(name="Pair", visible=True, level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=25)
    st_h8.hands["Two Pair"] = HandInfo(name="Two Pair", visible=True, level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=1)
    st_h8.jokers = [
        JokerCard(index=1, key="j_blue_joker", name="Blue Joker", rarity=1, ability={"extra": 2}),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
        JokerCard(index=3, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 26.0}),
        JokerCard(index=4, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
    ]
    st_h8.hand = [
        _card(1, "7", "Spades"), _card(2, "7", "Hearts"),
        _card(3, "Jack", "Clubs"), _card(4, "9", "Hearts"), _card(5, "5", "Clubs"),
        PlayingCard(index=6, sort_id=6, hidden=True),
        PlayingCard(index=7, sort_id=7, hidden=True),
        PlayingCard(index=8, sort_id=8, hidden=True),
    ]
    st_h8.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("King", "Diamonds"), ("King", "Spades"), ("Queen", "Hearts"), ("Queen", "Clubs"),
        ("10", "Spades"), ("8", "Diamonds"), ("6", "Clubs"), ("4", "Hearts"), ("3", "Spades"), ("2", "Diamonds"),
    ])]
    st_h8.full_deck = list(st_h8.hand[:5]) + [
        _card(90, "Ace", "Spades"), _card(91, "10", "Clubs"), _card(92, "8", "Hearts"),
        _card(93, "6", "Diamonds"), _card(94, "4", "Spades"), _card(95, "3", "Clubs"),
        _card(96, "2", "Hearts"), _card(97, "Queen", "Diamonds"),
    ] + list(st_h8.remaining_deck)
    scr_h8 = _screen_candidate_plays(st_h8, 18000.0, "Pair")
    assert not any(
        0 in p[0] and 1 in p[0] and any(h_i in p[0] for h_i in (5, 6, 7))
        for p in scr_h8
    ), "082213 House ?? kicker caution: _screen_candidate_plays must NOT stuff ?? kickers onto known Pair [7S, 7H]!"
    dec_h8 = solve_hand(st_h8)
    assert dec_h8.action == "play" and {1, 2}.issubset(set(dec_h8.card_indices))
    assert not any(idx in dec_h8.card_indices for idx in (6, 7, 8)), (
        f"082213 House ?? kicker caution: MUST NOT stuff face-down ?? onto known leveled Pair Lv6! Got {dec_h8}"
    )

    # Three of a Kind + ?? kickers must also remain filtered
    st_h8_3k = copy.deepcopy(st_h8)
    st_h8_3k.hand[2] = _card(3, "7", "Clubs")
    scr_3k = _screen_candidate_plays(st_h8_3k, 18000.0, "Three of a Kind")
    assert not any(
        {0, 1, 2}.issubset(set(p[0])) and any(h_i in p[0] for h_i in (5, 6, 7))
        for p in scr_3k
    ), "House ?? kicker caution: _screen_candidate_plays must NOT stuff ?? kickers onto Three of a Kind [7S, 7H, 7C]!"

    # Exemption check: j_square (4-card play) & j_blackboard still allow ?? kickers when needed
    st_h8_sq = copy.deepcopy(st_h8)
    st_h8_sq.jokers[1] = JokerCard(index=2, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 40}})
    st_h8_sq.hand = [
        _card(1, "7", "Spades"), _card(2, "7", "Hearts"),
        PlayingCard(index=3, sort_id=3, hidden=True),
        PlayingCard(index=4, sort_id=4, hidden=True),
        PlayingCard(index=5, sort_id=5, hidden=True),
    ]
    scr_sq = _screen_candidate_plays(st_h8_sq, 18000.0, "Pair")
    assert any(len(p[0]) == 4 and 0 in p[0] and 1 in p[0] for p in scr_sq), "j_square must retain 4-card Pair+?? exemption!"

    # 8. Regression: _is_blind_kicker_stuff MUST preserve mixed visible+hidden High Card Flush & brick cycling on The Wheel / The House (dL=0)
    # 8a. The Wheel dL=0 Flush cycle: 4 Spades + 1 visible off-suit Heart (idx 4) + 3 hidden ?? (idxs 5,6,7) -> (4,5,6,7) MUST survive!
    st_wh_fl = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_wh_fl.blind = BlindInfo(key="bl_wheel", name="The Wheel", chips_needed=20000, mult=2.0, boss=True)
    st_wh_fl.hands_left = 3
    st_wh_fl.discards_left = 0
    st_wh_fl.hands["Flush"] = HandInfo(name="Flush", visible=True, level=7, chips=125, mult=16, l_chips=15, l_mult=2, played=20)
    st_wh_fl.jokers = [
        JokerCard(index=1, key="j_tribe", name="The Tribe", rarity=3, ability={"Xmult": 2.0, "type": "Flush"}),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
    ]
    st_wh_fl.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Spades"), _card(3, "10", "Spades"), _card(4, "7", "Spades"),
        _card(5, "4", "Hearts"),
        PlayingCard(index=6, sort_id=6, hidden=True),
        PlayingCard(index=7, sort_id=7, hidden=True),
        PlayingCard(index=8, sort_id=8, hidden=True),
    ]
    st_wh_fl.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("9", "Spades"), ("8", "Spades"), ("6", "Spades"), ("5", "Spades"), ("3", "Spades"), ("2", "Spades"),
        ("9", "Hearts"), ("6", "Clubs"), ("3", "Diamonds"), ("2", "Hearts"),
    ])]
    st_wh_fl.full_deck = list(st_wh_fl.hand[:5]) + [
        _card(90, "Queen", "Clubs"), _card(91, "Jack", "Diamonds"), _card(92, "8", "Hearts"),
    ] + list(st_wh_fl.remaining_deck)
    scr_wh_fl = _screen_candidate_plays(st_wh_fl, 20000.0, "Flush")
    assert any(p[0] == (4, 5, 6, 7) for p in scr_wh_fl), (
        f"The Wheel dL=0 Flush cycle (4,5,6,7) mixing visible 4H + 3 hidden ?? MUST survive screening! Got {[p[0] for p in scr_wh_fl]}"
    )

    # 8b. The House dL=0 5-card brick cycle: 2 Steel + 2 visible junk + 3 hidden ?? -> (2,3,4,5,6) MUST survive!
    st_hs_br = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_hs_br.blind = BlindInfo(key="bl_house", name="The House", chips_needed=80000, mult=2.0, boss=True)
    st_hs_br.hands_left = 3
    st_hs_br.discards_left = 0
    st_hs_br.hands["Pair"] = HandInfo(name="Pair", visible=True, level=9, chips=130, mult=10, l_chips=15, l_mult=1, played=25)
    st_hs_br.jokers = [
        JokerCard(index=1, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
    ]
    st_hs_br.hand = [
        _card(1, "King", "Hearts", enhancement="m_steel"),
        _card(2, "Queen", "Spades", enhancement="m_steel"),
        _card(3, "9", "Clubs"),
        _card(4, "4", "Diamonds"),
        PlayingCard(index=5, sort_id=5, hidden=True),
        PlayingCard(index=6, sort_id=6, hidden=True),
        PlayingCard(index=7, sort_id=7, hidden=True),
    ]
    st_hs_br.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("Ace", "Spades"), ("Ace", "Hearts"), ("10", "Spades"), ("10", "Hearts"),
        ("8", "Clubs"), ("8", "Diamonds"), ("6", "Spades"), ("6", "Hearts"),
    ])]
    st_hs_br.full_deck = list(st_hs_br.hand[:4]) + [
        _card(90, "7", "Clubs"), _card(91, "5", "Diamonds"), _card(92, "3", "Hearts"),
    ] + list(st_hs_br.remaining_deck)
    scr_hs_br = _screen_candidate_plays(st_hs_br, 80000.0, "Pair")
    assert any(p[0] == (2, 3, 4, 5, 6) for p in scr_hs_br), (
        f"The House dL=0 5-card brick cycle (2,3,4,5,6) keeping both Steel cards MUST survive screening! Got {[p[0] for p in scr_hs_br]}"
    )


def test_r11a1_solo_square_vampire_obelisk_luckycat_rp_goldseal_stalling() -> None:
    """R11-A1.1/A1.3: unified $-equivalent Phase 1c stalling across solo Square, Vampire, Obelisk, Lucky Cat, Reserved Parking, Gold Seal, and Loyalty Card."""
    import copy

    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.hand_solver import solve_hand

    # 1. Solo j_square (+4 chips = $1.44) stalls safely at $20 (4-card disjoint hand) and skips on Green Deck ($2/hand)!
    st_sq = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_sq.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=240, mult=1.0, boss=False)
    st_sq.hands_left = 3
    st_sq.discards_left = 0
    st_sq.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=8, visible=True)
    st_sq.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 48}}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    # Pair of Aces = (40+22+48)*(4+8) = 1320 >> 240; 4 disjoint junk cards = High Card (5+7+48)*1 = 60 < 240*0.85!
    st_sq.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs"), _card(4, "5", "Diamonds"),
        _card(5, "4", "Spades"), _card(6, "3", "Hearts"),
    ]
    st_sq.remaining_deck = [_card(20 + i, "2", "Clubs") for i in range(10)]
    dec_sq = solve_hand(st_sq)
    assert dec_sq.action == "play" and "stall" in dec_sq.reason and len(dec_sq.card_indices) == 4, (
        f"Solo j_square at $20 MUST stall with 4 disjoint cards! Got {dec_sq}"
    )

    st_sq_green = copy.deepcopy(st_sq)
    st_sq_green.deck = "b_green"
    dec_sq_g = solve_hand(st_sq_green)
    assert dec_sq_g.action == "play" and "lethal" in dec_sq_g.reason, (
        f"Solo j_square ($1.44) MUST skip stall on Green Deck ($2.00/hand)! Got {dec_sq_g}"
    )

    # 2. j_vampire (+0.1x on Bonus = $2.80 - $0.50 = $2.30 > $1.10) stalls safely
    st_vamp = copy.deepcopy(st_sq)
    st_vamp.jokers = [
        JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.2, "extra": 0.1}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_vamp.hand[2] = _card(3, "7", "Clubs", enhancement="m_bonus")
    dec_vamp = solve_hand(st_vamp)
    assert dec_vamp.action == "play" and "stall" in dec_vamp.reason and 3 in dec_vamp.card_indices, (
        f"j_vampire MUST stall to eat disjoint Bonus card! Got {dec_vamp}"
    )

    # 3. j_obelisk (+0.2x = $5.60 without resetting Pair max_played) stalls with High Card while keeping non-resetting Two Pair lethal!
    st_ob = copy.deepcopy(st_sq)
    st_ob.hands["Pair"].played = 12
    st_ob.hands["Two Pair"] = HandInfo(name="Two Pair", level=3, chips=60, mult=4, l_chips=20, l_mult=1, played=2, visible=True)
    st_ob.hands["High Card"].played = 2
    st_ob.jokers = [
        JokerCard(index=1, key="j_obelisk", name="Obelisk", rarity=3, ability={"x_mult": 1.4, "extra": 0.2}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_ob.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs"), _card(4, "King", "Diamonds"),
        _card(5, "4", "Spades"), _card(6, "3", "Hearts"),
    ]
    dec_ob = solve_hand(st_ob)
    assert dec_ob.action == "play" and "stall" in dec_ob.reason and dec_ob.hand_name == "High Card", (
        f"j_obelisk MUST stall with non-resetting High Card! Got {dec_ob}"
    )

    # 4. j_lucky_cat + Lucky card stalls safely (blind=500 so Pair=930 is lethal and Lucky max_score=378 < 500*0.85)
    st_lc = copy.deepcopy(st_sq)
    st_lc.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=500, mult=1.0, boss=False)
    st_lc.jokers = [
        JokerCard(index=1, key="j_lucky_cat", name="Lucky Cat", rarity=2, ability={"x_mult": 1.25, "extra": 0.25}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_lc.hand[2] = _card(3, "7", "Clubs", enhancement="m_lucky")
    dec_lc = solve_hand(st_lc)
    assert dec_lc.action == "play" and "stall" in dec_lc.reason and 3 in dec_lc.card_indices, (
        f"j_lucky_cat MUST stall to trigger disjoint Lucky card! Got {dec_lc}"
    )

    # 5. j_reserved_parking (4 held faces = $2.00 > $1.10) stalls keeping faces held
    st_rp = copy.deepcopy(st_sq)
    st_rp.jokers = [
        JokerCard(index=1, key="j_reserved_parking", name="Reserved Parking", rarity=1, ability={"extra": {"odds": 2, "dollars": 1}}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_rp.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Hearts"),
        _card(3, "Queen", "Clubs"), _card(4, "Jack", "Diamonds"),
        _card(5, "Queen", "Spades"), _card(6, "3", "Hearts"),
    ]
    dec_rp = solve_hand(st_rp)
    assert dec_rp.action == "play" and "stall" in dec_rp.reason and dec_rp.card_indices == [6], (
        f"j_reserved_parking MUST stall playing non-face [6] while holding 5 faces! Got {dec_rp}"
    )

    # 6. Gold Seal card stalls safely ($3.00 > $1.10)
    st_gs = copy.deepcopy(st_sq)
    st_gs.jokers = [
        JokerCard(index=1, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_gs.hand[2] = _card(3, "7", "Clubs", seal="Gold")
    dec_gs = solve_hand(st_gs)
    assert dec_gs.action == "play" and "stall" in dec_gs.reason and 3 in dec_gs.card_indices, (
        f"Gold Seal card MUST stall for +$3! Got {dec_gs}"
    )

    # 7. j_loyalty_card: blocks stall ONLY when loyalty_remaining == 0, allows when > 0
    st_loy = copy.deepcopy(st_sq)
    st_loy.jokers.append(JokerCard(index=3, key="j_loyalty_card", name="Loyalty Card", rarity=2, ability={"loyalty_remaining": 0, "extra": {"Xmult": 4.0, "every": 5}}))
    dec_loy0 = solve_hand(st_loy)
    assert dec_loy0.action == "play" and "lethal" in dec_loy0.reason, f"loyalty_remaining==0 must block stall: {dec_loy0}"
    st_loy.jokers[-1].ability["loyalty_remaining"] = 2
    dec_loy2 = solve_hand(st_loy)
    assert dec_loy2.action == "play" and "stall" in dec_loy2.reason, f"loyalty_remaining==2 must allow stall: {dec_loy2}"


def test_r11a1_smooth_dollar_cost_no_15_cliff_and_zero_discard_seal_dig() -> None:
    """R11-A1.1/A1.3: Green Joker scales at $10 Ante 2 (no $15 cliff); 0-discard hypergeometric dig fires for 2 Blue/20 and skips 1 Gold/35."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.hand_solver import solve_hand

    # 1. Green Joker scales at $10 Ante 2 (previously blocked by money >= 15 cliff!)
    st_gj = base_state(deck="b_yellow", ante=2, money=10, stake=8)
    st_gj.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_gj.hands_left = 3
    st_gj.discards_left = 0
    st_gj.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=6, visible=True)
    st_gj.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 6}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_gj.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "4", "Clubs"), _card(4, "6", "Diamonds"), _card(5, "8", "Spades"),
    ]
    st_gj.remaining_deck = [_card(20 + i, "2", "Clubs") for i in range(15)]
    dec_gj = solve_hand(st_gj)
    assert dec_gj.action == "play" and "stall" in dec_gj.reason, (
        f"Green Joker at $10 Ante 2 MUST stall safely without $15 cliff! Got {dec_gj}"
    )

    # 2. 0-discard 5-card cycle digs for 2 Blue Seals in 20 remaining cards ($2.68 > $1.00)
    st_dig0 = base_state(deck="b_yellow", ante=3, money=25, stake=8)
    st_dig0.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_dig0.hands_left = 3
    st_dig0.discards_left = 0
    st_dig0.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=8, visible=True)
    st_dig0.jokers = [
        JokerCard(index=1, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_dig0.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "2", "Clubs"), _card(4, "4", "Diamonds"), _card(5, "6", "Spades"),
        _card(6, "8", "Hearts"), _card(7, "10", "Clubs"),
    ]
    st_dig0.remaining_deck = (
        [_card(20, "3", "Spades", seal="Blue"), _card(21, "5", "Hearts", seal="Blue")]
        + [_card(30 + i, "9", "Diamonds") for i in range(18)]
    )
    dec_dig0 = solve_hand(st_dig0)
    assert dec_dig0.action == "play" and "stall" in dec_dig0.reason and len(dec_dig0.card_indices) == 5, (
        f"0-discard 5-card cycle MUST dig for 2 Blue Seals in 20 remaining cards! Got {dec_dig0}"
    )

    # 3. 1 Gold card in 35 remaining cards w/o Mime ($0.43 < $1.00) MUST NOT stall
    st_dig0.remaining_deck = (
        [_card(20, "3", "Spades", enhancement="m_gold")]
        + [_card(30 + i, "9", "Diamonds") for i in range(34)]
    )
    dec_skip0 = solve_hand(st_dig0)
    assert dec_skip0.action == "play" and "lethal" in dec_skip0.reason, (
        f"1 Gold card in 35 cards w/o Mime MUST NOT stall ($0.43 < $1.00)! Got {dec_skip0}"
    )


def test_r11a1_phase1a_burnt_flush_twopair_straight_and_phase1b_unified_ev() -> None:
    """R11-A1.2 + GM-10: Burnt supports all 6 primary hands; Green+2xMail fires while Green+1xCastle skips; Trading+Caino/Glass; Mr Bones Heart H=1."""
    import copy

    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.hand_solver import _find_burnt_discard_subset, solve_hand

    # 1. _find_burnt_discard_subset supports Flush, Two Pair, Three of a Kind, Straight
    st_b = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_b.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Spades"), _card(3, "10", "Spades"),
        _card(4, "7", "Spades"), _card(5, "2", "Spades"),
        _card(6, "6", "Hearts"), _card(7, "6", "Clubs"), _card(8, "4", "Diamonds"), _card(9, "4", "Hearts"),
    ]
    assert _find_burnt_discard_subset(st_b, list(range(9)), "Flush") == (0, 1, 2, 3, 4)
    assert _find_burnt_discard_subset(st_b, [5, 6, 7, 8], "Two Pair") == (5, 6, 7, 8)
    st_b_st = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_b_st.hand = [
        _card(1, "Ace", "Spades"), _card(2, "2", "Hearts"), _card(3, "3", "Clubs"),
        _card(4, "4", "Diamonds"), _card(5, "5", "Spades"),
    ]
    assert _find_burnt_discard_subset(st_b_st, [0, 1, 2, 3, 4], "Straight") == (0, 1, 2, 3, 4)

    # 2. Phase 1b unified pricing: Green Joker + 2x Mail fires (+$10 - $1.85 > 0), while Green Joker + 1x Castle skips ($1.08 - $1.85 < 0)!
    st_gm = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_gm.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=200, mult=1.0, boss=False)
    st_gm.hands_left = 3
    st_gm.discards_left = 2
    st_gm.targets = {"mail_rank": "7"}
    st_gm.jokers = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10}),
        JokerCard(index=2, key="j_mail", name="Mail-In Rebate", rarity=1),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_gm.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs"), _card(4, "7", "Diamonds"), _card(5, "3", "Spades"),
    ]
    st_gm.remaining_deck = [_card(20 + i, "2", "Clubs") for i in range(10)]
    dec_gm = solve_hand(st_gm)
    assert dec_gm.action == "discard" and set(dec_gm.card_indices) == {3, 4}, (
        f"Green Joker + 2x Mail (+$10 - $1.85) MUST discard [3,4]! Got {dec_gm}"
    )

    st_gc = copy.deepcopy(st_gm)
    st_gc.targets = {"castle_suit": "Clubs"}
    st_gc.jokers[1] = JokerCard(index=2, key="j_castle", name="Castle", rarity=2, ability={"extra": {"chips": 9, "chip_mod": 3}})
    st_gc.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs"), _card(4, "5", "Diamonds"), _card(5, "3", "Hearts"),
    ]
    dec_gc = solve_hand(st_gc)
    assert dec_gc.action == "play", f"Green Joker + 1x Castle ($1.08 < $1.85) MUST NOT discard! Got {dec_gc}"

    # 3. GM-10: j_trading prioritizes Face card when j_caino is live, and destroys Glass when j_glass is live!
    st_tc_caino = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_tc_caino.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=200, mult=1.0, boss=False)
    st_tc_caino.hands_left = 1
    st_tc_caino.discards_left = 1
    st_tc_caino.discards_used = 0
    st_tc_caino.jokers = [
        JokerCard(index=1, key="j_trading", name="Trading Card", rarity=2),
        JokerCard(index=2, key="j_caino", name="Canio", rarity=4, ability={"caino_xmult": 1.0, "extra": 1.0}),
        JokerCard(index=3, key="j_smiley", name="Smiley Face", rarity=1),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_tc_caino.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs"),  # face card with keep_value > 2 due to Smiley!
        _card(4, "2", "Diamonds"),  # plain trash
    ]
    st_tc_caino.remaining_deck = [_card(20 + i, "5", "Clubs") for i in range(15)]
    dec_caino = solve_hand(st_tc_caino)
    assert dec_caino.action == "discard" and dec_caino.card_indices == [3], (
        f"j_trading + j_caino MUST prioritize Face card [3] over plain [4]! Got {dec_caino}"
    )

    st_tc_glass = copy.deepcopy(st_tc_caino)
    st_tc_glass.jokers[1] = JokerCard(index=2, key="j_glass", name="Glass Joker", rarity=2, ability={"x_mult": 1.0, "extra": 0.75})
    st_tc_glass.jokers.pop(2)
    st_tc_glass.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "9", "Clubs", enhancement="m_glass"),
        _card(4, "2", "Diamonds"),
    ]
    dec_glass = solve_hand(st_tc_glass)
    assert dec_glass.action == "discard" and dec_glass.card_indices == [3], (
        f"j_trading + j_glass MUST destroy Glass card [3]! Got {dec_glass}"
    )

    # 4. GM-10: j_mr_bones on Ante 8 Crimson Heart (bl_final_heart) unlocks at hands_left == 1 when live!
    st_mb = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_mb.blind = BlindInfo(key="bl_final_heart", name="Crimson Heart", chips_needed=100000, mult=2.0, boss=True)
    st_mb.chips = 24900
    st_mb.hands_left = 1
    st_mb.discards_left = 1
    st_mb.jokers = [
        JokerCard(index=1, key="j_mr_bones", name="Mr. Bones", rarity=2, debuff=False),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_mb.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs"), _card(4, "5", "Diamonds"), _card(5, "3", "Spades"),
    ]
    st_mb.remaining_deck = [_card(20 + i, "9", "Clubs") for i in range(10)]
    dec_mb1 = solve_hand(st_mb)
    assert dec_mb1.action == "play" and "mr_bones" in dec_mb1.reason, (
        f"Live j_mr_bones on Crimson Heart at H=1 crossing 25% MUST lock mr_bones win! Got {dec_mb1}"
    )


def test_r11a1_disjoint_stall_candidate_and_rollout_step0_pricing_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """R11-A1.3/A1.4: Phase 1c disjoint rem_pool augmentation + Step-0 rollout FC=1 == FC=0 bit-exact parity."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_rollout import _build_crn_shuffles, _pack_crn_shuffles, _rollout_remaining_blind
    from balatro_ai.solver.joker_order import fast_scoring_joker_order

    st = base_state(deck="b_yellow", ante=4, money=20, stake=8)
    st.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=4500, mult=1.5, boss=False)
    st.hands_left = 3
    st.discards_left = 2
    st.discards_used = 0
    st.targets = {"mail_rank": "King"}
    st.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_burnt", name="Burnt Joker", rarity=3),
        JokerCard(index=3, key="j_faceless", name="Faceless Joker", rarity=1),
        JokerCard(index=4, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 32}}),
        JokerCard(index=5, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "yorick_discards": 10, "extra": {"xmult": 1.0, "discards": 23}}),
    ]
    st.hand = [
        _card(1, "King", "Spades"), _card(2, "Queen", "Hearts"), _card(3, "Jack", "Clubs"),
        _card(4, "9", "Diamonds", enhancement="m_bonus"), _card(5, "9", "Spades"),
        _card(6, "6", "Hearts"), _card(7, "4", "Clubs"), _card(8, "2", "Diamonds"),
    ]
    st.remaining_deck = [_card(20 + i, r, s) for i, (r, s) in enumerate([
        ("Ace", "Spades"), ("Ace", "Hearts"), ("King", "Clubs"), ("10", "Spades"),
        ("8", "Hearts"), ("7", "Clubs"), ("5", "Diamonds"), ("3", "Spades"),
        ("2", "Hearts"), ("6", "Clubs"), ("8", "Diamonds"), ("10", "Hearts"),
    ])]
    shufs = _build_crn_shuffles(st, 8)
    pack = _pack_crn_shuffles(shufs)
    opt_j = fast_scoring_joker_order(st)

    # Check both Step-0 discard (Faceless + Burnt BP copies + Yorick) and Step-0 play (Square + Lucky + consolidation)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    rc_d = _rollout_remaining_blind(st, "discard", None, (0, 1, 2), shufs, "Pair", opt_j, packed_shuffles=pack)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    rp_d = _rollout_remaining_blind(st, "discard", None, (0, 1, 2), shufs, "Pair", opt_j, packed_shuffles=None)
    for k_i in range(5):
        assert rc_d[k_i] == pytest.approx(rp_d[k_i], abs=1e-9), f"Step-0 discard parity mismatch idx {k_i}: {rc_d} vs {rp_d}"

    p_cards = [st.hand[3], st.hand[4], st.hand[6], st.hand[7]]
    r0 = score_hand(st, p_cards, [st.hand[i] for i in (0, 1, 2, 5)], opt_j)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "1")
    rc_p = _rollout_remaining_blind(st, "play", ((3, 4, 6, 7), p_cards, None, r0), None, shufs, "Pair", opt_j, packed_shuffles=pack)
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    rp_p = _rollout_remaining_blind(st, "play", ((3, 4, 6, 7), p_cards, None, r0), None, shufs, "Pair", opt_j, packed_shuffles=None)
    for k_i in range(5):
        assert rc_p[k_i] == pytest.approx(rp_p[k_i], abs=1e-9), f"Step-0 play parity mismatch idx {k_i}: {rc_p} vs {rp_p}"


def test_r11a1_no_two_pair_drift_on_equal_lethal_and_trousers_still_prefers_tp() -> None:
    """R11-A1.5: Pure-physics primary-hand consolidation picks Pair over Two Pair on equal lethal, while j_trousers still picks Two Pair."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.hand_solver import solve_hand

    st_p = base_state(deck="b_yellow", ante=2, money=15, stake=8)
    st_p.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_p.hands_left = 1
    st_p.discards_left = 0
    st_p.hands["Pair"] = HandInfo(name="Pair", level=2, chips=25, mult=3, l_chips=15, l_mult=1, played=5, visible=True)
    st_p.hands["Two Pair"] = HandInfo(name="Two Pair", level=1, chips=20, mult=2, l_chips=20, l_mult=1, played=0, visible=True)
    st_p.jokers = [
        JokerCard(index=1, key="j_abstract", name="Abstract Joker", rarity=1),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1),
    ]
    st_p.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs"), _card(4, "King", "Diamonds"),
        _card(5, "7", "Spades"),
    ]
    st_p.remaining_deck = [_card(20 + i, "5", "Clubs") for i in range(40)]
    dec_p = solve_hand(st_p)
    assert dec_p.action == "play" and dec_p.hand_name == "Pair", (
        f"Equal-lethal without Trousers MUST consolidate into Pair (not Two Pair)! Got {dec_p}"
    )

    # With j_trousers, Two Pair scales +2 Mult and is primary -> MUST choose Two Pair!
    st_tp = base_state(deck="b_yellow", ante=2, money=15, stake=8)
    st_tp.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=300, mult=1.0, boss=False)
    st_tp.hands_left = 1
    st_tp.discards_left = 0
    st_tp.jokers = [
        JokerCard(index=1, key="j_trousers", name="Spare Trousers", rarity=2, ability={"mult": 12}),
        JokerCard(index=2, key="j_blue_joker", name="Blue Joker", rarity=1),
    ]
    st_tp.hand = list(st_p.hand)
    st_tp.remaining_deck = list(st_p.remaining_deck)
    dec_tp = solve_hand(st_tp)
    assert dec_tp.action == "play" and dec_tp.hand_name == "Two Pair", (
        f"With j_trousers, lethal play MUST still choose Two Pair! Got {dec_tp}"
    )


def test_r11a2_constrained_lethal_copier_bs_mime_split_dna_split_and_play_utilities() -> None:
    """R11-A2.1: BS-on-Mime split, cross-target Mime+RP split, overkill Vagabond/Todo/Space/Hiker swaps, and DNA-fail -> Mime fallback."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.joker_order import _count_joker_key_copies, optimize_lethal_joker_order

    played_a = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]

    # 1. Cross-target 2-copier split: 1 Gold + 4 plain Faces -> BS -> Mime (2) + BP -> RP (2): LSV = 45 + 27 = 72 > All-Mime (66) > All-RP (63)!
    st_ct = base_state(deck="b_yellow", ante=4, money=20, stake=8)
    st_ct.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=100, mult=1.0, boss=False)
    st_ct.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_mime", name="Mime", rarity=2),
        JokerCard(index=4, key="j_reserved_parking", name="Reserved Parking", rarity=1, ability={"extra": {"odds": 2, "dollars": 1}}),
        JokerCard(index=5, key="j_brainstorm", name="Brainstorm", rarity=3),
    ]
    held_ct = [
        _card(3, "King", "Clubs", enhancement="m_gold"),
        _card(4, "Queen", "Diamonds"),
        _card(5, "Jack", "Spades"),
        _card(6, "King", "Hearts"),
        _card(7, "Queen", "Clubs"),
    ]
    cur_res_ct = score_hand(st_ct, played_a, held_ct, st_ct.jokers)
    swap_ct = optimize_lethal_joker_order(
        st_ct, played_a, held_ct, [1, 2, 3, 4, 5], cur_res_ct, 100.0, "Pair",
        acorn_hidden=False, is_ante8_final=False,
    )
    assert swap_ct is not None
    ord_ct_j = [st_ct.jokers[i - 1] for i in swap_ct[0]]
    assert _count_joker_key_copies(ord_ct_j, "j_mime") >= 2 and _count_joker_key_copies(ord_ct_j, "j_reserved_parking") >= 2, (
        f"Cross-target split MUST assign 1 copier to Mime and 1 copier to Reserved Parking! Got {[j.key for j in ord_ct_j]}"
    )

    # 2. BS-on-Mime + Polychrome BP-on-Cavendish split (when BP staying on Cavendish is needed for lethal!)
    st_bsm = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_bsm.jokers = [
        JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=2, key="j_mime", name="Mime", rarity=2),
        JokerCard(index=3, key="j_blueprint", name="Blueprint", rarity=3, edition="polychrome"),
        JokerCard(index=4, key="j_brainstorm", name="Brainstorm", rarity=3),
    ]
    # Baseline: [Cav, Mime, Poly-BP->BS->Cav, BS->Cav]: 3*3*(1.5*3) = 40.5x!
    # Moving Poly-BP to Mime: [Cav, Poly-BP->Mime, Mime, BS->Cav]: 3 * 1.5 * 3 = 13.5x (wait: BP's 1.5x still fires!).
    # Moving BS to Mime & keeping Poly-BP on Cav: [Mime, Poly-BP->Cav, Cav, BS->Mime]: 3 * 1.5 * 3 = 13.5x AND Cav copied by Poly-BP!
    cur_ord_bsm = [1, 2, 3, 4]
    held_gold = [_card(3, "7", "Clubs", enhancement="m_gold")]
    cur_res_bsm = score_hand(st_bsm, played_a, held_gold, [st_bsm.jokers[i - 1] for i in cur_ord_bsm])
    # Set remaining so all-on-Mime (3 * 1.5 = 4.5x) FAILS, while 1-on-Cav + 1-on-Mime (13.5x) PASSES!
    rem_bsm = float(cur_res_bsm.min_score) * 0.25
    swap_bsm = optimize_lethal_joker_order(
        st_bsm, played_a, held_gold, cur_ord_bsm, cur_res_bsm, rem_bsm, "Pair",
        acorn_hidden=False, is_ante8_final=False,
    )
    assert swap_bsm is not None and swap_bsm[1].min_score >= rem_bsm
    assert _count_joker_key_copies([st_bsm.jokers[i - 1] for i in swap_bsm[0]], "j_mime", exclude_expiring=True) == 2

    # 3. Overkill copier swap onto j_vagabond ($3) and j_todo_list
    st_vag = base_state(deck="b_yellow", ante=3, money=3, stake=8)
    st_vag.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_vagabond", name="Vagabond", rarity=3),
    ]
    res_vag = score_hand(st_vag, played_a, [], st_vag.jokers)
    swap_vag = optimize_lethal_joker_order(
        st_vag, played_a, [], [1, 2, 3], res_vag, 100.0, "Pair", acorn_hidden=False, is_ante8_final=False
    )
    assert swap_vag is not None and _count_joker_key_copies([st_vag.jokers[i - 1] for i in swap_vag[0]], "j_vagabond") == 2

    # 4. Fixed DNA-fail -> Mime fallback in Phase 1d (Hand-1 1-card lethal where all-copiers DNA would drop below lethal, but Mime stays lethal!)
    st_dm = base_state(deck="b_yellow", ante=5, money=20, stake=8)
    st_dm.hands_played = 0
    st_dm.hands_left = 1
    st_dm.discards_left = 0
    st_dm.hands["High Card"] = HandInfo(name="High Card", level=5, chips=50, mult=5, l_chips=10, l_mult=1, played=10, visible=True)
    # 1 Steel King held: Mime boosts BOTH score (1.5x Steel!) AND Gold/Blue! DNA loses Cavendish AND gets no Steel retrigger!
    st_dm.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3.0}}),
        JokerCard(index=3, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=4, key="j_mime", name="Mime", rarity=2),
    ]
    st_dm.hand = [
        _card(1, "Ace", "Spades", seal="Red"),
        _card(2, "King", "Hearts", enhancement="m_steel"),
        _card(3, "King", "Clubs", enhancement="m_steel"),
        _card(4, "King", "Diamonds", enhancement="m_steel"),
        _card(5, "7", "Spades", seal="Blue"),
    ]
    # Check exact scores: BP->Cav (3*3*1.5^6 = 102.5x) vs BP->Mime (3*1.5^9 = 115.3x) vs BP->DNA (3*1.5^6 = 34.2x)
    sc_dna = score_hand(st_dm, [st_dm.hand[0]], st_dm.hand[1:], [st_dm.jokers[0], st_dm.jokers[2], st_dm.jokers[1], st_dm.jokers[3]])
    sc_mime = score_hand(st_dm, [st_dm.hand[0]], st_dm.hand[1:], [st_dm.jokers[0], st_dm.jokers[3], st_dm.jokers[1], st_dm.jokers[2]])
    assert sc_dna.min_score < sc_mime.min_score
    st_dm.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=int(sc_dna.min_score) + 50, mult=1.5, boss=False)
    dec_dm = solve_hand(st_dm)
    assert dec_dm.action == "play" and dec_dm.joker_order is not None
    assert _count_joker_key_copies([st_dm.jokers[i - 1] for i in dec_dm.joker_order], "j_mime") == 2, (
        f"When DNA swap fails min_score, Phase 1d MUST still copy Mime! Got {[st_dm.jokers[i - 1].key for i in dec_dm.joker_order]}"
    )


def test_r11a_review_blocking_regressions() -> None:
    """Regression suite for all 4 W11-Rev-1C blocking issues (Tooth+Bootstraps, Vampire+DriversLicense, DNA+Erosion, Seltzer dict+Abstract, Loyalty fallback, Hook key-only, Dagger+RiffRaff+Brainstorm)."""
    import copy

    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand
    from balatro_ai.solver.hand_solver import solve_hand
    from balatro_ai.solver.joker_order import choose_blind_select_joker_order

    # 1a. The Tooth + Bootstraps: at $27, Pair of Aces now ($27-$2=$25, +10m) scores 1280 >= 1275;
    #     any 1-card stall (max 5C -> 110) drops money $27 -> $26, then next Pair ($26-$2=$24, +8m) scores 1152 -> 110+1152=1262 < 1275!
    st_tb = base_state(deck="b_yellow", ante=3, money=27, stake=8)
    st_tb.hands_left = 2
    st_tb.discards_left = 0
    st_tb.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=5, visible=True)
    st_tb.jokers = [
        JokerCard(index=1, key="j_bootstraps", name="Bootstraps", rarity=2),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2.0, "type": "Pair"}),
        JokerCard(index=4, key="j_reserved_parking", name="Reserved Parking", rarity=1, ability={"extra": {"odds": 2, "dollars": 1}}),
        JokerCard(index=5, key="j_pareidolia", name="Pareidolia", rarity=2),
    ]
    st_tb.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "5", "Clubs"), _card(4, "4", "Diamonds"),
        _card(5, "3", "Spades"), _card(6, "2", "Hearts"),
    ]
    st_tb.remaining_deck = [_card(20 + i, "7", "Clubs") for i in range(10)]
    st_tb.blind = BlindInfo(key="bl_tooth", name="The Tooth", chips_needed=1275, mult=2.0, boss=True)
    dec_tb = solve_hand(st_tb)
    assert dec_tb.action == "play" and "lethal" in dec_tb.reason, (
        f"Tooth+Bootstraps -$1 loss breaks next-hand lethal (<=1262 < 1275), MUST NOT stall! Got {dec_tb}"
    )

    # 1b-i. Vampire + Driver's License: stripping 16th enhanced card turns off Driver's License 3x, breaking next-hand lethal!
    st_vd = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_vd.hands_left = 2
    st_vd.discards_left = 0
    st_vd.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=5, visible=True)
    st_vd.jokers = [
        JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.0, "extra": 0.1}),
        JokerCard(index=2, key="j_drivers_license", name="Driver's License", rarity=3, ability={"extra": 3.0}),
        JokerCard(index=3, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    bonus_c = _card(3, "7", "Clubs", enhancement="m_bonus")
    st_vd.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        bonus_c, _card(4, "5", "Diamonds"), _card(5, "4", "Spades"),
    ]
    # Exactly 16 enhanced cards in full_deck (bonus_c + 15 others in remaining_deck)
    enh_rem = [_card(20 + i, "2", "Clubs", enhancement="m_bonus") for i in range(15)]
    st_vd.remaining_deck = enh_rem
    st_vd.full_deck = list(st_vd.hand) + list(enh_rem)
    # Pair with Driver's License 3x = (10+22)*(2+8)*3 = 960; without Driver's License (15 enh) with Vampire 1.1x = 32*10*1.1 = 352!
    st_vd.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=800, mult=1.0, boss=False)
    dec_vd = solve_hand(st_vd)
    assert dec_vd.action == "play" and "lethal" in dec_vd.reason, (
        f"Vampire stripping 16th enhanced card disables Driver's License 3x, MUST NOT stall! Got {dec_vd}"
    )

    # 1b-ii. DNA + Erosion: 3x DNA cloning 2C(Red) raises full_deck 45 -> 48, dropping Erosion +28m -> +16m;
    #        Pair Lv6 + Half now = 107*55 = 5885 >= 5500; after stall (441), best Hand-2 subset is Pair (4601) -> 5042 < 5500!
    st_de = base_state(deck="b_yellow", ante=3, money=20, stake=8)
    st_de.hands_played = 0
    st_de.hands_left = 2
    st_de.discards_left = 0
    st_de.starting_deck_size = 52
    st_de.hands["Pair"] = HandInfo(name="Pair", level=6, chips=85, mult=7, l_chips=15, l_mult=1, played=10, visible=True)
    st_de.jokers = [
        JokerCard(index=1, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=2, key="j_erosion", name="Erosion", rarity=2, ability={"extra": 4}),
        JokerCard(index=3, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=4, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=5, key="j_half", name="Half Joker", rarity=1, ability={"extra": {"mult": 20, "size": 3}}),
    ]
    st_de.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "2", "Clubs", seal="Red"),
    ]
    st_de.remaining_deck = [_card(20 + i, "7", "Clubs") for i in range(42)]
    st_de.full_deck = list(st_de.hand) + list(st_de.remaining_deck)  # len == 45 -> Erosion = +28m
    st_de.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=5500, mult=1.0, boss=False)
    dec_de = solve_hand(st_de)
    assert dec_de.action == "play" and "lethal" in dec_de.reason, (
        f"3x DNA adding 3 cards drops Erosion +28m -> +16m (total 5042 < 5500), MUST NOT stall! Got {dec_de}"
    )

    # 1c. j_selzer dict-form extra={"hands": 1} must NOT crash with TypeError and must omit expired Seltzer from j_abstract!
    st_sz = base_state(deck="b_yellow", ante=3, money=25, stake=8)
    st_sz.hands_left = 2
    st_sz.discards_left = 0
    st_sz.hands["Pair"] = HandInfo(name="Pair", level=1, chips=10, mult=2, l_chips=15, l_mult=1, played=5, visible=True)
    st_sz.jokers = [
        JokerCard(index=1, key="j_selzer", name="Seltzer", rarity=2, ability={"extra": {"hands": 1}}),
        JokerCard(index=2, key="j_abstract", name="Abstract Joker", rarity=1),
        JokerCard(index=3, key="j_hiker", name="Hiker", rarity=2),
        JokerCard(index=4, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_sz.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs", seal="Gold"), _card(4, "5", "Diamonds"), _card(5, "4", "Spades"),
    ]
    st_sz.remaining_deck = [_card(20 + i, "2", "Clubs") for i in range(10)]
    # With Seltzer (4 jokers -> Abstract=+12m, Seltzer retriggers Pair): Pair = (10+44+10)*(2+12+8) = 1408;
    # After 7C Gold Seal stall (score ~ (5+14+10)*13 = 377? No, 1000-chip blind):
    # Wait: make chips_needed=1350 so Pair with Seltzer (1408) is lethal, while after Seltzer expires (3 jokers, Abstract=+9m, no retrigger), Pair = 32*(2+9+8)=608 -> 377+608=985 < 1350!
    st_sz.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1350, mult=1.0, boss=False)
    dec_sz = solve_hand(st_sz)
    assert dec_sz.action == "play" and "lethal" in dec_sz.reason, (
        f"Seltzer dict extra={{'hands':1}} must not crash and must drop expired Seltzer from Abstract/retriggers! Got {dec_sz}"
    )

    # 2. j_loyalty_card fallback off-by-one (loyalty_remaining=None, every=5, hands_played_at_create=0):
    # total_hands_played == 5 -> READY (4x!) -> MUST block stall; total_hands_played == 4 -> 1 remaining -> allows stall!
    st_loy_fb = base_state(deck="b_yellow", ante=3, money=25, stake=8)
    st_loy_fb.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=240, mult=1.0, boss=False)
    st_loy_fb.hands_left = 3
    st_loy_fb.discards_left = 0
    st_loy_fb.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=8, visible=True)
    st_loy_fb.jokers = [
        JokerCard(index=1, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 48}}),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
        JokerCard(index=3, key="j_loyalty_card", name="Loyalty Card", rarity=2, ability={"extra": {"Xmult": 4.0, "every": 5}, "hands_played_at_create": 0}),
    ]
    st_loy_fb.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "7", "Clubs"), _card(4, "5", "Diamonds"),
        _card(5, "4", "Spades"), _card(6, "3", "Hearts"),
    ]
    st_loy_fb.remaining_deck = [_card(20 + i, "2", "Clubs") for i in range(10)]
    st_loy_fb.total_hands_played = 5  # 6th hand = Loyalty Card READY (loyalty_remaining == 0)!
    dec_loy_rdy = solve_hand(st_loy_fb)
    assert dec_loy_rdy.action == "play" and "lethal" in dec_loy_rdy.reason, (
        f"Loyalty fallback at total_hands_played=5 (4x READY) MUST block stall! Got {dec_loy_rdy}"
    )
    st_loy_fb.total_hands_played = 4  # 1 hand before 4x -> safe to stall!
    dec_loy_pre = solve_hand(st_loy_fb)
    assert dec_loy_pre.action == "play" and "stall" in dec_loy_pre.reason, (
        f"Loyalty fallback at total_hands_played=4 (1 remaining) MUST allow stall! Got {dec_loy_pre}"
    )

    # 3. Hook key-only (`key="bl_hook", name=""`) blocks Phase 1c; Crimson Heart name-only (`key="", name="Crimson Heart"`) gates mr_bones on H==1!
    st_hk = copy.deepcopy(st_loy_fb)
    st_hk.jokers = st_hk.jokers[:2]
    st_hk.blind = BlindInfo(key="bl_hook", name="", chips_needed=240, mult=2.0, boss=True)
    dec_hk = solve_hand(st_hk)
    assert dec_hk.action == "play" and "lethal" in dec_hk.reason, (
        f"Key-only bl_hook MUST trigger hard_boss_hazard and block Phase 1c stall! Got {dec_hk}"
    )

    st_ch_nm = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_ch_nm.blind = BlindInfo(key="", name="Crimson Heart", chips_needed=100000, mult=2.0, boss=True)
    st_ch_nm.chips = 24900
    st_ch_nm.hands_left = 2
    st_ch_nm.discards_left = 0
    st_ch_nm.jokers = [
        JokerCard(index=1, key="j_mr_bones", name="Mr. Bones", rarity=2, debuff=False),
        JokerCard(index=2, key="j_jolly", name="Jolly Joker", rarity=1, ability={"t_mult": 8, "type": "Pair"}),
    ]
    st_ch_nm.hand = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"), _card(3, "7", "Clubs")]
    st_ch_nm.remaining_deck = [_card(20 + i, "9", "Clubs") for i in range(10)]
    dec_ch2 = solve_hand(st_ch_nm)
    assert "mr_bones_win" not in dec_ch2.reason, f"Name-only Crimson Heart at H=2 must NOT lock mr_bones_win! Got {dec_ch2}"
    st_ch_nm.hands_left = 1
    dec_ch1 = solve_hand(st_ch_nm)
    assert "mr_bones_win" in dec_ch1.reason, f"Name-only Crimson Heart at H=1 MUST lock mr_bones_win! Got {dec_ch1}"

    # 4. choose_blind_select_joker_order: Dagger + Riff-Raff + Brainstorm (empty core_pre, non-empty core_pre, and Negative victim guard)
    # 4a. core_pre empty: [BS, Riff-Raff, Dagger, debuffed_joker] (slots=4, free_j=0) -> BS at slot 0, [Dagger, debuffed] BEFORE Riff-Raff!
    st_drb0 = base_state(deck="b_yellow", ante=2, money=10, stake=8)
    st_drb0.joker_slots = 4
    st_drb0.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_riff_raff", name="Riff-Raff", rarity=1, sell_cost=3),
        JokerCard(index=3, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3),
        JokerCard(index=4, key="j_joker", name="Joker", rarity=1, sell_cost=2, debuff=True),
    ]
    ord_drb0 = choose_blind_select_joker_order(st_drb0, dagger_eval_fn=None)
    assert ord_drb0 is not None
    k_drb0 = [st_drb0.jokers[i - 1].key for i in ord_drb0]
    assert k_drb0[0] == "j_brainstorm", f"Empty core_pre MUST keep Brainstorm at slot 0 (never Dagger): {k_drb0}"
    assert k_drb0.index("j_ceremonial") + 1 == k_drb0.index("j_joker") < k_drb0.index("j_riff_raff"), (
        f"[Dagger, victim] MUST precede Riff-Raff inside rem_clean[1:]: {k_drb0}"
    )

    # 4b. core_pre non-empty: [BS, Burglar, Riff-Raff, Dagger, debuffed_joker] (slots=5, free_j=0) -> Burglar at slot 0, [Dagger, victim] BEFORE Riff-Raff!
    st_drb1 = base_state(deck="b_yellow", ante=2, money=10, stake=8)
    st_drb1.joker_slots = 5
    st_drb1.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_burglar", name="Burglar", rarity=2, sell_cost=3),
        JokerCard(index=3, key="j_riff_raff", name="Riff-Raff", rarity=1, sell_cost=3),
        JokerCard(index=4, key="j_ceremonial", name="Ceremonial Dagger", rarity=2, sell_cost=3),
        JokerCard(index=5, key="j_joker", name="Joker", rarity=1, sell_cost=2, debuff=True),
    ]
    ord_drb1 = choose_blind_select_joker_order(st_drb1, dagger_eval_fn=None)
    assert ord_drb1 is not None
    k_drb1 = [st_drb1.jokers[i - 1].key for i in ord_drb1]
    assert k_drb1[0] == "j_burglar", f"Non-empty core_pre MUST keep Burglar at slot 0 for BS: {k_drb1}"
    assert k_drb1.index("j_ceremonial") + 1 == k_drb1.index("j_joker") < k_drb1.index("j_riff_raff"), (
        f"[Dagger, victim] MUST sit right after core_pre and BEFORE Riff-Raff: {k_drb1}"
    )

    # 4c. Negative victim guard: eating Negative victim frees 0 non-negative slots -> riff_before is False (Dagger pair stays at end)!
    st_drb_neg = copy.deepcopy(st_drb0)
    st_drb_neg.jokers[3].edition = "negative"
    ord_drb_neg = choose_blind_select_joker_order(st_drb_neg, dagger_eval_fn=None)
    assert ord_drb_neg is not None
    k_drb_neg = [st_drb_neg.jokers[i - 1].key for i in ord_drb_neg]
    assert k_drb_neg[-2:] == ["j_ceremonial", "j_joker"], (
        f"Negative victim frees 0 slots so [Dagger, neg_victim] stays at tail: {k_drb_neg}"
    )


def test_w12_joker_order_brainstorm_stage34_and_all_xmult_cards() -> None:
    """Wave 12: Brainstorm B_enter5 hijack fix, all-xMult Stage-3 card ordering, and target_remaining survival ordering."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.joker_order import (
        fast_scoring_joker_order,
        optimize_joker_order,
        optimize_play_and_joker_order,
    )

    # 1a. Brainstorm + Photograph + Hanging Chad + Red Card (+36 Mult): Stage-3 B_enter5 = 4 * 2^3 = 32 -> MUST keep Photo at slot 0!
    st_bs = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_bs.hands["Pair"] = HandInfo(name="Pair", level=4, chips=55, mult=5, l_chips=15, l_mult=1, played=12, visible=True)
    st_bs.hand = [_card(1, "King", "Spades"), _card(2, "King", "Hearts"), _card(3, "5", "Clubs")]
    st_bs.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2}),
        JokerCard(index=3, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2}),
        JokerCard(index=4, key="j_red_card", name="Red Card", rarity=1, ability={"mult": 36}),
    ]
    ord_bs = fast_scoring_joker_order(st_bs)
    assert ord_bs[0].key == "j_photograph", f"Brainstorm must NOT hijack Photo+Chad onto +36 Red Card! Got {[j.key for j in ord_bs]}"

    # 1b. Brainstorm + Baron + 4 Kings + Red Card (+30): Stage-4 B_enter5 = 5 * 1.5^4 = 25.3 -> MUST keep Baron at slot 0!
    st_bar = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_bar.hands["High Card"] = HandInfo(name="High Card", level=5, chips=45, mult=5, l_chips=10, l_mult=1, played=10, visible=True)
    st_bar.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Hearts"),
        _card(3, "King", "Clubs"), _card(4, "King", "Diamonds"), _card(5, "2", "Spades"),
    ]
    st_bar.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3),
        JokerCard(index=2, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5}),
        JokerCard(index=3, key="j_red_card", name="Red Card", rarity=1, ability={"mult": 30}),
    ]
    ord_bar = fast_scoring_joker_order(st_bar)
    assert ord_bar[0].key == "j_baron", f"Brainstorm must NOT hijack 4-King Baron onto +30 Red Card! Got {[j.key for j in ord_bar]}"

    # 1c. Pure Stage-5 xMult (Cavendish x3) + Red Card (+36) with low B_enter5 (~4): copying Red Card gives (4+72)*3=228 > (4*3+36)*3=144!
    st_cav = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_cav.hand = [_card(1, "5", "Spades"), _card(2, "5", "Hearts")]
    st_cav.jokers = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3, "odds": 1000}}),
        JokerCard(index=3, key="j_red_card", name="Red Card", rarity=1, ability={"mult": 36}),
    ]
    ord_cav = fast_scoring_joker_order(st_cav)
    assert ord_cav[0].key == "j_red_card", f"Stage-5 Cavendish x3 with B_enter5=4 SHOULD copy +36 Red Card! Got {[j.key for j in ord_cav]}"

    # 2. All-xMult Stage-3 card ordering under Bloodstone (all 5 cards are Hearts!): Holo / Fib / m_mult MUST precede plain / Glass Hearts!
    st_bl = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_bl.probabilities_normal = 2.0  # Oops! All 6s -> deterministic 1.5x Bloodstone per Heart
    st_bl.jokers = [
        JokerCard(index=1, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
        JokerCard(index=2, key="j_oops", name="Oops! All 6s", rarity=2),
        JokerCard(index=3, key="j_fibonacci", name="Fibonacci", rarity=2, ability={"extra": 8}),
    ]
    c_gl = _card(1, "9", "Hearts", enhancement="m_glass")
    c_pl1 = _card(2, "7", "Hearts")
    c_pl2 = _card(3, "6", "Hearts")
    c_mm = _card(4, "10", "Hearts", enhancement="m_mult")
    c_fib_holo = _card(5, "5", "Hearts", edition="holo")
    opt_cards, _, opt_res = optimize_play_and_joker_order(st_bl, [c_gl, c_pl1, c_pl2, c_mm, c_fib_holo], [])
    assert opt_cards.index(c_fib_holo) < opt_cards.index(c_gl) and opt_cards.index(c_mm) < opt_cards.index(c_gl), (
        f"All-Hearts Bloodstone must put Holo/Fib and m_mult Hearts BEFORE Glass Heart! Got {[(c.rank, c.enhancement, c.edition) for c in opt_cards]}"
    )

    # 3. Final-hand survival ordering via target_remaining in optimize_joker_order & optimize_play_and_joker_order
    st_surv = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_surv.hands_left = 1
    st_surv.discards_left = 0
    st_surv.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=10, visible=True)
    st_surv.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3, "odds": 1000}}),
        JokerCard(index=3, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
    ]
    hearts5 = [
        _card(1, "Ace", "Hearts"), _card(2, "King", "Hearts"), _card(3, "Queen", "Hearts"),
        _card(4, "10", "Hearts"), _card(5, "9", "Hearts"),
    ]
    # Check Cavendish copy vs Bloodstone copy:
    # Blueprint->Cavendish: deterministic 3x * 3x = 9x on expected Bloodstone 1.25^5 = 3.05x -> max = 9x * 1.5^5
    # Make a deterministic xMult (e.g. Cavendish x3) vs stochastic Bloodstone where BP->Cavendish has LOWER max_score than BP->Bloodstone!
    j_ord_ev, res_ev = optimize_joker_order(st_surv, hearts5, [], target_remaining=None)
    # BP->Cavendish gives max_score = (95+50)*12*1.5^5*9 = 118,939; BP->Bloodstone gives max_score = (95+50)*12*1.5^10*3 = 301,064!
    # Pick target strictly between BP->Cavendish max_score and BP->Bloodstone max_score!
    from balatro_ai.engine.scorer import score_hand as _sc_w12
    res_bp_cav = _sc_w12(st_surv, hearts5, [], [st_surv.jokers[0], st_surv.jokers[1], st_surv.jokers[2]])
    res_bp_bs = _sc_w12(st_surv, hearts5, [], [st_surv.jokers[0], st_surv.jokers[2], st_surv.jokers[1]])
    assert res_bp_bs.max_score > res_bp_cav.max_score
    target_mid = float(res_bp_cav.max_score) + 10000.0
    assert res_bp_cav.max_score < target_mid <= res_bp_bs.max_score
    j_ord_surv, res_surv = optimize_joker_order(st_surv, hearts5, [], target_remaining=target_mid)
    assert res_surv.max_score >= target_mid, (
        f"With target_remaining={target_mid:.0f}, optimize_joker_order MUST copy Bloodstone to reach target! Got ord={j_ord_surv}, max={res_surv.max_score}"
    )


def test_w12_amber_acorn_probe_sync_discard_and_unique_unlock() -> None:
    """Wave 12: Amber Acorn real-hand/archetype probe, play/discard ability sync, and len==1 full reorder unlock."""
    import copy
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.joker_order import (
        choose_acorn_slot_order,
        filter_acorn_assignments_after_play,
        init_acorn_assignments,
        update_acorn_assignments_after_discard,
    )

    # 1. choose_acorn_slot_order with Flush archetype (j_tribe + j_joker): [K♠, K♣] dummy Pair would NEVER trigger j_tribe!
    st_fl = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_fl.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=100000, mult=2.0, boss=True)
    st_fl.hands["Flush"] = HandInfo(name="Flush", level=8, chips=140, mult=18, l_chips=15, l_mult=2, played=30, visible=True)
    known_fl = [
        JokerCard(index=1, key="j_tribe", name="The Tribe", rarity=3, sell_cost=4, ability={"Xmult": 2, "type": "Flush"}),
        JokerCard(index=2, key="j_joker", name="Joker", rarity=1, sell_cost=2, ability={"mult": 20}),
    ]
    st_fl.known_jokers = known_fl
    # Live slots: slot 1 has $4 (Tribe), slot 2 has $2 (Joker) -> Tribe is wrongly at slot 1!
    st_fl.jokers = [
        JokerCard(index=1, hidden=True, sell_cost=4, can_sell=True),
        JokerCard(index=2, hidden=True, sell_cost=2, can_sell=True),
    ]
    # 1a. Actual state.hand Flush probe
    st_fl.hand = [
        _card(1, "King", "Hearts"), _card(2, "Queen", "Hearts"), _card(3, "10", "Hearts"),
        _card(4, "7", "Hearts"), _card(5, "4", "Hearts"), _card(6, "2", "Clubs"),
    ]
    assns_fl = init_acorn_assignments(st_fl.jokers, known_fl)
    assert len(assns_fl) == 1
    assert choose_acorn_slot_order(st_fl, assns_fl) == [2, 1], "Acorn hand probe must move j_tribe right of +Mult!"
    # 1b. Empty state.hand synthetic fallback matching infer_primary_hand_and_suit (Flush)
    st_fl_empty = copy.copy(st_fl)
    st_fl_empty.hand = []
    assert choose_acorn_slot_order(st_fl_empty, assns_fl) == [2, 1], "Acorn synthetic Flush fallback must move j_tribe right of +Mult!"

    # 2. filter_acorn_assignments_after_play syncs mutable abilities even when len(assignments) == 1!
    st_sync = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_sync.hands_left = 4
    st_sync.hands_played = 0
    st_sync.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=2, visible=True)
    st_sync.hands["High Card"] = HandInfo(name="High Card", level=1, chips=5, mult=1, l_chips=10, l_mult=1, played=10, visible=True)
    known_sync = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10.0}),
        JokerCard(index=2, key="j_midas_mask", name="Midas Mask", rarity=2, ability={}),
        JokerCard(index=3, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.5, "extra": 0.1}),
        JokerCard(index=4, key="j_wee", name="Wee Joker", rarity=3, ability={"extra": {"chips": 16, "chip_mod": 8}}),
        JokerCard(index=5, key="j_square", name="Square Joker", rarity=1, ability={"extra": {"chips": 20, "chip_mod": 4}}),
        JokerCard(index=6, key="j_loyalty_card", name="Loyalty Card", rarity=2, ability={"extra": {"Xmult": 4, "every": 5}, "loyalty_remaining": 2}),
    ]
    st_sync.jokers = [JokerCard(index=i + 1, hidden=True, sell_cost=i + 1) for i in range(6)]
    st_sync.hand = [
        _card(1, "2", "Spades", seal="Red"),
        _card(2, "2", "Hearts"),
        _card(3, "King", "Clubs"),
        _card(4, "Queen", "Diamonds"),
    ]
    # Play 4-card Pair of 2s (2♠ Red Seal -> 2 reps + 2♥ -> 1 rep = 3 Wee triggers = +24 chips; 4 cards -> Square +4; Green +1; Loyalty 2->1)
    st_sync_after = copy.copy(st_sync)
    st_sync_after.chips = 500.0
    synced_out = filter_acorn_assignments_after_play(st_sync, [1, 2, 3, 4], None, st_sync_after, [tuple(known_sync)])
    assert len(synced_out) == 1
    by_k = {j.key: j for j in synced_out[0]}
    assert by_k["j_green_joker"].ability["mult"] == pytest.approx(11.0)
    assert by_k["j_wee"].ability["extra"]["chips"] == pytest.approx(40.0)
    assert by_k["j_square"].ability["extra"]["chips"] == pytest.approx(24.0)
    assert by_k["j_loyalty_card"].ability["loyalty_remaining"] == 1
    # Now test Midas Mask left of Vampire on a scoring Pair of Kings (unenhanced faces become Gold then stripped -> +0.2x!)
    st_mv = copy.copy(st_sync)
    st_mv.hand = [_card(1, "King", "Spades"), _card(2, "King", "Hearts")]
    synced_mv = filter_acorn_assignments_after_play(st_mv, [1, 2], None, st_sync_after, [tuple(known_sync)])
    by_k_mv = {j.key: j for j in synced_mv[0]}
    assert by_k_mv["j_vampire"].ability["x_mult"] == pytest.approx(1.7)

    # 3. update_acorn_assignments_after_discard syncs Green, Ramen, Hit the Road, Castle, Yorick
    st_disc = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_disc.targets = {"castle_suit": "Spades"}
    known_disc = [
        JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 12.0}),
        JokerCard(index=2, key="j_ramen", name="Ramen", rarity=2, ability={"x_mult": 1.80}),
        JokerCard(index=3, key="j_hit_the_road", name="Hit the Road", rarity=3, ability={"x_mult": 1.0, "extra": 0.5}),
        JokerCard(index=4, key="j_castle", name="Castle", rarity=2, ability={"extra": {"chips": 30, "chip_mod": 3}}),
        JokerCard(index=5, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 2.0, "extra": {"xmult": 1.0, "discards": 23}, "yorick_discards": 2}),
    ]
    st_disc.jokers = [JokerCard(index=i + 1, hidden=True) for i in range(5)]
    disc_cards = [_card(1, "Jack", "Spades"), _card(2, "Jack", "Hearts"), _card(3, "9", "Spades")]
    upd_d = update_acorn_assignments_after_discard(st_disc, [tuple(known_disc)], disc_cards)
    by_kd = {j.key: j for j in upd_d[0]}
    assert by_kd["j_green_joker"].ability["mult"] == pytest.approx(11.0)
    assert by_kd["j_ramen"].ability["x_mult"] == pytest.approx(1.77)
    assert by_kd["j_hit_the_road"].ability["x_mult"] == pytest.approx(2.0)  # 2 Jacks * 0.5
    assert by_kd["j_castle"].ability["extra"]["chips"] == pytest.approx(36.0)  # 2 Spades * 3
    assert by_kd["j_yorick"].ability["x_mult"] == pytest.approx(3.0)  # crossed 0 -> +1.0x
    assert by_kd["j_yorick"].ability["yorick_discards"] == 22  # 2 - 3 + 23 = 22

    # 4. Amber Acorn len==1 unlocks full optimize_play_and_joker_order in solve_hand!
    st_unlk = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_unlk.hands_left = 1
    st_unlk.discards_left = 0
    st_unlk.blind = BlindInfo(key="bl_final_acorn", name="Amber Acorn", chips_needed=100000, mult=2.0, boss=True)
    j_cav = JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=4, ability={"extra": {"Xmult": 3, "odds": 1000}})
    j_grn = JokerCard(index=2, key="j_green_joker", name="Green Joker", rarity=1, sell_cost=2, ability={"mult": 30.0})
    st_unlk.jokers = [
        JokerCard(index=1, hidden=True, sell_cost=4),
        JokerCard(index=2, hidden=True, sell_cost=2),
    ]
    st_unlk.hand = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"), _card(3, "7", "Clubs")]
    st_unlk.acorn_assignments = [(j_cav, j_grn)]
    dec_unlk = solve_hand(st_unlk)
    assert dec_unlk.joker_order == [2, 1], f"Unique Acorn assignment (len==1) MUST unlock joker_order=[2, 1]! Got {dec_unlk}"
    # With ambiguous len==2 assignments, joker_order stays locked (None)!
    st_unlk.acorn_assignments = [(j_cav, j_grn), (j_grn, j_cav)]
    dec_amb = solve_hand(st_unlk)
    assert dec_amb.joker_order is None, f"Ambiguous Acorn assignments (len==2) must keep joker_order=None! Got {dec_amb}"


def test_w12_bellman_calibration_and_final_hand_survival(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 12: 0.005/$ ante>=5 end_bonus, Bellman clamp/surv_drop/protect_acro, and final-hand 64-draw survival."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.hand_rollout import _score_terminal_trajectory

    # 1. end_bonus weight: 0.005/$ for ante >= 5 vs 0.018/$ for ante <= 4
    st_a4 = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_a4.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1000, mult=1.0, boss=False)
    _, _, u4 = _score_terminal_trajectory(st_a4, 1500.0, 0.0, 1000.0, 1000.0, 2, 1, 1.0, 8.0, 0.0, 0.0, [], set(), False, 250.0, False)
    assert u4 == pytest.approx(1.0 + 0.018 * 10.0)
    st_a5 = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_a5.blind = BlindInfo(key="bl_small", name="Small Blind", chips_needed=1000, mult=1.0, boss=False)
    _, _, u5 = _score_terminal_trajectory(st_a5, 1500.0, 0.0, 1000.0, 1000.0, 2, 1, 1.0, 8.0, 0.0, 0.0, [], set(), False, 250.0, False)
    assert u5 == pytest.approx(1.0 + 0.005 * 10.0)

    # 2. Bellman calibration: (a) clear_p=0.99 penalized NEVER loses to clear_p=0.94; (b) protect_acro hysteresis <= 0.015
    st_b = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_b.hands_left = 2
    st_b.discards_left = 1
    st_b.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=50000, mult=1.5, boss=False)
    st_b.jokers = [JokerCard(index=1, key="j_acrobat", name="Acrobat", rarity=2, ability={"extra": 3})]
    st_b.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"), _card(3, "9", "Clubs"),
        _card(4, "7", "Diamonds"), _card(5, "5", "Spades"), _card(6, "3", "Hearts"),
    ]
    st_b.remaining_deck = [c for c in st_b.full_deck if not any(c.rank == h.rank and c.suit == h.suit for h in st_b.hand)]

    # 2a. Penalized clear_p=0.995 (util=0.75, pen_gap=0.245) MUST beat risky clear_p=0.94 (util=1.10)!
    def _mock_99_vs_94(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "play":
            return (0.75, 0.995, 52000.0, 12000.0, 0.0)
        return (1.10, 0.94, 55000.0, 18000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_99_vs_94)
    dec_99 = solve_hand(st_b)
    assert dec_99.action == "play", f"Ante 6 clear_p=0.995 must NEVER lose to clear_p=0.94! Got {dec_99}"

    # 2b. protect_acro hysteresis <= 0.015: with j_acrobat, H=2, D=1, play clear=0.75 vs discard clear=0.79 (+4% surv) -> MUST discard!
    def _mock_acro(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "play":
            return (0.75, 0.75, 42000.0, 12000.0, 0.0)
        return (0.79, 0.79, 45000.0, 15000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_acro)
    dec_acro = solve_hand(st_b)
    assert dec_acro.action == "discard", f"protect_acro hysteresis (<=0.015) must let +4% survival discard beat play! Got {dec_acro}"
    monkeypatch.undo()

    # 3. Final-hand (H=1, D=0) 64-draw survival probability: Bloodstone gamble beats deterministic losing play with higher EV!
    st_fh = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_fh.hands_left = 1
    st_fh.discards_left = 0
    st_fh.hands["Four of a Kind"] = HandInfo(name="Four of a Kind", level=3, chips=120, mult=13, l_chips=30, l_mult=3, played=5, visible=True)
    st_fh.hands["Flush"] = HandInfo(name="Flush", level=1, chips=35, mult=4, l_chips=15, l_mult=2, played=5, visible=True)
    st_fh.jokers = [
        JokerCard(index=1, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
    ]
    # Hand: 4 Spades/Clubs/Diamonds Kings (deterministic 4oaK: (120+40)*13 = 2080) vs 5 Hearts (Flush: exp=(35+36)*4*1.25^5 = 867, max=2156!)
    st_fh.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Clubs"), _card(3, "King", "Diamonds"), _card(4, "King", "Hearts"),
        _card(5, "Ace", "Hearts"), _card(6, "Queen", "Hearts"), _card(7, "10", "Hearts"), _card(8, "9", "Hearts"),
    ]
    from balatro_ai.engine.scorer import score_hand as _sc_fh
    r_4k = _sc_fh(st_fh, st_fh.hand[:4], st_fh.hand[4:], st_fh.jokers)
    r_fl = _sc_fh(st_fh, st_fh.hand[3:8], st_fh.hand[:3], st_fh.jokers)
    # 4oaK has 1 Heart (K♥) so max = 160*13*1.5 = 3120; make 4oaK all non-Hearts so deterministic 2080 while 5-Heart Flush max > 2500!
    st_fh.hand[3] = _card(4, "King", "Spades")
    st_fh.hand.append(_card(9, "8", "Hearts"))
    r_4k = _sc_fh(st_fh, st_fh.hand[:4], st_fh.hand[4:], st_fh.jokers)
    r_fl = _sc_fh(st_fh, st_fh.hand[4:9], st_fh.hand[:4], st_fh.jokers)
    assert r_4k.max_score == r_4k.expected_score and r_4k.expected_score > r_fl.expected_score and r_fl.max_score > r_4k.max_score
    st_fh.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=int(r_4k.max_score) + 200, mult=1.5, boss=False)
    dec_fh = solve_hand(st_fh)
    assert dec_fh.hand_name == "Flush", (
        f"Final-hand H=1 D=0 MUST pick stochastic Flush (P(clear)>0) over deterministic losing 4oaK (higher EV, P=0)! Got {dec_fh}"
    )

    # 4. Final-hand Mr. Bones save probability beats higher-EV variance play that can miss 25% threshold!
    st_mb = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_mb.hands_left = 1
    st_mb.discards_left = 0
    st_mb.hands["Four of a Kind"] = HandInfo(name="Four of a Kind", level=3, chips=120, mult=13, l_chips=30, l_mult=3, played=5, visible=True)
    st_mb.hands["Flush"] = HandInfo(name="Flush", level=3, chips=65, mult=8, l_chips=15, l_mult=2, played=5, visible=True)
    st_mb.jokers = [
        JokerCard(index=1, key="j_mr_bones", name="Mr. Bones", rarity=2),
        JokerCard(index=2, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
    ]
    st_mb.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Clubs"), _card(3, "King", "Diamonds"), _card(4, "King", "Spades"),
        _card(5, "Ace", "Hearts"), _card(6, "Queen", "Hearts"), _card(7, "10", "Hearts"), _card(8, "9", "Hearts"), _card(9, "8", "Hearts"),
    ]
    r_4k_mb = _sc_fh(st_mb, st_mb.hand[:4], st_mb.hand[4:], st_mb.jokers)
    r_fl_mb = _sc_fh(st_mb, st_mb.hand[4:9], st_mb.hand[:4], st_mb.jokers)
    # 4oaK deterministic 2080 >= 25% of 8000 (2000); Flush has higher EV (~2800) but min=912 < 2000 and max=6900 < 8000!
    assert r_fl_mb.expected_score > r_4k_mb.expected_score and r_fl_mb.min_score < 2000 <= r_4k_mb.min_score and r_fl_mb.max_score < 8000
    st_mb.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=8000, mult=1.5, boss=False)
    dec_mb = solve_hand(st_mb)
    assert dec_mb.hand_name == "Four of a Kind", (
        f"Final-hand with Mr. Bones MUST pick P(bones)=1.0 Four of a Kind over higher-EV risky Flush! Got {dec_mb}"
    )


def test_w12_bosses_mouth_bell_card_sharp_and_dna_step0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 12: The Mouth all-debuffed cycle, Cerulean Bell Straight/FH/Splash seeding, Card Sharp non-Pair primers, Step-0 DNA A8 Boss."""
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.solver.hand_candidates import (
        _best_eye_cycle_play,
        _fast_best_play_on_sim_hand,
        _screen_candidate_plays,
    )

    # 1. The Mouth all-debuffed cycle preserves Flush / Straight outs and dumps non-outs
    st_mfl = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_mfl.hands_left = 2
    st_mfl.discards_left = 0
    st_mfl.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=20000, mult=2.0, boss=True, only_hand="Flush")
    st_mfl.hand = [
        _card(1, "Ace", "Spades"), _card(2, "King", "Spades"), _card(3, "9", "Spades"), _card(4, "5", "Spades"),
        _card(5, "8", "Hearts"), _card(6, "7", "Clubs"), _card(7, "4", "Diamonds"), _card(8, "2", "Hearts"),
    ]
    cyc_fl = _best_eye_cycle_play(st_mfl)
    assert cyc_fl is not None and set(cyc_fl) == {5, 6, 7, 8}, f"Mouth Flush cycle must dump non-Spades {{5,6,7,8}}! Got {cyc_fl}"
    dec_mfl = solve_hand(st_mfl)
    assert dec_mfl.action == "play" and set(dec_mfl.card_indices) == {5, 6, 7, 8}, (
        f"solve_hand on locked all-debuffed The Mouth MUST cycle non-Spades! Got {dec_mfl}"
    )

    st_mst = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_mst.hands_left = 2
    st_mst.discards_left = 0
    st_mst.blind = BlindInfo(key="bl_mouth", name="The Mouth", chips_needed=20000, mult=2.0, boss=True, only_hand="Straight")
    st_mst.hand = [
        _card(1, "9", "Spades"), _card(2, "8", "Hearts"), _card(3, "7", "Clubs"), _card(4, "6", "Diamonds"),
        _card(5, "2", "Hearts"), _card(6, "2", "Clubs"), _card(7, "King", "Diamonds"), _card(8, "Ace", "Spades"),
    ]
    cyc_st = _best_eye_cycle_play(st_mst)
    assert cyc_st is not None and set(cyc_st) == {5, 6, 7, 8}, f"Mouth Straight cycle must keep 9-8-7-6 and dump {{5,6,7,8}}! Got {cyc_st}"

    # 2. Cerulean Bell rollout Straight / Full House / Splash forced_card seeding
    st_cb = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_cb.blind = BlindInfo(key="bl_final_bell", name="Cerulean Bell", chips_needed=50000, mult=2.0, boss=True)
    st_cb.hands["Straight"] = HandInfo(name="Straight", level=8, chips=240, mult=25, l_chips=30, l_mult=3, played=20, visible=True)
    h_str = [
        _card(1, "10", "Spades"), _card(2, "9", "Hearts"), _card(3, "8", "Clubs"),
        _card(4, "7", "Diamonds"), _card(5, "6", "Spades"), _card(6, "5", "Hearts"),
    ]
    h_str[5].forced_selection = True
    p_cb_str, _, r_cb_str = _fast_best_play_on_sim_hand(st_cb, h_str, [], 50000.0, "Straight", forced_card=h_str[5])
    assert r_cb_str.hand_name == "Straight" and h_str[5] in p_cb_str, (
        f"Cerulean Bell rollout must find 9-8-7-6-5 Straight containing forced 5♥! Got {r_cb_str.hand_name}, {[c.rank for c in p_cb_str]}"
    )

    st_cb_fh = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_cb_fh.hands["Full House"] = HandInfo(name="Full House", level=8, chips=215, mult=18, l_chips=25, l_mult=2, played=20, visible=True)
    h_fh = [
        _card(1, "King", "Spades"), _card(2, "King", "Hearts"), _card(3, "King", "Clubs"),
        _card(4, "Queen", "Spades"), _card(5, "Queen", "Hearts"),
        _card(6, "7", "Spades"), _card(7, "7", "Clubs"),
    ]
    p_cb_fh, _, r_cb_fh = _fast_best_play_on_sim_hand(st_cb_fh, h_fh, [], 50000.0, "Full House", forced_card=h_fh[5])
    assert r_cb_fh.hand_name == "Full House" and h_fh[5] in p_cb_fh, (
        f"Cerulean Bell rollout must find KKK+77 Full House containing forced 7♠! Got {r_cb_fh.hand_name}, {[c.rank for c in p_cb_fh]}"
    )

    st_cb_sp = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    j_sp = JokerCard(index=1, key="j_splash", name="Splash", rarity=1)
    st_cb_sp.jokers = [j_sp]
    h_sp = [
        _card(1, "Ace", "Spades", enhancement="m_bonus"), _card(2, "King", "Hearts"), _card(3, "Queen", "Clubs"),
        _card(4, "Jack", "Diamonds"), _card(5, "10", "Spades"), _card(6, "2", "Hearts"),
    ]
    p_cb_sp, _, _ = _fast_best_play_on_sim_hand(st_cb_sp, h_sp, [j_sp], 50000.0, "High Card", forced_card=h_sp[5])
    assert len(p_cb_sp) == 5 and h_sp[5] in p_cb_sp, f"Cerulean Bell Splash must emit 5-card play containing forced 2♥! Got {[c.rank for c in p_cb_sp]}"

    # 3. j_card_sharp non-Pair primary_hand (Two Pair / Three of a Kind) primer injection & rollout boost
    st_cs = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_cs.hands_left = 3
    st_cs.discards_left = 0
    st_cs.hands["Three of a Kind"] = HandInfo(name="Three of a Kind", level=6, chips=130, mult=13, l_chips=20, l_mult=2, played=20, visible=True)
    st_cs.jokers = [JokerCard(index=1, key="j_card_sharp", name="Card Sharp", rarity=2, ability={"extra": {"Xmult": 3}})]
    st_cs.hand = [
        _card(1, "King", "Spades", enhancement="m_glass"), _card(2, "King", "Hearts"), _card(3, "King", "Clubs"),
        _card(4, "5", "Spades"), _card(5, "5", "Hearts"), _card(6, "5", "Diamonds"),
        _card(7, "2", "Clubs"), _card(8, "3", "Diamonds"),
    ]
    scr_cs = _screen_candidate_plays(st_cs, 20000.0, "Three of a Kind")
    assert any(p[3].hand_name == "Three of a Kind" and p[3].glass_count == 0 for p in scr_cs), (
        "Card Sharp Hand-1 screening must include clean non-Glass Three of a Kind primer!"
    )

    # 4. Step-0 Hand-1 DNA copier candidate enabled on Ante 8 Boss (Violet Vessel) when cloning beats direct play!
    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")
    st_dna8 = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_dna8.hands_left = 4
    st_dna8.hands_played = 0
    st_dna8.discards_left = 0
    st_dna8.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=300000, mult=6.0, boss=True)
    st_dna8.hands["High Card"] = HandInfo(name="High Card", level=8, chips=75, mult=8, l_chips=10, l_mult=1, played=20, visible=True)
    st_dna8.jokers = [
        JokerCard(index=1, key="j_dna", name="DNA", rarity=3),
        JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=3, key="j_brainstorm", name="Brainstorm", rarity=3),
        JokerCard(index=4, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5}),
        JokerCard(index=5, key="j_mime", name="Mime", rarity=2, ability={"extra": 1}),
    ]
    st_dna8.hand = [
        _card(1, "King", "Spades", enhancement="m_steel", seal="Red"),
        _card(2, "2", "Hearts"), _card(3, "3", "Clubs"), _card(4, "4", "Diamonds"),
        _card(5, "5", "Spades"), _card(6, "6", "Hearts"), _card(7, "7", "Clubs"), _card(8, "8", "Diamonds"),
    ]
    st_dna8.remaining_deck = [_card(20 + i, "3", "Clubs") for i in range(16)]
    st_dna8.full_deck = list(st_dna8.hand) + list(st_dna8.remaining_deck)
    dec_dna8 = solve_hand(st_dna8)
    assert dec_dna8.action == "play" and dec_dna8.card_indices == [1] and dec_dna8.joker_order is not None, (
        f"Ante 8 Violet Vessel Hand-1 with DNA+BP+BS+Baron+Mime MUST clone Red-Seal Steel King! Got {dec_dna8}"
    )
    from balatro_ai.solver.joker_order import _count_joker_key_copies
    ordered_dna8 = [st_dna8.jokers[i - 1] for i in dec_dna8.joker_order]
    assert _count_joker_key_copies(ordered_dna8, "j_dna") >= 2, (
        f"Ante 8 Violet Vessel Step-0 DNA order MUST copy j_dna with copiers! Got {[j.key for j in ordered_dna8]}"
    )


def test_w12_rollout_scaling_blackboard_and_hook_physics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 12: Mid-blind DNA/Hologram/Vampire+Midas/Wee/Yorick/Lucky Cat scaling, Blackboard trash exemption, Hook Matador & scalers."""
    import random as _rnd
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand as _sc_w12r
    from balatro_ai.solver.hand_rollout import (
        _apply_hook_discard,
        _apply_play_joker_and_hand_updates,
        _build_crn_shuffles,
        _rollout_remaining_blind,
    )

    monkeypatch.setenv("BALATRO_AI_USE_FAST_CORE", "0")

    # 1. _apply_play_joker_and_hand_updates: DNA+Hologram, Midas->Vampire ordering, Wee retriggers, Lucky Cat expected gain
    st_sc = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_sc.hands_left = 3
    st_sc.hands_played = 0
    j_dna = JokerCard(index=1, key="j_dna", name="DNA", rarity=3)
    j_bp = JokerCard(index=2, key="j_blueprint", name="Blueprint", rarity=3)
    j_holo = JokerCard(index=3, key="j_hologram", name="Hologram", rarity=2, ability={"x_mult": 1.0, "extra": 0.25})
    j_midas = JokerCard(index=4, key="j_midas_mask", name="Midas Mask", rarity=2)
    j_vamp = JokerCard(index=5, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.0, "extra": 0.1})
    # Place Blueprint immediately left of DNA -> 2 DNA copies! Midas Mask left of Vampire -> face card gets stripped!
    u_jokers = [j_bp, j_dna, j_holo, j_midas, j_vamp]
    k_card = _card(1, "King", "Spades")
    res_mv = _sc_w12r(st_sc, [k_card], [], u_jokers)
    _, dna_c, dna_cl = _apply_play_joker_and_hand_updates(
        st_sc, u_jokers, res_mv, [k_card],
        is_mouth=False, is_arm=False, ante=5, discards_left_base=0,
        remaining_total=10000.0, add_score=100.0, is_step0=True, primary_hand="High Card",
        used_jokers=u_jokers,
    )
    assert dna_c == 2 and dna_cl is not None
    assert j_holo.ability["x_mult"] == pytest.approx(1.5)  # +0.25 * 2 DNA copies
    assert j_vamp.ability["x_mult"] == pytest.approx(1.1)  # Midas Mask left of Vampire made King Gold -> Vampire stripped it!

    # Wee (+8 * reps with Red Seal + Hanging Chad = 4 reps = +32 chips) + Lucky Cat expected gain
    st_wl = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_wl.hands_left = 2
    j_chad = JokerCard(index=1, key="j_hanging_chad", name="Hanging Chad", rarity=1, ability={"extra": 2})
    j_wee = JokerCard(index=2, key="j_wee", name="Wee Joker", rarity=3, ability={"extra": {"chips": 0, "chip_mod": 8}})
    j_cat = JokerCard(index=3, key="j_lucky_cat", name="Lucky Cat", rarity=2, ability={"x_mult": 1.0, "extra": 0.25})
    wl_j = [j_chad, j_wee, j_cat]
    two_lk = _card(1, "2", "Hearts", enhancement="m_lucky", seal="Red")
    res_wl = _sc_w12r(st_wl, [two_lk], [], wl_j)
    _apply_play_joker_and_hand_updates(
        st_wl, wl_j, res_wl, [two_lk],
        is_mouth=False, is_arm=False, ante=5, discards_left_base=0,
        remaining_total=10000.0, add_score=100.0, is_step0=True, primary_hand="High Card",
        used_jokers=wl_j,
    )
    assert j_wee.ability["extra"]["chips"] == pytest.approx(32.0)  # (1 + 1 Red + 2 Chad) * 8 = 32
    assert j_cat.ability["x_mult"] > 1.0  # expected Lucky Cat gain applied mid-blind

    # 2. _apply_hook_discard updates Hit the Road, Castle, and Yorick!
    j_htr = JokerCard(index=1, key="j_hit_the_road", name="Hit the Road", rarity=3, ability={"x_mult": 1.0, "extra": 0.5})
    j_cas = JokerCard(index=2, key="j_castle", name="Castle", rarity=2, ability={"extra": {"chips": 0, "chip_mod": 3}})
    j_yor = JokerCard(index=3, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "extra": {"xmult": 1.0, "discards": 23}, "yorick_discards": 2})
    held_hk = [_card(1, "Jack", "Spades"), _card(2, "Jack", "Spades")]
    new_h_hk, _ = _apply_hook_discard(
        held_hk, [j_htr, j_cas, j_yor], _rnd.Random(1),
        castle_suit="Spades", has_sm=False,
    )
    assert new_h_hk == []
    assert j_htr.ability["x_mult"] == pytest.approx(2.0)  # 2 Jacks * 0.5
    assert j_cas.ability["extra"]["chips"] == pytest.approx(6.0)  # 2 Spades * 3
    assert j_yor.ability["x_mult"] == pytest.approx(2.0) and j_yor.ability["yorick_discards"] == 23

    # 3. The Hook + Matador: ZERO Hook double-application on Green Joker AND explicit +$8 Matador credit!
    st_hm = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_hm.hands_left = 1
    st_hm.discards_left = 0
    st_hm.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=100, mult=2.0, boss=True)
    j_grn_h = JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10.0})
    j_mat_h = JokerCard(index=2, key="j_matador", name="Matador", rarity=2, ability={"extra": 8})
    st_hm.hand = [_card(1, "Ace", "Spades"), _card(2, "King", "Hearts"), _card(3, "Queen", "Diamonds")]
    st_hm.jokers = [j_grn_h, j_mat_h]
    shufs_hm = _build_crn_shuffles(st_hm, 4, allow_fast_cap=False)
    p_hm = ((0,), [st_hm.hand[0]], [1, 2], _sc_w12r(st_hm, [st_hm.hand[0]], st_hm.hand[1:], st_hm.jokers))
    u_with_mat, cp_m, added_m, _, _ = _rollout_remaining_blind(st_hm, "play", p_hm, None, shufs_hm, "High Card", st_hm.jokers)
    # Exact score on Hook with Green Joker (10 -> -1 Hook -> +1 play = 10 mult): (5+11) * (1 + 10) = 176 (NOT double-Hook 160!)
    assert added_m == pytest.approx(176.0), f"Hook+Matador must NOT double-apply Hook to Green Joker! Expected 176.0, got {added_m}"
    assert cp_m == pytest.approx(1.0)
    # Compare utility without Matador: Matador must add +$8 * 0.018 = +0.144 utility!
    st_nm = base_state(deck="b_yellow", ante=4, money=10, stake=8)
    st_nm.hands_left = 1
    st_nm.discards_left = 0
    st_nm.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=100, mult=2.0, boss=True)
    st_nm.hand = list(st_hm.hand)
    st_nm.jokers = [JokerCard(index=1, key="j_green_joker", name="Green Joker", rarity=1, ability={"mult": 10.0})]
    p_nm = ((0,), [st_nm.hand[0]], [1], _sc_w12r(st_nm, [st_nm.hand[0]], st_nm.hand[1:], st_nm.jokers))
    u_no_mat, _, added_nm, _, _ = _rollout_remaining_blind(st_nm, "play", p_nm, None, shufs_hm, "High Card", st_nm.jokers)
    assert added_nm == pytest.approx(176.0)
    assert u_with_mat > u_no_mat + 0.10, f"Hook+Matador must explicitly credit +$8! with={u_with_mat:.4f}, without={u_no_mat:.4f}"

    # 4. Blackboard red-card dump exempted from trash_pen_p (even when add0 < 8% of remaining!)
    st_bb = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_bb.hands_left = 2
    st_bb.discards_left = 2
    st_bb.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=10000, mult=1.5, boss=False)
    st_bb.hands["Pair"] = HandInfo(name="Pair", level=8, chips=115, mult=9, l_chips=15, l_mult=1, played=15, visible=True)
    st_bb.jokers = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 20}),
        JokerCard(index=2, key="j_blackboard", name="Blackboard", rarity=2, ability={"extra": 3}),
        JokerCard(index=3, key="j_duo", name="The Duo", rarity=3, ability={"Xmult": 2, "type": "Pair"}),
    ]
    # Dumping 2 red cards [7♥, 4♦] clears ALL reds from hand (add0=756 < 8% of 10000 = 800) and guarantees Blackboard+Duo on Hand 2!
    st_bb.hand = [
        _card(1, "7", "Hearts"), _card(2, "4", "Diamonds"),
        _card(3, "King", "Spades"), _card(4, "King", "Clubs"), _card(5, "Ace", "Spades"), _card(6, "Queen", "Clubs"),
    ]
    st_bb.remaining_deck = [_card(20 + i, "9", "Spades") for i in range(12)]
    shufs_bb = _build_crn_shuffles(st_bb, 4, allow_fast_cap=False)
    p_bb_dump = ((0, 1), st_bb.hand[:2], [1, 2, 3], _sc_w12r(st_bb, st_bb.hand[:2], st_bb.hand[2:], st_bb.jokers))
    assert p_bb_dump[3].expected_score < 10000 * 0.08
    u_bb, cp_bb, _, _, _ = _rollout_remaining_blind(st_bb, "play", p_bb_dump, None, shufs_bb, "Pair", st_bb.jokers)
    assert cp_bb == pytest.approx(1.0) and u_bb >= 0.95, (
        f"Blackboard red-card dump must NOT incur trash_pen_p=0.18! Got u={u_bb:.4f}, cp={cp_bb:.4f}"
    )

    # 5. Followup discard triggers j_yorick mid-blind (+1.0 x_mult) to clear blind!
    st_yr = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_yr.hands_left = 1
    st_yr.discards_left = 2
    st_yr.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=700, mult=1.5, boss=False)
    st_yr.hands["Pair"] = HandInfo(name="Pair", level=3, chips=40, mult=4, l_chips=15, l_mult=1, played=10, visible=True)
    st_yr.jokers = [
        JokerCard(index=1, key="j_joker", name="Joker", rarity=1, ability={"mult": 10}),
        JokerCard(index=2, key="j_yorick", name="Yorick", rarity=4, ability={"x_mult": 1.0, "extra": {"xmult": 1.0, "discards": 23}, "yorick_discards": 6}),
    ]
    # Step-0 discard drops 4 cards (yorick_discards 6->2), followup discard drops >=2 cards (2->0 -> x_mult 1.0->2.0!), turning 420-pt Pair into 840 >= 700!
    st_yr.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "2", "Clubs"), _card(4, "3", "Diamonds"), _card(5, "4", "Spades"), _card(6, "5", "Hearts"),
    ]
    st_yr.remaining_deck = [_card(20 + i, "7", "Clubs") for i in range(12)]
    shufs_yr = _build_crn_shuffles(st_yr, 4, allow_fast_cap=False)
    _, cp_yr, added_yr, _, _ = _rollout_remaining_blind(st_yr, "discard", None, (2, 3, 4, 5), shufs_yr, "Pair", st_yr.jokers)
    assert cp_yr == pytest.approx(1.0) and added_yr >= 700.0, (
        f"Followup discard must trigger Yorick +1.0x mid-blind to clear 700! Got cp={cp_yr}, added={added_yr}"
    )


def test_w12_review_fixes_bugs_1_to_5_and_polish(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 12 Review fixes: Vampire/DNA unstripped scoring, guaranteed clear > risky EV, Bones Bellman, House/Mark hidden, Acorn bounds, tie-break & Ramen/Seltzer."""
    import copy
    from balatro_ai.engine.cards import JokerCard
    from balatro_ai.engine.scorer import score_hand as _sc_rev
    from balatro_ai.solver.hand_rollout import _apply_play_joker_and_hand_updates
    from balatro_ai.solver.joker_order import (
        _count_joker_key_copies,
        choose_acorn_slot_order,
        fast_scoring_joker_order,
        filter_acorn_assignments_after_play,
        init_acorn_assignments,
        optimize_joker_order,
        optimize_play_and_joker_order,
        update_acorn_assignments_after_discard,
    )

    # --- Bug #1: Unstripped scoring subset for Vampire + DNA/Midas in rollout & Acorn sync ---
    # 1a. [Vampire, DNA] on enhanced Mult King: Vampire scales +0.1x AND strips card before DNA clones -> clone is unenhanced!
    st_vd = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_vd.hands_played = 0
    st_vd.hands_left = 4
    j_v1 = JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.0, "extra": 0.1})
    j_d1 = JokerCard(index=2, key="j_dna", name="DNA", rarity=3)
    st_vd.jokers = [j_v1, j_d1]
    k_mult = _card(1, "King", "Spades", enhancement="m_mult")
    res_vd = _sc_rev(st_vd, [k_mult], [], st_vd.jokers)
    assert res_vd.scoring_cards[0].enhancement == "none", "Sanity check: scorer strips res.scoring_cards copy"
    _, dna_c1, dna_cl1 = _apply_play_joker_and_hand_updates(
        st_vd, st_vd.jokers, res_vd, [k_mult],
        is_mouth=False, is_arm=False, ante=5, discards_left_base=3,
        remaining_total=1000.0, add_score=res_vd.expected_score,
        is_step0=True, primary_hand="High Card", used_jokers=st_vd.jokers,
    )
    assert j_v1.ability["x_mult"] == pytest.approx(1.1), f"Vampire must scale on unstripped played card, got {j_v1.ability}"
    assert dna_c1 == 1 and dna_cl1 is not None and dna_cl1.enhancement == "none", (
        f"[Vampire, DNA] must strip card before DNA clones, got {dna_cl1.enhancement if dna_cl1 else None}"
    )

    # 1b. [DNA, Vampire] on enhanced Mult King: DNA clones BEFORE Vampire strips -> clone keeps m_mult AND Vampire still scales!
    st_dv = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_dv.hands_played = 0
    st_dv.hands_left = 4
    j_d2 = JokerCard(index=1, key="j_dna", name="DNA", rarity=3)
    j_v2 = JokerCard(index=2, key="j_vampire", name="Vampire", rarity=2, ability={"x_mult": 1.0, "extra": 0.1})
    st_dv.jokers = [j_d2, j_v2]
    k_mult2 = _card(1, "King", "Spades", enhancement="m_mult")
    res_dv = _sc_rev(st_dv, [k_mult2], [], st_dv.jokers)
    _, dna_c2, dna_cl2 = _apply_play_joker_and_hand_updates(
        st_dv, st_dv.jokers, res_dv, [k_mult2],
        is_mouth=False, is_arm=False, ante=5, discards_left_base=3,
        remaining_total=1000.0, add_score=res_dv.expected_score,
        is_step0=True, primary_hand="High Card", used_jokers=st_dv.jokers,
    )
    assert j_v2.ability["x_mult"] == pytest.approx(1.1)
    assert dna_c2 == 1 and dna_cl2 is not None and dna_cl2.enhancement == "m_mult", (
        f"[DNA, Vampire] must clone m_mult before Vampire strips, got {dna_cl2.enhancement if dna_cl2 else None}"
    )

    # 1c. [Midas Mask, DNA] on unenhanced King: Midas turns King Gold before DNA clones -> clone is m_gold!
    st_md = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_md.hands_played = 0
    st_md.hands_left = 4
    j_m3 = JokerCard(index=1, key="j_midas_mask", name="Midas Mask", rarity=2)
    j_d3 = JokerCard(index=2, key="j_dna", name="DNA", rarity=3)
    st_md.jokers = [j_m3, j_d3]
    k_plain = _card(1, "King", "Hearts")
    res_md = _sc_rev(st_md, [k_plain], [], st_md.jokers)
    _, dna_c3, dna_cl3 = _apply_play_joker_and_hand_updates(
        st_md, st_md.jokers, res_md, [k_plain],
        is_mouth=False, is_arm=False, ante=5, discards_left_base=3,
        remaining_total=1000.0, add_score=res_md.expected_score,
        is_step0=True, primary_hand="High Card", used_jokers=st_md.jokers,
    )
    assert dna_c3 == 1 and dna_cl3 is not None and dna_cl3.enhancement == "m_gold"

    # 1d. Amber Acorn filter_acorn_assignments_after_play scales j_vampire on enhanced cards (WITHOUT Midas Mask)
    st_av = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_av.hands_left = 3
    j_v_ac = JokerCard(index=1, key="j_vampire", name="Vampire", rarity=2, sell_cost=4, ability={"x_mult": 1.5, "extra": 0.1})
    st_av.jokers = [JokerCard(index=1, hidden=True, sell_cost=4)]
    st_av.hand = [_card(1, "King", "Spades", enhancement="m_mult"), _card(2, "King", "Hearts", enhancement="m_bonus")]
    st_av_after = copy.copy(st_av)
    st_av_after.chips = 1000.0
    synced_av = filter_acorn_assignments_after_play(st_av, [1, 2], None, st_av_after, [(j_v_ac,)])
    assert synced_av[0][0].ability["x_mult"] == pytest.approx(1.7), (
        f"Acorn sync must scale Vampire on unstripped enhanced scoring cards (1.5 -> 1.7), got {synced_av[0][0].ability}"
    )

    # --- Bug #2: 100%-guaranteed clear (BP -> Cavendish) MUST beat higher-EV risky gamble (BP -> Bloodstone) ---
    st_b2 = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_b2.hands_left = 1
    st_b2.discards_left = 0
    st_b2.hands["Flush"] = HandInfo(name="Flush", level=5, chips=95, mult=12, l_chips=15, l_mult=2, played=15, visible=True)
    j_bp2 = JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3)
    j_cav2 = JokerCard(index=2, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3, "odds": 1000}})
    j_bs2 = JokerCard(index=3, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}})
    st_b2.jokers = [j_bp2, j_cav2, j_bs2]
    hearts_5 = [
        _card(1, "Ace", "Hearts"), _card(2, "King", "Hearts"), _card(3, "Queen", "Hearts"),
        _card(4, "Jack", "Hearts"), _card(5, "8", "Hearts"),
    ]
    st_b2.hand = list(hearts_5)
    r_bp_cav = _sc_rev(st_b2, hearts_5, [], [j_bp2, j_cav2, j_bs2])
    r_bp_bs = _sc_rev(st_b2, hearts_5, [], [j_cav2, j_bp2, j_bs2])
    # 1.25^5 = 3.05176 > 3.0 -> BP->Bloodstone has strictly HIGHER EV, while BP->Cavendish has higher guaranteed min_score!
    assert r_bp_bs.expected_score > r_bp_cav.expected_score
    assert r_bp_bs.min_score < 14000.0 <= r_bp_cav.min_score
    ord_jo2, res_jo2 = optimize_joker_order(st_b2, hearts_5, [], target_remaining=14000.0)
    assert res_jo2.min_score >= 14000.0, f"optimize_joker_order must choose 100% clear BP->Cavendish, got {ord_jo2} min={res_jo2.min_score}"
    _, ord_pjo2, res_pjo2 = optimize_play_and_joker_order(st_b2, hearts_5, [], target_remaining=14000.0)
    assert res_pjo2.min_score >= 14000.0, f"optimize_play_and_joker_order must choose 100% clear BP->Cavendish, got {ord_pjo2} min={res_pjo2.min_score}"
    # Also verify solve_hand with H=1, D=1 (take_exact path!) takes BP->Cavendish even though its EV is lower!
    st_b2.discards_left = 1
    st_b2.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=14000, mult=1.5, boss=False)
    st_b2.remaining_deck = [_card(20 + i, "2", "Spades") for i in range(10)]
    dec_b2 = solve_hand(st_b2)
    assert dec_b2.action == "play" and dec_b2.joker_order is not None
    chosen_j2 = [st_b2.jokers[idx - 1] for idx in dec_b2.joker_order]
    r_dec_b2 = _sc_rev(st_b2, [st_b2.hand[i - 1] for i in dec_b2.card_indices], [], chosen_j2)
    assert r_dec_b2.min_score >= 14000.0, f"solve_hand(H=1) must pick 100% clear BP->Cavendish over risky higher-EV BP->Bloodstone! Got {dec_b2}"

    # --- Bug #3: _pick_final_hand_play with Mr. Bones (Ante 8 Boss = p_bones first; Ante 1-7 = Bellman p_clear + 0.65*(p_bones-p_clear)) ---
    st_mb8 = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_mb8.hands_left = 1
    st_mb8.discards_left = 0
    st_mb8.blind = BlindInfo(key="bl_final_vessel", name="Violet Vessel", chips_needed=10000, mult=6.0, boss=True)
    st_mb8.hands["Four of a Kind"] = HandInfo(name="Four of a Kind", level=3, chips=120, mult=19, l_chips=30, l_mult=3, played=5, visible=True)
    st_mb8.hands["Flush"] = HandInfo(name="Flush", level=3, chips=70, mult=13, l_chips=15, l_mult=2, played=5, visible=True)
    st_mb8.jokers = [
        JokerCard(index=1, key="j_mr_bones", name="Mr. Bones", rarity=2),
        JokerCard(index=2, key="j_bloodstone", name="Bloodstone", rarity=2, ability={"extra": {"odds": 2, "Xmult": 1.5}}),
    ]
    st_mb8.hand = [
        _card(1, "King", "Spades"), _card(2, "King", "Clubs"), _card(3, "King", "Diamonds"), _card(4, "King", "Spades"),
        _card(5, "Ace", "Hearts"), _card(6, "Queen", "Hearts"), _card(7, "10", "Hearts"), _card(8, "9", "Hearts"), _card(9, "8", "Hearts"),
    ]
    r_4k_b3 = _sc_rev(st_mb8, st_mb8.hand[:4], st_mb8.hand[4:], st_mb8.jokers)
    r_fl_b3 = _sc_rev(st_mb8, st_mb8.hand[4:9], st_mb8.hand[:4], st_mb8.jokers)
    # 4oaK deterministic 3040 >= 2500 (P(bones)=1.0, P(clear)=0.0); Flush min=1534 < 2500, max=11648 >= 10000 (P(clear)~3%, P(bones)~81%)!
    assert r_4k_b3.min_score >= 2500.0 and r_4k_b3.max_score < 10000.0
    assert r_fl_b3.min_score < 2500.0 and r_fl_b3.max_score >= 10000.0
    dec_mb8 = solve_hand(st_mb8)
    assert dec_mb8.hand_name == "Four of a Kind", (
        f"Ante 8 Boss with Mr. Bones MUST pick 100% Bones-win 4oaK over 3% clear / 81% bones Flush! Got {dec_mb8}"
    )
    # Ante 5 same numbers: 4oaK Bellman = 0.65 > Flush Bellman (~0.03 + 0.65*0.78 = 0.54) -> still picks 4oaK!
    st_mb5 = copy.deepcopy(st_mb8)
    st_mb5.ante = 5
    st_mb5.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=10000, mult=1.5, boss=False)
    dec_mb5a = solve_hand(st_mb5)
    assert dec_mb5a.hand_name == "Four of a Kind", (
        f"Ante 5 Mr. Bones Bellman must prefer 0.65 guaranteed Bones save over ~0.54 risky Flush! Got {dec_mb5a}"
    )
    # Ante 5 with stronger Flush (needs only 1/5 Heart hit -> P(clear)~97%, P(bones)=100% -> Bellman ~0.99 > 0.65): MUST pick Flush!
    st_mb5.hands["Flush"] = HandInfo(name="Flush", level=8, chips=150, mult=40, l_chips=15, l_mult=2, played=5, visible=True)
    dec_mb5b = solve_hand(st_mb5)
    assert dec_mb5b.hand_name == "Flush", (
        f"Ante 5 Mr. Bones Bellman must pick ~97% clean-clear Flush (saving Bones!) over 0%-clear 4oaK! Got {dec_mb5b}"
    )

    # --- Bug #4: fast_scoring_joker_order on all-hidden hand (The House -> full_deck; The Mark -> hidden faces) ---
    st_house = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_house.blind = BlindInfo(key="bl_house", name="The House", chips_needed=50000, mult=2.0, boss=True)
    st_house.hand = [PlayingCard(index=i + 1, rank="2", suit="Spades", hidden=True) for i in range(8)]
    st_house.full_deck = [_card(100 + i, "King", "Spades") for i in range(30)]
    st_house.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_baron", name="Baron", rarity=3, ability={"extra": 1.5}),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
    ]
    ord_house = fast_scoring_joker_order(st_house)
    bp_h_idx = next(i for i, j in enumerate(ord_house) if j.key == "j_blueprint")
    assert bp_h_idx + 1 < len(ord_house) and ord_house[bp_h_idx + 1].key == "j_baron", (
        f"The House all-hidden hand must fall back to full_deck (Kings -> BP copies Baron), got {[j.key for j in ord_house]}"
    )

    st_mark = base_state(deck="b_yellow", ante=5, money=10, stake=8)
    st_mark.blind = BlindInfo(key="bl_mark", name="The Mark", chips_needed=50000, mult=2.0, boss=True)
    st_mark.hand = [PlayingCard(index=i + 1, rank="2", suit="Spades", hidden=True) for i in range(6)]
    st_mark.full_deck = [_card(100 + i, "2", "Spades") for i in range(30)]
    st_mark.jokers = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_photograph", name="Photograph", rarity=1, ability={"extra": 2}),
        JokerCard(index=3, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
    ]
    ord_mark = fast_scoring_joker_order(st_mark)
    bp_m_idx = next(i for i, j in enumerate(ord_mark) if j.key == "j_blueprint")
    assert bp_m_idx + 1 < len(ord_mark) and ord_mark[bp_m_idx + 1].key == "j_photograph", (
        f"The Mark all-hidden hand must keep in_hand=True and count hidden cards as faces (BP -> Photo), got {[j.key for j in ord_mark]}"
    )

    # --- Bug #5: Acorn mismatched-length assignments & invalid joker_order bounds safety ---
    st_ac_safe = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_ac_safe.jokers = [
        JokerCard(index=1, hidden=True, edition="polychrome", sell_cost=4),
        JokerCard(index=2, hidden=True, edition="holo", sell_cost=2),
    ]
    st_ac_safe.hand = [_card(1, "King", "Spades"), _card(2, "King", "Hearts")]
    # Mismatched len=1 assignment must be filtered out instead of raising IndexError; edition fallback moves Polychrome right!
    ord_safe = choose_acorn_slot_order(st_ac_safe, [(JokerCard(index=1, key="j_joker", name="Joker"),)])
    assert ord_safe == [2, 1], f"Mismatched assignment must fall back safely to edition order [2, 1], got {ord_safe}"
    # Out-of-range joker_order=[1, 99] in filter_acorn_assignments_after_play must NOT raise IndexError!
    assns_safe = [
        (
            JokerCard(index=1, key="j_cavendish", name="Cavendish", rarity=1, ability={"extra": {"Xmult": 3, "odds": 1000}}),
            JokerCard(index=2, key="j_joker", name="Joker", rarity=1, ability={"mult": 4}),
        ),
    ]
    st_ac_after = copy.copy(st_ac_safe)
    st_ac_after.chips = 500.0
    res_safe = filter_acorn_assignments_after_play(st_ac_safe, [1, 2], [1, 99], st_ac_after, assns_safe)
    assert len(res_safe) == 1

    # --- Med #7, #8, #9: eff_util tie-break on floored 100% clears, Acorn hands_left preservation, Ramen Xmult fallback, Seltzer alias ---
    # Med #7: Two 100%-clear plays at Ante 6 both floored at eff_rank=0.975 (util=0.90 vs util=0.70, worse play has higher mean_added) -> pick util=0.90!
    st_m7 = base_state(deck="b_yellow", ante=6, money=10, stake=8)
    st_m7.hands_left = 3
    st_m7.discards_left = 1
    st_m7.blind = BlindInfo(key="bl_big", name="Big Blind", chips_needed=5000, mult=1.5, boss=False)
    st_m7.hand = [
        _card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts"),
        _card(3, "King", "Clubs"), _card(4, "King", "Diamonds"), _card(5, "9", "Spades"),
    ]
    st_m7.remaining_deck = [_card(20 + i, "7", "Clubs") for i in range(10)]

    def _mock_m7(eval_state, action_type, p_tuple, d_idxs, shuffles, primary_hand, opt_jokers, **kwargs):
        if action_type == "play":
            if p_tuple[3].hand_name == "Two Pair":
                # Higher overkill chips (mean_added) but heavier penalty (e.g. resets Obelisk -> util=0.70)
                return (0.70, 1.0, 9000.0, 9000.0, 0.0)
            # Clean Pair: lower overkill chips, much less penalty (util=0.90)
            return (0.90, 1.0, 6000.0, 6000.0, 0.0)
        return (0.60, 0.90, 5000.0, 5000.0, 0.0)

    monkeypatch.setattr(hand_solver, "_rollout_remaining_blind", _mock_m7)
    dec_m7 = solve_hand(st_m7)
    assert dec_m7.action == "play" and dec_m7.hand_name != "Two Pair", (
        f"Tie between floored 100%-clear actions must break by eff_util_val (0.90 > 0.70), not mean_added! Got {dec_m7}"
    )
    monkeypatch.undo()

    # Med #8a: choose_acorn_slot_order preserves hands_left=4 so dormant Acrobat does NOT hijack Slot 0 from active Cavendish!
    st_ac_h4 = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    st_ac_h4.hands_left = 4
    st_ac_h4.discards_left = 2
    st_ac_h4.hand = [_card(1, "Ace", "Spades"), _card(2, "Ace", "Hearts")]
    known_h4 = [
        JokerCard(index=1, key="j_brainstorm", name="Brainstorm", rarity=3, sell_cost=5),
        JokerCard(index=2, key="j_acrobat", name="Acrobat", rarity=2, sell_cost=3, ability={"extra": 3}),
        JokerCard(index=3, key="j_cavendish", name="Cavendish", rarity=1, sell_cost=2, ability={"extra": {"Xmult": 3, "odds": 1000}}),
    ]
    st_ac_h4.jokers = [JokerCard(index=i + 1, hidden=True, sell_cost=j.sell_cost) for i, j in enumerate(known_h4)]
    ord_h4 = choose_acorn_slot_order(st_ac_h4, init_acorn_assignments(st_ac_h4.jokers, known_h4))
    assert ord_h4 is not None and ord_h4[0] == 3, (
        f"On Hand 1 of 4, active Cavendish (3) must take Slot 0 for Brainstorm, not dormant Acrobat (2)! Got {ord_h4}"
    )

    # Med #8b: update_acorn_assignments_after_discard Ramen falls back to ab["Xmult"]
    st_rm = base_state(deck="b_yellow", ante=8, money=10, stake=8)
    j_rm = JokerCard(index=1, key="j_ramen", name="Ramen", rarity=2, ability={"Xmult": 1.85})
    st_rm.jokers = [JokerCard(index=1, hidden=True)]
    upd_rm = update_acorn_assignments_after_discard(st_rm, [(j_rm,)], [_card(1, "2", "Spades"), _card(2, "3", "Clubs"), _card(3, "4", "Hearts")])
    assert upd_rm[0][0].ability["x_mult"] == pytest.approx(1.82)
    assert upd_rm[0][0].ability["Xmult"] == pytest.approx(1.82)

    # Med #9: j_seltzer alias accepted alongside j_selzer
    j_sz_alias = [
        JokerCard(index=1, key="j_blueprint", name="Blueprint", rarity=3),
        JokerCard(index=2, key="j_seltzer", name="Seltzer", rarity=2, ability={"extra": 5}),
    ]
    assert _count_joker_key_copies(j_sz_alias, "j_selzer") == 2
    assert _count_joker_key_copies(j_sz_alias, "j_seltzer") == 2









