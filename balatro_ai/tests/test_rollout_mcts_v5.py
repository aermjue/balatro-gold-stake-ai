"""Comprehensive CPU unit & integration tests for V5 Imagined-Future MCTS (`solver_v5.rollout_mcts`)."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, JokerCard, PlayingCard, ShopItem
from balatro_ai.sim.env import HeadlessBalatroClient
from balatro_ai.solver_v2.transitions import BlindDecision, ConsumableAction, ShopDecision
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    ACT_TYPE_MAP,
    A_MAX_V4,
    DEC_CTX_V4,
    ActionSlot,
    enumerate_macro_actions_v4,
)
from balatro_ai.solver_v4.net_v4 import load_v4_model
from balatro_ai.solver_v4.search_v4 import V4SearchResult, V4SolverContext
from balatro_ai.solver_v5.rollout_mcts import (
    MCTSConfig,
    exec_macro_slot,
    maybe_refine_v4_decision,
    reconstruct_client_from_gamestate,
    run_lockstep_paired_rollouts,
    should_trigger_rollout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V4_DEEP128_CKPT = REPO_ROOT / "balatro_ai" / "solver_v4" / "checkpoints" / "v4_gold_iter3_clean_v4_deep128.pt"


def _make_shop_state(seed: str = "V5_TEST_SHOP") -> tuple[HeadlessBalatroClient, GameState]:
    cli = HeadlessBalatroClient(seed=seed, keyed_rng=False)
    st = cli.start_run(deck="b_yellow", stake=8, seed=seed)
    cli._state_name = "SHOP"
    cli._round = 1
    cli._money = 20
    cli._populate_shop(is_reroll=False)
    return cli, cli.get_state()


def _make_dummy_v4_res(
    slots: List[ActionSlot],
    q_blend: Dict[int, float],
    q_tree: Optional[Dict[int, float]] = None,
    q_neural: Optional[Dict[int, float]] = None,
    chosen_idx: Optional[int] = None,
    phase: str = "SHOP",
) -> V4SearchResult:
    qb = np.full(A_MAX_V4, -1.0, dtype=np.float32)
    qt = np.full(A_MAX_V4, -1.0, dtype=np.float32)
    qn = np.full(A_MAX_V4, -1.0, dtype=np.float32)
    for k, v in q_blend.items():
        qb[k] = float(v)
        qt[k] = float((q_tree or q_blend).get(k, v))
        qn[k] = float((q_neural or q_blend).get(k, v))
    if chosen_idx is None:
        chosen_idx = max(q_blend, key=lambda k: (q_blend[k], -k))
    return V4SearchResult(
        phase=phase,
        chosen_slot_idx=chosen_idx,
        decision=slots[chosen_idx].decision,
        slots=slots,
        dec_ctx=np.zeros(DEC_CTX_V4, dtype=np.float32),
        act_ints=np.zeros((A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
        act_nums=np.zeros((A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
        q_tree=qt,
        q_neural=qn,
        q_blend=qb,
        log_pi_old=np.zeros(A_MAX_V4, dtype=np.float32),
        pi_search=np.zeros(A_MAX_V4, dtype=np.float32),
        v_fast=float(qb[chosen_idx]),
        v_shop=float(qb[chosen_idx]),
        v_search=float(qb[chosen_idx]),
    )


def test_reconstruct_getter_parity_stickers_vouchers_and_raw() -> None:
    cli = HeadlessBalatroClient(seed="PARITY_SRC", keyed_rng=True)
    cli.start_run(deck="b_yellow", stake=8, seed="PARITY_SRC")
    # Apply vouchers & complex jokers/consumables/manacle/ecto/raw counters
    cli._apply_voucher("v_grabber")
    cli._apply_voucher("v_wasteful")
    cli._apply_voucher("v_clearance_sale")
    cli._apply_voucher("v_reroll_surplus")
    cli._add_joker("j_juggler", edition="negative", eternal=True)
    cli._add_joker("j_troubadour", perishable=True, perish_tally=3)
    cli._add_joker("j_turtle_bean", rental=True, ability={"h_size": 4})
    cli._add_joker("j_stuntman")
    cli._add_joker("j_merry_andy")
    cli._add_joker("j_drunkard")
    cli._add_joker("j_to_the_moon", edition="negative")
    cli._add_consumable("c_hermit", edition="negative")
    cli._add_consumable("c_mercury")
    cli._cons_extra_value[cli._consumables[1].sort_id] = 3
    cli._recalc_consumable_cost_and_sell(cli._consumables[1])
    cli._ectoplasm_uses = 2
    cli._unused_discards = 7
    cli._gros_michel_extinct = True
    cli._blind = BlindInfo(key="bl_manacle", name="The Manacle", chips_needed=1000, mult=2.0, disabled=False, boss=True)
    cli._state_name = "SHOP"
    cli._money = 35
    cli._populate_shop(is_reroll=False)
    orig = cli.get_state()

    rec_cli = reconstruct_client_from_gamestate(orig, "IMAGINED_PARITY_1", seen_bosses=["bl_hook"])
    rec = rec_cli.get_state()

    assert rec.joker_slots == orig.joker_slots
    assert rec.consumable_slots == orig.consumable_slots
    assert rec.hand_size == orig.hand_size
    assert rec.base_hands == orig.base_hands
    assert rec.base_discards == orig.base_discards
    assert rec.interest_amount == orig.interest_amount
    assert rec.ecto_minus == orig.ecto_minus
    assert rec.vouchers == orig.vouchers
    assert rec.money == orig.money
    assert rec.reroll_cost == orig.reroll_cost
    assert rec.raw["unused_discards"] == 7
    assert rec.raw["gros_michel_extinct"] is True
    assert rec_cli._discount_percent == 25
    assert rec_cli._base_reroll_cost == 3
    assert "bl_hook" in rec_cli._used_bosses
    assert rec.jokers[0].eternal and rec.jokers[0].edition == "negative"
    assert rec.jokers[1].perishable and rec.jokers[1].perish_tally == 3
    assert rec.jokers[2].rental
    assert rec_cli._cons_extra_value.get(rec.consumables[1].sort_id) == 3

    # Verify buying a new voucher succeeds (`_vouchers` must remain a list supporting `.append()`).
    rec_cli._apply_voucher("v_seed_money")
    assert "v_seed_money" in rec_cli._vouchers
    assert rec_cli._interest_cap == 50


def test_reconstruct_live_stripped_sort_id_aliasing_post_boss_and_pack_shelf() -> None:
    # 1. Stripped sort_id=0 aliasing: c_hanged_man & c_chariot MUST mutate `_full_deck`
    cli = HeadlessBalatroClient(seed="ALIAS_SRC", keyed_rng=True)
    cli.start_run(deck="b_yellow", stake=8, seed="ALIAS_SRC")
    cli.select_blind()
    cli._add_consumable("c_hanged_man")
    cli._add_consumable("c_chariot")
    st = copy.deepcopy(cli.get_state())
    for c in st.full_deck:
        c.sort_id = 0
    for c in st.hand:
        c.sort_id = 0

    rec_cli = reconstruct_client_from_gamestate(st, "ALIAS_IMG")
    assert len(rec_cli._hand) == len(st.hand)
    assert len(rec_cli._hand) + len(rec_cli._draw_pile) == len(rec_cli._full_deck)
    full_ids = {id(c) for c in rec_cli._full_deck}
    assert all(id(hc) in full_ids for hc in rec_cli._hand)

    n0 = len(rec_cli._full_deck)
    rec_cli.use_consumable(1, [1, 2])  # c_hanged_man destroys 2 cards
    assert len(rec_cli._full_deck) == n0 - 2
    target_card = rec_cli._hand[0]
    rec_cli.use_consumable(1, [1])  # c_chariot makes hand[0] Steel
    assert target_card.enhancement == "m_steel"
    assert any(fc is target_card and fc.enhancement == "m_steel" for fc in rec_cli._full_deck)

    # 2. Live Post-Boss empty blind_choices legal roll while preserving current shop_vouchers
    _, shop_st = _make_shop_state("POST_BOSS_SRC")
    assert len(shop_st.shop_vouchers) >= 1
    orig_v_key = shop_st.shop_vouchers[0].key
    pb_st = copy.deepcopy(shop_st)
    pb_st.blind_choices = {}
    pb_cli = reconstruct_client_from_gamestate(pb_st, "POST_BOSS_IMG")
    assert pb_cli._blind_choices["Boss"]["key"]
    assert len(pb_cli._shop_vouchers) == len(shop_st.shop_vouchers)
    assert pb_cli._shop_vouchers[0].key == orig_v_key
    assert pb_cli._current_ante_voucher == orig_v_key

    # 3. PACK shelf restoration: in_shop_pack=True restores shop shelf; in_shop_pack=False returns to BLIND_SELECT
    pk_cli_src, _ = _make_shop_state("PACK_SHELF_SRC")
    rem_j = copy.deepcopy(pk_cli_src._shop_jokers)
    rem_v = copy.deepcopy(pk_cli_src._shop_vouchers)
    rem_b = copy.deepcopy(pk_cli_src._shop_boosters[1:])
    pk_st = pk_cli_src.buy_card("boosters", 1)
    # Simulate live bridge stripping shop shelf while inside PACK
    pk_st_stripped = copy.deepcopy(pk_st)
    pk_st_stripped.shop_jokers, pk_st_stripped.shop_vouchers, pk_st_stripped.shop_boosters = [], [], []

    c_shop = reconstruct_client_from_gamestate(
        pk_st_stripped, "PK_SHOP", in_shop_pack=True, shop_shelf_override=(rem_j, rem_v, rem_b)
    )
    after_shop = c_shop.pack_skip()
    assert after_shop.state_name == "SHOP"
    assert [x.key for x in after_shop.shop_jokers] == [x.key for x in rem_j]
    assert [x.key for x in after_shop.shop_vouchers] == [x.key for x in rem_v]
    assert [x.key for x in after_shop.shop_boosters] == [x.key for x in rem_b]

    c_skip = reconstruct_client_from_gamestate(pk_st_stripped, "PK_SKIP", in_shop_pack=False)
    after_skip = c_skip.pack_skip()
    assert after_skip.state_name == "BLIND_SELECT"


def test_exec_macro_slot_covers_all_17_action_types() -> None:
    executed: set[int] = set()

    # SHOP actions: buy_joker, swap_joker, buy_voucher, buy_booster, buy_and_use_cons,
    # hold_cons, buy_playing_card, use_held_cons, sell_held_cons, sell_joker, reroll, next_round
    cli, _ = _make_shop_state("EXEC17_SHOP")
    cli._money = 100
    cli._joker_slots = 2
    cli._add_joker("j_joker")
    cli._add_joker("j_greedy_joker")
    cli._add_consumable("c_hermit")
    cli._add_consumable("c_chariot")
    cli._shop_jokers = [
        ShopItem(1, 501, "j_lusty_joker", "Joker", "Lusty Joker", 5),
        ShopItem(2, 502, "c_mercury", "Planet", "Mercury", 3, can_buy_and_use=True),
        ShopItem(3, 503, "c_justice", "Tarot", "Justice", 3),
        ShopItem(4, 504, "card_as", "Default", "Ace of Spades", 1, card=cli._make_card(14, "Spades")),
    ]
    st = cli.get_state()
    sb, pc = set(), {}

    # 1. swap_joker (slot full -> sell index 1 then buy sort_id 501)
    c1 = reconstruct_client_from_gamestate(st, "EX_SWAP")
    sw_dec = ShopDecision("sell_joker", "", 1, "swap", 501, "j_lusty_joker")
    st_sw = exec_macro_slot(c1, st, ActionSlot(0, ACT_TYPE_MAP["swap_joker"], sw_dec, True, True, False, "swap"), set(), {})
    assert any(j.key == "j_lusty_joker" for j in st_sw.jokers)
    executed.add(ACT_TYPE_MAP["swap_joker"])

    # 2. sell_joker
    c2 = reconstruct_client_from_gamestate(st, "EX_SELLJ")
    st_sj = exec_macro_slot(c2, st, ActionSlot(0, ACT_TYPE_MAP["sell_joker"], ShopDecision("sell_joker", "", 1), True, True, False, "sj"), set(), {})
    assert len(st_sj.jokers) == 1
    executed.add(ACT_TYPE_MAP["sell_joker"])

    # 3. buy_joker (after freeing a slot)
    st_bj = exec_macro_slot(c2, st_sj, ActionSlot(0, ACT_TYPE_MAP["buy_joker"], ShopDecision("buy_joker", "jokers", 1), True, True, False, "bj"), sb, pc)
    assert any(j.key == "j_lusty_joker" for j in st_bj.jokers)
    executed.add(ACT_TYPE_MAP["buy_joker"])

    # 4. buy_and_use_cons
    c3 = reconstruct_client_from_gamestate(st, "EX_BUC")
    st_buc = exec_macro_slot(c3, st, ActionSlot(0, ACT_TYPE_MAP["buy_and_use_cons"], ShopDecision("buy_and_use", "jokers", 2), True, True, False, "buc"), set(), {})
    assert st_buc.hands["Pair"].level == 2
    executed.add(ACT_TYPE_MAP["buy_and_use_cons"])

    # 5. hold_cons (after selling a held consumable to free slot)
    c4 = reconstruct_client_from_gamestate(st, "EX_HC")
    st_sc = exec_macro_slot(c4, st, ActionSlot(0, ACT_TYPE_MAP["sell_held_cons"], ShopDecision("sell_consumable", "", 2), True, True, False, "sc"), set(), {})
    assert len(st_sc.consumables) == 1
    executed.add(ACT_TYPE_MAP["sell_held_cons"])
    st_hc = exec_macro_slot(c4, st_sc, ActionSlot(0, ACT_TYPE_MAP["hold_cons"], ShopDecision("buy_joker", "jokers", 3, "hold c_justice"), True, True, False, "hc"), set(), pc)
    assert any(c.key == "c_justice" for c in st_hc.consumables)
    assert pc.get("c_justice", 0) == 1
    executed.add(ACT_TYPE_MAP["hold_cons"])

    # 6. use_held_cons (c_hermit)
    st_uhc = exec_macro_slot(c4, st_hc, ActionSlot(0, ACT_TYPE_MAP["use_held_cons"], ShopDecision("use_consumable", "", 1), True, True, False, "uhc"), set(), {})
    assert st_uhc.money > st_hc.money
    executed.add(ACT_TYPE_MAP["use_held_cons"])

    # 7. buy_playing_card
    c5 = reconstruct_client_from_gamestate(st, "EX_BPC")
    st_bpc = exec_macro_slot(c5, st, ActionSlot(0, ACT_TYPE_MAP["buy_playing_card"], ShopDecision("buy_joker", "jokers", 4), True, True, False, "bpc"), set(), {})
    assert len(st_bpc.full_deck) == len(st.full_deck) + 1
    executed.add(ACT_TYPE_MAP["buy_playing_card"])

    # 8. buy_voucher
    c6 = reconstruct_client_from_gamestate(st, "EX_BV")
    st_bv = exec_macro_slot(c6, st, ActionSlot(0, ACT_TYPE_MAP["buy_voucher"], ShopDecision("buy_voucher", "vouchers", 1), True, True, False, "bv"), set(), {})
    assert len(st_bv.vouchers) == len(st.vouchers) + 1
    executed.add(ACT_TYPE_MAP["buy_voucher"])

    # 9. reroll
    c7 = reconstruct_client_from_gamestate(st, "EX_RR")
    st_rr = exec_macro_slot(c7, st, ActionSlot(0, ACT_TYPE_MAP["reroll"], ShopDecision("reroll"), True, True, True, "rr"), set(), {})
    assert st_rr.money < st.money
    executed.add(ACT_TYPE_MAP["reroll"])

    # 10. buy_booster + 11. pack_select (with lazy target pick on Arcana!) + 12. pack_skip
    c8 = reconstruct_client_from_gamestate(st, "EX_BB")
    st_bb = exec_macro_slot(c8, st, ActionSlot(0, ACT_TYPE_MAP["buy_booster"], ShopDecision("buy_booster", "boosters", 1), True, True, True, "bb"), set(), {})
    assert "PACK" in st_bb.state_name or "BOOSTER" in st_bb.state_name
    executed.add(ACT_TYPE_MAP["buy_booster"])
    st_pskip = exec_macro_slot(c8, st_bb, ActionSlot(0, ACT_TYPE_MAP["pack_skip"], ConsumableAction("pack_skip"), True, True, False, "pskip"), set(), {})
    assert st_pskip.state_name == "SHOP"
    executed.add(ACT_TYPE_MAP["pack_skip"])

    c_arc = reconstruct_client_from_gamestate(st, "EX_ARC")
    c_arc._open_booster("p_arcana_normal_1")
    c_arc._pack_cards = [c_arc._make_pack_consumable_entry(1, "c_chariot", "Tarot")]
    st_arc = c_arc.get_state()
    assert len(st_arc.hand) >= 1
    st_psel = exec_macro_slot(
        c_arc,
        st_arc,
        ActionSlot(0, ACT_TYPE_MAP["pack_select"], ConsumableAction("pack_select", 1, None), True, True, False, "psel", meta={"pack_card": st_arc.pack_cards[0]}),
        set(),
        {},
    )
    assert any(c.enhancement == "m_steel" for c in st_psel.full_deck)
    executed.add(ACT_TYPE_MAP["pack_select"])

    # 13. next_round -> BLIND_SELECT -> 14. reroll_boss, 15. skip_blind, 16. select_blind
    c9 = reconstruct_client_from_gamestate(st, "EX_BS")
    c9._apply_voucher("v_directors_cut")
    st_bs = exec_macro_slot(c9, c9.get_state(), ActionSlot(0, ACT_TYPE_MAP["next_round"], ShopDecision("next_round"), True, True, False, "nr"), set(), {})
    assert st_bs.state_name == "BLIND_SELECT"
    executed.add(ACT_TYPE_MAP["next_round"])

    old_boss = st_bs.blind_choices["Boss"]["key"]
    st_rb = exec_macro_slot(c9, st_bs, ActionSlot(0, ACT_TYPE_MAP["reroll_boss"], BlindDecision("reroll_boss"), True, True, True, "rb"), set(), {})
    assert st_rb.blind_choices["Boss"]["key"] != old_boss
    executed.add(ACT_TYPE_MAP["reroll_boss"])

    c10 = reconstruct_client_from_gamestate(st_bs, "EX_SKIP")
    st_sk = exec_macro_slot(c10, st_bs, ActionSlot(0, ACT_TYPE_MAP["skip_blind"], BlindDecision("skip_blind"), True, True, True, "sk"), set(), {})
    assert st_sk.skips == st_bs.skips + 1
    executed.add(ACT_TYPE_MAP["skip_blind"])

    c11 = reconstruct_client_from_gamestate(st_bs, "EX_SEL")
    st_sel = exec_macro_slot(c11, st_bs, ActionSlot(0, ACT_TYPE_MAP["select_blind"], BlindDecision("select_blind"), True, True, False, "sel"), set(), {})
    assert st_sel.state_name == "SELECTING_HAND"
    executed.add(ACT_TYPE_MAP["select_blind"])

    expected_all = {v for k, v in ACT_TYPE_MAP.items() if k != "PAD"}
    assert executed == expected_all

    # Graceful error fallback on malformed slot (never crashes rollout)
    c_bad = reconstruct_client_from_gamestate(st, "EX_BAD")
    bad_slot = ActionSlot(0, 999, None, True, True, False, "unknown")
    st_bad = exec_macro_slot(c_bad, st, bad_slot, set(), {})
    assert st_bad.state_name == "BLIND_SELECT"


def test_real_v4_deep128_lockstep_rollout_zero_rng_leak_and_buffoon_preference() -> None:
    assert V4_DEEP128_CKPT.exists(), f"Missing checkpoint: {V4_DEEP128_CKPT}"
    model, _ = load_v4_model(V4_DEEP128_CKPT, device="cpu")

    # Build clean A1 R1 Shop ($16, 0 jokers, guaranteed Buffoon Pack on shelf)
    outer_cli = HeadlessBalatroClient(seed="OUTER_REAL_SEED_99", keyed_rng=False)
    outer_cli.start_run(deck="b_yellow", stake=8, seed="OUTER_REAL_SEED_99")
    outer_cli._round = 1
    outer_cli._money = 16
    outer_cli._blind_on_deck = "Big"
    outer_cli._blind_choices["Small"]["state"] = "Defeated"
    outer_cli._blind_choices["Big"]["state"] = "Select"
    outer_cli._state_name = "SHOP"
    outer_cli._populate_shop(is_reroll=False)
    # Ensure shelf has weak/irrelevant single jokers vs guaranteed Buffoon Pack ($4) so Buffoon clearly beats next_round
    outer_cli._shop_jokers = [
        ShopItem(1, 901, "j_seance", "Joker", "Seance", 6),
        ShopItem(2, 902, "j_flower_pot", "Joker", "Flower Pot", 6),
    ]
    assert any("buffoon" in b.key for b in outer_cli._shop_boosters)
    st = outer_cli.get_state()

    slots = enumerate_macro_actions_v4(st, phase="SHOP", allow_sells=True)
    idx_nr = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["next_round"])
    idx_buf = next(
        i
        for i, sl in enumerate(slots)
        if sl.act_type == ACT_TYPE_MAP["buy_booster"] and "buffoon" in str(sl.meta.get("booster").key)
    )
    idx_rr = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["reroll"])
    cands = [idx_nr, idx_buf, idx_rr]

    rng_before = outer_cli._rng.getstate()
    fast_sim_before = os.environ.get("BALATRO_AI_FAST_SIM")
    rl_fast_before = os.environ.get("BALATRO_AI_RL_FAST")

    q_mcts, se_map, diag = run_lockstep_paired_rollouts(
        st,
        slots,
        cands,
        model,
        M=4,
        horizon_antes=2,
        combat_n=4,
        leaf_combat_n=8,
        base_seed=4242,
    )

    # Zero RNG & env leakage!
    assert outer_cli._rng.getstate() == rng_before
    assert os.environ.get("BALATRO_AI_FAST_SIM") == fast_sim_before
    assert os.environ.get("BALATRO_AI_RL_FAST") == rl_fast_before

    # Finite bounds & telemetry
    assert diag["K"] == 3 and diag["M"] == 4 and diag["nn_batches"] >= 1
    for a in cands:
        assert math.isfinite(q_mcts[a]) and 0.0 <= q_mcts[a] <= 1.0
        assert math.isfinite(se_map[a]) and se_map[a] >= 0.0
    assert se_map[idx_nr] == 0.0

    # Paired-CRN determinism check
    q_mcts2, se_map2, _ = run_lockstep_paired_rollouts(
        st, slots, cands, model, M=4, horizon_antes=2, combat_n=4, leaf_combat_n=8, base_seed=4242
    )
    assert q_mcts == q_mcts2 and se_map == se_map2

    # On A1 R1 ($16, 0 jokers), opening the $4 Buffoon Pack must outperform skipping straight to next_round!
    assert q_mcts[idx_buf] > q_mcts[idx_nr], f"Expected Buffoon ({q_mcts[idx_buf]:.4f}) > next_round ({q_mcts[idx_nr]:.4f})"


def test_should_trigger_and_maybe_refine_override_and_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    _, st = _make_shop_state("TRIG_TEST")
    slots = enumerate_macro_actions_v4(st, phase="SHOP", allow_sells=True)
    idx_nr = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["next_round"])
    idx_bb = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["buy_booster"] and sl.legal)
    idx_rr = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["reroll"] and sl.legal)
    cfg = MCTSConfig(m_rollouts=8, top_k=3, max_calls_per_game=2, se_mult=0.50, prior_m=4.0)

    # 1. Close exit gap triggers
    res_close = _make_dummy_v4_res(slots, {idx_nr: 0.50, idx_bb: 0.49, idx_rr: 0.45})
    trig, cands = should_trigger_rollout(res_close, st, cfg)
    assert trig and cands[0] == idx_nr and idx_bb in cands

    # 2. Extreme v_best outside [min_v, max_v] does NOT trigger
    res_hi = _make_dummy_v4_res(slots, {idx_nr: 0.97, idx_bb: 0.965, idx_rr: 0.95})
    assert should_trigger_rollout(res_hi, st, cfg) == (False, [])

    # 3. Tree vs neural conflict triggers
    res_conf = _make_dummy_v4_res(
        slots,
        q_blend={idx_bb: 0.52, idx_rr: 0.505, idx_nr: 0.40},
        q_tree={idx_bb: 0.55, idx_rr: 0.48, idx_nr: 0.40},
        q_neural={idx_bb: 0.48, idx_rr: 0.54, idx_nr: 0.40},
    )
    trig_c, cands_c = should_trigger_rollout(res_conf, st, cfg)
    assert trig_c and idx_bb in cands_c and idx_rr in cands_c

    # 3b. Eternal/swap pivot triggers at wider pivot_gap_thr (0.035 * w_v) even when exit_slot not in Top-2 & tree==neural
    et_item = ShopItem(1, 777, "j_joker", "Joker", "Joker", 2, eternal=True)
    et_slots = [
        ActionSlot(0, ACT_TYPE_MAP["next_round"], ShopDecision("next_round"), True, True, False, "nr"),
        ActionSlot(1, ACT_TYPE_MAP["buy_joker"], ShopDecision("buy_joker", "jokers", 1), True, True, False, "bj_et", meta={"item": et_item}),
        ActionSlot(2, ACT_TYPE_MAP["buy_booster"], ShopDecision("buy_booster", "boosters", 1), True, True, True, "bb"),
    ]
    res_et = _make_dummy_v4_res(et_slots, {1: 0.50, 2: 0.47, 0: 0.30})
    trig_et, cands_et = should_trigger_rollout(res_et, st, cfg)
    assert trig_et and cands_et[0] == 1 and 2 in cands_et

    # 4. Call cap & rolled_shelves gating
    assert should_trigger_rollout(res_close, st, cfg, calls_used=2) == (False, [])
    assert should_trigger_rollout(res_close, st, cfg, shelf_key="S1", rolled_shelves={"S1"}) == (False, [])

    # 5. maybe_refine_v4_decision switches when Q_mcts[a_k] - Q_mcts[a_0] > se_mult * SE_k
    ctx = V4SolverContext(eval_mode=True)
    rolled: set[Any] = set()

    def _fake_rollout_win(*args: Any, **kwargs: Any):
        return {idx_nr: 0.45, idx_bb: 0.62, idx_rr: 0.44}, {idx_nr: 0.0, idx_bb: 0.05, idx_rr: 0.05}, {"elapsed_ms": 1.0}

    monkeypatch.setattr("balatro_ai.solver_v5.rollout_mcts.run_lockstep_paired_rollouts", _fake_rollout_win)
    new_res, fired, diag = maybe_refine_v4_decision(st, ctx, res_close, cfg, shelf_key="SH_1", rolled_shelves=rolled, calls_used=0)
    assert fired and diag["overrode"]
    assert new_res.chosen_slot_idx == idx_bb
    assert "SH_1" in rolled

    # Same shelf_key must NOT re-trigger
    same_res, fired2, _ = maybe_refine_v4_decision(st, ctx, res_close, cfg, shelf_key="SH_1", rolled_shelves=rolled, calls_used=1)
    assert (not fired2) and same_res.chosen_slot_idx == idx_nr

    # Noisy challenger with Q_mcts[a_k] - Q_mcts[a_0] <= se_mult * SE_k must NOT override
    def _fake_rollout_noisy(*args: Any, **kwargs: Any):
        return {idx_nr: 0.50, idx_bb: 0.52, idx_rr: 0.48}, {idx_nr: 0.0, idx_bb: 0.10, idx_rr: 0.10}, {"elapsed_ms": 1.0}

    monkeypatch.setattr("balatro_ai.solver_v5.rollout_mcts.run_lockstep_paired_rollouts", _fake_rollout_noisy)
    keep_res, fired3, diag3 = maybe_refine_v4_decision(st, ctx, res_close, cfg, shelf_key="SH_2", rolled_shelves=rolled, calls_used=1)
    assert fired3 and (not diag3["overrode"])
    assert keep_res.chosen_slot_idx == idx_nr


def test_regression_empty_hand_selecting_hand_terminates_dead() -> None:
    """Blocking #1: empty-hand SELECTING_HAND must terminate cleanly as dead (0.0), never infinite-loop."""
    from balatro_ai.solver_v5.rollout_mcts import _RolloutTraj, _advance_combat_and_eval

    cli = HeadlessBalatroClient(seed="EMPTY_HAND_REG", keyed_rng=True)
    cli.start_run(deck="b_yellow", stake=8, seed="EMPTY_HAND_REG")
    cli.select_blind()
    cli._hand = []
    cli._draw_pile = []
    st = cli.get_state()
    assert st.state_name == "SELECTING_HAND" and not st.hand

    traj = _RolloutTraj(0, 0, 0, cli, st, set(), {})
    _advance_combat_and_eval(traj, target_ante=3, max_macro_steps=160)
    assert traj.status == "dead" and traj.terminal_val == 0.0


def test_regression_pi_search_zero_suppressed_actions_excluded() -> None:
    """Blocking #2: V4-suppressed (`pi_search == 0`) actions must never leak into MCTS candidates."""
    _, st = _make_shop_state("PI_SUPP_REG")
    slots = enumerate_macro_actions_v4(st, phase="SHOP", allow_sells=True)
    idx_nr = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["next_round"])
    idx_bb = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["buy_booster"] and sl.legal)
    idx_rr = next(i for i, sl in enumerate(slots) if sl.act_type == ACT_TYPE_MAP["reroll"] and sl.legal)
    cfg = MCTSConfig(m_rollouts=8, top_k=4, max_calls_per_game=14)

    # Suppress `idx_rr` via pi_search == 0.0 even though q_blend/q_neural favor it heavily
    res = _make_dummy_v4_res(
        slots,
        q_blend={idx_nr: 0.50, idx_bb: 0.49, idx_rr: 0.55},
        q_tree={idx_nr: 0.50, idx_bb: 0.49, idx_rr: 0.40},
        q_neural={idx_nr: 0.48, idx_bb: 0.49, idx_rr: 0.60},
        chosen_idx=idx_nr,
    )
    res.pi_search[idx_nr] = 0.60
    res.pi_search[idx_bb] = 0.40
    res.pi_search[idx_rr] = 0.0

    trig, cands = should_trigger_rollout(res, st, cfg)
    assert trig
    assert idx_rr not in cands
    assert cands[0] == idx_nr and idx_bb in cands

    # If ALL challengers are suppressed (pi_search puts 1.0 on chosen_idx), must NOT trigger
    res_only_one = copy.deepcopy(res)
    res_only_one.pi_search[:] = 0.0
    res_only_one.pi_search[idx_nr] = 1.0
    assert should_trigger_rollout(res_only_one, st, cfg) == (False, [])


def test_regression_blind_select_eff_shelf_no_collision_on_skip_and_reroll_boss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocking #3: BLIND_SELECT Small->Big skip and reroll_boss must get distinct eff_shelf keys."""
    cli = HeadlessBalatroClient(seed="BS_SHELF_REG", keyed_rng=True)
    st_small = cli.start_run(deck="b_yellow", stake=8, seed="BS_SHELF_REG")
    assert st_small.state_name == "BLIND_SELECT" and st_small.blind_on_deck == "Small"

    slots_s = enumerate_macro_actions_v4(st_small, phase="BLIND_SELECT", allow_sells=True)
    idx_sel = next(i for i, sl in enumerate(slots_s) if sl.act_type == ACT_TYPE_MAP["select_blind"])
    idx_skp = next(i for i, sl in enumerate(slots_s) if sl.act_type == ACT_TYPE_MAP["skip_blind"])
    res_s = _make_dummy_v4_res(slots_s, {idx_sel: 0.50, idx_skp: 0.49}, phase="BLIND_SELECT")

    ctx = V4SolverContext(eval_mode=True)
    ctx._shop_bought_cons["c_chariot"] = 1
    cfg = MCTSConfig(m_rollouts=4, top_k=2, max_calls_per_game=10)
    rolled: set[Any] = set()
    captured_init_pc: list[Any] = []

    def _fake_rollout(*args: Any, **kwargs: Any):
        captured_init_pc.append(kwargs.get("init_prot_cons"))
        cidxs = args[2]
        return {a: 0.50 for a in cidxs}, {a: 0.0 for a in cidxs}, {"elapsed_ms": 1.0}

    monkeypatch.setattr("balatro_ai.solver_v5.rollout_mcts.run_lockstep_paired_rollouts", _fake_rollout)

    _, fired1, _ = maybe_refine_v4_decision(st_small, ctx, res_s, cfg, in_shop_pack=False, rolled_shelves=rolled, calls_used=0)
    assert fired1
    # Same Small state again -> deduplicated!
    _, fired_dup, _ = maybe_refine_v4_decision(st_small, ctx, res_s, cfg, in_shop_pack=False, rolled_shelves=rolled, calls_used=1)
    assert not fired_dup

    # Skip Small -> Big (same ante=1, round=0, phase=BLIND_SELECT) -> MUST trigger!
    st_big = copy.deepcopy(st_small)
    st_big.blind_on_deck = "Big"
    st_big.blind_choices["Small"]["state"] = "Skipped"
    st_big.blind_choices["Big"]["state"] = "Select"
    slots_b = enumerate_macro_actions_v4(st_big, phase="BLIND_SELECT", allow_sells=True)
    res_b = _make_dummy_v4_res(slots_b, {0: 0.50, 1: 0.49}, phase="BLIND_SELECT")
    _, fired2, _ = maybe_refine_v4_decision(st_big, ctx, res_b, cfg, in_shop_pack=False, rolled_shelves=rolled, calls_used=1)
    assert fired2

    # Reroll Boss on Big (same ante=1, round=0, blind_on_deck="Big", new Boss key) -> MUST trigger!
    st_big_rr = copy.deepcopy(st_big)
    old_boss = st_big_rr.blind_choices["Boss"]["key"]
    st_big_rr.blind_choices["Boss"]["key"] = "bl_goad" if old_boss != "bl_goad" else "bl_head"
    _, fired3, _ = maybe_refine_v4_decision(st_big_rr, ctx, res_b, cfg, in_shop_pack=False, rolled_shelves=rolled, calls_used=2)
    assert fired3
    assert len(rolled) == 3

    # Verify init_prot_cons propagation during SHOP
    _, st_shop = _make_shop_state("PROT_CONS_PROP")
    slots_sh = enumerate_macro_actions_v4(st_shop, phase="SHOP", allow_sells=True)
    idx_nr = next(i for i, sl in enumerate(slots_sh) if sl.act_type == ACT_TYPE_MAP["next_round"])
    idx_bb = next(i for i, sl in enumerate(slots_sh) if sl.act_type == ACT_TYPE_MAP["buy_booster"] and sl.legal)
    res_sh = _make_dummy_v4_res(slots_sh, {idx_nr: 0.50, idx_bb: 0.49}, phase="SHOP")
    _, fired_sh, _ = maybe_refine_v4_decision(st_shop, ctx, res_sh, cfg, in_shop_pack=True, rolled_shelves=rolled, calls_used=3)
    assert fired_sh and captured_init_pc[-1] == {"c_chariot": 1}


def test_regression_post_boss_empty_voucher_pack_and_minor_edge_cases() -> None:
    """Medium #4 + Minor #5/#6/#8: Post-Boss PACK voucher leak, A1 R0 tag_buffoon, hand sort_id, Ante 8 Boss leaf."""
    # Medium #4: Post-Boss SHOP PACK with empty shop_vouchers must NOT leak a rolled _current_ante_voucher
    cli, _ = _make_shop_state("PB_PACK_REG")
    pk_st = cli.buy_card("boosters", 1)
    pb_pk = copy.deepcopy(pk_st)
    pb_pk.blind_choices = {}
    pb_pk.shop_vouchers = []
    rec_in_shop = reconstruct_client_from_gamestate(pb_pk, "PB_PK_SHOP", in_shop_pack=True)
    assert rec_in_shop._blind_choices["Boss"]["key"]
    assert rec_in_shop._current_ante_voucher is None

    # Whereas Skip-Tag PACK (in_shop_pack=False) before visiting the ante's shop SHOULD have a rolled voucher
    rec_skip_pk = reconstruct_client_from_gamestate(pb_pk, "PB_PK_SKIP", in_shop_pack=False)
    assert rec_skip_pk._current_ante_voucher is not None

    # Minor #5: A1 R0 tag_buffoon (in_shop_pack=False, BUFFOON_PACK) must NOT set _first_shop_buffoon=True
    a1r0 = copy.deepcopy(pk_st)
    a1r0.ante, a1r0.round, a1r0.state_name = 1, 0, "BUFFOON_PACK"
    rec_tag_buf = reconstruct_client_from_gamestate(a1r0, "A1R0_TAG_BUF", in_shop_pack=False)
    assert rec_tag_buf._first_shop_buffoon is False

    # Minor #6: state.hand max sort_id must be included in _sort_counter
    hi_hand = copy.deepcopy(pk_st)
    hi_hand.hand = [PlayingCard(index=1, sort_id=9999, rank="Ace", rank_id=14, suit="Spades", base_chips=11)]
    rec_hi = reconstruct_client_from_gamestate(hi_hand, "HI_HAND_SID")
    assert rec_hi._sort_counter >= 10009

    # Minor #8: Ante 8 Boss leaf (remaining_horizon == 0) must use v_cond = 1.0 (never calling model.score_full)
    cli8 = HeadlessBalatroClient(seed="A8_LEAF_REG", keyed_rng=True)
    cli8.start_run(deck="b_yellow", stake=8, seed="A8_LEAF_REG")
    cli8._ante = cli8._blind_ante = 8
    cli8._round = 23
    cli8._roll_ante_blinds(8)
    cli8._blind_on_deck = "Boss"
    cli8._blind_choices["Small"]["state"] = "Defeated"
    cli8._blind_choices["Big"]["state"] = "Defeated"
    cli8._blind_choices["Boss"]["state"] = "Select"
    cli8._state_name = "SHOP"
    cli8._money = 10
    cli8._populate_shop(is_reroll=False)
    st8 = cli8.get_state()
    slots8 = enumerate_macro_actions_v4(st8, phase="SHOP", allow_sells=True)
    idx_nr8 = next(i for i, sl in enumerate(slots8) if sl.act_type == ACT_TYPE_MAP["next_round"])

    class _NoScoreFullModel:
        def score_policy_q_value(self, states, dc, ai, an, combats=None):
            n = len(states)
            z = np.zeros((n, A_MAX_V4), dtype=np.float32)
            v = np.full((n,), 0.5, dtype=np.float32)
            return z, z, v, v, v

        def score_full(self, pairs):
            raise AssertionError("score_full must NOT be called for Ante 8 terminal Boss leaf!")

    # horizon_antes=0 -> target_ante=8 so next_round -> BLIND_SELECT(Ante 8, Boss) is immediately a terminal leaf!
    # Wait: horizon_antes clamps to >=1, so test with max_macro_steps=1 (next_round leaves traj at BLIND_SELECT A8 Boss as leaf)
    q8, _, diag8 = run_lockstep_paired_rollouts(
        st8, slots8, [idx_nr8], _NoScoreFullModel(), M=2, horizon_antes=1, combat_n=2, leaf_combat_n=2, max_macro_steps=1
    )
    assert diag8["n_leaf"] == 2 and 0.0 <= q8[idx_nr8] <= 1.0
