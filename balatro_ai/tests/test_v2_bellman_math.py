"""Regression tests for Wave-1A pure-Bellman math, CRN, use_derived decoupling, and cache/state fixes."""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest
import torch

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, ShopItem
from balatro_ai.sim.catalog import JOKERS, JOKERS_BY_RARITY
from balatro_ai.solver_v2 import fast_sim as fs_mod
from balatro_ai.solver_v2 import search as search_mod
from balatro_ai.solver_v2 import transitions as tr_mod
from balatro_ai.solver_v2.features import FEATURE_VERSION, encode_owned_states_batch
from balatro_ai.solver_v2.value_model import (
    BalatroValueNet,
    BootstrapValueV0,
    load_value_model,
    save_value_model,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker


def test_use_derived_decoupled_v1_v2_and_strict_checkpoints(tmp_path: Path) -> None:
    """use_derived=True works without sim_film (v1 & v2), roundtrips strict=True, and preserves legacy checkpoints."""
    assert FEATURE_VERSION == 1
    st = base_state(deck="b_yellow", ante=4, money=25, stake=8, state_name="SHOP")
    st.jokers = [
        make_joker("j_constellation", index=1, ability={"x_mult": 2.0}),
        make_joker("j_jolly", index=2, eternal=True, rental=True),
        make_joker("j_photograph", index=3, perishable=True, perish_tally=3),
    ]
    st.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot")]
    c_st = fs_mod.evaluate_combat(st, n_samples=8)

    for fv, exp_dim in ((1, 13), (2, 18), (3, 20)):
        net = BalatroValueNet(d_model=48, nhead=4, dim_ff=96, num_layers=2, sim_film=False, use_derived=True, film_version=fv).eval()
        assert net.use_derived is True and net.sim_film is False and net.film_version == fv
        assert hasattr(net, "derived_proj") and net.derived_proj[0].in_features == exp_dim
        assert not hasattr(net, "sim_film_mlp") and not hasattr(net, "_blind_log_off")

        batch1 = encode_owned_states_batch([st], [c_st])
        batch2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch1.items()}
        batch2["sim_feats"] = batch2["sim_feats"] + 3.5
        with torch.no_grad():
            o1, o2 = net(batch1), net(batch2)
        assert torch.allclose(o1["win_fast_logit"], o2["win_fast_logit"], atol=1e-7)
        assert not torch.allclose(o1["win_cond_logit"], o2["win_cond_logit"], atol=1e-6)

        # Save/load strict=True roundtrip + config cleanliness
        ckpt_p = tmp_path / f"derived_v{fv}.pt"
        save_value_model(net, str(ckpt_p), {"tag": f"v{fv}"})
        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
        cfg = raw["config"]
        assert cfg.get("use_derived") is True and "sim_film" not in cfg
        if fv == 1:
            assert "film_version" not in cfg
        else:
            assert cfg.get("film_version") == fv
        reloaded, _ = load_value_model(str(ckpt_p), device="cpu")
        assert reloaded.use_derived is True and reloaded.sim_film is False and reloaded.film_version == fv
        assert np.allclose(net.score_fast([st]), reloaded.score_fast([st]), atol=1e-7)
        assert np.allclose(net.score_full([(st, c_st)]), reloaded.score_full([(st, c_st)]), atol=1e-7)

    # sim_film=True keeps cfg["sim_film"]=True (no redundant use_derived key)
    net_f = BalatroValueNet(d_model=48, nhead=4, dim_ff=96, num_layers=2, sim_film=True, film_version=2).eval()
    assert net_f.use_derived is True and net_f.sim_film is True and hasattr(net_f, "sim_film_mlp")
    fp = tmp_path / "film_v2.pt"
    save_value_model(net_f, str(fp))
    fcfg = torch.load(str(fp), map_location="cpu", weights_only=True)["config"]
    assert fcfg.get("sim_film") is True and "use_derived" not in fcfg and fcfg.get("film_version") == 2
    reloaded_f, _ = load_value_model(str(fp), device="cpu")
    assert np.allclose(net_f.score_full([(st, c_st)]), reloaded_f.score_full([(st, c_st)]), atol=1e-7)

    # Verify production checkpoints load strictly if present
    ckpt_dir = Path("balatro_ai/solver_v2/checkpoints")
    for fname, exp_film in (("v2_green_iter6.pt", False), ("v2_gold_r7b_film_0.pt", True)):
        p = ckpt_dir / fname
        if p.exists():
            m, _ = load_value_model(str(p), device="cpu")
            assert m.sim_film is exp_film and m.use_derived is exp_film
            val = float(m.score_fast([st])[0])
            assert 0.0 < val < 1.0


def test_true_crn_shop_refreshes_and_booster_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Voucher/deck CRN, run-salted blind_choices anti-collision, joker-count-free seeds, and A1 R0 n_draws=24."""
    st = base_state(deck="b_yellow", ante=5, money=30, stake=8, state_name="SHOP")
    st.round = 13
    st.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "tag_key": "tag_economy"},
        "Big": {"key": "bl_big", "state": "Defeated", "tag_key": "tag_foil"},
        "Boss": {"key": "bl_hook", "state": "Select"},
    }
    st.jokers = [
        make_joker("j_joker", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
    ]

    # 1. Voucher buy (v_clearance_sale / v_hone) and plain-card deck additions preserve 100% identical CRN
    st_sold = tr_mod.apply_sell_joker(st, 0)
    assert st_sold is not None
    st_deck = copy.deepcopy(st)
    for k in range(4):
        st_deck.full_deck.append(make_card("King", "Spades", sort_id=9000 + k))
    st_clear = copy.deepcopy(st)
    st_clear.vouchers = ["v_clearance_sale"]
    st_hone = copy.deepcopy(st)
    st_hone.vouchers = ["v_hone"]

    r_base = tr_mod.sample_shop_refreshes(st, n_draws=20)
    r_sold = tr_mod.sample_shop_refreshes(st_sold, n_draws=20)
    r_deck = tr_mod.sample_shop_refreshes(st_deck, n_draws=20)
    r_clear = tr_mod.sample_shop_refreshes(st_clear, n_draws=20)
    r_hone = tr_mod.sample_shop_refreshes(st_hone, n_draws=20)

    def _sig_full(draws: Any) -> List[List[Tuple[Any, ...]]]:
        return [[(it.set, it.key, it.edition, it.eternal, it.perishable, it.rental) for it in items] for _, items in draws]

    assert _sig_full(r_base) == _sig_full(r_deck), "Deck length change must not shift shop refresh CRN"
    assert _sig_full(r_base) == _sig_full(r_clear), "Buying v_clearance_sale must not shift shop refresh CRN"
    assert [[(it.set, it.key) for it in items] for _, items in r_base] == [[(it.set, it.key) for it in items] for _, items in r_hone], "Buying v_hone must keep identical shop keys"

    # Selling a joker excludes len(jokers) from seed -> identical shop categories & Joker rarity/edition/rental streams
    for (_, b_items), (_, s_items) in zip(r_base, r_sold):
        assert [it.set for it in b_items] == [it.set for it in s_items]
        for bi, si in zip(b_items, s_items):
            if bi.set == "Joker":
                assert bi.rarity == si.rarity and bi.edition == si.edition and bi.rental == si.rental

    # 2. Different blind_choices (Boss / Small tag / Big tag) produce distinct run-salted shop & booster samples
    alt_variants = []
    for label, slot, field, val in (
        ("Boss", "Boss", "key", "bl_club"),
        ("Small tag", "Small", "tag_key", "tag_rare"),
        ("Big tag", "Big", "tag_key", "tag_holo"),
    ):
        st_alt = copy.deepcopy(st)
        st_alt.blind_choices[slot][field] = val
        alt_variants.append((label, st_alt))
        r_alt = tr_mod.sample_shop_refreshes(st_alt, n_draws=20)
        assert _sig_full(r_alt) != _sig_full(r_base), f"Changing {label} must vary shop refresh salt"

    # 3. Booster outcomes: 100% CRN across deck/voucher changes, clean joker-count-free seed, and run-salted across blind_choices
    for bk, bname, ch, ex in (
        ("p_buffoon_normal_1", "Buffoon Pack", 1, 2),
        ("p_standard_normal_1", "Standard Pack", 1, 3),
        ("p_arcana_normal_1", "Arcana Pack", 1, 3),
        ("p_spectral_normal_1", "Spectral Pack", 1, 2),
    ):
        b_item = ShopItem(index=1, sort_id=50, key=bk, set="Booster", name=bname, cost=4, choose=ch, extra=ex)
        ob = tr_mod.sample_booster_outcomes(st, b_item, n_draws=12)
        os_ = tr_mod.sample_booster_outcomes(st_sold, b_item, n_draws=12)
        od = tr_mod.sample_booster_outcomes(st_deck, b_item, n_draws=12)
        oc = tr_mod.sample_booster_outcomes(st_clear, b_item, n_draws=12)
        oh = tr_mod.sample_booster_outcomes(st_hone, b_item, n_draws=12)
        if bk != "p_buffoon_normal_1":
            assert ob == od and ob == oc and ob == os_, f"{bk} must be 100% CRN-invariant across joker/deck/voucher changes"
        else:
            def _bsig(outs: Any) -> Any:
                return [(w, [(c["key"], c["edition"], c["eternal"], c["perishable"], c["rental"]) for c in cs]) for w, cs in outs]
            assert _bsig(ob) == _bsig(od), "Deck change must not shift Buffoon Pack CRN"
            assert _bsig(ob) == _bsig(oc), "Buying v_clearance_sale must not shift Buffoon Pack CRN"
            assert [[c["key"] for c in cs] for _, cs in ob] == [[c["key"] for c in cs] for _, cs in oh], "Buying v_hone must keep identical Buffoon keys"
            for (_, bcs), (_, scs) in zip(ob, os_):
                assert len({c["key"] for c in scs}) == len(scs)
                for bc, sc in zip(bcs, scs):
                    assert bc["rarity"] == sc["rarity"] and bc["edition"] == sc["edition"] and bc["rental"] == sc["rental"]
        for label, st_alt in alt_variants:
            oa = tr_mod.sample_booster_outcomes(st_alt, b_item, n_draws=12)
            assert oa != ob, f"Changing {label} must vary {bk} booster outcomes"

    # 4. _eval_win_shop uses n_draws=24 on opening A1 R0 (ante==1, round==0) and n_draws=8 otherwise
    seen_ref: List[int] = []
    seen_pk: List[int] = []
    orig_ref = search_mod.sample_shop_refreshes
    orig_pk = search_mod.sample_booster_outcomes
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: (seen_ref.append(n_draws) or orig_ref(s, n_draws=n_draws)))
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda s, b, n_draws=16: (seen_pk.append(n_draws) or orig_pk(s, b, n_draws=n_draws)))
    ctx_a1 = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8)
    st_a1 = base_state(deck="b_yellow", ante=1, money=14, stake=8, state_name="BLIND_SELECT")
    st_a1.round = 0
    st_a1.blind_on_deck = "Big"
    search_mod._eval_win_shop(st_a1, 0.30, ctx_a1, {})
    assert seen_ref == [24] and seen_pk == [24], f"A1 R0 _eval_win_shop must use n_draws=24, got ref={seen_ref}, pk={seen_pk}"
    seen_ref.clear(); seen_pk.clear()
    st_a2 = copy.copy(st_a1); st_a2.ante = 2; st_a2.round = 3
    search_mod._eval_win_shop(st_a2, 0.30, ctx_a1, {})
    assert seen_ref == [8] and seen_pk == [2, 2, 2, 2], f"Non-A1 _eval_win_shop must use n_draws=8 + 4x2 packs, got ref={seen_ref}, pk={seen_pk}"

    # 5. _run_salt edge cases: None, {}, truthy non-dict entries, and explicit None values never crash or stringify "None"
    for bad_bc in (None, {}, {"Boss": "bl_hook", "Small": 123, "Big": ["x"]}, {"Small": {"tag_key": None}}):
        st_bad = copy.copy(st)
        st_bad.blind_choices = bad_bc  # type: ignore[assignment]
        assert tr_mod._run_salt(st_bad) == "||", f"_run_salt failed on {bad_bc!r}"
        assert len(tr_mod.sample_shop_refreshes(st_bad, n_draws=4)) == 4
        assert len(tr_mod.sample_booster_outcomes(st_bad, ShopItem(index=1, sort_id=50, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2), n_draws=4)) == 4


def test_exact_all_rare_wraith_expectation() -> None:
    """c_wraith expands exact uniform expectation over ALL eligible Rare jokers."""
    st = base_state(deck="b_yellow", ante=5, money=18, stake=8, state_name="SHOP")
    st.jokers = [make_joker("j_blueprint", index=1, sort_id=1), make_joker("j_baron", index=2, sort_id=2)]
    it_wr = ShopItem(index=1, sort_id=11, key="c_wraith", set="Spectral", name="Wraith", cost=4)
    s_wr = tr_mod.apply_buy_and_use_consumable(st, it_wr)
    assert s_wr is not None
    br = tr_mod.expand_consumable_eval_branches(st, "c_wraith", s_wr)
    expected_rares = set(JOKERS_BY_RARITY[3]) - {"j_blueprint", "j_baron"}
    assert len(br) == len(expected_rares)
    assert {bs.jokers[-1].key for _, bs in br} == expected_rares
    assert sum(w for w, _ in br) == pytest.approx(1.0, abs=1e-6)
    for w, bs in br:
        assert w == pytest.approx(1.0 / len(expected_rares), abs=1e-6)
        assert bs.money == 0 and int(JOKERS[bs.jokers[-1].key]["rarity"]) == 3
        assert not bs.jokers[-1].eternal and not bs.jokers[-1].perishable and not bs.jokers[-1].rental


def test_post_pack_remaining_shop_bellman_continuation_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    """solve_pack values remaining shop boosters/rerolls when opened from solve_shop, stays <150ms, and skips on tag packs."""
    st_shop = base_state(deck="b_yellow", ante=8, money=8, stake=8, state_name="SHOP")
    st_shop.round = 23
    st_shop.blind_on_deck = "Boss"
    st_shop.reroll_cost = 99
    st_shop.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 400000},
    }
    st_shop.hands["Pair"].level, st_shop.hands["Pair"].chips, st_shop.hands["Pair"].mult, st_shop.hands["Pair"].played = 8, 115, 9, 25
    st_shop.jokers = [
        make_joker("j_photograph", index=1, sort_id=1),
        make_joker("j_hanging_chad", index=2, sort_id=2),
        make_joker("j_duo", index=3, sort_id=3),
    ]
    b1 = ShopItem(index=1, sort_id=201, key="p_arcana_normal_1", set="Booster", name="Arcana Pack", cost=4, choose=1, extra=3)
    b2 = ShopItem(index=2, sort_id=202, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4)
    st_shop.shop_boosters = [b1, b2]
    st_shop.shop_jokers = []

    def _mock_boosters(s: GameState, b: ShopItem, n_draws: int = 16) -> Any:
        if b.key == "p_buffoon_mega_1":
            return [(1.0, [
                {"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 4, "can_select": True},
                {"index": 2, "set": "Joker", "key": "j_trio", "name": "The Trio", "rarity": 3, "cost": 8, "can_select": True},
            ])]
        return [(1.0, [
            {"index": 1, "set": "Tarot", "key": "c_hermit", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0, "can_select": True},
            {"index": 2, "set": "Tarot", "key": "c_lovers", "name": "The Lovers", "min_highlighted": 1, "max_highlighted": 1, "can_select": True},
        ])]

    monkeypatch.setattr(search_mod, "sample_booster_outcomes", _mock_boosters)

    # 1. Context tracking via solve_shop -> solve_pack
    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=16, booster_draws=8, reroll_draws=8)
    ctx._shop_id = search_mod._shop_sid(st_shop)
    ctx._shop_rem_boosters = (b2,)

    st_pack = copy.deepcopy(st_shop)
    st_pack.state_name = "SMODS_BOOSTER_OPENED"
    st_pack.money = 4  # Paid $4 for b1; cannot afford b2 ($8) unless c_hermit doubles $4 -> $8!
    st_pack.shop_boosters = [b2]
    st_pack.pack_choices_left = 1
    st_pack.pack_cards = [
        {"index": 1, "set": "Tarot", "key": "c_hermit", "name": "The Hermit", "min_highlighted": 0, "max_highlighted": 0, "can_select": True},
        {"index": 2, "set": "Planet", "key": "c_venus", "name": "Venus", "min_highlighted": 0, "max_highlighted": 0, "can_select": True},
    ]
    t0 = time.perf_counter()
    dec = search_mod.solve_pack(st_pack, ctx=ctx)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dec.action == "pack_select" and dec.index == 1, f"Expected c_hermit to unlock remaining $8 Mega Buffoon Pack, got {dec}"
    assert dt_ms < 150.0, f"Post-pack continuation solve_pack took {dt_ms:.1f}ms >= 150ms"

    # 2. solve_blind_select resets _shop_id / _shop_rem_boosters so Tag packs do NOT run remaining-shop continuation
    st_bs = base_state(deck="b_yellow", ante=5, money=10, stake=8, state_name="BLIND_SELECT")
    st_bs.round = 13
    search_mod.solve_blind_select(st_bs, ctx=ctx)
    assert ctx._shop_id == (-1, -1) and ctx._shop_rem_boosters == ()
    br_calls = 0
    orig_br = search_mod._eval_boosters_and_reroll

    def _spy_br(*a: Any, **kw: Any) -> Any:
        nonlocal br_calls
        br_calls += 1
        return orig_br(*a, **kw)

    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_br)
    search_mod.solve_pack(st_pack, ctx=ctx)
    assert br_calls == 0, "Non-shop Tag pack after solve_blind_select must NOT invoke remaining-shop continuation"


def test_deferred_tag_causal_timing_and_no_phantom_explosion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repro 082747 (A5 tag_double+tag_rare) & 084053 (A6 tag_ethereal) + A8 Big skip Mega Pack pick-2."""
    # 1. Live 082747 repro: A5 R11 Small (tag_double + tag_rare, low p_boss vs The Eye) must NOT explode 11x
    st_5 = base_state(deck="b_yellow", ante=5, money=12, stake=8, state_name="BLIND_SELECT")
    st_5.round = 11
    st_5.blind_on_deck = "Small"
    st_5.tags = ["tag_double"]
    st_5.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 25000, "tag_key": "tag_rare"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 37500},
        "Boss": {"key": "bl_eye", "name": "The Eye", "state": "Upcoming", "chips_needed": 50000},
    }
    st_5.hands["Pair"].level, st_5.hands["Pair"].chips, st_5.hands["Pair"].mult = 4, 55, 5
    st_5.jokers = [
        make_joker("j_jolly", index=1, sort_id=1),
        make_joker("j_abstract", index=2, sort_id=2),
        make_joker("j_ramen", index=3, sort_id=3, ability={"x_mult": 1.8}),
    ]

    class _InflatedTagModel(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0
        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return np.array([0.45 if len(s.jokers) > 3 else 0.15 for s in states], dtype=np.float32)
        def score_full(self, states: Any) -> Any:
            return np.array([0.45 if len(s.jokers) > 3 else 0.15 for s, _ in states], dtype=np.float32)

    s_sk5 = tr_mod.apply_skip_blind(st_5, "Small", "tag_rare")
    c_sk5 = fs_mod.evaluate_combat(s_sk5, n_samples=12)
    c_sk5_low = copy.copy(c_sk5)
    c_sk5_low.p_next, c_sk5_low.p_boss = 0.032, 0.015
    m_inf = _InflatedTagModel()
    j_tag5 = search_mod._eval_deferred_tag(s_sk5, "tag_rare", 2, 0.0039, search_mod.V2SolverContext(model=m_inf, n_sim_samples=12), {}, p_sk=0.032, c_sk=c_sk5_low)
    assert m_inf.fast_calls == 0, "Low-p_sk/p_boss deferred Joker tag must evaluate with combat emerg=True, not score_fast"
    assert j_tag5 <= 0.032 + 1e-6, f"082747 A5 tag_double+tag_rare must never exceed p_sk=0.032, got {j_tag5:.5f}"
    assert j_tag5 < 0.020, f"082747 A5 tag_double+tag_rare must not explode 11x (old 0.0443), got {j_tag5:.5f}"

    # 1b. Guard B on not-em_t (082747 doomed-boss: p_sk=0.92 >= 0.85, j_sk=0.0039 << V_fast=0.080 -> +0.022):
    #     scales additive V_fast delta by j_sk/scores[0] (~0.049) so it does NOT explode 11x, while healthy j_sk==scores[0] has 0 distortion!
    class _FastDeltaModel(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0
            self.full_calls = 0
        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return np.array([0.102 if len(s.jokers) > 3 else 0.080 for s in states], dtype=np.float32)
        def score_full(self, states: Any) -> Any:
            self.full_calls += 1
            return np.array([0.45 if len(s.jokers) > 3 else 0.15 for s, _ in states], dtype=np.float32)

    m_doomed = _FastDeltaModel()
    j_tag5_hi_p = search_mod._eval_deferred_tag(s_sk5, "tag_rare", 2, 0.0039, search_mod.V2SolverContext(model=m_doomed, n_sim_samples=12), {}, p_sk=0.92, c_sk=c_sk5_low)
    assert m_doomed.fast_calls >= 1 and m_doomed.full_calls == 0, "Safe next-blind A5 tag_rare must stay on score_fast"
    assert j_tag5_hi_p < 0.008, f"Guard B must scale doomed-boss V_fast delta (old 0.0443), got {j_tag5_hi_p:.5f}"
    m_ok = _FastDeltaModel()
    j_tag5_ok = search_mod._eval_deferred_tag(s_sk5, "tag_rare", 1, 0.080, search_mod.V2SolverContext(model=m_ok, n_sim_samples=12), {}, p_sk=0.92)
    assert j_tag5_ok == pytest.approx(0.080 + 0.92 * 0.022, abs=1e-5), f"Healthy board Guard B must have zero distortion, got {j_tag5_ok:.5f}"

    # 2. Live 084053 repro (W1-E Add-On #1): A6 R15 Small tag_ethereal at p_sk=0.02 must NOT explode to 0.2734
    st_6 = base_state(deck="b_yellow", ante=6, money=10, stake=8, state_name="BLIND_SELECT")
    st_6.round = 15
    st_6.blind_on_deck = "Small"
    st_6.blind_choices = {
        "Small": {"key": "bl_small", "name": "Small Blind", "state": "Select", "chips_needed": 60000, "tag_key": "tag_ethereal"},
        "Big": {"key": "bl_big", "name": "Big Blind", "state": "Upcoming", "chips_needed": 90000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Upcoming", "chips_needed": 120000},
    }
    st_6.hands["Pair"].level, st_6.hands["Pair"].chips, st_6.hands["Pair"].mult = 2, 25, 3
    st_6.jokers = [
        make_joker("j_red_card", index=1, sort_id=1, ability={"mult": 6}),
        make_joker("j_ramen", index=2, sort_id=2, ability={"x_mult": 1.4}),
        make_joker("j_idol", index=3, sort_id=3),
        make_joker("j_hologram", index=4, sort_id=4, ability={"x_mult": 1.25}),
        make_joker("j_blueprint", index=5, sort_id=5),
    ]
    s_sk6 = tr_mod.apply_skip_blind(st_6, "Small", "tag_ethereal")
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [
        {"index": 1, "set": "Spectral", "key": "c_incantation", "name": "Incantation", "min_highlighted": 0, "max_highlighted": 0, "can_select": True},
        {"index": 2, "set": "Spectral", "key": "c_familiar", "name": "Familiar", "min_highlighted": 0, "max_highlighted": 0, "can_select": True},
    ])])

    class _HoloFastHallucinator(BootstrapValueV0):
        def __init__(self) -> None:
            self.fast_calls = 0
        def score_fast(self, states: Any) -> Any:
            self.fast_calls += 1
            return np.array([0.45 if len(s.full_deck) > 52 else 0.18 for s in states], dtype=np.float32)
        def score_full(self, states: Any) -> Any:
            return np.array([0.95 if len(s.full_deck) > 52 else 0.50 for s, _ in states], dtype=np.float32)

    m_h = _HoloFastHallucinator()
    j_eth = search_mod._eval_deferred_tag(s_sk6, "tag_ethereal", 1, 0.0177, search_mod.V2SolverContext(model=m_h, n_sim_samples=12), {}, p_sk=0.020)
    assert m_h.fast_calls == 0, "084053 low-p_sk tag_ethereal must run combat emerg=True (0 score_fast calls)"
    assert j_eth <= 0.020 + 1e-6, f"084053 tag_ethereal must be capped <= p_sk=0.020 (old 0.2734), got {j_eth:.5f}"

    # Double-tag tag_charm on p_sk=0.02 with non-combat Tarots also stays <= p_sk
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [
        {"index": 1, "set": "Tarot", "key": "c_world", "name": "The World", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
        {"index": 2, "set": "Tarot", "key": "c_star", "name": "The Star", "min_highlighted": 1, "max_highlighted": 3, "can_select": True},
    ])])
    j_ch = search_mod._eval_deferred_tag(s_sk6, "tag_charm", 2, 0.0177, search_mod.V2SolverContext(model=m_h, n_sim_samples=12), {}, p_sk=0.020)
    assert j_ch <= 0.020 + 1e-6, f"Double tag_charm with non-combat cards must stay <= p_sk=0.020, got {j_ch:.5f}"

    # Guard A must NOT trigger emerg on healthy Ante 4-7 tag_standard (p_sk=0.65 >= 0.25 even when p_boss < 0.85)
    c_sk6_low_b = copy.copy(fs_mod.evaluate_combat(s_sk6, n_samples=8))
    c_sk6_low_b.p_next, c_sk6_low_b.p_boss = 0.65, 0.20
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [
        {"index": 1, "set": "Default", "rank": "Queen", "rank_id": 12, "suit": "Hearts", "base_chips": 10, "enhancement": "none", "seal": "Blue", "can_select": True},
    ])])
    m_std = _HoloFastHallucinator()
    j_std = search_mod._eval_deferred_tag(s_sk6, "tag_standard", 1, 0.18, search_mod.V2SolverContext(model=m_std, n_sim_samples=12), {}, p_sk=0.65, c_sk=c_sk6_low_b)
    assert m_std.fast_calls >= 1 and j_std > 0.30, f"Healthy A6 tag_standard (p_sk>=0.25, low p_boss) must stay on score_fast _val_xfer, got {j_std:.4f}"

    # 3. A8 Big skip Mega Buffoon Pack (dev_sk == 0) evaluates pick 2 with 0 model calls
    st_8 = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="BLIND_SELECT")
    st_8.round = 22
    st_8.blind_on_deck = "Boss"
    st_8.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Skipped", "chips_needed": 150000},
        "Boss": {"key": "bl_final_heart", "name": "Crimson Heart", "state": "Select", "chips_needed": 400000},
    }
    monkeypatch.setattr(search_mod, "sample_booster_outcomes", lambda st, b, n_draws=16: [(1.0, [
        {"index": 1, "set": "Joker", "key": "j_cavendish", "name": "Cavendish", "rarity": 1, "cost": 0, "can_select": True},
        {"index": 2, "set": "Joker", "key": "j_stuntman", "name": "Stuntman", "rarity": 3, "cost": 0, "can_select": True},
        {"index": 3, "set": "Joker", "key": "j_jolly", "name": "Jolly Joker", "rarity": 1, "cost": 0, "can_select": True},
    ])])
    mega_calls = 0
    orig_m2 = search_mod._eval_mega_2nd

    def _spy_m2(*a: Any, **kw: Any) -> Any:
        nonlocal mega_calls
        mega_calls += 1
        return orig_m2(*a, **kw)

    monkeypatch.setattr(search_mod, "_eval_mega_2nd", _spy_m2)
    m_z = _HoloFastHallucinator()
    search_mod._eval_deferred_tag(st_8, "tag_buffoon", 1, 0.05, search_mod.V2SolverContext(model=m_z, n_sim_samples=8), {}, p_sk=0.05)
    assert mega_calls == 1 and m_z.fast_calls == 0, "A8 Big skip Mega Pack (dev_sk == 0) must evaluate pick 2 via _eval_mega_2nd"


def test_probe_3b_ante2_small_does_not_skip_into_holo_or_polychrome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bisect-A Probe 3B regression: A2 Small ($10, j_jolly, p_sk~0.799) selects blind instead of skipping into tag_holo/tag_polychrome."""
    st2 = base_state(deck="b_yellow", ante=2, money=10, stake=8, state_name="BLIND_SELECT")
    st2.round = 3
    st2.blind_on_deck = "Small"
    st2.blind_choices = {
        "Small": {"key": "bl_small", "state": "Select", "chips_needed": 800, "tag_key": "tag_holo"},
        "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 1200},
        "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 1600},
    }
    st2.jokers = [make_joker("j_jolly", index=1, sort_id=1)]

    # Deterministic Probe-3B calibrated stub matching Bisect-A Probe 3B (V_cond: 0.081->0.110 w/ payout, 0.112 w/ tag joker; V_fast: 0.127->0.149)
    class _Probe3BModel(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            return np.array([0.149 if len(s.jokers) > 1 else 0.127 for s in states], dtype=np.float32)
        def score_full(self, states: Any) -> Any:
            return np.array([0.112 if len(s.jokers) > 1 else (0.110 if int(s.money) >= 14 else 0.081) for s, _ in states], dtype=np.float32)

    s_sk2 = tr_mod.apply_skip_blind(st2, "Small", "tag_holo")
    p_sk2 = float(fs_mod.evaluate_combat(s_sk2, n_samples=16).p_next)
    assert 0.60 <= p_sk2 <= 0.92, f"Expected Probe 3B p_sk around ~0.80, got {p_sk2:.3f}"

    ctx_p = search_mod.V2SolverContext(model=_Probe3BModel(), n_sim_samples=16)
    # _eval_win_shop must apply full _val_xfer (+0.022) without logit compression
    s_win2 = copy.copy(st2); s_win2.blind_on_deck = "Big"; s_win2.money = 15
    ws2 = search_mod._eval_win_shop(s_win2, 0.0878, ctx_p, {})
    assert ws2 > 0.0878 + 0.018, f"_eval_win_shop must use full _val_xfer without _post_tag_xfer compression, got {ws2:.4f}"
    for tk in ("tag_holo", "tag_polychrome"):
        st_t = copy.deepcopy(st2)
        st_t.blind_choices["Small"]["tag_key"] = tk
        dec = search_mod.solve_blind_select(st_t, ctx=ctx_p)
        assert dec.action == "select_blind", f"Probe 3B A2 Small (p_sk={p_sk2:.3f}) must select_blind over {tk}, got {dec}"

    # Verify on real production checkpoint if available
    r7b_ckpt = Path("balatro_ai/solver_v2/checkpoints/v2_gold_r7b_film_0.pt")
    if r7b_ckpt.exists():
        m_r7b, _ = load_value_model(str(r7b_ckpt), device="cpu")
        ctx_r7b = search_mod.V2SolverContext(model=m_r7b, n_sim_samples=16)
        for tk in ("tag_holo", "tag_polychrome"):
            st_t = copy.deepcopy(st2)
            st_t.blind_choices["Small"]["tag_key"] = tk
            dec_r7b = search_mod.solve_blind_select(st_t, ctx=ctx_r7b)
            assert dec_r7b.action == "select_blind", f"Probe 3B (r7b_film_0) A2 Small must select_blind over {tk}, got {dec_r7b}"


def test_negative_money_hermit_no_br_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    """W1-E Add-On #2 (083608 repro): c_hermit at $-12 -> $-15 ($0 payout) must NOT trigger _PREC_REASONS _br_max or be bought."""
    st = base_state(deck="b_yellow", ante=8, money=-12, stake=8, state_name="SHOP")
    st.round = 28
    st.bankrupt_at = -20
    st.reroll_cost = 5
    st.blind_on_deck = "Boss"
    st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 1200000},
    }
    st.jokers = [make_joker("j_credit_card", index=1, sort_id=1), make_joker("j_photograph", index=2, sort_id=2)]
    st.shop_jokers = [ShopItem(index=1, sort_id=101, key="c_hermit", set="Tarot", name="The Hermit", cost=3)]
    st.shop_boosters = []

    br_moneys: List[int] = []
    orig_br = search_mod._eval_boosters_and_reroll

    def _spy_br(s: GameState, *a: Any, **kw: Any) -> Any:
        br_moneys.append(int(s.money))
        return orig_br(s, *a, **kw)

    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_br)
    dec = search_mod.solve_shop(st, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, reroll_draws=4))
    assert -15 not in br_moneys, f"Negative-money c_hermit ($-12->$-15) must NOT trigger _PREC_REASONS _br_max: {br_moneys}"
    assert not (dec.action == "buy_and_use" and dec.reason == "use c_hermit"), f"Must not buy $0-payout c_hermit at $-12, got {dec}"

    # Positive-payout c_hermit ($10 -> $14) on A8 Boss DOES trigger _PREC_REASONS _br_max
    st_pos = copy.deepcopy(st)
    st_pos.money = 10
    br_moneys.clear()
    search_mod.solve_shop(st_pos, ctx=search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, reroll_draws=4))
    assert 14 in br_moneys, f"Positive-payout c_hermit ($10->$14) on A8 Boss must expand _br_max: {br_moneys}"


def test_a8_sell_to_reroll_guard_and_prog_tb_reroll_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    """A8 sell-to-reroll rejects q25 drops (<0.98) & non-increasing k; _prog_tb (<=1.1e-5) cannot suppress reroll."""
    st = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SHOP")
    st.round = 23
    st.blind_on_deck = "Boss"
    st.reroll_cost = 5
    st.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 100000},
        "Big": {"state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_vessel", "name": "Violet Vessel", "state": "Select", "chips_needed": 1200000},
    }
    st.hands["Pair"].level, st.hands["Pair"].chips, st.hands["Pair"].mult = 6, 85, 7
    st.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=4),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=4),
        make_joker("j_duo", index=3, sort_id=3, sell_cost=4),
    ]
    st.shop_jokers = [ShopItem(index=1, sort_id=101, key="j_joker", set="Joker", name="Joker", cost=2, rarity=1)]
    st.shop_boosters = []

    # 1. Weak non_persistent shop joker (+prog_tb < 2e-5) MUST NOT suppress reroll when reroll can hit a game-winning carry
    monkeypatch.setattr(
        search_mod,
        "sample_shop_refreshes",
        lambda s, n_draws=20: [(1.0, [ShopItem(index=1, sort_id=0, key="j_triboulet", set="Joker", name="Triboulet", cost=4, rarity=4)])],
    )
    allow_rr_seen: List[bool] = []
    orig_br = search_mod._eval_boosters_and_reroll

    def _spy_br(s: GameState, *a: Any, **kw: Any) -> Any:
        if len(s.jokers) == 3 and int(s.money) == 10:
            allow_rr_seen.append(bool(kw.get("allow_reroll", True)))
        return orig_br(s, *a, **kw)

    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_br)
    ctx = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8, reroll_draws=4)
    # Give enough money ($14) so 1 reroll ($5) + Triboulet ($4) is affordable and scoring jokers would drop q25 if sold
    st_rr = copy.deepcopy(st)
    st_rr.money = 14
    st_rr.hands["Pair"].level, st_rr.hands["Pair"].chips, st_rr.hands["Pair"].mult = 10, 145, 11
    st_rr.jokers = [
        make_joker("j_photograph", index=1, sort_id=1, sell_cost=4),
        make_joker("j_hanging_chad", index=2, sort_id=2, sell_cost=4),
        make_joker("j_sock_and_buskin", index=3, sort_id=3, sell_cost=4),
    ]
    br_seen_keys: List[Tuple[int, int]] = []

    def _spy_br2(s: GameState, *a: Any, **kw: Any) -> Any:
        br_seen_keys.append((len(s.jokers), int(s.money)))
        return orig_br(s, *a, **kw)

    monkeypatch.setattr(search_mod, "_eval_boosters_and_reroll", _spy_br2)
    dec = search_mod.solve_shop(st_rr, ctx=ctx)
    # All 3 jokers are essential scoring jokers (selling any drops q25 << 0.98 * q25_stay when p_n0 < 0.02), so sb_t must NOT expand any 2-joker state!
    c0_rr = fs_mod.evaluate_combat(st_rr, n_samples=8)
    if c0_rr.p_next < 0.02:
        assert all(nj == 3 for nj, _ in br_seen_keys), f"q25_next < 0.98*q25_stay guard must block selling core carry on A8 Boss: {br_seen_keys}"
    assert dec.action == "reroll", f"_prog_tb (<=1.1e-5) from weak +4 mult j_joker must NOT suppress winning reroll, got {dec}"

    # 2. Zero-scoring fodder (j_golden) at $12 (k0=1 -> selling for $4 gives $16, k=2) DOES trigger sb_t sell-to-reroll
    st_fod = copy.deepcopy(st_rr)
    st_fod.money = 12
    st_fod.jokers.append(make_joker("j_golden", index=4, sort_id=4, sell_cost=4))
    br_seen_keys.clear()
    search_mod.solve_shop(st_fod, ctx=ctx)
    assert (3, 16) in br_seen_keys, f"Selling zero-scoring j_golden to gain an extra reroll ($12->$16) must expand sb_t: {br_seen_keys}"


def test_four_engine_state_cache_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the 4 solver_v2 state/cache bugs: shop boss-disable gate, _fs_ord money key, _fs_cl cons_sig key, ice_cream/popcorn decay."""
    # 1. apply_sell_joker gates Boss Blind disable on SELECTING_HAND (never disables in SHOP)
    for jkey, bkey in (("j_luchador", "bl_wall"), ("j_jolly", "bl_final_leaf")):
        st_sh = base_state(deck="b_yellow", ante=8, money=10, stake=8, state_name="SHOP")
        st_sh.blind = BlindInfo(key=bkey, name=bkey, chips_needed=800000 if bkey == "bl_wall" else 400000, mult=4.0 if bkey == "bl_wall" else 2.0, disabled=False, boss=True)
        st_sh.jokers = [make_joker(jkey, index=1, sort_id=1)]
        s_after_sh = tr_mod.apply_sell_joker(st_sh, 0)
        assert s_after_sh is not None and s_after_sh.blind.disabled is False
        assert s_after_sh.blind.chips_needed == st_sh.blind.chips_needed

        st_play = copy.deepcopy(st_sh)
        st_play.state_name = "SELECTING_HAND"
        s_after_play = tr_mod.apply_sell_joker(st_play, 0)
        assert s_after_play is not None and s_after_play.blind.disabled is True
        if bkey == "bl_wall":
            assert s_after_play.blind.chips_needed == 400000

    # 2. _fs_ord cache hits on repeated $5 call (1 order call) AND invalidates/reorders Blueprint onto j_bootstraps at $120
    sc_m: dict[Any, Any] = {}
    st_m1 = base_state(deck="b_yellow", ante=3, money=5, stake=3, state_name="SHOP")
    st_m1.jokers = [
        make_joker("j_blueprint", index=1, sort_id=1),
        make_joker("j_bootstraps", index=2, sort_id=2),
        make_joker("j_jolly", index=3, sort_id=3),
    ]
    ord_calls: List[List[str]] = []
    orig_ord = fs_mod.fast_scoring_joker_order

    def _spy_ord(s: GameState) -> Any:
        res = orig_ord(s)
        ord_calls.append([j.key for j in res])
        return res

    monkeypatch.setattr(fs_mod, "fast_scoring_joker_order", _spy_ord)
    c_m1 = fs_mod.evaluate_combat(st_m1, n_samples=12, cache={}, need_clean=False, sig_cache=sc_m)
    c_m1_rep = fs_mod.evaluate_combat(st_m1, n_samples=12, cache={}, need_clean=False, sig_cache=sc_m)
    assert len(ord_calls) == 1, f"_fs_ord must HIT on repeated $5 call (got {len(ord_calls)} calls: {ord_calls})"
    assert c_m1_rep.mean_next == pytest.approx(c_m1.mean_next)
    bp_lo = ord_calls[0].index("j_blueprint")
    assert ord_calls[0][bp_lo + 1] == "j_jolly", f"At $5 (+2 mult Bootstraps vs +8 mult Jolly), Blueprint should copy j_jolly: {ord_calls[0]}"

    st_m2 = copy.copy(st_m1)
    st_m2.money = 120
    c_m2 = fs_mod.evaluate_combat(st_m2, n_samples=12, cache={}, need_clean=False, sig_cache=sc_m)
    assert len(ord_calls) == 2, f"_fs_ord must INVALIDATE when state.money changes $5->$120 (got {len(ord_calls)} calls)"
    bp_hi = ord_calls[1].index("j_blueprint")
    assert ord_calls[1][bp_hi + 1] == "j_bootstraps", f"At $120 (+48 mult Bootstraps), Blueprint must reorder onto j_bootstraps: {ord_calls[1]}"
    assert c_m2.mean_next > c_m1.mean_next * 1.5, f"_fs_ord reorder at $120 must raise score: {c_m1.mean_next} vs {c_m2.mean_next}"

    # 3. _fs_cl clean-boss cache key distinguishes cons_sig on active Boss bl_hook (v_observatory + held Planets)
    sc_c: dict[Any, Any] = {}
    st_o1 = base_state(deck="b_yellow", ante=4, money=15, stake=3, state_name="SHOP")
    st_o1.blind_on_deck = "Boss"
    st_o1.blind = BlindInfo(key="bl_hook", name="The Hook", chips_needed=20000, mult=2.0, boss=True)
    st_o1.blind_choices = {
        "Small": {"state": "Defeated", "chips_needed": 10000},
        "Big": {"state": "Defeated", "chips_needed": 15000},
        "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select", "chips_needed": 20000},
    }
    st_o1.vouchers = ["v_observatory"]
    st_o1.hands["Pair"].level, st_o1.hands["Pair"].chips, st_o1.hands["Pair"].mult = 6, 85, 7
    st_o1.jokers = [make_joker("j_jolly", index=1, sort_id=1)]
    st_o1.consumables = []
    st_o2 = copy.copy(st_o1)
    st_o2.consumables = [
        ConsumableCard(index=1, key="c_mercury", set="Planet", name="Mercury"),
        ConsumableCard(index=2, key="c_mercury", set="Planet", name="Mercury"),
        ConsumableCard(index=3, key="c_mercury", set="Planet", name="Mercury"),
    ]
    c_o1 = fs_mod.evaluate_combat(st_o1, n_samples=12, cache={}, need_clean=True, sig_cache=sc_c)
    c_o2 = fs_mod.evaluate_combat(st_o2, n_samples=12, cache={}, need_clean=True, sig_cache=sc_c)
    assert len(sc_c.get("_fs_cl") or {}) == 2, f"_fs_cl must store 2 distinct entries for different cons_sig, got {len(sc_c.get('_fs_cl') or {})}"
    assert c_o2.ante8_2x_ratio > c_o1.ante8_2x_ratio * 3.0, f"_fs_cl clean-boss ratio must reflect Observatory 1.5^3=3.375x: {c_o1.ante8_2x_ratio} vs {c_o2.ante8_2x_ratio}"

    # 4. _boss_jokers_after_perish decays j_ice_cream (-15*b2b) and j_popcorn (-4*b2b), clamped >= 0, copy-on-write
    j_ic = make_joker("j_ice_cream", index=1, sort_id=1, ability={"extra": {"chips": 100.0, "chip_mod": 5.0}})
    j_pc = make_joker("j_popcorn", index=2, sort_id=2, ability={"mult": 20.0, "extra": 4.0})
    dec_sm, ch_sm = fs_mod._boss_jokers_after_perish([j_ic, j_pc], "Small")
    assert ch_sm is True and dec_sm[0].ability["extra"]["chips"] == pytest.approx(70.0) and dec_sm[1].ability["mult"] == pytest.approx(12.0)
    dec_bg, ch_bg = fs_mod._boss_jokers_after_perish([j_ic, j_pc], "Big")
    assert ch_bg is True and dec_bg[0].ability["extra"]["chips"] == pytest.approx(85.0) and dec_bg[1].ability["mult"] == pytest.approx(16.0)
    dec_bs, ch_bs = fs_mod._boss_jokers_after_perish([j_ic, j_pc], "Boss")
    assert ch_bs is False and dec_bs[0].ability["extra"]["chips"] == pytest.approx(100.0)
    j_ic_lo = make_joker("j_ice_cream", index=1, sort_id=1, ability={"extra": {"chips": 20.0, "chip_mod": 5.0}})
    j_pc_lo = make_joker("j_popcorn", index=2, sort_id=2, ability={"mult": 6.0, "extra": 4.0})
    dec_cl, ch_cl = fs_mod._boss_jokers_after_perish([j_ic_lo, j_pc_lo], "Small")
    assert ch_cl is True and dec_cl[0].ability["extra"]["chips"] == pytest.approx(0.0) and dec_cl[1].ability["mult"] == pytest.approx(0.0)
    # Input jokers untouched
    assert j_ic.ability["extra"]["chips"] == pytest.approx(100.0) and j_pc.ability["mult"] == pytest.approx(20.0)


def test_r10_tail_swap_jq_crn_overlap_and_xmult_std() -> None:
    """R10 Fix 3: TAIL_SWAP_JQ achieves >=90% sell-1-joker CRN key overlap across midgame states without Buffoon Xmult-std regression."""
    import random
    import statistics
    import zlib

    joker_sets = [
        ["j_joker", "j_photograph", "j_hanging_chad", "j_duo", "j_abstract"],
        ["j_supernova", "j_green_joker", "j_card_sharp", "j_blueprint", "j_ramen"],
        ["j_ride_the_bus", "j_square", "j_constellation", "j_steel_joker", "j_egg"],
        ["j_jolly", "j_smiley", "j_scary_face", "j_sock_and_buskin", "j_baron"],
        ["j_red_card", "j_hologram", "j_lucky_cat", "j_brainstorm", "j_golden"],
    ]
    bosses = ["bl_hook", "bl_club", "bl_wall", "bl_eye", "bl_flint", "bl_plant", "bl_ox", "bl_psychic"]
    tags = ["tag_economy", "tag_foil", "tag_holo", "tag_rare", "tag_buffoon"]
    buff_mega = ShopItem(index=1, sort_id=99, key="p_buffoon_mega_1", set="Booster", name="Mega Buffoon Pack", cost=8, choose=2, extra=4)
    buff_norm = ShopItem(index=1, sort_id=98, key="p_buffoon_normal_1", set="Booster", name="Buffoon Pack", cost=4, choose=1, extra=2)

    overlaps_shop: List[float] = []
    overlaps_buf: List[float] = []
    for idx, jks in enumerate(joker_sets):
        st = base_state(deck="b_yellow", ante=3 + (idx % 4), money=25, stake=8, state_name="SHOP")
        st.round = 8 + idx * 3
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Defeated", "tag_key": tags[idx % len(tags)]},
            "Big": {"key": "bl_big", "state": "Defeated", "tag_key": tags[(idx + 2) % len(tags)]},
            "Boss": {"key": bosses[idx], "state": "Select"},
        }
        st.jokers = [make_joker(k, index=i + 1, sort_id=i + 1) for i, k in enumerate(jks)]
        base_sh = tr_mod.sample_shop_refreshes(st, n_draws=20)
        base_bf = tr_mod.sample_booster_outcomes(st, buff_mega, n_draws=16)
        # Shop & Buffoon Pack independence (no intra-shop lock-in)
        sh_keys = [it.key for _, items in base_sh for it in items if it.set == "Joker"]
        bf_keys = [c["key"] for _, cs in base_bf for c in cs]
        assert sh_keys[:10] != bf_keys[:10], "Shop refreshes and Buffoon packs must use independent per-caller seeds"
        for sell_i in range(len(jks)):
            st_s = tr_mod.apply_sell_joker(st, sell_i)
            assert st_s is not None
            s_sh = tr_mod.sample_shop_refreshes(st_s, n_draws=20)
            s_bf = tr_mod.sample_booster_outcomes(st_s, buff_mega, n_draws=16)
            sk_sh = [it.key for _, items in s_sh for it in items if it.set == "Joker"]
            sk_bf = [c["key"] for _, cs in s_bf for c in cs]
            assert len(sh_keys) == len(sk_sh) and len(bf_keys) == len(sk_bf)
            overlaps_shop.append(sum(a == b for a, b in zip(sh_keys, sk_sh)) / max(1, len(sh_keys)))
            overlaps_buf.append(sum(a == b for a, b in zip(bf_keys, sk_bf)) / max(1, len(bf_keys)))

    assert statistics.mean(overlaps_shop) >= 0.90 and min(overlaps_shop) >= 0.90, f"Shop CRN overlap too low: mean={statistics.mean(overlaps_shop):.4f} min={min(overlaps_shop):.4f}"
    assert statistics.mean(overlaps_buf) >= 0.90 and min(overlaps_buf) >= 0.90, f"Buffoon CRN overlap too low: mean={statistics.mean(overlaps_buf):.4f} min={min(overlaps_buf):.4f}"

    # Verify Buffoon Pack Xmult-hit std does not regress vs OLD_JQ across 60 states
    def _old_jq_xmult_rate(st: GameState, buff: ShopItem, nd: int = 16) -> float:
        mt = nd * buff.extra
        seed = zlib.crc32(f"{st.ante}|{st.round}|{st.stake}|{st.deck}|{tr_mod._run_salt(st)}|b:{buff.key}:Buffoon:{buff.extra}:{nd}".encode())
        u0, rk, used_j, hits, ci = tr_mod._strat(mt, random.Random(seed ^ 0x11)), random.Random(seed ^ 0x55), {}, 0, 0
        for _ in range(nd):
            seen_d: set[str] = set()
            got_xm = False
            for _ in range(buff.extra):
                rar = 1 if u0[ci] < 0.70 else (2 if u0[ci] < 0.95 else 3)
                ci += 1
                q = used_j.get(rar)
                key = None
                for _ in range(2):
                    if not q:
                        q = tr_mod._build_strat_jqueue(tr_mod._eligible_jokers(st, rar), rk)
                        used_j[rar] = q
                    for ii in range(len(q) - 1, -1, -1):
                        if q[ii] not in seen_d:
                            key = q.pop(ii)
                            break
                    if key is not None:
                        break
                    q.clear()
                if key is None:
                    key = rk.choice(tr_mod._eligible_jokers(st, rar, extra_owned=seen_d))
                seen_d.add(key)
                if key in tr_mod._XMULT_JOKERS:
                    got_xm = True
            hits += int(got_xm)
        return hits / nd

    for buff in (buff_norm, buff_mega):
        old_r, new_r = [], []
        for i in range(60):
            st_i = base_state(deck="b_yellow", ante=2 + (i % 6), money=20, stake=8, state_name="SHOP")
            st_i.round = 3 + i
            st_i.blind_choices = {
                "Small": {"key": "bl_small", "state": "Defeated", "tag_key": tags[i % len(tags)]},
                "Big": {"key": "bl_big", "state": "Defeated", "tag_key": tags[(i * 3 + 1) % len(tags)]},
                "Boss": {"key": bosses[i % len(bosses)], "state": "Select"},
            }
            st_i.jokers = [make_joker(k, index=j + 1, sort_id=j + 1) for j, k in enumerate(joker_sets[i % len(joker_sets)])]
            old_r.append(_old_jq_xmult_rate(st_i, buff, 16))
            outs = tr_mod.sample_booster_outcomes(st_i, buff, n_draws=16)
            new_r.append(sum(1 for _, cs in outs if any(c["key"] in tr_mod._XMULT_JOKERS for c in cs)) / len(outs))
        assert statistics.stdev(new_r) <= statistics.stdev(old_r) + 0.015, (
            f"{buff.key} Xmult std regressed: NEW={statistics.stdev(new_r):.4f} vs OLD={statistics.stdev(old_r):.4f}"
        )


def test_r10_a8_big_win_shop_multi_roll_monotonic_zero_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """R10 Fix 4: _eval_win_shop on A8 Big (dev_win==0) increases monotonically ($19 < $25 < $45) with 0 model calls; A1-7/A8 Small untouched."""
    class _ZeroModelSpy(BootstrapValueV0):
        def score_fast(self, states: Any) -> Any:
            raise AssertionError("score_fast must NOT be called when dev_win == 0")
        def score_full(self, states: Any) -> Any:
            raise AssertionError("score_full must NOT be called when dev_win == 0")

    st_a8 = base_state(deck="b_yellow", ante=8, money=19, stake=8, state_name="BLIND_SELECT")
    st_a8.round = 23
    st_a8.blind_on_deck = "Boss"
    st_a8.reroll_cost = 5
    st_a8.free_rerolls = 0
    st_a8.blind_choices = {
        "Small": {"key": "bl_small", "state": "Defeated", "chips_needed": 100000},
        "Big": {"key": "bl_big", "state": "Defeated", "chips_needed": 150000},
        "Boss": {"key": "bl_final_acorn", "name": "Amber Acorn", "state": "Select", "chips_needed": 400000},
    }
    st_a8.hands["Pair"].level, st_a8.hands["Pair"].chips, st_a8.hands["Pair"].mult, st_a8.hands["Pair"].played = 16, 235, 17, 45
    st_a8.jokers = [
        make_joker("j_supernova", index=1, sort_id=1),
        make_joker("j_photograph", index=2, sort_id=2),
        make_joker("j_hanging_chad", index=3, sort_id=3),
        make_joker("j_duo", index=4, sort_id=4),
    ]
    zctx = search_mod.V2SolverContext(model=_ZeroModelSpy(), n_sim_samples=16)
    j0 = search_mod._terminal_j_fight(fs_mod.evaluate_combat(st_a8, n_samples=16))
    assert 0.001 < j0 < 0.90, f"Expected sub-lethal A8 Boss win prob for monotonic cash test, got {j0:.4f}"

    seen_nd: List[int] = []
    orig_ref = search_mod.sample_shop_refreshes
    monkeypatch.setattr(search_mod, "sample_shop_refreshes", lambda s, n_draws=20: (seen_nd.append(n_draws) or orig_ref(s, n_draws=n_draws)))

    vals: dict[int, float] = {}
    for cash in (19, 25, 45):
        s_c = copy.copy(st_a8)
        s_c.money = cash
        vals[cash] = search_mod._eval_win_shop(s_c, j0, zctx, {})
    assert seen_nd == [16, 16, 16], f"A8 Big _eval_win_shop (dev_win==0) must use nd=16, got {seen_nd}"
    assert j0 < vals[19] < vals[25] < vals[45] <= 1.0, (
        f"A8 Big _eval_win_shop must strictly increase with cash ($19<$25<$45): j0={j0:.4f}, vals={vals}"
    )

    # A1-7 and A8 Small (dev_win > 0) keep nd=8 and add up to 2 above-cap rerolls (len(paid_idxs) >= 2 at $35)
    rr_lens: List[int] = []
    orig_rrb = search_mod._rr_bellman

    def _spy_rrb(synth: Any, paid_idxs: Any, *a: Any, **kw: Any) -> float:
        rr_lens.append(len(paid_idxs))
        return orig_rrb(synth, paid_idxs, *a, **kw)

    monkeypatch.setattr(search_mod, "_rr_bellman", _spy_rrb)
    ctx_m = search_mod.V2SolverContext(model=BootstrapValueV0(), n_sim_samples=8)
    for ante, round_n, bod in ((5, 13, "Big"), (8, 22, "Big")):
        seen_nd.clear()
        rr_lens.clear()
        st_dev = base_state(deck="b_yellow", ante=ante, money=35, stake=8, state_name="BLIND_SELECT")
        st_dev.round = round_n
        st_dev.blind_on_deck = bod
        st_dev.blind_choices = {"Small": {"state": "Defeated"}, "Big": {"state": "Select", "chips_needed": 50000}, "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 100000}}
        search_mod._eval_win_shop(st_dev, 0.40, ctx_m, {})
        assert seen_nd == [8] and rr_lens and rr_lens[0] >= 2, f"Ante {ante} {bod} (dev_win>0) must keep nd=8 & above-cap rerolls, got nd={seen_nd}, rr_lens={rr_lens}"
