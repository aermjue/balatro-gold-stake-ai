"""TDD tests for V2 Task 6: solver_v2.features and solver_v2.value_model."""
from __future__ import annotations

import ast
import copy
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

import numpy as np
import pytest
import torch

from balatro_ai.engine.cards import BlindInfo, ConsumableCard, GameState, ShopItem
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS: Set[str] = {
    "balatro_ai.train",
    "balatro_ai.solver.state_eval",
    "balatro_ai.solver.shop_solver",
    "balatro_ai.solver.consumable_solver",
    "balatro_ai.solver.deck_sim",
    "balatro_ai.solver.blind_solver",
    "balatro_ai.solver.archetype",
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


def test_zero_legacy_imports() -> None:
    """AST-check features.py and value_model.py import zero train or V1 macro modules."""
    for rel in ("balatro_ai/solver_v2/features.py", "balatro_ai/solver_v2/value_model.py"):
        fpath = _REPO_ROOT / rel
        assert fpath.exists(), f"Missing module {fpath}"
        mods = _imported_modules(fpath)
        for mod in mods:
            for bad in _FORBIDDEN_IMPORTS:
                assert mod != bad and not mod.startswith(bad + "."), (
                    f"Forbidden import {mod!r} found in {rel}"
                )


def _assert_encoded_contract(enc: Dict[str, np.ndarray], num_vouchers: int) -> None:
    expected = {
        "global_feats": ((72,), np.float32),
        "sim_feats": ((10,), np.float32),
        "boss_id": ((), np.int64),
        "owned_vouchers": ((num_vouchers,), np.float32),
        "hand_feats": ((12, 6), np.float32),
        "joker_ids": ((8,), np.int64),
        "joker_cats": ((8, 4), np.int64),
        "joker_nums": ((8, 8), np.float32),
        "joker_sem": ((8, 20), np.float32),
        "cons_ids": ((4,), np.int64),
        "cons_nums": ((4, 4), np.float32),
        "pad_mask": ((28,), np.bool_),
    }
    assert set(enc.keys()) == set(expected.keys())
    for k, (shape, dtype) in expected.items():
        arr = enc[k]
        assert isinstance(arr, np.ndarray), f"{k} not ndarray"
        assert arr.shape == shape, f"{k} shape {arr.shape} != {shape}"
        assert arr.dtype == dtype, f"{k} dtype {arr.dtype} != {dtype}"
        assert np.all(np.isfinite(arr)), f"{k} contains non-finite values"


def test_encode_owned_state_shapes_and_no_nans_across_stakes_1_to_8() -> None:
    """Pin Review Focus #1: Stakes 1-8, stickers, hidden Amber Acorn, empty fields, shop invariance."""
    from balatro_ai.solver_v2.features import (
        CONS_VOCAB_SIZE,
        FEATURE_VERSION,
        GLOBAL_DIM,
        JOKER_VOCAB,
        JOKER_VOCAB_SIZE,
        NUM_STATE_TOKENS,
        NUM_VOUCHERS,
        SIM_DIM,
        collate_encoded_states,
        encode_owned_state,
        encode_owned_states_batch,
    )

    assert FEATURE_VERSION == 1
    assert GLOBAL_DIM == 72
    assert SIM_DIM == 10
    assert NUM_STATE_TOKENS == 28
    assert JOKER_VOCAB_SIZE > 150
    assert CONS_VOCAB_SIZE > 50
    assert NUM_VOUCHERS >= 32

    # 1. Stake 1 vs Stake 3 vs Stake 8 with stickers & consumables
    s1 = base_state(deck="b_yellow", ante=2, money=18, stake=1, state_name="SHOP")
    s3 = base_state(deck="b_blue", ante=4, money=25, stake=3, state_name="SHOP")
    s8 = base_state(deck="b_plasma", ante=6, money=-12, stake=8, state_name="SHOP")
    s8.bankrupt_at = -20
    s8.vouchers = ["v_seed_money", "v_directors_cut"]
    s8.jokers = [
        make_joker("j_jolly", index=1, eternal=True, edition="foil", sell_cost=2),
        make_joker("j_constellation", index=2, perishable=True, perish_tally=2, rental=True, ability={"x_mult": 2.4}),
        make_joker("j_cavendish", index=3, debuff=True, perishable=True, perish_tally=0),
    ]
    s8.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice"),
        ConsumableCard(index=2, key="c_hermit", set="Tarot", name="The Hermit", edition="negative"),
    ]
    s8.full_deck[0] = make_card("King", "Hearts", index=1, enhancement="m_steel", seal="Blue", edition="polychrome")
    s8.full_deck[1] = make_card("Queen", "Spades", index=2, enhancement="m_glass", seal="Red")

    e1 = encode_owned_state(s1)
    e3 = encode_owned_state(s3)
    combat8 = evaluate_combat(s8, n_samples=8)
    e8 = encode_owned_state(s8, combat=combat8)

    for enc in (e1, e3, e8):
        _assert_encoded_contract(enc, NUM_VOUCHERS)

    assert np.all(e1["sim_feats"] == 0.0)
    assert not np.all(e8["sim_feats"] == 0.0)
    assert not np.allclose(e1["global_feats"], e3["global_feats"])
    assert not np.allclose(e3["global_feats"], e8["global_feats"])

    # Sticker bits & pad_mask exactness on s8 (3 jokers, 2 consumables)
    assert e8["joker_cats"][0, 0] == 1  # foil
    assert e8["joker_cats"][0, 2] == 1  # E=1
    assert e8["joker_cats"][0, 3] == 1  # visible
    assert e8["joker_cats"][1, 2] == (2 | 4)  # P=2 | R=4
    assert e8["joker_cats"][2, 2] == (2 | 8)  # P=2 | debuff=8
    assert e8["joker_nums"][2, 4] == pytest.approx(0.0, abs=1e-6)  # expired perishable
    assert e8["cons_nums"][1, 3] == pytest.approx(1.0, abs=1e-6)  # negative consumable

    expected_pad = np.zeros(28, dtype=np.bool_)
    expected_pad[19:24] = True  # jokers 3..7 empty
    expected_pad[26:28] = True  # consumables 2..3 empty
    assert np.array_equal(e8["pad_mask"], expected_pad)

    # 2. Amber Acorn hidden joker safety (must NOT leak key/sem/live scalars)
    s_acorn = copy.deepcopy(s8)
    cav = make_joker("j_cavendish", index=1, edition="polychrome", eternal=True, sell_cost=4)
    cav.hidden = True
    s_acorn.jokers = [cav]
    e_acorn = encode_owned_state(s_acorn)
    _assert_encoded_contract(e_acorn, NUM_VOUCHERS)
    assert e_acorn["joker_ids"][0] == 0
    assert e_acorn["joker_cats"][0, 0] == 3  # polychrome preserved
    assert e_acorn["joker_cats"][0, 2] == 1  # eternal sticker preserved
    assert e_acorn["joker_cats"][0, 3] == 2  # vis_flag == 2 (hidden)
    assert np.all(e_acorn["joker_sem"][0] == 0.0)
    assert np.all(e_acorn["joker_nums"][0, :3] == 0.0)  # live scalars zeroed
    assert e_acorn["joker_nums"][0, 3] > 0.0  # sell_cost preserved
    assert JOKER_VOCAB["j_cavendish"] != 0

    # 3. Empty full_deck, empty hands, empty blind_choices, >8 jokers / >4 consumables
    s_empty = base_state(ante=1, money=0, stake=1, state_name="SHOP")
    s_empty.full_deck = []
    s_empty.hands = {}
    s_empty.blind_choices = {}
    s_empty.blind = BlindInfo()
    s_empty.jokers = [make_joker("j_joker", index=i + 1) for i in range(10)]
    s_empty.consumables = [ConsumableCard(index=i + 1, key="c_pluto", set="Planet") for i in range(5)]
    e_empty = encode_owned_state(s_empty)
    _assert_encoded_contract(e_empty, NUM_VOUCHERS)
    assert int(e_empty["boss_id"]) == 0
    assert not np.any(e_empty["pad_mask"])

    # 4. Invariance to shop shelf layout
    s_shop = copy.deepcopy(s8)
    s_shop.shop_jokers = [ShopItem(index=1, sort_id=1, key="j_blueprint", set="Joker", name="Blueprint", cost=10)]
    s_shop.shop_boosters = [ShopItem(index=1, sort_id=2, key="p_buffoon_normal_1", set="Booster", name="Buffoon", cost=4)]
    s_shop.shop_vouchers = [ShopItem(index=1, sort_id=3, key="v_wasteful", set="Voucher", name="Wasteful", cost=10)]
    s_shop.pack_cards = [{"key": "j_brainstorm", "set": "Joker"}]
    e_shop = encode_owned_state(s_shop, combat=combat8)
    for k in e8:
        assert np.array_equal(e8[k], e_shop[k]), f"Shop state leaked into {k}"

    # 5. Batch encoder matches collate(single encodes)
    batch_list = [s1, s3, s8, s_acorn, s_empty]
    collated = collate_encoded_states([encode_owned_state(s) for s in batch_list])
    batched = encode_owned_states_batch(batch_list)
    for k in collated:
        assert torch.allclose(collated[k].float(), batched[k].float(), atol=1e-6), f"Batch mismatch on {k}"


def test_bootstrap_v0_monotonic_econ_xmult_and_sticker_penalties() -> None:
    """Verify BootstrapValueV0 score_full & score_fast obey Balatro monotonicity invariants."""
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    vm = BootstrapValueV0()

    def _pair_scores(st_a: GameState, st_b: GameState) -> tuple[float, float, float, float]:
        ca = evaluate_combat(st_a, n_samples=12)
        cb = evaluate_combat(st_b, n_samples=12)
        sf = vm.score_full([(st_a, ca), (st_b, cb)])
        sfast = vm.score_fast([st_a, st_b])
        assert sf.shape == (2,) and sf.dtype == np.float32
        assert sfast.shape == (2,) and sfast.dtype == np.float32
        assert np.all((sf > 0.0) & (sf < 1.0))
        assert np.all((sfast > 0.0) & (sfast < 1.0))
        return float(sf[0]), float(sf[1]), float(sfast[0]), float(sfast[1])

    # 1. Ante 2: $25 > $5
    st_rich = base_state(ante=2, money=25, stake=3, state_name="SHOP")
    st_rich.jokers = [make_joker("j_joker", index=1)]
    st_poor = copy.deepcopy(st_rich)
    st_poor.money = 5
    f_rich, f_poor, fast_rich, fast_poor = _pair_scores(st_rich, st_poor)
    assert f_rich > f_poor
    assert fast_rich > fast_poor

    # 2. Ante 5: Constellation 2.5x > Jolly Joker
    st_const = base_state(ante=5, money=25, stake=3, state_name="SHOP")
    st_const.jokers = [make_joker("j_constellation", index=1, ability={"x_mult": 2.5})]
    st_jolly = copy.deepcopy(st_const)
    st_jolly.jokers = [make_joker("j_jolly", index=1)]
    f_c, f_j, fast_c, fast_j = _pair_scores(st_const, st_jolly)
    assert f_c > f_j
    assert fast_c > fast_j

    # 3. Stake 8: Eternal on weak flat joker < non-Eternal same joker
    st_non_et = base_state(ante=2, money=15, stake=8, state_name="SHOP")
    st_non_et.jokers = [make_joker("j_jolly", index=1, eternal=False)]
    st_et = copy.deepcopy(st_non_et)
    st_et.jokers = [make_joker("j_jolly", index=1, eternal=True)]
    f_ne, f_e, fast_ne, fast_e = _pair_scores(st_non_et, st_et)
    assert f_ne > f_e
    assert fast_ne > fast_e

    # 4. Stake 8: Rental joker < non-Rental same joker
    st_non_rent = base_state(ante=2, money=15, stake=8, state_name="SHOP")
    st_non_rent.jokers = [make_joker("j_gros_michel", index=1, rental=False)]
    st_rent = copy.deepcopy(st_non_rent)
    st_rent.jokers = [make_joker("j_gros_michel", index=1, rental=True)]
    f_nr, f_r, fast_nr, fast_r = _pair_scores(st_non_rent, st_rent)
    assert f_nr > f_r
    assert fast_nr > fast_r


def test_balatro_value_net_dual_heads_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify dual heads, strict sim_feats isolation of fast head, param count, and save/load."""
    from balatro_ai.solver_v2.features import encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import BalatroValueNet, load_value_model, save_value_model

    model = BalatroValueNet().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 150_000 <= n_params <= 320_000, f"Unexpected param count {n_params}"

    s1 = base_state(ante=2, money=20, stake=3, state_name="SHOP")
    s1.jokers = [make_joker("j_joker", index=1)]
    s2 = base_state(ante=5, money=30, stake=8, state_name="SHOP")
    s2.jokers = [
        make_joker("j_constellation", index=1, ability={"x_mult": 2.5}),
        make_joker("j_hanging_chad", index=2, rental=True),
    ]
    s2.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot")]
    c1 = evaluate_combat(s1, n_samples=8)
    c2 = evaluate_combat(s2, n_samples=8)

    batch = encode_owned_states_batch([s1, s2], combats=[c1, c2])
    with torch.inference_mode():
        out = model(batch)
    assert set(out.keys()) == {"win_cond_logit", "win_fast_logit", "reach_ante_logits", "expected_ante"}
    assert out["win_cond_logit"].shape == (2,)
    assert out["win_fast_logit"].shape == (2,)
    assert out["reach_ante_logits"].shape == (2, 8)
    assert out["expected_ante"].shape == (2,)

    # Fast head MUST be strictly invariant to sim_feats perturbation
    batch_pert = {k: v.clone() for k, v in batch.items()}
    batch_pert["sim_feats"] = batch_pert["sim_feats"] + 5.0
    with torch.inference_mode():
        out_pert = model(batch_pert)
    assert torch.allclose(out["win_fast_logit"], out_pert["win_fast_logit"], atol=1e-7)
    assert not torch.allclose(out["win_cond_logit"], out_pert["win_cond_logit"], atol=1e-4)

    # Non-default temperature buffers + checkpoint roundtrip
    with torch.no_grad():
        model.temp_full.fill_(1.37)
        model.temp_fast.fill_(0.73)

    probs_full_0 = model.score_full([(s1, c1), (s2, c2)])
    probs_fast_0 = model.score_fast([s1, s2])
    assert probs_full_0.shape == (2,) and probs_full_0.dtype == np.float32
    assert probs_fast_0.shape == (2,) and probs_fast_0.dtype == np.float32
    assert np.all((probs_full_0 >= 0.0) & (probs_full_0 <= 1.0))
    assert np.all((probs_fast_0 >= 0.0) & (probs_fast_0 <= 1.0))

    ckpt_path = tmp_path / "m.pt"
    meta_in = {"epoch": 3, "brier_full": 0.142, "tag": "smoke"}
    save_value_model(model, str(ckpt_path), meta=meta_in)
    loaded, meta_out = load_value_model(str(ckpt_path), device="cpu")
    assert not loaded.training
    assert float(loaded.temp_full.item()) == pytest.approx(1.37, abs=1e-6)
    assert float(loaded.temp_fast.item()) == pytest.approx(0.73, abs=1e-6)
    assert meta_out == meta_in

    probs_full_1 = loaded.score_full([(s1, c1), (s2, c2)])
    probs_fast_1 = loaded.score_fast([s1, s2])
    assert np.allclose(probs_full_0, probs_full_1, atol=1e-6)
    assert np.allclose(probs_fast_0, probs_fast_1, atol=1e-6)

    # Empty batch & encoder mathematical equivalence (trimmed cls_only vs full 28-token untrimmed)
    assert loaded.score_fast([]).shape == (0,)
    assert loaded.score_full([]).shape == (0,)
    m_nodrop = BalatroValueNet(dropout=0.0).eval()
    tokens_28 = torch.randn(2, 28, 96)
    pm28 = batch["pad_mask"]
    with torch.inference_mode():
        cls_fast = m_nodrop.encoder(tokens_28, src_key_padding_mask=pm28, return_cls_only=True)
        cls_full = m_nodrop.encoder(tokens_28, src_key_padding_mask=pm28, return_cls_only=False)[:, 0, :]
        assert torch.allclose(cls_fast, cls_full, atol=1e-5)
    m_nodrop.train()
    with torch.no_grad():
        cls_train = m_nodrop.encoder(tokens_28, src_key_padding_mask=pm28, return_cls_only=True)
        assert torch.allclose(cls_fast, cls_train, atol=1e-5)


def test_eval_cache_autograd_and_bias_invalidation() -> None:
    """Regression test (Critical #1): score_fast inference_mode must not break eval autograd or serve stale mutated biases."""
    from balatro_ai.solver_v2.features import encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import BalatroValueNet

    model = BalatroValueNet(dropout=0.0).eval()
    s1 = base_state(ante=2, money=20, stake=3, state_name="SHOP")
    s1.jokers = [make_joker("j_jolly", index=1), make_joker("j_hanging_chad", index=2)]
    s2 = base_state(ante=5, money=30, stake=8, state_name="SHOP")
    s2.jokers = [make_joker("j_constellation", index=1, ability={"x_mult": 2.4})]
    s2.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot")]
    c1, c2 = evaluate_combat(s1, n_samples=6), evaluate_combat(s2, n_samples=6)
    batch = encode_owned_states_batch([s1, s2], combats=[c1, c2])

    # 1. Run score_fast inside inference_mode first (populates _eval_w)
    fast_before = model.score_fast([s1, s2])
    assert fast_before.shape == (2,)

    # 2. Eval mode WITH autograd enabled must run cleanly with zero inference-tensor / zero-grad errors
    model.eval()
    model.zero_grad(set_to_none=True)
    out = model(batch)
    out["win_cond_logit"].sum().backward()
    for layer in model.encoder.layers:
        for pname, p in (
            ("gate_attn", layer.gate_attn),
            ("gate_ffn", layer.gate_ffn),
            ("out_proj.weight", layer.out_proj.weight),
            ("out_proj.bias", layer.out_proj.bias),
            ("ff2.weight", layer.ff2.weight),
            ("ff2.bias", layer.ff2.bias),
        ):
            assert p.grad is not None, f"Missing gradient on {pname} after score_fast"
            assert torch.all(torch.isfinite(p.grad)) and float(p.grad.abs().sum()) > 0.0

    # 3. Bias mutations must invalidate _eval_w immediately and match unfused grad-enabled logits
    with torch.no_grad():
        for layer in model.encoder.layers:
            layer.out_proj.bias[:48].add_(1.5)
    fast_after_out = model.score_fast([s1, s2])
    assert not np.allclose(fast_before, fast_after_out, atol=1e-5)

    with torch.no_grad():
        for layer in model.encoder.layers:
            layer.ff2.bias[:48].add_(-1.25)
    fast_after_ff2 = model.score_fast([s1, s2])
    assert not np.allclose(fast_after_out, fast_after_ff2, atol=1e-5)

    model.eval()
    out_after = model(batch)
    probs_grad = torch.sigmoid(out_after["win_fast_logit"] / model.temp_fast.clamp(min=1e-3)).detach().cpu().numpy()
    assert np.allclose(fast_after_ff2, probs_grad, atol=1e-5)

    # 4. Dtype switch (float64) must invalidate cached float32 folded weights cleanly
    m64 = copy.deepcopy(model).double().eval()
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
    with torch.inference_mode():
        out64 = m64(b64)
        assert out64["win_fast_logit"].dtype == torch.float64 and torch.all(torch.isfinite(out64["win_fast_logit"]))


def test_batch_encoder_shallow_sibling_exact_parity() -> None:
    """Regression test (Critical #2): batched encoder matches collate(single) bit-for-bit across shallow siblings."""
    from balatro_ai.solver_v2.features import collate_encoded_states, encode_owned_state, encode_owned_states_batch

    base = base_state(ante=3, money=14, stake=6, state_name="SHOP")
    base.consumable_slots = 6
    base.jokers = [
        make_joker("j_perkeo", index=1),
        make_joker("j_gift", index=2),
        make_joker("j_delayed_grat", index=3),
        make_joker("j_erosion", index=4),
        make_joker("j_todo_list", index=5),
    ]
    base.targets = {"to_do_hand": "Pair"}

    siblings: List[GameState] = []

    # 1. j_perkeo + j_gift with consumables variations (empty -> Pluto -> Hermit)
    s_empty_c = copy.copy(base); s_empty_c.consumables = []
    s_planet_c = copy.copy(base); s_planet_c.consumables = [ConsumableCard(index=1, key="c_pluto", set="Planet")]
    s_hermit_c = copy.copy(base); s_hermit_c.consumables = [ConsumableCard(index=1, key="c_hermit", set="Tarot")]
    siblings.extend([s_empty_c, s_planet_c, s_hermit_c])

    # 2. j_delayed_grat + base_discards
    s_d2 = copy.copy(base); s_d2.base_discards = 2
    s_d5 = copy.copy(base); s_d5.base_discards = 5
    siblings.extend([s_d2, s_d5])

    # 3. j_erosion + starting_deck_size
    s_er52 = copy.copy(base); s_er52.starting_deck_size = 52
    s_er64 = copy.copy(base); s_er64.starting_deck_size = 64
    siblings.extend([s_er52, s_er64])

    # 4. j_todo_list + targets change
    s_td1 = copy.copy(base); s_td1.targets = {"to_do_hand": "High Card"}
    s_td2 = copy.copy(base); s_td2.targets = {"to_do_hand": "Straight Flush"}
    siblings.extend([s_td1, s_td2])

    # 5. probabilities_normal change with j_business / j_reserved_parking / j_hallucination
    s_prob1 = copy.copy(base)
    s_prob1.jokers = [make_joker("j_business", index=1), make_joker("j_reserved_parking", index=2), make_joker("j_hallucination", index=3)]
    s_prob1.probabilities_normal = 1.0
    s_prob2 = copy.copy(s_prob1); s_prob2.probabilities_normal = 2.0
    siblings.extend([s_prob1, s_prob2])

    # 6. blind_on_deck with empty blind_choices
    s_bod_s = copy.copy(base); s_bod_s.blind_choices = {}; s_bod_s.blind_on_deck = "Small"
    s_bod_b = copy.copy(base); s_bod_b.blind_choices = {}; s_bod_b.blind_on_deck = "Big"
    s_bod_x = copy.copy(base); s_bod_x.blind_choices = {}; s_bod_x.blind_on_deck = "Boss"
    siblings.extend([s_bod_s, s_bod_b, s_bod_x])

    # 7. 4 vs 5 negative consumables (consumable_slots_free + j_gift)
    c4 = [ConsumableCard(index=i + 1, key="c_pluto", set="Planet", edition="negative") for i in range(4)]
    c5 = [ConsumableCard(index=i + 1, key="c_pluto", set="Planet", edition="negative") for i in range(5)]
    s_c4 = copy.copy(base); s_c4.consumables = c4
    s_c5 = copy.copy(base); s_c5.consumables = c5
    siblings.extend([s_c4, s_c5])

    # 8. blind.disabled / blind.debuff / blind.name changes
    s_bl_act = copy.copy(base); s_bl_act.jokers = [make_joker("j_baron", index=1)]
    s_bl_act.blind = BlindInfo(key="bl_plant", name="The Plant", boss=True, disabled=False)
    s_bl_dis = copy.copy(s_bl_act); s_bl_dis.blind = BlindInfo(key="bl_plant", name="The Plant", boss=True, disabled=True)
    s_bl_deb1 = copy.copy(base); s_bl_deb1.blind = BlindInfo(key="bl_head", name="The Head", boss=True, debuff={"suit": "Hearts"}, disabled=False)
    s_bl_deb2 = copy.copy(base); s_bl_deb2.blind = BlindInfo(key="bl_head", name="The Head", boss=True, debuff={"suit": "Clubs"}, disabled=False)
    siblings.extend([s_bl_act, s_bl_dis, s_bl_deb1, s_bl_deb2])

    # 9. Empty full_deck + ability tallies, and j_trading with/without j_burglar
    s_ed1 = copy.copy(base); s_ed1.full_deck = []; s_ed1.jokers = [make_joker("j_steel_joker", index=1, ability={"steel_tally": 2})]
    s_ed2 = copy.copy(base); s_ed2.full_deck = []; s_ed2.jokers = [make_joker("j_steel_joker", index=1, ability={"steel_tally": 6})]
    s_tr1 = copy.copy(base); s_tr1.jokers = [make_joker("j_trading", index=1)]
    s_tr2 = copy.copy(base); s_tr2.jokers = [make_joker("j_trading", index=1), make_joker("j_burglar", index=2)]
    siblings.extend([s_ed1, s_ed2, s_tr1, s_tr2])

    batched = encode_owned_states_batch(siblings)
    collated = collate_encoded_states([encode_owned_state(s) for s in siblings])
    for k in collated:
        assert torch.equal(batched[k], collated[k]), f"Shallow-sibling mismatch in {k}: max={(batched[k].float() - collated[k].float()).abs().max()}"


def test_zero_joker_and_consumable_slots_not_coerced() -> None:
    """Regression test (Important #3): joker_slots=0 and consumable_slots=0 must not coerce to 5 and 2."""
    from balatro_ai.solver_v2.features import encode_owned_state
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    s_zero = base_state(ante=2, money=12, stake=4, state_name="SHOP")
    s_zero.joker_slots = 0
    s_zero.consumable_slots = 0
    s_zero.jokers = []
    s_zero.consumables = []
    enc0 = encode_owned_state(s_zero)
    _assert_encoded_contract(enc0, len(enc0["owned_vouchers"]))
    assert float(enc0["global_feats"][36]) == pytest.approx(0.0, abs=1e-6)
    assert float(enc0["global_feats"][37]) == pytest.approx(0.0, abs=1e-6)  # open_joker_slots == 0
    assert float(enc0["global_feats"][38]) == pytest.approx(0.0, abs=1e-6)  # joker_slots / 8 == 0
    assert float(enc0["global_feats"][43]) == pytest.approx(0.0, abs=1e-6)  # consumable_slots_free == 0

    s_neg = copy.copy(s_zero)
    s_neg.jokers = [make_joker("j_joker", index=1, edition="negative"), make_joker("j_jolly", index=2, edition="negative")]
    enc_neg = encode_owned_state(s_neg)
    assert float(enc_neg["global_feats"][36]) == pytest.approx(2.0, abs=1e-6)  # 2 / max(1, 0)
    assert float(enc_neg["global_feats"][37]) == pytest.approx(0.0, abs=1e-6)
    assert float(enc_neg["global_feats"][38]) == pytest.approx(0.0, abs=1e-6)

    vm = BootstrapValueV0()
    c_zero = evaluate_combat(s_zero, n_samples=6)
    sf = vm.score_full([(s_zero, c_zero), (s_neg, c_zero)])
    sfast = vm.score_fast([s_zero, s_neg])
    assert np.all(np.isfinite(sf)) and np.all((sf > 0.0) & (sf < 1.0))
    assert np.all(np.isfinite(sfast)) and np.all((sfast > 0.0) & (sfast < 1.0))


def test_balatro_value_net_fast_batch_300_under_15ms_cpu() -> None:
    """Benchmark score_fast(300 GameStates with freshly instantiated JokerCards) on CPU (4 threads) < 15.0 ms."""
    from balatro_ai.solver_v2.value_model import BalatroValueNet

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    time.sleep(0.22)  # Allow prior multi-thread OpenMP pool to idle before 4-thread timing
    try:
        model = BalatroValueNet().eval()
        base = base_state(deck="b_yellow", ante=4, money=25, stake=8, state_name="SHOP")
        base.vouchers = ["v_seed_money", "v_overstock"]
        base.jokers = [
            make_joker("j_constellation", index=1, ability={"x_mult": 2.2}),
            make_joker("j_hanging_chad", index=2),
            make_joker("j_photograph", index=3, eternal=True),
            make_joker("j_golden", index=4, rental=True),
        ]
        base.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot")]

        synth_keys = [
            "j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
            "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll", "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty",
            "j_half", "j_stencil", "j_four_fingers", "j_mime", "j_credit_card", "j_ceremonial", "j_banner",
            "j_mystic_summit", "j_marble", "j_loyalty_card", "j_8_ball", "j_misprint", "j_dusk", "j_raised_fist",
            "j_chaos", "j_fibonacci", "j_steel_joker", "j_scary_face", "j_abstract", "j_delayed_grat", "j_hack",
            "j_pareidolia", "j_gros_michel", "j_even_steven", "j_odd_todd", "j_scholar", "j_business", "j_supernova",
            "j_ride_the_bus", "j_space", "j_egg", "j_burglar", "j_blackboard", "j_runner", "j_ice_cream", "j_dna",
            "j_splash", "j_blue_joker", "j_sixth_sense", "j_constellation", "j_hiker", "j_faceless", "j_green_joker",
            "j_superposition", "j_todo_list", "j_cavendish", "j_card_sharp", "j_red_card", "j_madness", "j_square",
            "j_seance", "j_riff_raff", "j_vampire", "j_shortcut", "j_hologram", "j_vagabond", "j_baron", "j_cloud_9",
            "j_rocket", "j_obelisk", "j_midas_mask", "j_luchador", "j_photograph", "j_gift", "j_turtle_bean",
        ]
        editions = [None, "foil", "holo", "polychrome", "negative"]
        batch_300: List[GameState] = []
        for i in range(300):
            st = copy.copy(base)
            st.money = 4 + (i % 35)
            fresh_j5 = make_joker(
                synth_keys[i % len(synth_keys)],
                index=5,
                edition=editions[i % len(editions)],
                eternal=(i % 5 == 0),
                perishable=(i % 7 == 0),
                rental=(i % 9 == 0),
                sell_cost=2 + (i % 4),
            )
            st.jokers = list(base.jokers) + [fresh_j5]
            if i % 4 == 0:
                st.consumables = []
            if i % 6 == 0:
                st.hands = dict(base.hands)
                st.hands["Pair"] = copy.copy(base.hands["Pair"])
                st.hands["Pair"].level = 1 + (i % 3)
            batch_300.append(st)

        # Warmup
        warm = model.score_fast(batch_300)
        assert warm.shape == (300,)

        times_ms: List[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = model.score_fast(batch_300)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert out.shape == (300,) and out.dtype == np.float32
        med_ms = statistics.median(times_ms)
        assert med_ms < 15.0, f"score_fast(300) median {med_ms:.2f} ms >= 15.0 ms (runs={times_ms})"
    finally:
        torch.set_num_threads(prev_threads)


def test_transformer_gate_init_and_v2_green_iter6_checkpoint() -> None:
    """Task 9 regression: fresh GatedTransformerLayer initializes gates to -0.5; v2_green_iter6.pt loads with strict=True."""
    from balatro_ai.solver_v2.value_model import BalatroValueNet, load_value_model

    fresh = BalatroValueNet().eval()
    for layer in fresh.encoder.layers:
        assert torch.allclose(layer.gate_attn, torch.full_like(layer.gate_attn, -0.5))
        assert torch.allclose(layer.gate_ffn, torch.full_like(layer.gate_ffn, -0.5))

    ckpt = _REPO_ROOT / "balatro_ai/solver_v2/checkpoints/v2_green_iter6.pt"
    if ckpt.exists():
        loaded, _ = load_value_model(str(ckpt), device="cpu")
        st = base_state(deck="b_green", ante=4, money=20, stake=3, state_name="SHOP")
        st.jokers = [make_joker("j_jolly", index=1)]
        c = evaluate_combat(st, n_samples=8)
        pf = loaded.score_fast([st])
        pc = loaded.score_full([(st, c)])
        assert pf.shape == (1,) and 0.0 <= float(pf[0]) <= 1.0 and bool(np.isfinite(pf[0]))
        assert pc.shape == (1,) and 0.0 <= float(pc[0]) <= 1.0 and bool(np.isfinite(pc[0]))

    # B=200 (>160 chunk threshold) CPU chunked vs unchunked parity with mixed padding mask
    m_par = BalatroValueNet(dropout=0.0).eval()
    tokens_200 = torch.randn(200, 22, 96)
    pm_200 = torch.zeros(200, 22, dtype=torch.bool)
    pm_200[::3, 20:] = True
    pm_200[1::5, 19:] = True
    with torch.inference_mode():
        cls_chunked = m_par.encoder(tokens_200, src_key_padding_mask=pm_200, return_cls_only=True)
        cls_unchunked = m_par.encoder(tokens_200, src_key_padding_mask=pm_200, return_cls_only=False)[:, 0, :]
        assert cls_chunked.shape == (200, 96)
        assert torch.allclose(cls_chunked, cls_unchunked, atol=1e-5)


def test_perishable_horizon_canonicalization_and_prefix_cache_isolation() -> None:
    """Fix 1A: live Perishables that cannot expire before A8 Boss canonicalize to Clean; c_jpref never collides across rem_blinds."""
    from balatro_ai.solver_v2.features import collate_encoded_states, encode_owned_state, encode_owned_states_batch

    def _mk(ante: int, slot: str, perishable: bool, tally: int | None, debuff: bool = False, hidden: bool = False) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=20, stake=8, state_name="SHOP")
        st.blind_on_deck = slot
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Select" if slot == "Small" else "Defeated", "chips_needed": 10000},
            "Big": {"key": "bl_big", "state": "Select" if slot == "Big" else ("Defeated" if slot == "Boss" else "Upcoming"), "chips_needed": 15000},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select" if slot == "Boss" else "Upcoming", "chips_needed": 20000},
        }
        jk = make_joker("j_duo", index=1, perishable=perishable, perish_tally=tally, debuff=debuff)
        jk.hidden = hidden
        st.jokers = [jk]
        return st

    # 1. Ante 7 Big (rem_blinds=5): live P5 == Clean bit-for-bit; P4 keeps perishable=1; Ante 7 Small (rem_blinds=6) P5 keeps perishable=1
    e_a7b_clean = encode_owned_state(_mk(7, "Big", False, None))
    e_a7b_p5 = encode_owned_state(_mk(7, "Big", True, 5))
    for k in e_a7b_clean:
        assert np.array_equal(e_a7b_clean[k], e_a7b_p5[k]), f"Ante 7 Big P5 diverged from Clean on {k}"

    e_a7b_p4 = encode_owned_state(_mk(7, "Big", True, 4))
    assert int(e_a7b_p4["joker_cats"][0, 2]) & 2 == 2
    assert float(e_a7b_p4["joker_nums"][0, 4]) == pytest.approx(0.8, abs=1e-6)
    assert float(e_a7b_p4["global_feats"][40]) == pytest.approx(0.2, abs=1e-6)
    assert float(e_a7b_p4["global_feats"][41]) == pytest.approx(0.8, abs=1e-6)

    e_a7s_p5 = encode_owned_state(_mk(7, "Small", True, 5))
    assert int(e_a7s_p5["joker_cats"][0, 2]) & 2 == 2
    assert float(e_a7s_p5["global_feats"][40]) == pytest.approx(0.2, abs=1e-6)

    # 2. Ante 7 Boss (rem_blinds=4), Ante 8 Small (rem_blinds=3), and Ante 8 Big (rem_blinds=2) exact thresholds
    for ante_b, slot_b, rem_b in ((7, "Boss", 4), (8, "Small", 3), (8, "Big", 2)):
        e_cl = encode_owned_state(_mk(ante_b, slot_b, False, None))
        e_eq = encode_owned_state(_mk(ante_b, slot_b, True, rem_b))
        for k in e_cl:
            assert np.array_equal(e_cl[k], e_eq[k]), f"Ante {ante_b} {slot_b} P{rem_b} diverged from Clean on {k}"
        e_lt = encode_owned_state(_mk(ante_b, slot_b, True, rem_b - 1))
        assert int(e_lt["joker_cats"][0, 2]) & 2 == 2
        assert float(e_lt["joker_nums"][0, 4]) == pytest.approx((rem_b - 1) * 0.2, abs=1e-6)

    # 3. Ante 8 Boss (rem_blinds=1): live P1 == Clean; expired P0 (debuff=True and debuff=False) keeps perishable=1; hidden P5 at A7 Big == Clean hidden
    e_a8x_clean = encode_owned_state(_mk(8, "Boss", False, None))
    e_a8x_p1 = encode_owned_state(_mk(8, "Boss", True, 1))
    for k in e_a8x_clean:
        assert np.array_equal(e_a8x_clean[k], e_a8x_p1[k]), f"Ante 8 Boss P1 diverged from Clean on {k}"
    e_a8x_exp = encode_owned_state(_mk(8, "Boss", True, 0, debuff=True))
    assert int(e_a8x_exp["joker_cats"][0, 2]) == (2 | 8)
    assert float(e_a8x_exp["joker_nums"][0, 4]) == pytest.approx(0.0, abs=1e-6)
    e_a8x_p0_nodeb = encode_owned_state(_mk(8, "Boss", True, 0, debuff=False))
    assert int(e_a8x_p0_nodeb["joker_cats"][0, 2]) == 2
    assert float(e_a8x_p0_nodeb["joker_nums"][0, 4]) == pytest.approx(0.0, abs=1e-6)
    assert float(e_a8x_p0_nodeb["global_feats"][40]) == pytest.approx(0.0, abs=1e-6)
    assert float(e_a8x_p0_nodeb["global_feats"][41]) == pytest.approx(0.0, abs=1e-6)

    e_hid_clean = encode_owned_state(_mk(7, "Big", False, None, hidden=True))
    e_hid_p5 = encode_owned_state(_mk(7, "Big", True, 5, hidden=True))
    for k in e_hid_clean:
        assert np.array_equal(e_hid_clean[k], e_hid_p5[k]), f"Hidden Ante 7 Big P5 diverged from Clean on {k}"

    # 4. Endless Ante 9 keeps perishable=1
    e_a9_p5 = encode_owned_state(_mk(9, "Boss", True, 5))
    assert int(e_a9_p5["joker_cats"][0, 2]) & 2 == 2
    assert float(e_a9_p5["global_feats"][40]) == pytest.approx(0.2, abs=1e-6)

    # 5. Batch prefix-cache (c_jpref) isolation across mixed Ante 7 Small (rem_blinds=6) and Ante 7 Big (rem_blinds=5) sharing identical jokers
    shared_j0 = make_joker("j_jolly", index=1, perishable=True, perish_tally=5)
    shared_j1 = make_joker("j_joker", index=2)
    shared_j2 = make_joker("j_sly", index=2)
    st_s1 = _mk(7, "Small", False, None); st_s1.jokers = [shared_j0, shared_j1]
    st_s2 = _mk(7, "Small", False, None); st_s2.jokers = [shared_j0, shared_j2]
    st_s3 = _mk(7, "Small", False, None); st_s3.jokers = [shared_j0, shared_j1]
    st_b1 = _mk(7, "Big", False, None); st_b1.jokers = [shared_j0, shared_j1]
    st_b2 = _mk(7, "Big", False, None); st_b2.jokers = [shared_j0, shared_j2]
    st_b3 = _mk(7, "Big", False, None); st_b3.jokers = [shared_j0, shared_j1]
    mixed = [st_s1, st_s2, st_s3, st_b1, st_b2, st_b3]
    batched = encode_owned_states_batch(mixed)
    collated = collate_encoded_states([encode_owned_state(s) for s in mixed])
    for k in collated:
        assert torch.equal(batched[k], collated[k]), f"c_jpref collision across rem_blinds on {k}"
    assert int(batched["joker_cats"][2, 0, 2]) & 2 == 2
    assert int(batched["joker_cats"][5, 0, 2]) & 2 == 0


def test_rental_before_interest_econ_feature() -> None:
    """Fix 1B: Gold Stake Rental -$3 is deducted BEFORE interest when computing global_feats[28]."""
    from balatro_ai.solver_v2.features import encode_owned_state

    def _gf28(money: int, n_rentals: int, deck: str = "b_yellow", extra_jokers: Sequence[Any] = ()) -> float:
        st = base_state(deck=deck, ante=3, money=money, stake=8, state_name="SHOP")
        st.blind_on_deck = "Small"  # stake=8 Small blind base_cash == 0
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Select", "chips_needed": 1600},
            "Big": {"key": "bl_big", "state": "Upcoming", "chips_needed": 2400},
            "Boss": {"key": "bl_hook", "state": "Upcoming", "chips_needed": 3200},
        }
        st.jokers = [make_joker("j_joker", index=i + 1, rental=True) for i in range(n_rentals)] + list(extra_jokers)
        return float(encode_owned_state(st)["global_feats"][28])

    # $7 with 1 Rental -> eff_m=$4 (<$5 -> $0 interest, NOT $1): (0 + 0 - 3) * 0.04 = -0.12
    assert _gf28(7, 1) == pytest.approx(-0.12, abs=1e-6)
    # $8 with 1 Rental -> eff_m=$5 ($1 interest): (0 + 1 - 3) * 0.04 = -0.08
    assert _gf28(8, 1) == pytest.approx(-0.08, abs=1e-6)
    # $27 with 1 Rental (cap=25) -> eff_m=$24 ($4 interest, NOT $5): (0 + 4 - 3) * 0.04 = +0.04
    assert _gf28(27, 1) == pytest.approx(0.04, abs=1e-6)
    # $28 with 1 Rental (cap=25) -> eff_m=$25 ($5 interest): (0 + 5 - 3) * 0.04 = +0.08
    assert _gf28(28, 1) == pytest.approx(0.08, abs=1e-6)
    # Negative eff_m ($2 with 1 Rental -> eff_m=-1; -$5 with 2 Rentals -> eff_m=-11): $0 interest
    assert _gf28(2, 1) == pytest.approx(-0.12, abs=1e-6)
    assert _gf28(-5, 2) == pytest.approx(-0.24, abs=1e-6)
    # Green Deck never earns interest regardless of eff_m
    assert _gf28(20, 1, deck="b_green") == pytest.approx(-0.12, abs=1e-6)
    # To the Moon doubles interest per $5 bracket AFTER -$3 rental deduction ($27 -> 4*2=$8; $28 -> 5*2=$10)
    ttm_j = [make_joker("j_to_the_moon", index=2)]
    assert _gf28(27, 1, extra_jokers=ttm_j) == pytest.approx(0.20, abs=1e-6)
    assert _gf28(28, 1, extra_jokers=ttm_j) == pytest.approx(0.28, abs=1e-6)


def test_reroll_cost_and_free_rerolls_canonicalization() -> None:
    """Item 1: gb[33] canonicalizes to base_rc/15.0 (or 0 for outside-shop tag_d_six), gb[34]==0.0, and j_chaos econ is invariant to inflated reroll_cost."""
    from balatro_ai.solver_v2.features import collate_encoded_states, encode_owned_state, encode_owned_states_batch

    s_entry = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="BLIND_SELECT")
    s_entry.reroll_cost = 5
    s_entry.free_rerolls = 0
    s_entry.jokers = [make_joker("j_chaos", index=1)]

    s_shop = copy.copy(s_entry)
    s_shop.state_name = "SHOP"
    s_shop.reroll_cost = 9
    s_shop.free_rerolls = 2

    e_entry = encode_owned_state(s_entry)
    e_shop = encode_owned_state(s_shop)
    for k in e_entry:
        assert np.array_equal(e_entry[k], e_shop[k]), f"Shop reroll/free_rerolls contaminated {k}"
    assert float(e_shop["global_feats"][33]) == pytest.approx(5.0 / 15.0, abs=1e-6)
    assert float(e_shop["global_feats"][34]) == pytest.approx(0.0, abs=1e-6)

    s_surp = copy.copy(s_shop); s_surp.vouchers = ["v_reroll_surplus"]
    s_glut = copy.copy(s_shop); s_glut.vouchers = ["v_reroll_surplus", "v_reroll_glut"]
    assert float(encode_owned_state(s_surp)["global_feats"][33]) == pytest.approx(3.0 / 15.0, abs=1e-6)
    assert float(encode_owned_state(s_glut)["global_feats"][33]) == pytest.approx(1.0 / 15.0, abs=1e-6)

    # tag_d_six with reroll_cost=0 sets gb[33]=0.0 outside SHOP, but canonicalizes to base_rc/15.0 inside SHOP
    s_d6_out = copy.copy(s_entry); s_d6_out.tags = ["tag_d_six"]; s_d6_out.reroll_cost = 0
    s_d6_in = copy.copy(s_d6_out); s_d6_in.state_name = "SHOP"
    assert float(encode_owned_state(s_d6_out)["global_feats"][33]) == pytest.approx(0.0, abs=1e-6)
    assert float(encode_owned_state(s_d6_in)["global_feats"][33]) == pytest.approx(5.0 / 15.0, abs=1e-6)

    # Batch vs collate exact parity (verifies gfb_k cache keys)
    all_s = [s_entry, s_shop, s_surp, s_glut, s_d6_out, s_d6_in]
    bat = encode_owned_states_batch(all_s)
    col = collate_encoded_states([encode_owned_state(s) for s in all_s])
    for k in col:
        assert torch.equal(bat[k], col[k]), f"Batch mismatch on {k}"


def test_blueprint_brainstorm_order_invariant_encoding() -> None:
    """Item 2: j_blueprint/j_brainstorm resolve to best compatible live joker (subtracting target edition, adding own) when no joker is hidden."""
    import math
    from balatro_ai.solver_v2.features import collate_encoded_states, encode_owned_state, encode_owned_states_batch

    s_right = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    s_right.jokers = [
        make_joker("j_joker", index=1),
        make_joker("j_cavendish", index=2, edition="polychrome"),
        make_joker("j_blueprint", index=3, edition="foil"),
    ]
    s_reord = copy.copy(s_right)
    s_reord.jokers = [
        make_joker("j_blueprint", index=1, edition="foil"),
        make_joker("j_cavendish", index=2, edition="polychrome"),
        make_joker("j_joker", index=3),
    ]
    e_r, e_o = encode_owned_state(s_right), encode_owned_state(s_reord)
    # Blueprint at rightmost slot copies raw Cavendish 3.0x (NOT 4.5x polychrome) + own Foil (+50 chips)
    assert float(e_r["joker_nums"][2, 0]) == pytest.approx(math.log1p(50.0) / 6.0, abs=1e-5)
    assert float(e_r["joker_nums"][2, 2]) == pytest.approx(math.log(3.0) / 3.0, abs=1e-5)
    assert np.allclose(e_r["global_feats"][61:72], e_o["global_feats"][61:72], atol=1e-6)

    # Brainstorm skips slot-0 incompatible j_golden and copies j_duo (2.0x)
    s_bs = base_state(deck="b_yellow", ante=4, money=20, stake=8, state_name="SHOP")
    s_bs.jokers = [make_joker("j_golden", index=1), make_joker("j_duo", index=2), make_joker("j_brainstorm", index=3)]
    e_bs = encode_owned_state(s_bs)
    assert float(e_bs["joker_nums"][2, 2]) == pytest.approx(math.log(2.0) / 3.0, abs=1e-5)

    # Compatible econ joker (j_mail) copied by Blueprint boosts gb[28]
    s_ec_bp = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
    s_ec_bp.jokers = [make_joker("j_joker", index=1), make_joker("j_mail", index=2), make_joker("j_blueprint", index=3)]
    s_ec_no = copy.copy(s_ec_bp)
    s_ec_no.jokers = [make_joker("j_joker", index=1), make_joker("j_mail", index=2), make_joker("j_joker", index=3)]
    assert float(encode_owned_state(s_ec_bp)["global_feats"][28]) > float(encode_owned_state(s_ec_no)["global_feats"][28]) + 0.10

    # Amber Acorn hidden joker -> safe fallback (does not peek at hidden jokers)
    s_hid = copy.copy(s_right)
    j_hid = make_joker("j_cavendish", index=2)
    j_hid.hidden = True
    s_hid.jokers = [make_joker("j_joker", index=1), j_hid, make_joker("j_blueprint", index=3)]
    e_hid = encode_owned_state(s_hid)
    assert float(e_hid["joker_nums"][2, 2]) == pytest.approx(0.0, abs=1e-6)

    # Batch parity including shared prefix before newly appended Blueprint
    s_pre = copy.copy(s_right); s_pre.jokers = s_right.jokers[:2]
    s_alt = copy.copy(s_right); s_alt.jokers = s_right.jokers[:2] + [make_joker("j_jolly", index=3)]
    all_s = [s_pre, s_alt, s_right, s_reord, s_bs, s_ec_bp, s_hid]
    bat = encode_owned_states_batch(all_s)
    col = collate_encoded_states([encode_owned_state(s) for s in all_s])
    for k in col:
        assert torch.equal(bat[k], col[k]), f"Copier batch parity mismatch on {k}"


def test_sim_film_opt_in_head_and_checkpoint_compat(tmp_path: Path) -> None:
    """Item 8: opt-in BalatroValueNet(sim_film=True) adds derived owned + FiLM full head while preserving default ckpt compat and win_fast_logit sim invariance."""
    import math
    from balatro_ai.engine.cards import base_blind_amount
    from balatro_ai.solver_v2.features import encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import BalatroValueNet, load_value_model, save_value_model

    # 1. Default model unchanged & config omits sim_film
    m_def = BalatroValueNet().eval()
    assert not m_def.sim_film and not hasattr(m_def, "sim_film_mlp") and not hasattr(m_def, "derived_proj")
    p_def = tmp_path / "def.pt"
    save_value_model(m_def, str(p_def))
    ckpt_def = torch.load(str(p_def), map_location="cpu", weights_only=True)
    assert "sim_film" not in ckpt_def["config"]

    # 2. sim_film=True param count within [150k, 320k]
    m_film = BalatroValueNet(dropout=0.0, sim_film=True).eval()
    n_params = sum(p.numel() for p in m_film.parameters())
    assert 150_000 <= n_params <= 320_000, f"sim_film param count {n_params} out of [150k, 320k]"

    s1 = base_state(deck="b_yellow", ante=4, money=27, stake=8, state_name="SHOP")
    s1.vouchers = ["v_directors_cut"]
    s1.jokers = [
        make_joker("j_cavendish", index=1, perishable=True, perish_tally=3),
        make_joker("j_duo", index=2),
        make_joker("j_joker", index=3, eternal=True, rental=True),
    ]
    s1.full_deck[0].seal = "Blue"
    s1.full_deck[1].enhancement = "m_steel"
    s2 = copy.deepcopy(s1)
    s2.money = 4
    s2.boss_rerolled = True
    s2.vouchers = ["v_directors_cut"]
    c1, c2 = evaluate_combat(s1, n_samples=6), evaluate_combat(s2, n_samples=6)
    batch = encode_owned_states_batch([s1, s2], combats=[c1, c2])

    # 3. Verify _derived_owned & _rich_sim exact physics
    der = m_film._derived_owned(batch)
    assert der.shape == (2, 13) and torch.all(torch.isfinite(der))
    assert float(der[0, 0]) == pytest.approx(math.log1p(1.0), abs=1e-4)  # 1 Blue Seal
    assert float(der[0, 4]) == pytest.approx(math.log1p(1.0), abs=1e-4)  # 1 Steel card
    # Perishable Cavendish (ln 3) / (ln 3 + ln 2)
    assert float(der[0, 9]) == pytest.approx(math.log(3.0) / (math.log(3.0) + math.log(2.0)), abs=1e-4)
    assert float(der[0, 10]) == pytest.approx(math.log(2.0) * 0.25, abs=1e-4)  # non-perish prod_xm
    assert float(der[0, 11]) == pytest.approx(0.2, abs=1e-5)  # 1 eternal junk j_joker
    # Rental-before-interest: $27 - $3 = $24 -> 4 brackets -> 4 * 0.05 = 0.20
    assert float(der[0, 12]) == pytest.approx(0.20, abs=1e-5)

    batch_ctr = {k: v.clone() for k, v in batch.items()}
    batch_ctr["sim_feats"][:, 9] = 1.0  # boss counter active
    rs = m_film._rich_sim(batch_ctr)
    assert rs.shape == (2, 16)
    # s1 has v_directors_cut + $27 + not boss_rerolled -> can_rr=1, unmitigated_boss_counter=0
    assert float(rs[0, 12]) == pytest.approx(1.0, abs=1e-6)
    assert float(rs[0, 13]) == pytest.approx(0.0, abs=1e-6)
    # s2 has boss_rerolled=True and money=$4 -> can_rr=0, unmitigated_boss_counter=1
    assert float(rs[1, 12]) == pytest.approx(0.0, abs=1e-6)
    assert float(rs[1, 13]) == pytest.approx(1.0, abs=1e-6)
    # Ante+1 / Ante+2 log offset recovery
    exp_off1 = math.log(float(base_blind_amount(8, 8)) / float(base_blind_amount(5, 8))) * 0.25
    assert float(rs[0, 10] - batch_ctr["sim_feats"][0, 6]) == pytest.approx(exp_off1, abs=1e-5)

    # 4. Strict sim_feats invariance for win_fast_logit, sensitivity for win_cond_logit
    b_pert = {k: v.clone() for k, v in batch.items()}
    b_pert["sim_feats"] = torch.tensor([[0.99, 0.99, 2.0, 2.0, 2.0, 2.0, 1.5, 1.0, 0.8, 0.0], [0.01, 0.01, -2.0, -2.0, -2.0, -2.0, -1.5, -2.0, 0.0, 1.0]], dtype=torch.float32)
    with torch.inference_mode():
        o1 = m_film(batch)
        o2 = m_film(b_pert)
    assert torch.allclose(o1["win_fast_logit"], o2["win_fast_logit"], atol=1e-7)
    assert torch.allclose(o1["reach_ante_logits"], o2["reach_ante_logits"], atol=1e-7)
    assert torch.allclose(o1["expected_ante"], o2["expected_ante"], atol=1e-7)
    assert float((o1["win_cond_logit"] - o2["win_cond_logit"]).abs().max()) > 1e-4

    # 5. forward() == score_full() / score_fast() parity & autograd & save/load roundtrip & empty & float64
    pf0 = m_film.score_full([(s1, c1), (s2, c2)])
    pfast0 = m_film.score_fast([s1, s2])
    with torch.inference_mode():
        of = m_film(batch)
        assert np.allclose(pf0, torch.sigmoid(of["win_cond_logit"]).numpy(), atol=1e-5)
        assert np.allclose(pfast0, torch.sigmoid(of["win_fast_logit"]).numpy(), atol=1e-5)
    assert m_film.score_full([]).shape == (0,) and m_film.score_fast([]).shape == (0,)

    m_film.train()
    m_film.zero_grad(set_to_none=True)
    out_tr = m_film(batch)
    (out_tr["win_cond_logit"].sum() + out_tr["win_fast_logit"].sum()).backward()
    assert m_film.derived_proj[0].weight.grad is not None and float(m_film.derived_proj[0].weight.grad.abs().sum()) > 0.0
    assert m_film.sim_film_mlp[0].weight.grad is not None and float(m_film.sim_film_mlp[0].weight.grad.abs().sum()) > 0.0

    m_film.eval()
    p_film = tmp_path / "film.pt"
    save_value_model(m_film, str(p_film), meta={"sim_film_test": True})
    loaded_f, meta_f = load_value_model(str(p_film), device="cpu")
    assert loaded_f.sim_film and meta_f == {"sim_film_test": True}
    assert np.allclose(loaded_f.score_full([(s1, c1), (s2, c2)]), pf0, atol=1e-6)
    assert np.allclose(loaded_f.score_fast([s1, s2]), pfast0, atol=1e-6)

    m64 = copy.deepcopy(m_film).double().eval()
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
    with torch.inference_mode():
        o64 = m64(b64)
        assert o64["win_cond_logit"].dtype == torch.float64 and torch.all(torch.isfinite(o64["win_cond_logit"]))


def test_wave2b_bug4_live_to_the_moon_and_drunk_andy_parity() -> None:
    """Wave 2B: live To the Moon (interest_amount=2) has zero double-count; BootstrapV0 b_disc has zero drunk_andy double-count; checkpoints load strict=True."""
    from balatro_ai.solver_v2.features import encode_owned_state
    from balatro_ai.solver_v2.semantics import net_expected_econ_per_round
    from balatro_ai.solver_v2.value_model import BootstrapValueV0, load_value_model

    # 1. Live To the Moon (interest_amount=2 + j_to_the_moon) == synthetic (interest_amount=1 + j_to_the_moon) == $2/bracket
    s_syn = base_state(deck="b_yellow", ante=3, money=25, stake=8, state_name="SHOP")
    s_syn.blind_on_deck = "Small"
    s_syn.blind_choices = {"Small": {"key": "bl_small", "state": "Select", "chips_needed": 1600}, "Big": {"state": "Upcoming"}, "Boss": {"key": "bl_hook", "state": "Upcoming"}}
    s_syn.jokers = [make_joker("j_to_the_moon", index=1)]
    s_syn.interest_amount = 1
    s_live = copy.deepcopy(s_syn)
    s_live.interest_amount = 2
    assert float(encode_owned_state(s_live)["global_feats"][28]) == pytest.approx(float(encode_owned_state(s_syn)["global_feats"][28]), abs=1e-6)
    assert float(encode_owned_state(s_live)["global_feats"][28]) == pytest.approx(10.0 * 0.04, abs=1e-6)  # 5 brackets * $2 = $10 (NOT $15!)
    assert net_expected_econ_per_round(s_live) == pytest.approx(10.0, abs=1e-6)
    vm = BootstrapValueV0()
    assert float(vm.score_fast([s_live])[0]) == pytest.approx(float(vm.score_fast([s_syn])[0]), abs=1e-6)

    # 2. BootstrapValueV0 b_disc does NOT double-count j_drunkard / j_merry_andy when base_discards > 0
    for jk, live_disc in (("j_drunkard", 3), ("j_merry_andy", 5)):
        s_unset = base_state(deck="b_yellow", ante=3, money=20, stake=8, state_name="SHOP")
        s_unset.base_discards = 0
        s_unset.jokers = [make_joker(jk, index=1)]
        s_set = copy.deepcopy(s_unset)
        s_set.base_discards = live_disc  # Stake 8 base=2 + drunkard(1)=3 / merry_andy(3)=5
        assert float(vm.score_fast([s_set])[0]) == pytest.approx(float(vm.score_fast([s_unset])[0]), abs=1e-6)

    # 3. Both v2_green_iter6.pt and v2_gold_r6_film_ucb_0.pt load with strict=True and score cleanly
    c_s = evaluate_combat(s_live, n_samples=6)
    for ckpt_rel in ("balatro_ai/solver_v2/checkpoints/v2_green_iter6.pt", "balatro_ai/solver_v2/checkpoints/v2_gold_r6_film_ucb_0.pt"):
        ckpt_p = _REPO_ROOT / ckpt_rel
        if ckpt_p.exists():
            m_ck, _ = load_value_model(str(ckpt_p), device="cpu")
            pf, pfast = m_ck.score_full([(s_live, c_s)]), m_ck.score_fast([s_live])
            assert 0.0 < float(pf[0]) < 1.0 and 0.0 < float(pfast[0]) < 1.0


def test_film_version_2_derived_features_roundtrip_and_ckpt_compat(tmp_path: Path) -> None:
    """Wave 2G-C: opt-in film_version=2 computes 18-dim Gold-Stake derived features, round-trips strict=True, preserves sim invariance and R1-R6 ckpt compat."""
    from balatro_ai.solver_v2.features import encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import BalatroValueNet, load_value_model, save_value_model

    # 1. Default film_version=1 & sim_film=False coercion
    m_base = BalatroValueNet(sim_film=False, film_version=2).eval()
    assert not m_base.sim_film and m_base.film_version == 1 and not hasattr(m_base, "derived_proj")
    m_v1 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True).eval()
    assert m_v1.sim_film and m_v1.film_version == 1 and m_v1.derived_proj[0].in_features == 13
    m_v2 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=2).eval()
    assert m_v2.sim_film and m_v2.film_version == 2 and m_v2.derived_proj[0].in_features == 18

    def _mk_shop(ante: int, slot: str, money: int, hand_size: int, jokers: List[Any]) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=money, stake=8, state_name="SHOP")
        st.blind_on_deck = slot
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Select" if slot == "Small" else "Defeated", "chips_needed": 300},
            "Big": {"key": "bl_big", "state": "Select" if slot == "Big" else ("Defeated" if slot == "Boss" else "Upcoming"), "chips_needed": 450},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select" if slot == "Boss" else "Upcoming", "chips_needed": 600},
        }
        st.hand_size = hand_size
        st.jokers = jokers
        return st

    # State 0: v1 vs v2 et_junk contrast (4 cores + 4 v2-only eternal junks: econ, ER scaler, poly junk, high-chip flat)
    s_junk = _mk_shop(3, "Small", 20, 8, [
        make_joker("j_duo", index=1, eternal=True),
        make_joker("j_blueprint", index=2, eternal=True),
        make_joker("j_hanging_chad", index=3, eternal=True),
        make_joker("j_green_joker", index=4, eternal=True),
        make_joker("j_golden", index=5, eternal=True),
        make_joker("j_abstract", index=6, eternal=True, rental=True),
        make_joker("j_misprint", index=7, edition="polychrome", eternal=True),
        make_joker("j_stuntman", index=8, eternal=True),
    ])
    # State 1: Ante 1 Small (rem_rounds=23), 1 ER + 1 R, $2 -> post_m=-4, hs=5
    s_er1 = _mk_shop(1, "Small", 2, 5, [
        make_joker("j_abstract", index=1, eternal=True, rental=True),
        make_joker("j_jolly", index=2, rental=True),
    ])
    # State 2: Ante 2 Small (rem_rounds=20), 2 ER + 1 R, $2 -> post_m=-7, f14 clamped to 4.0, hs=4 (Stuntman+Ectoplasm)
    s_er2 = _mk_shop(2, "Small", 2, 4, [
        make_joker("j_banner", index=1, eternal=True, rental=True),
        make_joker("j_egg", index=2, eternal=True, rental=True),
        make_joker("j_joker", index=3, rental=True),
    ])
    # State 3: Ante 8 Boss (rem_rounds=0), 1 ER, -$12 debt -> f14=0, f15=0.6, f16=0.75, hs=6 -> f17=0
    s_debt = _mk_shop(8, "Boss", -12, 6, [
        make_joker("j_trading", index=1, eternal=True, rental=True),
    ])
    # State 4: Deep bankruptcy -$50 with 2 Rentals -> f15 & f16 clamped to 2.0, debuffed Eternal core counted as et_junk
    s_bankrupt = _mk_shop(4, "Big", -50, 8, [
        make_joker("j_duo", index=1, eternal=True, debuff=True),
        make_joker("j_jolly", index=2, rental=True),
        make_joker("j_sly", index=3, rental=True),
    ])

    states = [s_junk, s_er1, s_er2, s_debt, s_bankrupt]
    combats = [evaluate_combat(s, n_samples=6) for s in states]
    batch = encode_owned_states_batch(states, combats=combats)

    der_v1 = m_v1._derived_owned(batch)
    der_v2 = m_v2._derived_owned(batch)
    assert der_v1.shape == (5, 13) and der_v2.shape == (5, 18)
    assert torch.all(torch.isfinite(der_v2))
    # Shared slots 0..10 and 12 match bit-for-bit
    assert torch.equal(der_v2[:, :11], der_v1[:, :11])
    assert torch.equal(der_v2[:, 12], der_v1[:, 12])

    # State 0: v1 flags 0 et_junk, v2 flags 4 (golden[E], abstract[ER], misprint<pol>[E], stuntman[E])
    assert float(der_v1[0, 11]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[0, 11]) == pytest.approx(0.8, abs=1e-6)
    assert float(der_v2[0, 13]) == pytest.approx(0.2, abs=1e-6)  # 1 ER (abstract)

    # State 1: 1 ER at A1 Small (rem=23/24), $2, 2 Rentals -> post_m=-4, hs=5
    assert float(der_v2[1, 11]) == pytest.approx(0.2, abs=1e-6)
    assert float(der_v2[1, 13]) == pytest.approx(0.2, abs=1e-6)
    assert float(der_v2[1, 14]) == pytest.approx(23.0 / 8.0, abs=1e-5)
    assert float(der_v2[1, 15]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[1, 16]) == pytest.approx(4.0 * 0.05, abs=1e-5)
    assert float(der_v2[1, 17]) == pytest.approx(0.5, abs=1e-6)

    # State 2: 2 ER at A2 Small (rem=20/24 -> 5.0 clamped to 4.0), $2, 3 Rentals -> post_m=-7, hs=4
    assert float(der_v2[2, 11]) == pytest.approx(0.4, abs=1e-6)  # banner[ER] + egg[ER]
    assert float(der_v2[2, 13]) == pytest.approx(0.4, abs=1e-6)
    assert float(der_v2[2, 14]) == pytest.approx(4.0, abs=1e-6)
    assert float(der_v2[2, 15]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[2, 16]) == pytest.approx(7.0 * 0.05, abs=1e-5)
    assert float(der_v2[2, 17]) == pytest.approx(1.0, abs=1e-6)

    # State 3: A8 Boss (rem=0), 1 ER (trading[ER]), money=-12, post_m=-15, hs=6
    assert float(der_v2[3, 11]) == pytest.approx(0.2, abs=1e-6)
    assert float(der_v2[3, 13]) == pytest.approx(0.2, abs=1e-6)
    assert float(der_v2[3, 14]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[3, 15]) == pytest.approx(12.0 * 0.05, abs=1e-5)
    assert float(der_v2[3, 16]) == pytest.approx(15.0 * 0.05, abs=1e-5)
    assert float(der_v2[3, 17]) == pytest.approx(0.0, abs=1e-6)

    # State 4: Deep bankruptcy clamp (40 * 0.05 = 2.0), debuffed eternal core -> et_junk=0.2, hs=8 -> 0.0
    assert float(der_v2[4, 11]) == pytest.approx(0.2, abs=1e-6)
    assert float(der_v2[4, 13]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[4, 15]) == pytest.approx(2.0, abs=1e-6)
    assert float(der_v2[4, 16]) == pytest.approx(2.0, abs=1e-6)
    assert float(der_v2[4, 17]) == pytest.approx(0.0, abs=1e-6)

    # 2. Forward pass & strict sim_feats invariance for win_fast_logit
    b_pert = {k: v.clone() for k, v in batch.items()}
    b_pert["sim_feats"] = torch.full_like(b_pert["sim_feats"], 0.77)
    with torch.inference_mode():
        o1 = m_v2(batch)
        o2 = m_v2(b_pert)
    assert o1["win_cond_logit"].shape == (5,) and o1["win_fast_logit"].shape == (5,)
    assert torch.allclose(o1["win_fast_logit"], o2["win_fast_logit"], atol=1e-7)
    assert torch.allclose(o1["reach_ante_logits"], o2["reach_ante_logits"], atol=1e-7)
    assert torch.allclose(o1["expected_ante"], o2["expected_ante"], atol=1e-7)
    assert float((o1["win_cond_logit"] - o2["win_cond_logit"]).abs().max()) > 1e-4

    # 3. Autograd & float64 & save/load round-trip (strict=True)
    m_v2.train()
    m_v2.zero_grad(set_to_none=True)
    out_tr = m_v2(batch)
    (out_tr["win_cond_logit"].sum() + out_tr["win_fast_logit"].sum()).backward()
    assert m_v2.derived_proj[0].weight.grad is not None and m_v2.derived_proj[0].weight.grad.shape == (128, 18)
    assert float(m_v2.derived_proj[0].weight.grad.abs().sum()) > 0.0

    m_v2.eval()
    pf0 = m_v2.score_full(list(zip(states, combats)))
    pfast0 = m_v2.score_fast(states)
    p_v2 = tmp_path / "film_v2.pt"
    save_value_model(m_v2, str(p_v2), meta={"film_v2": True})
    raw_ck = torch.load(str(p_v2), map_location="cpu", weights_only=True)
    assert raw_ck["config"]["sim_film"] is True and raw_ck["config"]["film_version"] == 2
    loaded_v2, meta_v2 = load_value_model(str(p_v2), device="cpu")
    assert loaded_v2.sim_film and loaded_v2.film_version == 2 and meta_v2 == {"film_v2": True}
    assert np.allclose(loaded_v2.score_full(list(zip(states, combats))), pf0, atol=1e-6)
    assert np.allclose(loaded_v2.score_fast(states), pfast0, atol=1e-6)

    m64 = copy.deepcopy(m_v2).double().eval()
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
    with torch.inference_mode():
        o64 = m64(b64)
        assert o64["win_cond_logit"].dtype == torch.float64 and torch.all(torch.isfinite(o64["win_cond_logit"]))

    # 4. Existing R1-R6 checkpoints load strict=True with film_version == 1
    for ckpt_rel, exp_film in (
        ("balatro_ai/solver_v2/checkpoints/v2_green_iter6.pt", False),
        ("balatro_ai/solver_v2/checkpoints/v2_gold_r6_film_ucb_0.pt", True),
        ("balatro_ai/solver_v2/checkpoints/v2_gold_r6_film_cfkd.pt", True),
        ("balatro_ai/solver_v2/checkpoints/v2_gold_r6_d96_955k_soup4.pt", False),
    ):
        ckpt_p = _REPO_ROOT / ckpt_rel
        if ckpt_p.exists():
            m_ck, _ = load_value_model(str(ckpt_p), device="cpu")
            assert m_ck.sim_film is exp_film and m_ck.film_version == 1
            pf, pfast = m_ck.score_full([(s_junk, combats[0])]), m_ck.score_fast([s_junk])
            assert 0.0 < float(pf[0]) < 1.0 and 0.0 < float(pfast[0]) < 1.0


def test_film_version_3_derived_features_roundtrip_and_ckpt_compat(tmp_path: Path) -> None:
    """Wave 8: opt-in film_version=3 computes 20-dim derived features (13 v1 + 7 LOO-positive), round-trips strict=True, and preserves ckpt compat."""
    import math
    from balatro_ai.solver_v2.features import FEATURE_VERSION, encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import BalatroValueNet, load_value_model, save_value_model

    assert FEATURE_VERSION == 1

    # 1. Coercion & derived_proj dimensions
    m_base = BalatroValueNet(sim_film=False, film_version=3).eval()
    assert not m_base.sim_film and not m_base.use_derived and m_base.film_version == 1 and not hasattr(m_base, "derived_proj")
    m_v1 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=1).eval()
    m_v2 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=2).eval()
    m_v3_film = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=3).eval()
    m_v3_der = BalatroValueNet(d_model=96, nhead=4, dim_ff=192, num_layers=3, dropout=0.0, sim_film=False, use_derived=True, film_version=3).eval()
    assert m_v3_film.sim_film and m_v3_film.use_derived and m_v3_film.film_version == 3 and m_v3_film.derived_proj[0].in_features == 20
    assert (not m_v3_der.sim_film) and m_v3_der.use_derived and m_v3_der.film_version == 3 and m_v3_der.derived_proj[0].in_features == 20
    assert not hasattr(m_v3_der, "sim_film_mlp")

    def _mk_shop(
        ante: int,
        slot: str,
        money: int,
        hand_size: int,
        jokers: List[Any],
        vouchers: Sequence[str] = (),
        base_hands: int = 4,
        base_discards: int = 2,
        deck_n: int = 52,
        n_blue: int = 0,
        n_steel: int = 0,
    ) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=money, stake=8, state_name="SHOP")
        st.blind_on_deck = slot
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Select" if slot == "Small" else "Defeated", "chips_needed": 300},
            "Big": {"key": "bl_big", "state": "Select" if slot == "Big" else ("Defeated" if slot == "Boss" else "Upcoming"), "chips_needed": 450},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select" if slot == "Boss" else "Upcoming", "chips_needed": 600},
        }
        st.hand_size = hand_size
        st.base_hands = base_hands
        st.base_discards = base_discards
        st.vouchers = list(vouchers)
        st.jokers = jokers
        cards = [copy.deepcopy(c) for c in st.full_deck]
        while len(cards) < deck_n:
            cards.append(make_card("Ace", "Spades", index=len(cards) + 1, sort_id=5000 + len(cards)))
        cards = cards[:deck_n]
        for i in range(n_blue):
            cards[i].seal = "Blue"
        for i in range(n_steel):
            cards[n_blue + i].enhancement = "m_steel"
        st.full_deck = cards
        return st

    # State 0: v1 vs v2 et_junk contrast (v3 MUST match v1 et_junk bit-for-bit, NOT v2!)
    s_junk = _mk_shop(3, "Small", 20, 8, [
        make_joker("j_duo", index=1, eternal=True),
        make_joker("j_blueprint", index=2, eternal=True),
        make_joker("j_hanging_chad", index=3, eternal=True),
        make_joker("j_green_joker", index=4, eternal=True),
        make_joker("j_golden", index=5, eternal=True),
        make_joker("j_abstract", index=6, eternal=True, rental=True),
        make_joker("j_misprint", index=7, edition="polychrome", eternal=True),
        make_joker("j_stuntman", index=8, eternal=True),
    ])

    # State 1: Ante 6 Small (rem=8/24), Hieroglyph+Petroglyph, 3H/1D, hs=4, 37-card thinned deck (2 Blue, 3 Steel), 1 live Mime + perishable Cavendish
    s_glyph_mime = _mk_shop(
        6, "Small", 25, 4,
        [make_joker("j_mime", index=1), make_joker("j_cavendish", index=2, perishable=True, perish_tally=2)],
        vouchers=["v_hieroglyph", "v_petroglyph"],
        base_hands=3, base_discards=1, deck_n=37, n_blue=2, n_steel=3,
    )

    # State 2: Ante 8 Big (rem=1/24), 6H/4D, hs=5, Hieroglyph only, 20-card deck + 2x live Hologram (.any() clamp!) + 2x live Mime, 1 Blue, 2 Steel
    s_2holo = _mk_shop(
        8, "Big", 30, 5,
        [
            make_joker("j_hologram", index=1, ability={"x_mult": 3.0}),
            make_joker("j_hologram", index=2, ability={"x_mult": 2.0}),
            make_joker("j_mime", index=3),
            make_joker("j_mime", index=4),
        ],
        vouchers=["v_hieroglyph"],
        base_hands=6, base_discards=4, deck_n=20, n_blue=1, n_steel=2,
    )

    # State 3: Ante 8 Boss (rem=0!), debuffed & Amber-Acorn-hidden Mime/Hologram masked by j_live, 72-card thick deck (clamped to -1.0), 3 Blue, 4 Steel
    j_mime_hid = make_joker("j_mime", index=2); j_mime_hid.hidden = True
    j_holo_hid = make_joker("j_hologram", index=4, ability={"x_mult": 4.0}); j_holo_hid.hidden = True
    s_masked_a8boss = _mk_shop(
        8, "Boss", 15, 6,
        [
            make_joker("j_mime", index=1, debuff=True),
            j_mime_hid,
            make_joker("j_hologram", index=3, debuff=True, ability={"x_mult": 4.0}),
            j_holo_hid,
        ],
        vouchers=["v_petroglyph"],
        base_hands=4, base_discards=2, deck_n=72, n_blue=3, n_steel=4,
    )

    # State 4: Ante 8 Small, 20-card deck without Hologram (clamped to +1.5), huge non-perishable xmult (> target -> nonper_xm_def==0.0)
    s_thin_bigxm = _mk_shop(
        8, "Small", 20, 8,
        [make_joker("j_constellation", index=1, ability={"x_mult": 500.0}), make_joker("j_duo", index=2)],
        deck_n=20,
    )

    states = [s_junk, s_glyph_mime, s_2holo, s_masked_a8boss, s_thin_bigxm]
    combats = [evaluate_combat(s, n_samples=6) for s in states]
    batch = encode_owned_states_batch(states, combats=combats)

    der_v1 = m_v1._derived_owned(batch)
    der_v2 = m_v2._derived_owned(batch)
    der_v3 = m_v3_film._derived_owned(batch)
    assert der_v3.shape == (5, 20) and torch.all(torch.isfinite(der_v3))
    # Crucial pitfall check: der_v3[:, :13] MUST equal der_v1 bit-for-bit even where v1 vs v2 et_junk differs!
    assert float(der_v1[0, 11]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[0, 11]) == pytest.approx(0.8, abs=1e-6)
    assert torch.equal(der_v3[:, :13], der_v1)

    # Exact checks on all 7 new slots (13..19)
    # State 0: baseline 4H/2D, no glyphs, hs=8, Ante 3, 0 Blue/Steel, 52 cards
    assert float(der_v3[0, 13]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[0, 14]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[0, 15]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[0, 16]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[0, 17]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[0, 18]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[0, 19]) == pytest.approx(0.0, abs=1e-6)

    # State 1: 3H+1D -> -0.5; both glyphs -> 1.0; hs=4 -> 1.0; A6 nonper_xm=0 -> 0.9375; 2 Blue*2*(8/24); 37 cards -> 1.0; 3 Steel*2 - 3 Steel
    assert float(der_v3[1, 13]) == pytest.approx(-0.5, abs=1e-6)
    assert float(der_v3[1, 14]) == pytest.approx(1.0, abs=1e-6)
    assert float(der_v3[1, 15]) == pytest.approx(1.0, abs=1e-6)
    assert float(der_v3[1, 16]) == pytest.approx((0.75 - 0.375) * 2.5, abs=1e-5)
    assert float(der_v3[1, 17]) == pytest.approx(math.log1p(4.0) * (8.0 / 24.0), abs=1e-5)
    assert float(der_v3[1, 18]) == pytest.approx(1.0, abs=1e-5)
    assert float(der_v3[1, 19]) == pytest.approx(math.log1p(6.0) - math.log1p(3.0), abs=1e-5)

    # State 2: 6H+4D -> +1.0; Hiero only -> 0.5; hs=5 -> 0.5; A8 target 1.5625 - ln(6)*0.25; 1 Blue*3*(1/24); 2x Holo -> 0.0 (.any()!); 2 Steel*3 - 2 Steel
    assert float(der_v3[2, 13]) == pytest.approx(1.0, abs=1e-6)
    assert float(der_v3[2, 14]) == pytest.approx(0.5, abs=1e-6)
    assert float(der_v3[2, 15]) == pytest.approx(0.5, abs=1e-6)
    assert float(der_v3[2, 16]) == pytest.approx((1.0 - 0.375) * 2.5 - math.log(6.0) * 0.25, abs=1e-4)
    assert float(der_v3[2, 17]) == pytest.approx(math.log1p(3.0) * (1.0 / 24.0), abs=1e-5)
    assert float(der_v3[2, 18]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[2, 19]) == pytest.approx(math.log1p(6.0) - math.log1p(2.0), abs=1e-5)

    # State 3: A8 Boss (rem=0), debuffed & hidden Mime/Hologram excluded by j_live, 72 cards -> -1.0 clamp
    assert float(der_v3[3, 13]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[3, 14]) == pytest.approx(0.5, abs=1e-6)
    assert float(der_v3[3, 15]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[3, 16]) == pytest.approx((1.0 - 0.375) * 2.5, abs=1e-5)
    assert float(der_v3[3, 17]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[3, 18]) == pytest.approx(-1.0, abs=1e-6)
    assert float(der_v3[3, 19]) == pytest.approx(0.0, abs=1e-6)

    # State 4: positive thin clamp (+1.5) without Hologram, nonper_xm_def clamped to 0.0
    assert float(der_v3[4, 16]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v3[4, 18]) == pytest.approx(1.5, abs=1e-6)

    # 2. Strict sim_feats invariance, autograd, float64, and strict=True checkpoint round-trip for both v3 modes
    b_pert = {k: v.clone() for k, v in batch.items()}
    b_pert["sim_feats"] = torch.full_like(b_pert["sim_feats"], 0.83)
    for tag, net, exp_film in (("v3_film", m_v3_film, True), ("v3_der", m_v3_der, False)):
        net.eval()
        with torch.inference_mode():
            o1 = net(batch)
            o2 = net(b_pert)
        assert o1["win_cond_logit"].shape == (5,) and o1["win_fast_logit"].shape == (5,)
        assert torch.allclose(o1["win_fast_logit"], o2["win_fast_logit"], atol=1e-7)
        assert torch.allclose(o1["reach_ante_logits"], o2["reach_ante_logits"], atol=1e-7)
        assert torch.allclose(o1["expected_ante"], o2["expected_ante"], atol=1e-7)
        assert float((o1["win_cond_logit"] - o2["win_cond_logit"]).abs().max()) > 1e-4

        net.train()
        net.zero_grad(set_to_none=True)
        out_tr = net(batch)
        (out_tr["win_cond_logit"].sum() + out_tr["win_fast_logit"].sum()).backward()
        assert net.derived_proj[0].weight.grad is not None and net.derived_proj[0].weight.grad.shape == (net.d_model, 20)
        assert float(net.derived_proj[0].weight.grad.abs().sum()) > 0.0
        if exp_film:
            assert net.sim_film_mlp[0].weight.grad is not None and float(net.sim_film_mlp[0].weight.grad.abs().sum()) > 0.0

        net.eval()
        pf0 = net.score_full(list(zip(states, combats)))
        pfast0 = net.score_fast(states)
        p_ck = tmp_path / f"{tag}.pt"
        save_value_model(net, str(p_ck), meta={"tag": tag})
        raw_ck = torch.load(str(p_ck), map_location="cpu", weights_only=True)
        assert raw_ck["config"]["film_version"] == 3
        if exp_film:
            assert raw_ck["config"].get("sim_film") is True and "use_derived" not in raw_ck["config"]
        else:
            assert raw_ck["config"].get("use_derived") is True and "sim_film" not in raw_ck["config"]
        loaded, meta_out = load_value_model(str(p_ck), device="cpu")
        assert loaded.sim_film is exp_film and loaded.use_derived is True and loaded.film_version == 3 and meta_out == {"tag": tag}
        assert np.allclose(loaded.score_full(list(zip(states, combats))), pf0, atol=1e-6)
        assert np.allclose(loaded.score_fast(states), pfast0, atol=1e-6)

        m64 = copy.deepcopy(net).double().eval()
        b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
        with torch.inference_mode():
            o64 = m64(b64)
            assert o64["win_cond_logit"].dtype == torch.float64 and torch.all(torch.isfinite(o64["win_cond_logit"]))

    # 3. Existing checkpoints load strict=True cleanly
    for ckpt_rel in (
        "balatro_ai/solver_v2/checkpoints/v2_green_iter6.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r6_film_ucb_0.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r7_film_0.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r7b_film_0.pt",
    ):
        ckpt_p = _REPO_ROOT / ckpt_rel
        assert ckpt_p.exists(), f"Missing expected checkpoint {ckpt_p}"
        m_ck, _ = load_value_model(str(ckpt_p), device="cpu")
        pf, pfast = m_ck.score_full([(s_junk, combats[0])]), m_ck.score_fast([s_junk])
        assert 0.0 < float(pf[0]) < 1.0 and 0.0 < float(pfast[0]) < 1.0


def test_film_version_4_derived_and_rich_sim_roundtrip_and_compat(tmp_path: Path) -> None:
    """R10: clean film_version=4 (20 pure-physics derived floats + 17 _rich_sim floats), voucher/sim invariance, float64, strict=True roundtrip & ckpt compat."""
    import math
    from balatro_ai.engine.cards import HAND_ORDER, base_blind_amount
    from balatro_ai.solver_v2.features import FEATURE_VERSION, SIM_DIM, encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import BalatroValueNet, _LOG_A8_6X, load_value_model, save_value_model

    assert FEATURE_VERSION == 1 and HAND_ORDER[10] == "Pair" and HAND_ORDER[6] == "Flush" and HAND_ORDER[11] == "High Card"
    assert _LOG_A8_6X.shape == (8,) and _LOG_A8_6X.dtype == torch.float32

    # 1. Coercion, derived_proj width (20), sim_film_mlp width (SIM_DIM+7), and non-persistent _log_a8_6x buffer
    m_base = BalatroValueNet(sim_film=False, film_version=4).eval()
    assert not m_base.sim_film and not m_base.use_derived and m_base.film_version == 1
    assert not hasattr(m_base, "derived_proj") and not hasattr(m_base, "_log_a8_6x")
    m_v1 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=1).eval()
    m_v2 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=2).eval()
    m_v3 = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=3).eval()
    m_v4_film = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=4).eval()
    m_v4_der = BalatroValueNet(d_model=96, nhead=4, dim_ff=192, num_layers=3, dropout=0.0, sim_film=False, use_derived=True, film_version=4).eval()

    assert m_v1.derived_proj[0].in_features == 13 and m_v1.sim_film_mlp[0].in_features == SIM_DIM + 6
    assert m_v2.derived_proj[0].in_features == 18 and m_v2.sim_film_mlp[0].in_features == SIM_DIM + 6
    assert m_v3.derived_proj[0].in_features == 20 and m_v3.sim_film_mlp[0].in_features == SIM_DIM + 6
    assert m_v4_film.sim_film and m_v4_film.use_derived and m_v4_film.film_version == 4
    assert m_v4_film.derived_proj[0].in_features == 20 and m_v4_film.sim_film_mlp[0].in_features == SIM_DIM + 7
    assert hasattr(m_v4_film, "_log_a8_6x") and "_log_a8_6x" not in m_v4_film.state_dict()
    assert (not m_v4_der.sim_film) and m_v4_der.use_derived and m_v4_der.film_version == 4
    assert m_v4_der.derived_proj[0].in_features == 20 and not hasattr(m_v4_der, "sim_film_mlp")
    assert hasattr(m_v4_der, "_log_a8_6x") and "_log_a8_6x" not in m_v4_der.state_dict()

    def _mk_shop(
        ante: int,
        slot: str,
        money: int,
        stake: int = 8,
        hand_size: int = 8,
        base_hands: int = 4,
        base_discards: int = 2,
        jokers: Sequence[Any] = (),
        consumables: Sequence[Any] = (),
        vouchers: Sequence[str] = (),
        n_steel: int = 0,
        n_glass: int = 0,
    ) -> GameState:
        st = base_state(deck="b_yellow", ante=ante, money=money, stake=stake, state_name="SHOP")
        st.blind_on_deck = slot
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Select" if slot == "Small" else "Defeated", "chips_needed": 300},
            "Big": {"key": "bl_big", "state": "Select" if slot == "Big" else ("Defeated" if slot == "Boss" else "Upcoming"), "chips_needed": 450},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select" if slot == "Boss" else "Upcoming", "chips_needed": 600},
        }
        st.hand_size = hand_size
        st.base_hands = base_hands
        st.base_discards = base_discards
        st.vouchers = list(vouchers)
        st.jokers = list(jokers)
        st.consumables = list(consumables)
        cards = [copy.deepcopy(c) for c in st.full_deck]
        for i in range(n_steel):
            cards[i].enhancement = "m_steel"
        for i in range(n_glass):
            cards[n_steel + i].enhancement = "m_glass"
        st.full_deck = cards
        return st

    # State 0: v1 vs v2 et_junk contrast + Pair fallback (index 10; all lv=1, played=0) + Hieroglyph/Petroglyph vouchers + 1 Rental at $20
    s_pair_fb = _mk_shop(
        3, "Small", 20, stake=8, hand_size=8, base_hands=4, base_discards=2,
        jokers=[
            make_joker("j_duo", index=1, eternal=True),
            make_joker("j_blueprint", index=2, eternal=True),
            make_joker("j_hanging_chad", index=3, eternal=True),
            make_joker("j_green_joker", index=4, eternal=True),
            make_joker("j_golden", index=5, eternal=True),
            make_joker("j_abstract", index=6, eternal=True, rental=True),
            make_joker("j_misprint", index=7, edition="polychrome", eternal=True),
            make_joker("j_stuntman", index=8, eternal=True),
        ],
        vouchers=["v_hieroglyph", "v_petroglyph"],
    )

    # State 1: Ante 6 Small, $5, 2 Rentals, 0 non-perishable xMult, Flush (idx 6, max level) + Pair (idx 10, max played) weighting, 1 live Mime, 3 Steel, 2 Glass, 2 combat tarots + 1 non-combat tarot
    s_a6_flush_pair = _mk_shop(
        6, "Small", 5, stake=8, hand_size=8, base_hands=4, base_discards=2,
        jokers=[
            make_joker("j_mime", index=1),
            make_joker("j_cavendish", index=2, perishable=True, perish_tally=2, rental=True),
            make_joker("j_jolly", index=3, rental=True),
        ],
        consumables=[
            ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice"),
            ConsumableCard(index=2, key="c_chariot", set="Tarot", name="The Chariot"),
            ConsumableCard(index=3, key="c_hermit", set="Tarot", name="The Hermit"),
        ],
        n_steel=3, n_glass=2,
    )
    s_a6_flush_pair.hands = copy.deepcopy(s_a6_flush_pair.hands)
    s_a6_flush_pair.hands["Flush"].level = 4
    s_a6_flush_pair.hands["Flush"].played = 2
    s_a6_flush_pair.hands["Flush"].chips = 80
    s_a6_flush_pair.hands["Flush"].mult = 10
    s_a6_flush_pair.hands["Pair"].level = 2
    s_a6_flush_pair.hands["Pair"].played = 7
    s_a6_flush_pair.hands["Pair"].chips = 25
    s_a6_flush_pair.hands["Pair"].mult = 3

    # State 2: Ante 8 Boss, $40 (>= $25 -> rent_x_lowcash==0), High Card (idx 11 > 8!), huge nonper_xm (def==0), 2x live Mime + 12 Steel (clamps steel term to 4.0)
    s_a8_hc = _mk_shop(
        8, "Boss", 40, stake=8, hand_size=9, base_hands=5, base_discards=3,
        jokers=[
            make_joker("j_constellation", index=1, ability={"x_mult": 800.0}),
            make_joker("j_duo", index=2),
            make_joker("j_golden", index=3, rental=True),
            make_joker("j_mime", index=4),
            make_joker("j_mime", index=5),
        ],
        n_steel=12, n_glass=0,
    )
    s_a8_hc.hands = copy.deepcopy(s_a8_hc.hands)
    s_a8_hc.hands["High Card"].level = 6
    s_a8_hc.hands["High Card"].played = 12
    s_a8_hc.hands["High Card"].chips = 55
    s_a8_hc.hands["High Card"].mult = 6

    # State 3: Ante 5 Big, Stake 3, -$20 debt (clamps lowcash factor to 1.5), 2 Rentals, debuffed & hidden Mime ignored by j_live, 1 live Cavendish (partial nonper_xm_def), 1 combat tarot
    j_mime_hid = make_joker("j_mime", index=2); j_mime_hid.hidden = True
    s_a5_debt = _mk_shop(
        5, "Big", -20, stake=3, hand_size=8, base_hands=4, base_discards=3,
        jokers=[
            make_joker("j_mime", index=1, debuff=True),
            j_mime_hid,
            make_joker("j_joker", index=3, rental=True),
            make_joker("j_sly", index=4, rental=True),
            make_joker("j_cavendish", index=5),
        ],
        consumables=[ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot")],
        n_steel=4, n_glass=1,
    )

    states = [s_pair_fb, s_a6_flush_pair, s_a8_hc, s_a5_debt]
    combats = [evaluate_combat(s, n_samples=6) for s in states]
    batch = encode_owned_states_batch(states, combats=combats)

    der_v1 = m_v1._derived_owned(batch)
    der_v2 = m_v2._derived_owned(batch)
    der_v4 = m_v4_film._derived_owned(batch)
    assert der_v4.shape == (4, 20) and torch.all(torch.isfinite(der_v4))
    assert float(der_v1[0, 11]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v2[0, 11]) == pytest.approx(0.8, abs=1e-6)
    assert torch.equal(der_v4[:, :13], der_v1)

    # Strict owned_vouchers invariance on _derived_owned (NO v_hieroglyph shortcut!)
    batch_ov = {k: v.clone() for k, v in batch.items()}
    batch_ov["owned_vouchers"] = 1.0 - batch_ov["owned_vouchers"]
    assert torch.equal(der_v4, m_v4_film._derived_owned(batch_ov))

    # Padded consumable slots masked out by ~pad_mask[:, 24:28]
    batch_pad_c = {k: v.clone() for k, v in batch.items()}
    batch_pad_c["cons_nums"][:, :, 1] = torch.where(batch_pad_c["pad_mask"][:, 24:28], torch.ones_like(batch_pad_c["cons_nums"][:, :, 1]), batch_pad_c["cons_nums"][:, :, 1])
    assert torch.equal(der_v4, m_v4_film._derived_owned(batch_pad_c))

    # Exact numerical checks on all 7 new derived slots (13..19)
    gf = batch["global_feats"]
    for i in range(4):
        exp_net = float(gf[i, 28])
        assert float(der_v4[i, 13]) == pytest.approx(exp_net, abs=1e-6)
        assert float(der_v4[i, 14]) == pytest.approx(max(0.0, 0.24 - exp_net), abs=1e-6)

    # Slot 15: rent_x_lowcash
    assert float(der_v4[0, 15]) == pytest.approx(0.2 * ((25.0 - 20.0) / 25.0), abs=1e-5)
    assert float(der_v4[1, 15]) == pytest.approx(0.4 * ((25.0 - 5.0) / 25.0), abs=1e-5)
    assert float(der_v4[2, 15]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v4[3, 15]) == pytest.approx(0.4 * 1.5, abs=1e-5)

    # Slot 16 & 17: owned_log_vessel_gs (Pair fallback idx 10, Flush+Pair avg across all 12 hands, High Card idx 11, Stake 3 _log_a8_6x) & gs_draw_xmult
    def _exp_lv_gs(row: int, pc_v: float, pm_v: float, bh_v: float, bd_v: float, hsz_v: float, n_st: int, n_gl: int, n_mime: int, stake_v: int) -> tuple[float, float]:
        gs_x = math.log(2.0) * (1.0 - (1.0 - n_gl / 52.0) ** (hsz_v + 2.0 * bd_v)) + math.log(1.5) * min(4.0, (n_st / 52.0) * hsz_v * (1.0 + n_mime))
        tot_c = math.expm1(float(gf[row, 69]) * 7.0)
        tot_m = math.expm1(float(gf[row, 70]) * 6.0)
        l_xm = float(gf[row, 71]) * 4.0
        raw = (math.log(max(1.0, pc_v + tot_c)) + math.log(max(1.0, pm_v + tot_m)) + l_xm + math.log(bh_v) + gs_x - math.log(6.0 * float(base_blind_amount(8, stake_v)))) * 0.25
        return max(-2.0, min(2.0, raw)), gs_x

    for row, exp_args in (
        (0, (10.0, 2.0, 4.0, 2.0, 8.0, 0, 0, 0, 8)),                 # Pair fallback idx 10
        (1, (52.5, 6.5, 4.0, 2.0, 8.0, 3, 2, 1, 8)),                 # Flush (80,10) + Pair (25,3) avg across all 12 hands!
        (2, (55.0, 6.0, 5.0, 3.0, 9.0, 12, 0, 2, 8)),                # High Card idx 11 + steel clamp to 4.0
        (3, (10.0, 2.0, 4.0, 3.0, 8.0, 4, 1, 0, 3)),                 # Stake 3 + debuffed/hidden Mime excluded
    ):
        exp_lv, exp_gs = _exp_lv_gs(row, *exp_args)
        assert float(der_v4[row, 16]) == pytest.approx(exp_lv, abs=1e-4)
        assert float(der_v4[row, 17]) == pytest.approx(exp_gs, abs=1e-4)

    # Slot 18: held_combat_tarots
    assert float(der_v4[0, 18]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v4[1, 18]) == pytest.approx(1.0, abs=1e-6)
    assert float(der_v4[2, 18]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v4[3, 18]) == pytest.approx(0.5, abs=1e-6)

    # Slot 19: nonper_xm_def (uses unclamped nonper_xm)
    assert float(der_v4[0, 19]) == pytest.approx(0.0, abs=1e-6)  # Ante 3 -> target 0
    assert float(der_v4[1, 19]) == pytest.approx((0.75 - 0.375) * 2.5, abs=1e-5)  # Ante 6, 0 non-perishable xMult
    assert float(der_v4[2, 19]) == pytest.approx(0.0, abs=1e-6)  # huge nonper_xm > target
    assert float(der_v4[3, 19]) == pytest.approx((0.625 - 0.375) * 2.5 - math.log(3.0) * 0.25, abs=1e-4)  # Ante 5, 1 Cavendish (3x) partial deficit

    # 2. _rich_sim (17 floats for v4 vs 16 floats for v3) + exact vessel_gap_a58 check
    batch_rs = {k: v.clone() for k, v in batch.items()}
    batch_rs["sim_feats"][:, 7] = torch.tensor([-1.2, -0.8, 0.6, -1.5], dtype=torch.float32)
    rs_v3 = m_v3._rich_sim(batch_rs)
    rs_v4 = m_v4_film._rich_sim(batch_rs)
    assert rs_v3.shape == (4, 16) and rs_v4.shape == (4, 17)
    assert torch.equal(rs_v4[:, :16], rs_v3)
    assert float(rs_v4[0, 16]) == pytest.approx(0.0, abs=1e-6)           # Ante 3 -> 0
    assert float(rs_v4[1, 16]) == pytest.approx(0.8 * 0.5, abs=1e-6)     # Ante 6 -> 0.5 weight
    assert float(rs_v4[2, 16]) == pytest.approx(0.0, abs=1e-6)           # Ante 8, sf[7] > 0 -> clamped 0
    assert float(rs_v4[3, 16]) == pytest.approx(1.5 * 0.25, abs=1e-6)    # Ante 5 -> 0.25 weight

    # 3. Strict sim_feats invariance on win_fast_logit, autograd, float64 parity, and strict=True roundtrip for FiLMv4 & decoupled v4
    b_pert = {k: v.clone() for k, v in batch.items()}
    b_pert["sim_feats"] = torch.tensor(
        [[0.9, 0.9, 1.5, 1.5, 1.5, 1.5, 1.0, -1.7, 0.4, 0.0]] * 4, dtype=torch.float32
    )
    for tag, net, exp_film in (("v4_film", m_v4_film, True), ("v4_der", m_v4_der, False)):
        net.eval()
        with torch.inference_mode():
            o1 = net(batch)
            o2 = net(b_pert)
        assert o1["win_cond_logit"].shape == (4,) and o1["win_fast_logit"].shape == (4,)
        assert torch.allclose(o1["win_fast_logit"], o2["win_fast_logit"], atol=1e-7)
        assert torch.allclose(o1["reach_ante_logits"], o2["reach_ante_logits"], atol=1e-7)
        assert torch.allclose(o1["expected_ante"], o2["expected_ante"], atol=1e-7)
        assert float((o1["win_cond_logit"] - o2["win_cond_logit"]).abs().max()) > 1e-4

        net.train()
        net.zero_grad(set_to_none=True)
        out_tr = net(batch)
        (out_tr["win_cond_logit"].sum() + out_tr["win_fast_logit"].sum()).backward()
        assert net.derived_proj[0].weight.grad is not None and net.derived_proj[0].weight.grad.shape == (net.d_model, 20)
        assert float(net.derived_proj[0].weight.grad.abs().sum()) > 0.0
        if exp_film:
            assert net.sim_film_mlp[0].weight.grad is not None and net.sim_film_mlp[0].weight.grad.shape == (64, SIM_DIM + 7)
            assert float(net.sim_film_mlp[0].weight.grad.abs().sum()) > 0.0

        net.eval()
        pf0 = net.score_full(list(zip(states, combats)))
        pfast0 = net.score_fast(states)
        p_ck = tmp_path / f"{tag}.pt"
        save_value_model(net, str(p_ck), meta={"tag": tag})
        raw_ck = torch.load(str(p_ck), map_location="cpu", weights_only=True)
        assert raw_ck["config"]["film_version"] == 4
        if exp_film:
            assert raw_ck["config"].get("sim_film") is True and "use_derived" not in raw_ck["config"]
        else:
            assert raw_ck["config"].get("use_derived") is True and "sim_film" not in raw_ck["config"]
        loaded, meta_out = load_value_model(str(p_ck), device="cpu")
        assert loaded.sim_film is exp_film and loaded.use_derived is True and loaded.film_version == 4 and meta_out == {"tag": tag}
        assert np.allclose(loaded.score_full(list(zip(states, combats))), pf0, atol=1e-6)
        assert np.allclose(loaded.score_fast(states), pfast0, atol=1e-6)

        m64 = copy.deepcopy(net).double().eval()
        b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
        with torch.inference_mode():
            o64 = m64(b64)
            o32 = net(batch)
            assert o64["win_cond_logit"].dtype == torch.float64 and torch.all(torch.isfinite(o64["win_cond_logit"]))
            assert torch.allclose(o64["win_cond_logit"].float(), o32["win_cond_logit"], atol=1e-5)
            assert torch.allclose(o64["win_fast_logit"].float(), o32["win_fast_logit"], atol=1e-5)

    # 4. strict=True reload of existing v0/v1/v2/v3 checkpoints
    for ckpt_rel in (
        "balatro_ai/solver_v2/checkpoints/v2_green_iter6.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r7b_film_0.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r9_film_0.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r9b_film_0.pt",
    ):
        ckpt_p = _REPO_ROOT / ckpt_rel
        assert ckpt_p.exists(), f"Missing expected checkpoint {ckpt_p}"
        m_ck, _ = load_value_model(str(ckpt_p), device="cpu")
        pf, pfast = m_ck.score_full([(s_pair_fb, combats[0])]), m_ck.score_fast([s_pair_fb])
        assert 0.0 < float(pf[0]) < 1.0 and 0.0 < float(pfast[0]) < 1.0


def test_value_net_v5_equivariant_pair_bias_swiglu_film5_roundtrip_and_compat(tmp_path: Path) -> None:
    """Wave 11: ValueNet-V5 (equivariant, pair_bias, SwiGLU, drop_path, film_version=5) + BootstrapV0 Tier-A fixes + strict=True compat."""
    import math
    from balatro_ai.engine.cards import base_blind_amount
    from balatro_ai.solver_v2.features import SIM_DIM, encode_owned_states_batch
    from balatro_ai.solver_v2.value_model import (
        BalatroValueNet,
        BootstrapValueV0,
        _V5_JMASK,
        load_value_model,
        save_value_model,
    )

    # 1. BootstrapValueV0 Tier-A fixes: smooth debt ramp on [-10, 0] and in_round c_justice cons_val=0.18
    vm0 = BootstrapValueV0()
    s_debt_pts = []
    for m_val in (0, -2, -5, -10, -15):
        st = base_state(deck="b_yellow", ante=3, money=m_val, stake=8, state_name="SHOP")
        st.jokers = [make_joker("j_duo", index=1)]
        s_debt_pts.append(st)
    debt_scores = vm0.score_fast(s_debt_pts)
    assert debt_scores[0] > debt_scores[1] > debt_scores[2] > debt_scores[3]
    assert float(debt_scores[3]) == pytest.approx(float(debt_scores[4]), abs=1e-6)

    s_in_just = base_state(deck="b_yellow", ante=3, money=15, stake=8, state_name="SELECTING_HAND")
    s_in_just.jokers = [make_joker("j_duo", index=1)]
    s_in_just.consumables = [ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice")]
    s_in_char = copy.deepcopy(s_in_just)
    s_in_char.consumables = [ConsumableCard(index=1, key="c_chariot", set="Tarot", name="The Chariot")]
    c_j = vm0._owned_components(s_in_just, tuple({} for _ in range(9)))
    c_c = vm0._owned_components(s_in_char, tuple({} for _ in range(9)))
    assert float(c_j[6] - c_c[6]) == pytest.approx(1.0 * (0.18 - 0.015), abs=1e-5)

    # 2. Legacy default config omission + synthetic v1..v4 + real v2_gold_r9b_film_0.pt strict=True compat
    m_def = BalatroValueNet().eval()
    p_def = tmp_path / "v5_def.pt"
    save_value_model(m_def, str(p_def))
    cfg_def = torch.load(str(p_def), map_location="cpu", weights_only=True)["config"]
    for flag in ("equivariant", "pair_bias", "swiglu", "drop_path"):
        assert flag not in cfg_def
    for fv_leg in (1, 2, 3, 4):
        m_leg = BalatroValueNet(d_model=96, nhead=4, dim_ff=192, num_layers=3, dropout=0.0, sim_film=True, film_version=fv_leg).eval()
        p_leg = tmp_path / f"leg_v{fv_leg}.pt"
        save_value_model(m_leg, str(p_leg))
        m_leg_ld, _ = load_value_model(str(p_leg), device="cpu")
        assert m_leg_ld.film_version == fv_leg and not m_leg_ld.equivariant and not m_leg_ld.pair_bias and not m_leg_ld.swiglu
    for ckpt_rel in (
        "balatro_ai/solver_v2/checkpoints/v2_green_iter6.pt",
        "balatro_ai/solver_v2/checkpoints/v2_gold_r9b_film_0.pt",
    ):
        ckpt_p = _REPO_ROOT / ckpt_rel
        if ckpt_p.exists():
            m_ck, _ = load_value_model(str(ckpt_p), device="cpu")
            assert not m_ck.equivariant and not m_ck.pair_bias and not m_ck.swiglu
            s_probe = s_debt_pts[0]
            c_probe = evaluate_combat(s_probe, n_samples=6)
            pf, pfast = m_ck.score_full([(s_probe, c_probe)]), m_ck.score_fast([s_probe])
            assert 0.0 < float(pf[0]) < 1.0 and 0.0 < float(pfast[0]) < 1.0

    # 3. V5 3-arch roster instantiation, param checks, non-persistent buffers, SwiGLU + drop_path ramp
    assert _V5_JMASK.shape[1] == 4 and int(_V5_JMASK.sum().item()) == 18
    roster = {
        "d96": BalatroValueNet(d_model=96, nhead=4, dim_ff=192, num_layers=3, dropout=0.0, sim_film=True, film_version=5, equivariant=True, pair_bias=True, swiglu=False, drop_path=0.0),
        "d128": BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=5, equivariant=True, pair_bias=True, swiglu=False, drop_path=0.0),
        "sw160": BalatroValueNet(d_model=160, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=5, equivariant=True, pair_bias=True, swiglu=True, drop_path=0.08),
        "der_only": BalatroValueNet(d_model=96, nhead=4, dim_ff=192, num_layers=3, dropout=0.0, sim_film=False, use_derived=True, film_version=5, equivariant=True, pair_bias=True),
    }
    for name, m in roster.items():
        assert m.equivariant and m.pair_bias and m.film_version == 5
        assert m.joker_slot_emb is None and m.cons_slot_emb is None
        assert m.pair_w.shape == (4, 23, 23) and m.derived_proj[0].in_features == 24
        sd = m.state_dict()
        assert "_v5_jmask" not in sd and "_log_a8_6x" not in sd and "_blind_log_off" not in sd
        if m.sim_film:
            assert m.sim_film_mlp[0].in_features == 14
        # Non-zero pair_w so pair_bias is actively exercised everywhere!
        torch.manual_seed(101)
        with torch.no_grad():
            m.pair_w.normal_(std=0.25)
        m.eval()
    assert roster["sw160"].encoder.layers[0].ff1.out_features == 512
    assert [l.drop_path_p for l in roster["sw160"].encoder.layers] == pytest.approx([0.0, 0.08 / 3.0, 0.16 / 3.0, 0.08], abs=1e-6)

    def _mk_v5_shop(
        ante: int,
        slot: str,
        money: int,
        jokers: Sequence[Any],
        consumables: Sequence[Any] = (),
        vouchers: Sequence[str] = (),
        deck: str = "b_yellow",
    ) -> GameState:
        st = base_state(deck=deck, ante=ante, money=money, stake=8, state_name="SHOP")
        st.blind_on_deck = slot
        st.blind_choices = {
            "Small": {"key": "bl_small", "state": "Select" if slot == "Small" else "Defeated", "chips_needed": 300},
            "Big": {"key": "bl_big", "state": "Select" if slot == "Big" else ("Defeated" if slot == "Boss" else "Upcoming"), "chips_needed": 450},
            "Boss": {"key": "bl_hook", "name": "The Hook", "state": "Select" if slot == "Boss" else "Upcoming", "chips_needed": 600},
        }
        st.jokers = list(jokers)
        st.consumables = list(consumables)
        st.vouchers = list(vouchers)
        return st

    # 4. Exact permutation invariance (< 1e-6) on multi-joker (Blueprint/Brainstorm/Ceremonial/Chad/Photo) + multi-consumable
    j_list = [
        make_joker("j_blueprint", index=1, edition="foil"),
        make_joker("j_photograph", index=2, eternal=True),
        make_joker("j_hanging_chad", index=3),
        make_joker("j_ceremonial", index=4, ability={"mult": 22}),
        make_joker("j_brainstorm", index=5, rental=True),
        make_joker("j_constellation", index=6, perishable=True, perish_tally=3, ability={"x_mult": 2.2}),
    ]
    c_list = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice"),
        ConsumableCard(index=2, key="c_hermit", set="Tarot", name="The Hermit"),
        ConsumableCard(index=3, key="c_pluto", set="Planet", name="Pluto"),
    ]
    s_perm0 = _mk_v5_shop(4, "Small", 18, j_list, c_list, vouchers=["v_directors_cut"])
    s_perm1 = _mk_v5_shop(4, "Small", 18, [j_list[4], j_list[2], j_list[0], j_list[5], j_list[1], j_list[3]], [c_list[2], c_list[0], c_list[1]], vouchers=["v_directors_cut"])
    s_perm2 = _mk_v5_shop(4, "Small", 18, list(reversed(j_list)), list(reversed(c_list)), vouchers=["v_directors_cut"])
    cb_p = evaluate_combat(s_perm0, n_samples=6)
    b_perm = encode_owned_states_batch([s_perm0, s_perm1, s_perm2], combats=[cb_p, cb_p, cb_p])
    for name in ("d96", "d128", "sw160"):
        with torch.inference_mode():
            op = roster[name](b_perm)
        assert float((op["win_cond_logit"][0] - op["win_cond_logit"][1]).abs()) < 1e-6
        assert float((op["win_cond_logit"][0] - op["win_cond_logit"][2]).abs()) < 1e-6
        assert float((op["win_fast_logit"][0] - op["win_fast_logit"][1]).abs()) < 1e-6
        assert float((op["win_fast_logit"][0] - op["win_fast_logit"][2]).abs()) < 1e-6

    # 5. film_version==5 24D _derived_owned: is_core fix, debt monotonicity, 3 Goldmine channels, sim_feats & voucher invariance
    s_core_et = _mk_v5_shop(
        3, "Small", -10,
        [
            make_joker("j_burglar", index=1, eternal=True),
            make_joker("j_chicot", index=2, eternal=True),
            make_joker("j_burnt", index=3, eternal=True),
            make_joker("j_perkeo", index=4, eternal=True),
            make_joker("j_dna", index=5, eternal=True),
            make_joker("j_chicot", index=6, eternal=True, debuff=True),  # debuffed -> et_junk=0.2, excluded from leg_util
        ],
    )
    s_goldmines = _mk_v5_shop(
        2, "Big", -45,
        [
            make_joker("j_campfire", index=1),
            make_joker("j_hologram", index=2),
            make_joker("j_constellation", index=3, perishable=True, perish_tally=3),  # perishable -> excluded from slot 21
            make_joker("j_bull", index=4),
            make_joker("j_bootstraps", index=5),
            make_joker("j_bull", index=6),  # 3rd cash scaler -> capped at 2.0
            make_joker("j_perkeo", index=7, perishable=True, perish_tally=2),  # live perishable Perkeo still counts in slot 23!
        ],
        vouchers=["v_seed_money"],  # interest_cap=50 -> cap*4/100 = 2.0
    )
    s_green_cap = _mk_v5_shop(
        5, "Small", -5,
        [make_joker("j_bull", index=1), make_joker("j_joker", index=2, eternal=True)],
        deck="b_green",  # cap=0 -> clamped to 0.5
    )
    s_zero_j = _mk_v5_shop(6, "Boss", 25, [])  # max_j=0 test state too
    st_v5 = [s_core_et, s_goldmines, s_green_cap, s_zero_j]
    cb_v5 = [evaluate_combat(s, n_samples=6) for s in st_v5]
    b_v5 = encode_owned_states_batch(st_v5, combats=cb_v5)

    m_v4_ref = BalatroValueNet(d_model=128, nhead=4, dim_ff=256, num_layers=4, dropout=0.0, sim_film=True, film_version=4).eval()
    der_v4 = m_v4_ref._derived_owned(b_v5)
    der_v5 = roster["d128"]._derived_owned(b_v5)
    assert der_v5.shape == (4, 24) and torch.all(torch.isfinite(der_v5))
    # is_core fix: s_core_et has 5 live eternal core_extra + 1 debuffed eternal Chicot -> v5 et_junk == 0.2 (strictly < v4!)
    assert float(der_v5[0, 11]) == pytest.approx(0.2, abs=1e-6)
    assert float(der_v4[0, 11]) > float(der_v5[0, 11]) + 0.3
    # Non-et_junk shared slots 0..10, 12..19 equal v4 bit-for-bit
    assert torch.equal(der_v5[:, :11], der_v4[:, :11])
    assert torch.equal(der_v5[:, 12:20], der_v4[:, 12:20])
    # Slot 20: debt = (-money).clamp(0, 40) * 0.05 -> (-10 -> 0.5, -45 -> 2.0, -5 -> 0.25, +25 -> 0.0)
    assert [float(der_v5[i, 20]) for i in range(4)] == pytest.approx([0.5, 2.0, 0.25, 0.0], abs=1e-4)
    # Slot 21: nonper_scaling_xm_potential -> s_goldmines has 2 live nonper (campfire+hologram) * rem(19/24)
    rem_gm = float(b_v5["global_feats"][1, 23])
    assert float(der_v5[0, 21]) == pytest.approx(0.0, abs=1e-6)
    assert float(der_v5[1, 21]) == pytest.approx(min(3.0, 2.0 * rem_gm), abs=1e-5)
    # Slot 22: cash_scaler_potential -> s_goldmines: min(2, 3) * (0.50*4) * rem_gm; s_green_cap: 1 * 0.5 * rem_gr
    rem_gr = float(b_v5["global_feats"][2, 23])
    assert float(der_v5[1, 22]) == pytest.approx(min(4.0, 2.0 * 2.0 * rem_gm), abs=1e-5)
    assert float(der_v5[2, 22]) == pytest.approx(1.0 * 0.5 * rem_gr, abs=1e-5)
    # Slot 23: legendary_utility_value -> s_core_et: 2 live (chicot+perkeo, debuffed excluded) * rem_ce; s_goldmines: 1 * rem_gm
    rem_ce = float(b_v5["global_feats"][0, 23])
    assert float(der_v5[0, 23]) == pytest.approx(2.0 * rem_ce, abs=1e-5)
    assert float(der_v5[1, 23]) == pytest.approx(1.0 * rem_gm, abs=1e-5)
    assert float(der_v5[3, 23]) == pytest.approx(0.0, abs=1e-6)

    # Strict owned_vouchers invariance on _derived_owned & strict sim_feats invariance on win_fast_logit
    b_ov = {k: v.clone() for k, v in b_v5.items()}
    b_ov["owned_vouchers"] = 1.0 - b_ov["owned_vouchers"]
    assert torch.equal(der_v5, roster["d128"]._derived_owned(b_ov))
    b_sf = {k: v.clone() for k, v in b_v5.items()}
    b_sf["sim_feats"] = torch.tensor([[0.9, 0.7, 0.2, 0.6, -0.4, 0.3, -1.1, -0.9, 0.5, 1.0]] * 4, dtype=torch.float32)
    with torch.inference_mode():
        o1, o2 = roster["sw160"](b_v5), roster["sw160"](b_sf)
    assert torch.allclose(o1["win_fast_logit"], o2["win_fast_logit"], atol=1e-7)
    assert torch.allclose(o1["reach_ante_logits"], o2["reach_ante_logits"], atol=1e-7)
    assert torch.allclose(o1["expected_ante"], o2["expected_ante"], atol=1e-7)
    assert float((o1["win_cond_logit"] - o2["win_cond_logit"]).abs().max()) > 1e-4

    # 6. 14D orthogonal _rich_sim exact checks (including disjoint boss-counter cols 11/12 & a1_gap)
    b_rs = {k: v.clone() for k, v in b_sf.items()}
    b_rs["owned_vouchers"][0, :] = 0.0
    b_rs["global_feats"][3, 24] = math.log1p(25.0) / 5.0
    b_rs["owned_vouchers"][3, :] = 1.0  # can_rr = 1 on row 3 (Boss, $25)
    rs5 = roster["d128"]._rich_sim(b_rs)
    assert rs5.shape == (4, 14) and torch.all(torch.isfinite(rs5))
    assert float(rs5[0, 0]) == pytest.approx(0.8, abs=1e-6)        # p_avg
    assert float(rs5[0, 1]) == pytest.approx(-0.2, abs=1e-6)       # p_boss - p_next
    assert float(rs5[0, 2]) == pytest.approx(-0.1, abs=1e-6)       # q25_avg
    assert float(rs5[0, 3]) == pytest.approx(-0.6, abs=1e-6)       # q25_boss - q25_next
    assert float(rs5[0, 4]) == pytest.approx(0.55, abs=1e-6)       # spr_avg: 0.5*(0.4+0.7)
    assert float(rs5[0, 5]) == pytest.approx(0.3, abs=1e-6)        # spr_diff: 0.7-0.4
    assert float(rs5[0, 6]) == pytest.approx(-1.1, abs=1e-6)       # a8_2x
    off_a3 = math.log(float(base_blind_amount(8, 8)) / float(base_blind_amount(4, 8))) * 0.25
    assert float(rs5[0, 7]) == pytest.approx(max(0.0, -(-1.1 + off_a3)), abs=1e-5)
    assert float(rs5[3, 8]) == pytest.approx(0.9 * 0.5, abs=1e-5)  # Ante 6 v_gap
    assert float(rs5[0, 9]) == pytest.approx(0.5, abs=1e-6)        # hands_saved
    assert float(rs5[0, 10]) == pytest.approx(0.0, abs=1e-6) and float(rs5[0, 11]) == pytest.approx(1.0, abs=1e-6) and float(rs5[0, 12]) == pytest.approx(0.0, abs=1e-6)
    assert float(rs5[3, 10]) == pytest.approx(1.0, abs=1e-6) and float(rs5[3, 11]) == pytest.approx(0.0, abs=1e-6) and float(rs5[3, 12]) == pytest.approx(1.0, abs=1e-6)
    assert [float(rs5[i, 13]) for i in range(4)] == pytest.approx([1.0, 0.5, 1.0, 0.0], abs=1e-6)

    # 7. Edge cases: B=0, max_j=0, B=300 CPU chunking with pair_bias, autograd, float64, save/load round-trip
    b_z = encode_owned_states_batch([s_zero_j, copy.deepcopy(s_zero_j)], combats=[cb_v5[3], cb_v5[3]])
    for name, net in roster.items():
        assert net.score_fast([]).shape == (0,) and net.score_full([]).shape == (0,)
        with torch.inference_mode():
            oz = net(b_z)
            assert oz["win_cond_logit"].shape == (2,) and torch.all(torch.isfinite(oz["win_cond_logit"]))
        net.train()
        net.zero_grad(set_to_none=True)
        otr = net(b_v5)
        (otr["win_cond_logit"].sum() + otr["win_fast_logit"].sum()).backward()
        assert net.pair_w.grad is not None and float(net.pair_w.grad.abs().sum()) > 0.0
        assert net.derived_proj[0].weight.grad is not None and net.derived_proj[0].weight.grad.shape == (net.d_model, 24)
        net.eval()
        pf0, pfast0 = net.score_full(list(zip(st_v5, cb_v5))), net.score_fast(st_v5)
        p_ck = tmp_path / f"v5_{name}.pt"
        save_value_model(net, str(p_ck), meta={"arch": name})
        ld, meta_ld = load_value_model(str(p_ck), device="cpu")
        assert meta_ld == {"arch": name} and ld.equivariant and ld.pair_bias and ld.film_version == 5
        assert ld.swiglu is net.swiglu and ld.drop_path == pytest.approx(net.drop_path, abs=1e-6)
        assert np.allclose(ld.score_full(list(zip(st_v5, cb_v5))), pf0, atol=1e-6)
        assert np.allclose(ld.score_fast(st_v5), pfast0, atol=1e-6)

    # float64 parity + B=300 CPU chunking parity with non-zero pair_bias
    m_sw = roster["sw160"]
    m64 = copy.deepcopy(m_sw).double().eval()
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in b_v5.items()}
    with torch.inference_mode():
        o64, o32 = m64(b64), m_sw(b_v5)
        assert torch.allclose(o64["win_cond_logit"].float(), o32["win_cond_logit"], atol=1e-5)
        assert torch.allclose(o64["win_fast_logit"].float(), o32["win_fast_logit"], atol=1e-5)

    toks_300 = torch.randn(300, 24, 160)
    pm_300 = torch.zeros(300, 24, dtype=torch.bool)
    pm_300[::3, 21:] = True
    pb_300 = torch.randn(300, 4, 8, 8).clamp(-2.0, 2.0)
    with torch.inference_mode():
        cls_chunk = m_sw.encoder(toks_300, src_key_padding_mask=pm_300, return_cls_only=True, pair_bias=pb_300)
        cls_full = m_sw.encoder(toks_300, src_key_padding_mask=pm_300, return_cls_only=False, pair_bias=pb_300)[:, 0, :]
        assert cls_chunk.shape == (300, 160)
        assert torch.allclose(cls_chunk, cls_full, atol=1e-5)








