"""Comprehensive tests for `balatro_ai.solver_v4.net_v4` (`BalatroV4Net`)."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pytest
import torch

from balatro_ai.engine.cards import GameState
from balatro_ai.sim.env import HeadlessBalatroClient
from balatro_ai.solver_v2.fast_sim import CombatStats
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    ACT_TYPE_MAP,
    A_MAX_V4,
    DEC_CTX_V4,
    encode_decision_and_actions_v4,
    enumerate_macro_actions_v4,
    find_exit_slot_idx,
)
from balatro_ai.solver_v4.features_v4 import encode_v4_states_batch
from balatro_ai.solver_v4.net_v4 import (
    ACT_NEXT_ROUND,
    ACT_PACK_SKIP,
    ACT_SELECT_BLIND,
    V4_ARCH_PRESETS,
    BalatroV4Net,
    _MASK_NEG,
    load_v4_model,
    save_v4_model,
)
from balatro_ai.tests.conftest import base_state, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NET_V4_PATH = _REPO_ROOT / "balatro_ai" / "solver_v4" / "net_v4.py"


def _collect_real_phase_samples() -> Tuple[List[GameState], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int], List[str]]:
    """Harvest real Gold Stake SHOP, PACK, and BLIND_SELECT states from `HeadlessBalatroClient`."""
    wanted = {"BLIND_SELECT": None, "SHOP": None, "PACK": None}
    decks = ("b_yellow", "b_blue", "b_red", "b_checkered", "b_plasma")

    for seed_i in range(24):
        if all(v is not None for v in wanted.values()):
            break
        client = HeadlessBalatroClient(seed=f"V4NET_{seed_i}")
        st = client.start_run(deck=decks[seed_i % len(decks)], stake=8, seed=f"V4NET_{seed_i}")
        client._money += 30
        if seed_i % 2 == 1:
            client._vouchers.append("v_directors_cut")
            client._add_consumable("c_hermit")
        st = client.get_state()

        for _ in range(20):
            if st.game_over or st.won or all(v is not None for v in wanted.values()):
                break
            sn = str(st.state_name or "")
            if sn == "BLIND_SELECT":
                if wanted["BLIND_SELECT"] is None:
                    wanted["BLIND_SELECT"] = copy.deepcopy(st)
                st = client.select_blind()
            elif sn == "SELECTING_HAND":
                client._chips = float(client._blind.chips_needed) + 100.0
                st = client.play([1])
            elif sn == "ROUND_EVAL":
                st = client.cash_out()
            elif sn == "SHOP":
                if wanted["SHOP"] is None and st.shop_boosters and st.shop_jokers:
                    wanted["SHOP"] = copy.deepcopy(st)
                if wanted["PACK"] is None and st.shop_boosters:
                    b = st.shop_boosters[0]
                    st = client.buy_card("boosters", b.index)
                else:
                    st = client.next_round()
            elif "PACK" in sn or "BOOSTER" in sn:
                if wanted["PACK"] is None:
                    wanted["PACK"] = copy.deepcopy(st)
                st = client.pack_skip()
            else:
                break

    assert all(v is not None for v in wanted.values()), f"Missing real phases: {[k for k, v in wanted.items() if v is None]}"
    phase_order = ["SHOP", "PACK", "BLIND_SELECT"]
    states: List[GameState] = [wanted[p] for p in phase_order]  # type: ignore[misc]
    dcs: List[np.ndarray] = []
    ais: List[np.ndarray] = []
    ans: List[np.ndarray] = []
    exit_idxs: List[int] = []
    for st in states:
        slots = enumerate_macro_actions_v4(st)
        dc, ai, an = encode_decision_and_actions_v4(st, slots)
        dcs.append(dc)
        ais.append(ai)
        ans.append(an)
        exit_idxs.append(find_exit_slot_idx(slots))
    return states, dcs, ais, ans, exit_idxs, phase_order


def _pack_action_tensors(
    dcs: List[np.ndarray], ais: List[np.ndarray], ans: List[np.ndarray]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(np.stack(dcs, axis=0)),
        torch.from_numpy(np.stack(ais, axis=0)).long(),
        torch.from_numpy(np.stack(ans, axis=0)),
    )


def _dummy_combat(p_next: float = 0.85, p_boss: float = 0.65) -> CombatStats:
    return CombatStats(p_next, 5000.0, 8000.0, 2.0, p_boss, 9000.0, 12000.0, 0.7, 0.25, False, 3000.0, 6000.0)


@pytest.fixture(scope="module")
def real_phase_bundle() -> Dict[str, Any]:
    states, dcs, ais, ans, exit_idxs, phases = _collect_real_phase_samples()
    combats = [_dummy_combat(0.90, 0.75), _dummy_combat(0.60, 0.45), _dummy_combat(0.95, 0.88)]
    batch = encode_v4_states_batch(states, combats=combats)
    dc_t, ai_t, an_t = _pack_action_tensors(dcs, ais, ans)
    return {
        "states": states,
        "combats": combats,
        "phases": phases,
        "exit_idxs": exit_idxs,
        "dcs": dcs,
        "ais": ais,
        "ans": ans,
        "batch": batch,
        "dc_t": dc_t,
        "ai_t": ai_t,
        "an_t": an_t,
    }


# ---------------------------------------------------------------------------
# 1. Isolation & CUDA-Graph Static Hygiene
# ---------------------------------------------------------------------------


def test_net_v4_zero_legacy_imports_and_cuda_graph_ast_safety() -> None:
    src = _NET_V4_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_NET_V4_PATH))

    # Zero imports from balatro_ai.solver, balatro_ai.train, balatro_ai.solver_v3
    mods: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    for mod in mods:
        for bad in ("balatro_ai.solver", "balatro_ai.train", "balatro_ai.solver_v3"):
            assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod} in net_v4.py"

    # Zero `.item()` / `.tolist()` / `if <expr>.any()` inside any nn.Module forward / inference method!
    infer_classes = {"GatedStateLayer", "GatedStateEncoder", "GatedActionDecoderLayer", "BalatroV4Net"}
    infer_methods = {
        "forward",
        "forward_all",
        "forward_fast_logits",
        "forward_full_logits",
        "forward_pqv_tensors",
        "_encode_state_tokens",
        "_encode_actions",
        "_decode_action_heads",
        "_v_fast_raw_and_logit",
        "_v_cond_logit",
    }
    for cls_node in tree.body:
        if isinstance(cls_node, ast.ClassDef) and cls_node.name in infer_classes:
            for item in cls_node.body:
                if isinstance(item, ast.FunctionDef) and item.name in infer_methods:
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                            assert sub.func.attr not in ("item", "tolist"), (
                                f"Forbidden CPU sync `.{sub.func.attr}()` in {cls_node.name}.{item.name}"
                            )
                        if isinstance(sub, ast.If):
                            for cond_sub in ast.walk(sub.test):
                                if isinstance(cond_sub, ast.Call) and isinstance(cond_sub.func, ast.Attribute):
                                    assert cond_sub.func.attr not in ("any", "all"), (
                                        f"Forbidden dynamic tensor branch `if .{cond_sub.func.attr}()` "
                                        f"in {cls_node.name}.{item.name}"
                                    )


# ---------------------------------------------------------------------------
# 2. All 4 Presets: Instantiation, Param Counts, Forward, Backward & Grad Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_all_four_presets_forward_backward_and_grad_check(preset: str, real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(42)
    model = BalatroV4Net.from_preset(preset)
    model_alt = BalatroV4Net(preset=preset)
    assert model.get_config() == model_alt.get_config()

    total_p = model.count_parameters()
    bb_p = sum(p.numel() for p in model._backbone_parameters())
    dec_p = sum(p.numel() for p in model._decoder_parameters())
    assert bb_p + dec_p == total_p
    print(f"[BalatroV4Net preset={preset}] total={total_p:,} (backbone={bb_p:,}, decoder={dec_p:,})")
    assert total_p > 500_000

    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]
    B = batch["global_feats"].shape[0]

    # Eval parity: forward_fast_logits & forward_full_logits match forward_all & forward_pqv_tensors
    model.eval()
    with torch.no_grad():
        out_all = model.forward_all(batch, dc_t, ai_t, an_t)
        v_fast_l = model.forward_fast_logits(batch)
        v_full_l = model.forward_full_logits(batch)
        pol_t, q_p, vf_p, vs_p, vc_p = model.forward_pqv_tensors(batch, dc_t, ai_t, an_t)

    assert out_all["v_fast_logit"].shape == (B,)
    assert out_all["v_cond_logit"].shape == (B,)
    assert out_all["v_shop_logit"].shape == (B,)
    assert out_all["q_logits"].shape == (B, A_MAX_V4)
    assert out_all["q_probs"].shape == (B, A_MAX_V4)
    assert out_all["policy_logits"].shape == (B, A_MAX_V4)
    assert out_all["p_reach_a8_logit"].shape == (B,)
    assert out_all["outcome_9bin_logits"].shape == (B, 9)
    assert out_all["e_cash_next_ante"].shape == (B,)
    assert out_all["e_log_margin_a8"].shape == (B,)

    for k, t in out_all.items():
        assert torch.isfinite(t).all(), f"Non-finite in {preset} out_all[{k}]"
    assert torch.allclose(v_fast_l, out_all["v_fast_logit"], atol=1e-5)
    assert torch.allclose(v_full_l, out_all["v_cond_logit"], atol=1e-5)
    assert torch.allclose(pol_t, out_all["policy_logits"], atol=1e-5)
    assert torch.allclose(q_p, out_all["q_probs"], atol=1e-5)
    assert torch.allclose(vf_p, out_all["v_fast"], atol=1e-5)
    assert torch.allclose(vs_p, out_all["v_shop"], atol=1e-5)
    assert torch.allclose(vc_p, out_all["v_cond"], atol=1e-5)

    # Zero-initialized residual v_shop_head => initial v_shop_logit == v_fast_logit bit-exact!
    assert torch.allclose(out_all["v_shop_logit"], out_all["v_fast_logit"], atol=1e-6)

    # Train mode backward + gradient check across ALL primary + 4 auxiliary heads!
    model.train()
    opt = torch.optim.AdamW(model.get_backbone_param_groups(lr=1e-3, backbone_lr_mult=0.25))
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(batch, dc_t, ai_t, an_t)
        legal_f = ((ai_t[..., 15] & 1) != 0).float()
        loss = (
            out["v_fast_logit"].pow(2).mean()
            + out["v_cond_logit"].pow(2).mean()
            + out["v_shop_logit"].pow(2).mean()
            + (out["q_logits"].pow(2) * legal_f).sum() / legal_f.sum().clamp(min=1.0)
            + (out["policy_logits"] * legal_f).pow(2).sum() / legal_f.sum().clamp(min=1.0)
            + out["p_reach_a8_logit"].pow(2).mean()
            + out["outcome_9bin_logits"].pow(2).mean()
            + out["e_cash_next_ante"].pow(2).mean()
            + out["e_log_margin_a8"].pow(2).mean()
        )
        assert torch.isfinite(loss), f"Non-finite loss on {preset} step {step}"
        loss.backward()

        nonzero_grads = 0
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad for {preset}.{name} on step {step}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {preset}.{name} on step {step}"
            if p.grad.abs().max().item() > 0.0:
                nonzero_grads += 1
        assert nonzero_grads >= int(0.8 * len(list(model.parameters())))
        if step == 1:
            # After step 0 updates zero-init v_shop_head[-1], step 1 flows non-zero grads into v_shop_pool_score too!
            assert model.v_shop_pool_score.weight.grad.abs().max().item() > 0.0
        opt.step()


def test_equivariant_presets_joker_permutation_invariance() -> None:
    st = base_state(ante=3, money=15, stake=8, state_name="SHOP")
    st.joker_slots = 5
    st.jokers = [
        make_joker("j_cavendish", index=1, sort_id=1, sell_cost=3),
        make_joker("j_constellation", index=2, sort_id=2, sell_cost=4, ability={"x_mult": 1.8}),
        make_joker("j_golden", index=3, sort_id=3, sell_cost=3, edition="foil"),
        make_joker("j_hanging_chad", index=4, sort_id=4, sell_cost=2, perishable=True, perish_tally=3),
    ]
    st_perm = copy.deepcopy(st)
    st_perm.jokers = [st_perm.jokers[2], st_perm.jokers[0], st_perm.jokers[3], st_perm.jokers[1]]

    combat = _dummy_combat()
    b0 = encode_v4_states_batch([st], [combat])
    b1 = encode_v4_states_batch([st_perm], [combat])

    for preset in ("v4_eq160", "v4_deep128"):
        model = BalatroV4Net.from_preset(preset).eval()
        with torch.no_grad():
            o0 = model.forward_all(b0)
            o1 = model.forward_all(b1)
        for k in ("v_fast_logit", "v_cond_logit", "p_reach_a8_logit", "outcome_9bin_logits", "e_cash_next_ante", "e_log_margin_a8"):
            assert torch.allclose(o0[k], o1[k], atol=1e-5), f"{preset} broke Joker equivariance on {k}"


# ---------------------------------------------------------------------------
# 3. Real HeadlessBalatroClient Integration & High-Level Scoring APIs
# ---------------------------------------------------------------------------


def test_real_headless_client_end_to_end_scoring_and_has_sim_mask(real_phase_bundle: Dict[str, Any]) -> None:
    model = BalatroV4Net.from_preset("v4_sw192").eval()
    states = real_phase_bundle["states"]
    combats = real_phase_bundle["combats"]
    dcs, ais, ans = real_phase_bundle["dcs"], real_phase_bundle["ais"], real_phase_bundle["ans"]
    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]

    # High-level score_fast & score_full
    vf = model.score_fast(states)
    vc = model.score_full(list(zip(states, combats)))
    assert vf.shape == (3,) and vf.dtype == np.float32 and np.all((vf >= 0.0) & (vf <= 1.0))
    assert vc.shape == (3,) and vc.dtype == np.float32 and np.all((vc >= 0.0) & (vc <= 1.0))
    # Combat-conditioned score should differ from unconditional fast score when sim_feats is populated
    assert not np.allclose(vf, vc, atol=1e-6)

    # High-level score_policy_q_value with combats=None -> v_cond falls back to v_fast!
    pol0, qp0, vf0, vs0, vc0 = model.score_policy_q_value(states, dcs, ais, ans, combats=None)
    assert pol0.shape == (3, A_MAX_V4) and qp0.shape == (3, A_MAX_V4)
    assert np.allclose(vf0, vf, atol=1e-5)
    assert np.allclose(vc0, vf0, atol=1e-6)
    assert np.all((qp0 >= 0.0) & (qp0 <= 1.0))

    # Illegal slots strictly masked to _MASK_NEG
    for row in range(3):
        legal = (ais[row][:, 15] & 1) != 0
        assert np.all(pol0[row, ~legal] == _MASK_NEG)
        assert np.isfinite(pol0[row, legal]).all()

    # Mixed combats [combat, None, combat] -> row 1 falls back to v_fast, rows 0 & 2 match score_full!
    pol_m, qp_m, vf_m, vs_m, vc_m = model.score_policy_q_value(states, dcs, ais, ans, combats=[combats[0], None, combats[2]])
    assert np.allclose(vc_m[0], vc[0], atol=1e-5)
    assert np.allclose(vc_m[1], vf_m[1], atol=1e-6)
    assert np.allclose(vc_m[2], vc[2], atol=1e-5)

    # Direct tensor `has_sim_mask` check
    has_sim = torch.tensor([True, False, True], dtype=torch.bool)
    with torch.no_grad():
        _, _, vf_t, _, vc_t = model.forward_pqv_tensors(batch, dc_t, ai_t, an_t, has_sim_mask=has_sim)
    assert torch.allclose(vc_t[1], vf_t[1], atol=1e-6)
    assert not torch.allclose(vc_t[0], vf_t[0], atol=1e-6)

    # Empty batch (B = 0) safety across all entry points
    empty_b = encode_v4_states_batch([])
    e_dc = torch.zeros((0, DEC_CTX_V4), dtype=torch.float32)
    e_ai = torch.zeros((0, A_MAX_V4, ACT_INTS_V4), dtype=torch.long)
    e_an = torch.zeros((0, A_MAX_V4, ACT_NUMS_V4), dtype=torch.float32)
    assert model.forward_fast_logits(empty_b).shape == (0,)
    assert model.forward_full_logits(empty_b).shape == (0,)
    e_pqv = model.forward_pqv_tensors(empty_b, e_dc, e_ai, e_an)
    assert [t.shape for t in e_pqv] == [(0, A_MAX_V4), (0, A_MAX_V4), (0,), (0,), (0,)]
    assert model.forward_all(empty_b)["outcome_9bin_logits"].shape == (0, 9)
    assert model.score_fast([]).shape == (0,)
    assert model.score_full([]).shape == (0,)
    assert [a.shape for a in model.score_policy_q_value([], e_dc, e_ai, e_an)] == [
        (0, A_MAX_V4), (0, A_MAX_V4), (0,), (0,), (0,),
    ]


# ---------------------------------------------------------------------------
# 4. Dueling Counterfactual Q Exit-Baseline Invariant & Temperature Scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_dueling_q_exit_baseline_invariant(preset: str, real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(7)
    model = BalatroV4Net.from_preset(preset).eval()
    # Perturb zero-init v_shop_head[-1] and calibration temps so v_shop != v_fast and adv_raw != 0!
    with torch.no_grad():
        model.v_shop_head[-1].weight.normal_(std=0.25)
        model.v_shop_head[-1].bias.fill_(0.35)
        model.temp_fast.fill_(1.3)
        model.temp_shop.fill_(1.15)
        model.temp_full.fill_(1.25)
        model.temp_pol.fill_(0.85)

    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]
    exit_idxs = real_phase_bundle["exit_idxs"]

    with torch.no_grad():
        out = model.forward_all(batch, dc_t, ai_t, an_t)
        _, q_probs, _, v_shop_prob, _ = model.forward_pqv_tensors(batch, dc_t, ai_t, an_t)

    # Verify real exit action types exist on all 3 phases (next_round, pack_skip, select_blind)
    assert int(ai_t[0, exit_idxs[0], 0]) == ACT_NEXT_ROUND
    assert int(ai_t[1, exit_idxs[1], 0]) == ACT_PACK_SKIP
    assert int(ai_t[2, exit_idxs[2], 0]) == ACT_SELECT_BLIND

    # Exact Bellman optimal-value Dueling invariant: max_{a in legal} q_logits == v_shop_logit & max q_probs == v_shop_prob!
    legal_m0 = (ai_t[..., 15] & 1) != 0
    for row in range(ai_t.shape[0]):
        max_q = out["q_logits"][row, legal_m0[row]].max()
        max_qp = q_probs[row, legal_m0[row]].max()
        assert torch.allclose(max_q, out["v_shop_logit"][row], atol=1e-6), (
            f"{preset} row {row} violated max_legal q_logits == v_shop_logit"
        )
        assert torch.allclose(max_qp, v_shop_prob[row], atol=1e-6), (
            f"{preset} row {row} violated max_legal q_probs == v_shop_prob"
        )
        # Non-optimal legal actions (including exit when a better action exists) cleanly satisfy q_logits <= v_shop_logit!
        assert bool((out["q_logits"][row, legal_m0[row]] <= out["v_shop_logit"][row] + 1e-6).all())

    # Same invariant holds even when NO exit slot is present (universal legal-max Bellman centering)!
    ai_no_exit = ai_t.clone()
    for row, e_idx in enumerate(exit_idxs):
        ai_no_exit[row, e_idx, 0] = ACT_TYPE_MAP["reroll"]
    with torch.no_grad():
        out_ne = model.forward_all(batch, dc_t, ai_no_exit, an_t)
    legal_m = (ai_no_exit[..., 15] & 1) != 0
    for row in range(ai_no_exit.shape[0]):
        max_q = out_ne["q_logits"][row, legal_m[row]].max()
        assert torch.allclose(max_q, out_ne["v_shop_logit"][row], atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Save / Reload (`weights_only=True`) Bit-Exact Parity & `torch.compile`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_save_load_weights_only_bit_exact_parity(preset: str, tmp_path: Path, real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(101)
    model = BalatroV4Net.from_preset(preset).eval()
    with torch.no_grad():
        model.v_shop_head[-1].weight.normal_(std=0.1)
        model.temp_fast.fill_(1.2)
        model.temp_full.fill_(0.9)
        model.temp_shop.fill_(1.1)
        model.temp_pol.fill_(0.75)

    ckpt_path = tmp_path / f"{preset}.pt"
    meta_in = {
        "preset": preset,
        "epoch": np.int64(7),
        "val_loss": np.float32(0.1234),
        "tags": ["gold_stake", "v4"],
        "arr": np.array([1.0, 2.0], dtype=np.float32),
    }
    save_v4_model(model, ckpt_path, meta=meta_in)
    loaded, meta_out = load_v4_model(ckpt_path, device="cpu")

    assert loaded.get_config() == model.get_config()
    assert loaded.preset == preset
    assert meta_out["epoch"] == 7 and meta_out["tags"] == ["gold_stake", "v4"]

    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]
    with torch.no_grad():
        o1 = model.forward_all(batch, dc_t, ai_t, an_t)
        o2 = loaded.forward_all(batch, dc_t, ai_t, an_t)
        pqv1 = model.forward_pqv_tensors(batch, dc_t, ai_t, an_t)
        pqv2 = loaded.forward_pqv_tensors(batch, dc_t, ai_t, an_t)

    for k in o1:
        assert torch.max(torch.abs(o1[k] - o2[k])).item() <= 1e-6, f"Reload mismatch in {preset}.{k}"
    for t1, t2 in zip(pqv1, pqv2):
        assert torch.max(torch.abs(t1 - t2)).item() <= 1e-6


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_torch_compile_fullgraph_no_breaks(preset: str, real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(17)
    model = BalatroV4Net.from_preset(preset).eval()
    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]
    has_sim = torch.tensor([True, False, True], dtype=torch.bool)

    with torch.no_grad():
        ref_fast = model.forward_fast_logits(batch)
        ref_full = model.forward_full_logits(batch)
        ref_pqv = model.forward_pqv_tensors(batch, dc_t, ai_t, an_t, has_sim_mask=has_sim)

    # `fullgraph=True` strictly fails on ANY graph break / CPU sync / `.item()` / dynamic tensor control flow!
    c_fast = torch.compile(model.forward_fast_logits, fullgraph=True, backend="aot_eager")
    c_full = torch.compile(model.forward_full_logits, fullgraph=True, backend="aot_eager")
    c_pqv = torch.compile(model.forward_pqv_tensors, fullgraph=True, backend="aot_eager")

    with torch.no_grad():
        out_fast = c_fast(batch)
        out_full = c_full(batch)
        out_pqv = c_pqv(batch, dc_t, ai_t, an_t, has_sim)

    assert torch.allclose(out_fast, ref_fast, atol=1e-5)
    assert torch.allclose(out_full, ref_full, atol=1e-5)
    for t_c, t_r in zip(out_pqv, ref_pqv):
        assert torch.allclose(t_c, t_r, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. FP16 & BF16 Safety (Masked Slots, All-Pad Guard & Malformed Token-0 Guard)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_fp16_and_bf16_safety_including_all_masked_edge_cases(preset: str, real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(23)
    batch_fp32 = real_phase_bundle["batch"]
    dc_fp32 = real_phase_bundle["dc_t"]
    ai_t = real_phase_bundle["ai_t"]
    an_fp32 = real_phase_bundle["an_t"]
    exit_idxs = real_phase_bundle["exit_idxs"]

    # Build a pathological batch row: ALL 48 action slots masked, ALL jokers/cons/pack-hand masked,
    # AND malformed pad_mask[:, 0] = True (network MUST keep Token 0 unmasked!).
    bad_batch = {k: v.clone() for k, v in batch_fp32.items()}
    bad_batch["pad_mask"][1, :] = True  # Even Token 0 set True to verify safe_pm guard!
    bad_ai = ai_t.clone()
    bad_ai[1, :, 15] = 0  # Every single action slot masked (legal=0, visible=0)!

    for dtype in (torch.float16, torch.bfloat16):
        model = BalatroV4Net.from_preset(preset).to(dtype=dtype).eval()
        b_cast = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in bad_batch.items()}
        dc_c = dc_fp32.to(dtype=dtype)
        an_c = an_fp32.to(dtype=dtype)

        with torch.no_grad():
            vf_l = model.forward_fast_logits(b_cast)
            vc_l = model.forward_full_logits(b_cast)
            pol, qp, vf_p, vs_p, vc_p = model.forward_pqv_tensors(b_cast, dc_c, bad_ai, an_c)
            out_all = model.forward_all(b_cast, dc_c, bad_ai, an_c)

        for name, t in [
            ("vf_l", vf_l), ("vc_l", vc_l), ("pol", pol), ("qp", qp),
            ("vf_p", vf_p), ("vs_p", vs_p), ("vc_p", vc_p),
            *list(out_all.items()),
        ]:
            assert torch.isfinite(t).all(), f"{preset} ({dtype}) produced NaN/Inf in {name}"

        # Illegal slots strictly masked to _MASK_NEG without overflow
        assert (pol[1] == _MASK_NEG).all()
        # Bellman optimal-value Dueling invariant holds in FP16/BF16 on uncorrupted rows 0 & 2!
        leg_b = (bad_ai[..., 15] & 1) != 0
        for row in (0, 2):
            assert torch.allclose(out_all["q_logits"][row, leg_b[row]].max(), out_all["v_shop_logit"][row], atol=1e-3)
            assert torch.allclose(qp[row, leg_b[row]].max(), vs_p[row], atol=1e-3)


# ---------------------------------------------------------------------------
# 7. Backbone Freezing (`set_backbone_trainable`) & Optimizer Param Groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_set_backbone_trainable_and_param_groups(preset: str, real_phase_bundle: Dict[str, Any]) -> None:
    model = BalatroV4Net.from_preset(preset)
    all_ids = {id(p) for p in model.parameters()}
    bb_ids = {id(p) for p in model._backbone_parameters()}
    dec_ids = {id(p) for p in model._decoder_parameters()}

    assert bb_ids.isdisjoint(dec_ids)
    assert (bb_ids | dec_ids) == all_ids

    # Default: all trainable -> 2 param groups with exact LR scaling
    groups = model.get_backbone_param_groups(lr=2e-3, backbone_lr_mult=0.1, weight_decay=1e-4)
    assert [g["name"] for g in groups] == ["backbone", "decoder"]
    assert abs(groups[0]["lr"] - 2e-4) < 1e-12
    assert abs(groups[1]["lr"] - 2e-3) < 1e-12
    assert {id(p) for g in groups for p in g["params"]} == all_ids

    # Freeze backbone -> only decoder params trainable!
    model.set_backbone_trainable(False)
    assert all(not p.requires_grad for p in model._backbone_parameters())
    assert all(p.requires_grad for p in model._decoder_parameters())
    frozen_groups = model.get_backbone_param_groups(lr=2e-3, backbone_lr_mult=0.1)
    assert [g["name"] for g in frozen_groups] == ["decoder"]
    assert {id(p) for p in frozen_groups[0]["params"]} == dec_ids

    # Backward with frozen backbone updates ONLY decoder grads!
    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]
    out = model.forward_all(batch, dc_t, ai_t, an_t)
    loss = out["v_shop_logit"].pow(2).mean() + out["q_logits"].pow(2).mean() + out["policy_logits"].pow(2).mean()
    loss.backward()
    assert all(p.grad is None for p in model._backbone_parameters())
    assert any(p.grad is not None and p.grad.abs().max().item() > 0.0 for p in model._decoder_parameters())

    # Unfreeze backbone -> both groups back & trainable!
    model.set_backbone_trainable(True)
    assert all(p.requires_grad for p in model.parameters())
    unfrozen_groups = model.get_backbone_param_groups(lr=1e-3, backbone_lr_mult=0.25)
    assert [g["name"] for g in unfrozen_groups] == ["backbone", "decoder"]
    opt = torch.optim.AdamW(unfrozen_groups)
    assert len(opt.param_groups) == 2


# ---------------------------------------------------------------------------
# 8. Exact Masking Isolation (Token 28/29, Padded Actions, Visible Shelf, Autocast)
# ---------------------------------------------------------------------------


def test_masking_isolation_token28_token29_visible_shelf_and_autocast(real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(31)
    model = BalatroV4Net.from_preset("v4_wide224").eval()
    with torch.no_grad():
        model.v_shop_head[-1].weight.normal_(std=0.2)

    batch = {k: v.clone() for k, v in real_phase_bundle["batch"].items()}
    dc_t = real_phase_bundle["dc_t"].clone()
    ai_t = real_phase_bundle["ai_t"].clone()
    an_t = real_phase_bundle["an_t"].clone()

    # 1. Token 29 (`pack_hand_feats`) masked when pad_mask[:, 29] == True -> ZERO leakage!
    batch_m = {k: v.clone() for k, v in batch.items()}
    batch_m["pad_mask"][0, 29] = True
    batch_m2 = {k: v.clone() for k, v in batch_m.items()}
    batch_m2["pack_hand_feats"][0] = 2.5
    with torch.no_grad():
        assert torch.allclose(model.forward_fast_logits(batch_m), model.forward_fast_logits(batch_m2), atol=1e-6)

    # When pad_mask[:, 29] == False -> Token 29 actively affects `v_fast_logit`!
    batch_u = {k: v.clone() for k, v in batch_m.items()}
    batch_u["pad_mask"][0, 29] = False
    batch_u2 = {k: v.clone() for k, v in batch_u.items()}
    batch_u2["pack_hand_feats"][0] = 2.5
    with torch.no_grad():
        assert not torch.allclose(model.forward_fast_logits(batch_u)[0], model.forward_fast_logits(batch_u2)[0], atol=1e-5)

    # 2. Token 28 (`last_cons_id`, `skip_tag_ids`) actively affects `v_fast_logit`!
    batch_t28 = {k: v.clone() for k, v in batch.items()}
    batch_t28["last_cons_id"][0] = 5
    batch_t28["skip_tag_ids"][0, 0] = 3
    with torch.no_grad():
        assert not torch.allclose(model.forward_fast_logits(batch)[0], model.forward_fast_logits(batch_t28)[0], atol=1e-5)

    # 3. Padded action slots (flags == 0) have ZERO leakage into v_shop_logit, legal policy_logits, or legal q_logits!
    pad_slots = (ai_t[0, :, 15] & 3) == 0
    assert pad_slots.any()
    an_pad_noise = an_t.clone()
    an_pad_noise[0, pad_slots] = 3.0
    ai_pad_noise = ai_t.clone()
    ai_pad_noise[0, pad_slots, 1] = 12  # Perturb joker_id inside padded slots only
    with torch.no_grad():
        o_ref = model.forward_all(batch, dc_t, ai_t, an_t)
        o_pn = model.forward_all(batch, dc_t, ai_pad_noise, an_pad_noise)
    assert torch.allclose(o_ref["v_shop_logit"][0], o_pn["v_shop_logit"][0], atol=1e-6)
    assert torch.allclose(o_ref["policy_logits"][0], o_pn["policy_logits"][0], atol=1e-6)
    assert torch.allclose(o_ref["q_logits"][0], o_pn["q_logits"][0], atol=1e-6)

    # 4. Visible unaffordable / shop-shelf item (flags == 6: legal=0, visible=1, shop_shelf=1)
    #    MUST stay masked to _MASK_NEG in policy_logits while actively shifting `v_shop_logit`!
    first_pad = int(torch.nonzero(pad_slots, as_tuple=False)[0].item())
    ai_shelf = ai_t.clone()
    an_shelf = an_t.clone()
    ai_shelf[0, first_pad, 0] = ACT_TYPE_MAP["buy_joker"]
    ai_shelf[0, first_pad, 1] = 15
    ai_shelf[0, first_pad, 15] = 6  # legal=0, visible=1, is_shop_shelf=1
    an_shelf[0, first_pad, 0] = 1.5
    with torch.no_grad():
        o_sh = model.forward_all(batch, dc_t, ai_shelf, an_shelf)
    assert o_sh["policy_logits"][0, first_pad].item() == _MASK_NEG
    assert not torch.allclose(o_sh["v_shop_logit"][0], o_ref["v_shop_logit"][0], atol=1e-5)

    # 5. CPU BF16 `torch.autocast` runs cleanly with zero NaN/Inf
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        ac_pqv = model.forward_pqv_tensors(batch, dc_t, ai_shelf, an_shelf)
        ac_all = model.forward_all(batch, dc_t, ai_shelf, an_shelf)
    for t in (*ac_pqv, *ac_all.values()):
        assert torch.isfinite(t).all()


# ---------------------------------------------------------------------------
# 9. Temperature Scaling Linearity & Out-of-Range Embedding Index Clamping
# ---------------------------------------------------------------------------


def test_temperature_scaling_linearity_and_no_double_division(real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(55)
    batch = real_phase_bundle["batch"]
    dc_t, ai_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["ai_t"], real_phase_bundle["an_t"]
    legal_m = (ai_t[..., 15] & 1) != 0

    # Part A: zero-init `v_shop_head[-1] == 0` with `T_f == T_s != 1.0` => `v_shop_logit == v_fast_logit`!
    m_init = BalatroV4Net.from_preset("v4_sw192").eval()
    with torch.no_grad():
        m_init.temp_fast.fill_(1.8)
        m_init.temp_shop.fill_(1.8)
        o_eq = m_init.forward_all(batch, dc_t, ai_t, an_t)
    assert torch.allclose(o_eq["v_shop_logit"], o_eq["v_fast_logit"], atol=1e-6)

    # Part B: non-zero `v_shop_head[-1]` and distinct `(T_f, T_c, T_s, T_p)` => exact linear 1/T scaling!
    model = BalatroV4Net.from_preset("v4_sw192").eval()
    with torch.no_grad():
        model.v_shop_head[-1].weight.normal_(std=0.25)
        model.v_shop_head[-1].bias.fill_(0.2)
        ref = model.forward_all(batch, dc_t, ai_t, an_t)

        t_f, t_c, t_s, t_p = 1.7, 2.3, 1.4, 0.6
        model.temp_fast.fill_(t_f)
        model.temp_full.fill_(t_c)
        model.temp_shop.fill_(t_s)
        model.temp_pol.fill_(t_p)
        scaled = model.forward_all(batch, dc_t, ai_t, an_t)
        s_fast = model.forward_fast_logits(batch)
        s_full = model.forward_full_logits(batch)
        s_pol, s_qp, s_vfp, s_vsp, s_vcp = model.forward_pqv_tensors(batch, dc_t, ai_t, an_t)

    assert torch.allclose(scaled["v_fast_logit"], ref["v_fast_logit"] / t_f, atol=1e-5)
    assert torch.allclose(s_fast, ref["v_fast_logit"] / t_f, atol=1e-5)
    assert torch.allclose(scaled["v_cond_logit"], ref["v_cond_logit"] / t_c, atol=1e-5)
    assert torch.allclose(s_full, ref["v_cond_logit"] / t_c, atol=1e-5)
    # No double-division by `t_f`: `v_shop_logit` and `q_logits` scale strictly by `1 / t_s`!
    assert torch.allclose(scaled["v_shop_logit"], ref["v_shop_logit"] / t_s, atol=1e-5)
    assert torch.allclose(scaled["q_logits"], ref["q_logits"] / t_s, atol=1e-5)
    assert torch.allclose(scaled["policy_logits"][legal_m], ref["policy_logits"][legal_m] / t_p, atol=1e-5)
    assert (scaled["policy_logits"][~legal_m] == _MASK_NEG).all()
    assert torch.allclose(s_pol, scaled["policy_logits"], atol=1e-5)
    assert torch.allclose(s_qp, torch.sigmoid(scaled["q_logits"]), atol=1e-5)
    assert torch.allclose(s_vfp, torch.sigmoid(scaled["v_fast_logit"]), atol=1e-5)
    assert torch.allclose(s_vsp, torch.sigmoid(scaled["v_shop_logit"]), atol=1e-5)
    assert torch.allclose(s_vcp, torch.sigmoid(scaled["v_cond_logit"]), atol=1e-5)
    for row in range(ai_t.shape[0]):
        assert torch.allclose(scaled["q_logits"][row, legal_m[row]].max(), scaled["v_shop_logit"][row], atol=1e-6)
        assert torch.allclose(s_qp[row, legal_m[row]].max(), s_vsp[row], atol=1e-6)


@pytest.mark.parametrize("preset", ["v4_sw192", "v4_eq160"])
def test_out_of_range_embedding_indices_clamped_safely(preset: str, real_phase_bundle: Dict[str, Any]) -> None:
    torch.manual_seed(77)
    model = BalatroV4Net.from_preset(preset).eval()
    dc_t, an_t = real_phase_bundle["dc_t"], real_phase_bundle["an_t"]

    for bad_val in (-7, 999_999):
        b_bad = {k: v.clone() for k, v in real_phase_bundle["batch"].items()}
        b_bad["boss_id"].fill_(bad_val)
        b_bad["joker_ids"].fill_(bad_val)
        b_bad["joker_cats"].fill_(bad_val)
        b_bad["cons_ids"].fill_(bad_val)
        b_bad["last_cons_id"].fill_(bad_val)
        b_bad["skip_tag_ids"].fill_(bad_val)

        ai_bad = real_phase_bundle["ai_t"].clone()
        ai_bad[..., :15] = bad_val  # Out-of-range across all action embedding & entity-gather indices!

        with torch.no_grad():
            vf_l = model.forward_fast_logits(b_bad)
            vc_l = model.forward_full_logits(b_bad)
            pqv = model.forward_pqv_tensors(b_bad, dc_t, ai_bad, an_t)
            out_all = model.forward_all(b_bad, dc_t, ai_bad, an_t)

        for t in (vf_l, vc_l, *pqv, *out_all.values()):
            assert torch.isfinite(t).all(), f"Non-finite output for {preset} with bad_val={bad_val}"


# ---------------------------------------------------------------------------
# 10. V4.0 -> V4.1 Zero-Weight-Loss Checkpoint Expansion & Step-0 Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(V4_ARCH_PRESETS.keys()))
def test_v40_to_v41_zero_weight_loss_step0_equivalence(
    preset: str, tmp_path: Path, real_phase_bundle: Dict[str, Any]
) -> None:
    """Loading a V4.0 checkpoint (48/24/28) into V4.1 (64/32/42) MUST match bit-exact (<1e-6) at step 0."""
    torch.manual_seed(314)
    m40 = BalatroV4Net.from_preset(preset, meta_dim=48, dec_ctx_dim=24, act_nums_dim=28).eval()
    with torch.no_grad():
        m40.v_shop_head[-1].weight.normal_(std=0.2)
        m40.v_shop_head[-1].bias.fill_(0.15)
        m40.temp_fast.fill_(1.15)
        m40.temp_full.fill_(0.95)
        m40.temp_shop.fill_(1.10)
        m40.temp_pol.fill_(0.85)

    # Save exact V4.0 checkpoint format (no meta_dim / dec_ctx_dim / act_nums_dim in config!)
    v40_cfg = m40.get_config()
    v40_cfg.pop("meta_dim", None)
    v40_cfg.pop("dec_ctx_dim", None)
    v40_cfg.pop("act_nums_dim", None)
    v40_path = tmp_path / f"v40_{preset}.pt"
    torch.save(
        {
            "model_kind": "v4_joint_net",
            "feature_version": 4,
            "config": v40_cfg,
            "state_dict": {k: v.detach().cpu() for k, v in m40.state_dict().items()},
            "meta": {"src": "v40"},
        },
        str(v40_path),
    )

    m41, meta41 = load_v4_model(v40_path, device="cpu")
    assert meta41 == {"src": "v40"}
    assert (m41.meta_dim, m41.dec_ctx_dim, m41.act_nums_dim) == (64, 32, 42)

    # Verify newly inserted columns are EXACT 0.0 and trailing embeddings/flag_bits were preserved!
    assert torch.all(m41.meta_proj[0].weight[:, 48:64] == 0.0)
    assert torch.equal(m41.meta_proj[0].weight[:, 64:], m40.meta_proj[0].weight[:, 48:])
    assert torch.all(m41.ctx_proj[0].weight[:, 24:32] == 0.0)
    assert torch.all(m41.act_proj[0].weight[:, 272:286] == 0.0)
    assert torch.equal(m41.act_proj[0].weight[:, 286:290], m40.act_proj[0].weight[:, 272:276])
    if m41.state_film_ctx is not None:
        assert m40.state_film_ctx is not None
        assert torch.all(m41.state_film_ctx[0].weight[:, 148:164] == 0.0)
        assert torch.equal(m41.state_film_ctx[0].weight[:, :148], m40.state_film_ctx[0].weight)

    # Build V4.1 inputs with large non-zero values in the new slices + matching V4.0 truncated slices
    b41 = {k: v.clone() for k, v in real_phase_bundle["batch"].items()}
    dc41 = real_phase_bundle["dc_t"].clone()
    ai_t = real_phase_bundle["ai_t"].clone()
    an41 = real_phase_bundle["an_t"].clone()
    b41["meta_feats"][:, 48:64] = 1.75
    dc41[:, 24:32] = -1.25
    an41[:, :, 28:42] = 2.35

    b40 = {k: v.clone() for k, v in b41.items()}
    b40["meta_feats"] = b41["meta_feats"][:, :48].clone()
    dc40 = dc41[:, :24].clone()
    an40 = an41[:, :, :28].clone()

    with torch.no_grad():
        o40 = m40.forward_all(b40, dc40, ai_t, an40)
        o41 = m41.forward_all(b41, dc41, ai_t, an41)
    for k in o40:
        diff = float(torch.max(torch.abs(o40[k] - o41[k])).item())
        assert diff < 1e-6, f"V4.0->V4.1 step-0 mismatch on {preset}.{k}: max_abs_diff={diff:.3e}"

    # Re-saving V4.1 checkpoint writes exact V4.1 dims and reloads natively with strict=True!
    v41_path = tmp_path / f"v41_{preset}.pt"
    save_v4_model(m41, v41_path, meta={"ver": "4.1"})
    m41_re, meta_re = load_v4_model(v41_path, device="cpu")
    assert meta_re == {"ver": "4.1"}
    assert m41_re.get_config()["meta_dim"] == 64 and m41_re.get_config()["dec_ctx_dim"] == 32 and m41_re.get_config()["act_nums_dim"] == 42
    with torch.no_grad():
        o41_re = m41_re.forward_all(b41, dc41, ai_t, an41)
    for k in o41:
        assert float(torch.max(torch.abs(o41[k] - o41_re[k])).item()) < 1e-6

    # Strict mismatch check: unexpected key or non-expandable shape mismatch MUST still raise RuntimeError!
    bad_ckpt = torch.load(str(v40_path), map_location="cpu", weights_only=True)
    bad_ckpt["state_dict"]["unexpected_garbage_weight"] = torch.zeros(3)
    bad_path = tmp_path / f"bad_key_{preset}.pt"
    torch.save(bad_ckpt, str(bad_path))
    with pytest.raises(RuntimeError):
        load_v4_model(bad_path, device="cpu")

    bad_shape_ckpt = torch.load(str(v40_path), map_location="cpu", weights_only=True)
    bad_shape_ckpt["state_dict"]["fast_win_head.0.weight"] = torch.zeros(1, 1)
    bad_shape_path = tmp_path / f"bad_shape_{preset}.pt"
    torch.save(bad_shape_ckpt, str(bad_shape_path))
    with pytest.raises(RuntimeError):
        load_v4_model(bad_shape_path, device="cpu")

    # Corrupt non-V4.0 shapes on expandable input projections MUST also raise RuntimeError!
    d_m = m40.d_model
    corrupt_cases = [
        ("ctx_proj.0.weight", (d_m, 10)),
        ("act_proj.0.weight", (d_m, 100)),
        ("meta_proj.0.weight", (d_m, 90)),
    ]
    if m40.state_film_ctx is not None:
        corrupt_cases.append(("state_film_ctx.0.weight", (d_m, 120)))
    for bad_k, bad_sh in corrupt_cases:
        c_ckpt = torch.load(str(v40_path), map_location="cpu", weights_only=True)
        c_ckpt["state_dict"][bad_k] = torch.zeros(bad_sh)
        c_path = tmp_path / f"bad_exp_{preset}_{bad_k.replace('.', '_')}.pt"
        torch.save(c_ckpt, str(c_path))
        with pytest.raises(RuntimeError):
            load_v4_model(c_path, device="cpu")

    # Native V4.1 config declaring (64, 32, 42) MUST bypass expansion and reject V4.0-shaped weights!
    v41_corrupt = torch.load(str(v41_path), map_location="cpu", weights_only=True)
    v41_corrupt["state_dict"]["ctx_proj.0.weight"] = torch.zeros(d_m, 24)
    v41_corrupt_path = tmp_path / f"v41_corrupt_{preset}.pt"
    torch.save(v41_corrupt, str(v41_corrupt_path))
    with pytest.raises(RuntimeError):
        load_v4_model(v41_corrupt_path, device="cpu")


