"""CPU unit tests for V3 BalatroPolicyValueNet (`balatro_ai/solver_v3/policy_value_net.py`)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch

from balatro_ai.engine.cards import ConsumableCard, GameState
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat
from balatro_ai.solver_v2.features import JOKER_VOCAB, JOKER_VOCAB_SIZE, encode_owned_states_batch
from balatro_ai.solver_v2.semantics import JOKER_SEM_DIM, joker_semantic_vec
from balatro_ai.solver_v2.value_model import BalatroValueNet, load_value_model
from balatro_ai.solver_v3.policy_value_net import (
    A_MAX,
    ACT_INTS,
    ACT_NUMS,
    DEC_CTX_DIM,
    N_ACT_TYPES,
    N_BOOSTER_KINDS,
    N_ENH,
    N_SEAL,
    N_SUIT,
    N_TAGS,
    N_VOUCHERS,
    BalatroPolicyValueNet,
    load_policy_value_model,
    save_policy_value_model,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CKPT_DIR = _REPO_ROOT / "balatro_ai" / "solver_v2" / "checkpoints"
_V2_CKPTS: Tuple[str, ...] = (
    "v2_gold_r11_film_0.pt",
    "v2_gold_r11_sw160_0.pt",
    "v2_gold_r11_sw128_0.pt",
    "v2_gold_r10s2_d96_0.pt",
)


def _diverse_states() -> List[GameState]:
    """Build 4 diverse states covering empty, mid, full, and hidden-Acorn boards."""
    # 0 jokers, 0 consumables (tests max_j == 0 trimming vs fixed L=28)
    s0 = base_state(deck="b_yellow", ante=1, money=14, stake=8, state_name="SHOP")

    # 3 jokers (stickers + editions) + 2 consumables + vouchers
    s1 = base_state(deck="b_blue", ante=4, money=27, stake=8, state_name="SHOP")
    s1.vouchers = ["v_seed_money", "v_directors_cut", "v_reroll_surplus"]
    s1.jokers = [
        make_joker("j_jolly", index=1, eternal=True, edition="foil", sell_cost=2),
        make_joker("j_constellation", index=2, perishable=True, perish_tally=3, rental=True, ability={"x_mult": 2.2}),
        make_joker("j_blueprint", index=3, edition="polychrome", sell_cost=5),
    ]
    s1.consumables = [
        ConsumableCard(index=1, key="c_justice", set="Tarot", name="Justice"),
        ConsumableCard(index=2, key="c_hermit", set="Tarot", name="The Hermit", edition="negative"),
    ]
    s1.full_deck[0] = make_card("King", "Hearts", index=1, enhancement="m_steel", seal="Blue", edition="polychrome")
    s1.full_deck[1] = make_card("Queen", "Spades", index=2, enhancement="m_glass", seal="Red")

    # Full 8 jokers + 4 consumables
    s2 = base_state(deck="b_plasma", ante=6, money=45, stake=8, state_name="SHOP")
    s2.jokers = [
        make_joker(k, index=i + 1)
        for i, k in enumerate(
            ("j_joker", "j_gros_michel", "j_cavendish", "j_hanging_chad", "j_photograph", "j_mime", "j_baron", "j_dna")
        )
    ]
    s2.consumables = [
        ConsumableCard(index=i + 1, key=k, set="Planet")
        for i, k in enumerate(("c_mercury", "c_jupiter", "c_pluto", "c_mars"))
    ]

    # Amber Acorn hidden joker
    s3 = copy.deepcopy(s1)
    hid = make_joker("j_cavendish", index=1, edition="holo", eternal=True, sell_cost=4)
    hid.hidden = True
    s3.jokers = [hid]
    return [s0, s1, s2, s3]


def _make_action_tensors(
    B: int, seed: int = 42, mode: str = "normal"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create valid `(dec_ctx, act_ints, act_nums)` tensors matching the pinned V3 contract."""
    rng = np.random.default_rng(seed)
    dec_ctx = torch.from_numpy(rng.normal(0.0, 0.5, size=(B, DEC_CTX_DIM)).astype(np.float32))
    act_ints = torch.zeros((B, A_MAX, ACT_INTS), dtype=torch.long)
    act_nums = torch.from_numpy(rng.normal(0.0, 0.5, size=(B, A_MAX, ACT_NUMS)).astype(np.float32))

    if mode == "edge_cases":
        assert B >= 4
        # Row 0: all-pad (flags = 0 everywhere)
        act_nums[0].zero_()
        # Row 1: single legal+visible action at slot 7
        act_ints[1, 7] = torch.tensor([1, JOKER_VOCAB["j_joker"], 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 3])
        # Row 2: visible-only (flags = 2, zero legal)
        for j in range(3):
            act_ints[2, j] = torch.tensor([2, JOKER_VOCAB["j_blueprint"], 3, 3, 1, 0, 5, 2, 4, 2, 1, 2, 0, 1, 4, 2])
        # Row 3: dense mixed legal + visible-only + out-of-range gather indices (clamp safety)
        for j in range(6):
            act_ints[3, j] = torch.tensor([j % N_ACT_TYPES, JOKER_VOCAB["j_constellation"], 2, 2, 4, 3, 10, 3, 8, 4, 2, 3, 2, 1, 5, 3])
        act_ints[3, 6] = torch.tensor([1, JOKER_VOCAB["j_baron"], 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 99, 99, 99, 3])
        act_ints[3, 7] = torch.tensor([2, JOKER_VOCAB["j_brainstorm"], 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2])
        return dec_ctx, act_ints, act_nums

    for b in range(B):
        n_leg = 4
        for j in range(n_leg):
            act_ints[b, j] = torch.tensor(
                [
                    (j + 1) % N_ACT_TYPES,
                    int(rng.integers(0, JOKER_VOCAB_SIZE)),
                    int(rng.integers(0, 5)),
                    int(rng.integers(0, 5)),
                    int(rng.integers(0, 16)),
                    int(rng.integers(0, 30)),
                    int(rng.integers(0, N_VOUCHERS)),
                    int(rng.integers(0, N_BOOSTER_KINDS)),
                    int(rng.integers(0, N_TAGS)),
                    int(rng.integers(0, N_ENH)),
                    int(rng.integers(0, N_SEAL)),
                    int(rng.integers(0, N_SUIT)),
                    j % 4,
                    j % 3,
                    (j * 2) % 13,
                    3,  # legal + visible
                ],
                dtype=torch.long,
            )
        # Slot 4: visible-but-illegal shelf item
        act_ints[b, 4] = torch.tensor([2, JOKER_VOCAB["j_blueprint"], 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2])
    return dec_ctx, act_ints, act_nums


def test_pinned_constants_loc_and_embedding_warmstart() -> None:
    """Verify exact pinned constants, <=420 LOC cap, joker_sem_table, and SVD voucher_emb init."""
    assert (A_MAX, DEC_CTX_DIM, ACT_INTS, ACT_NUMS) == (32, 16, 16, 24)
    assert (N_ACT_TYPES, N_VOUCHERS, N_BOOSTER_KINDS, N_TAGS) == (18, 33, 6, 25)
    assert (N_ENH, N_SEAL, N_SUIT) == (9, 5, 5)

    src_path = _REPO_ROOT / "balatro_ai" / "solver_v3" / "policy_value_net.py"
    loc = len(src_path.read_text(encoding="utf-8").splitlines())
    assert loc <= 420, f"policy_value_net.py exceeded 420 LOC cap ({loc} lines)"

    pv = BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / _V2_CKPTS[1], device="cpu")
    assert pv.joker_sem_table.shape == (JOKER_VOCAB_SIZE, JOKER_SEM_DIM)
    assert torch.all(pv.joker_sem_table[0] == 0.0)
    for k in ("j_blueprint", "j_constellation", "j_joker", "j_baron"):
        expected = torch.from_numpy(joker_semantic_vec(k))
        assert torch.allclose(pv.joker_sem_table[JOKER_VOCAB[k]], expected, atol=1e-7)

    # Voucher embedding SVD warm-start: row 0 is zeros, rows 1..32 match top-24 SVD of voucher_proj[0].weight^T.
    assert torch.all(pv.voucher_emb.weight[0] == 0.0)
    wt = pv.value_net.voucher_proj[0].weight.detach().float().t()
    u, s, _ = torch.linalg.svd(wt, full_matrices=False)
    expected_v = u[:, :24] * s[:24].unsqueeze(0)
    assert torch.allclose(pv.voucher_emb.weight[1:33], expected_v, atol=1e-5)
    assert pv.voucher_emb.weight[1:33].abs().max().item() > 1e-3

    # Shared V2 embeddings must NOT be duplicated as separate state_dict keys.
    sd_keys = list(pv.state_dict().keys())
    assert sum(1 for k in sd_keys if k.endswith("joker_id_emb.weight")) == 1
    assert sum(1 for k in sd_keys if k.endswith("cons_id_emb.weight")) == 1


@pytest.mark.parametrize("ckpt_name", _V2_CKPTS)
def test_warm_start_bit_exact_all_three_v2_archs(ckpt_name: str) -> None:
    """Warm-start from all 3 real V2 checkpoints matches BalatroValueNet cls/v_fast/v_cond <= 1e-5."""
    ckpt_path = _CKPT_DIR / ckpt_name
    assert ckpt_path.exists(), f"Missing real checkpoint {ckpt_path}"

    v2, _ = load_value_model(str(ckpt_path), device="cpu")
    pv = BalatroPolicyValueNet.from_v2_checkpoint(ckpt_path, device="cpu")

    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=8) for s in states]
    batch = encode_owned_states_batch(states, combats)
    dec_ctx, act_ints, act_nums = _make_action_tensors(len(states), seed=7)

    with torch.inference_mode():
        cls_v2 = v2._encode_cls(batch)
        cls_pv, h_raw, hand_h, joker_h, cons_h, pm = pv._encode_state_tokens(batch)
        assert h_raw.shape == (len(states), 28, v2.d_model)
        assert hand_h.shape == (len(states), 12, v2.d_model)
        assert joker_h.shape == (len(states), 8, v2.d_model)
        assert cons_h.shape == (len(states), 4, v2.d_model)
        assert pm.shape == (len(states), 28)
        assert torch.allclose(cls_pv, cls_v2, atol=1e-5), f"cls_h diff={(cls_pv - cls_v2).abs().max().item()}"

        out_v2 = v2(batch)
        out_pv = pv.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=batch["sim_feats"])
        assert torch.allclose(out_pv["v_fast_logit"], out_v2["win_fast_logit"], atol=1e-5)
        assert torch.allclose(out_pv["v_cond_logit"], out_v2["win_cond_logit"], atol=1e-5)
        # Zero-init residual v_shop_head -> starts bit-exact at v_fast!
        assert torch.allclose(out_pv["v_shop_logit"], out_pv["v_fast_logit"], atol=1e-7)
        assert torch.allclose(out_pv["v_shop"], out_pv["v_fast"], atol=1e-7)

        # Delegation methods match V2 within <= 1e-5 (CUDA-Graph safe path)
        assert torch.allclose(pv.forward_fast_logits(batch), out_v2["win_fast_logit"], atol=1e-5)
        assert torch.allclose(pv.forward_full_logits(batch, batch["sim_feats"]), out_v2["win_cond_logit"], atol=1e-5)

        # cls_h / v_fast / v_cond NEVER see dec_ctx or actions!
        out_pv_alt = pv.forward_policy_value(
            batch, dec_ctx * -3.5 + 2.0, torch.zeros_like(act_ints), act_nums * 0.0, sim_feats=batch["sim_feats"]
        )
        assert torch.equal(out_pv["v_fast_logit"], out_pv_alt["v_fast_logit"])
        assert torch.equal(out_pv["v_cond_logit"], out_pv_alt["v_cond_logit"])

    # Also test single-item 0-joker batch (where V2 sets pair_b=None vs fixed L=28 all-zero pair_b)
    b_empty_j = encode_owned_states_batch([states[0]], [combats[0]])
    with torch.inference_mode():
        c_v2_0 = v2._encode_cls(b_empty_j)
        c_pv_0 = pv._encode_state_tokens(b_empty_j)[0]
        assert torch.allclose(c_pv_0, c_v2_0, atol=1e-5)

    # V2 duck-typed numpy inference & score_policy_and_value (with and without combats, plus empty batch)
    assert np.allclose(pv.score_fast(states), v2.score_fast(states), atol=1e-5)
    pairs = list(zip(states, combats))
    assert np.allclose(pv.score_full(pairs), v2.score_full(pairs), atol=1e-5)

    pol4 = pv.score_policy_and_value(states, dec_ctx.numpy(), act_ints.numpy(), act_nums.numpy())
    assert len(pol4) == 4
    pl, qp, vf, vs = pol4
    assert pl.shape == (len(states), A_MAX) and pl.dtype == np.float32
    assert qp.shape == (len(states), A_MAX) and qp.dtype == np.float32
    assert vf.shape == (len(states),) and vs.shape == (len(states),)
    assert np.allclose(vf, v2.score_fast(states), atol=1e-5)
    assert np.allclose(vs, vf, atol=1e-6)

    pol5 = pv.score_policy_and_value(states, dec_ctx.numpy(), act_ints.numpy(), act_nums.numpy(), combats=combats)
    assert len(pol5) == 5
    assert np.allclose(pol5[4], v2.score_full(pairs), atol=1e-5)

    # Empty batch contract
    e4 = pv.score_policy_and_value([], np.zeros((0, DEC_CTX_DIM)), np.zeros((0, A_MAX, ACT_INTS)), np.zeros((0, A_MAX, ACT_NUMS)))
    assert len(e4) == 4 and e4[0].shape == (0, A_MAX) and e4[2].shape == (0,)
    e5 = pv.score_policy_and_value([], np.zeros((0, DEC_CTX_DIM)), np.zeros((0, A_MAX, ACT_INTS)), np.zeros((0, A_MAX, ACT_NUMS)), combats=[])
    assert len(e5) == 5 and e5[4].shape == (0,)


def test_zero_cpu_sync_cuda_graph_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove all `forward*` methods execute zero `.tolist()`/`.item()`/`__bool__` CPU-GPU syncs."""
    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=4) for s in states]
    batch = encode_owned_states_batch(states, combats)
    dec_ctx, act_ints, act_nums = _make_action_tensors(len(states), seed=11)

    models = [
        BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / _V2_CKPTS[1], device="cpu"),
        BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / _V2_CKPTS[3], device="cpu"),
        BalatroPolicyValueNet(BalatroValueNet(d_model=64, nhead=4, dim_ff=128, num_layers=2, pair_bias=False, equivariant=False)).eval(),
    ]

    def _forbid_sync(self: torch.Tensor) -> None:
        raise RuntimeError("Forbidden CPU-GPU sync (.tolist/.item/__bool__) during forward*!")

    monkeypatch.setattr(torch.Tensor, "tolist", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_sync)

    with torch.inference_mode():
        for m in models:
            out = m.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=batch["sim_feats"])
            fl = m.forward_fast_logits(batch)
            cl = m.forward_full_logits(batch, batch["sim_feats"])
            cl_def = m.forward_full_logits(batch)
            assert out["policy_logits"].shape == (len(states), A_MAX)
            assert out["v_cond"].shape == (len(states),)
            assert fl.shape == (len(states),)
            assert cl.shape == (len(states),)
            assert cl_def.shape == (len(states),)


@pytest.mark.parametrize("ckpt_name", _V2_CKPTS)
def test_fp32_and_fp16_zero_nan_all_pad_and_single_legal(ckpt_name: str) -> None:
    """Zero NaN/Inf in FP32, true FP16 (.half()), and autocast FP16/BF16 on all-pad & 1-legal rows."""
    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=4) for s in states]
    batch_f32 = encode_owned_states_batch(states, combats)
    dc_f32, ai, an_f32 = _make_action_tensors(len(states), seed=19, mode="edge_cases")
    legal_mask = (ai[..., 15] & 1) != 0

    pv_f32 = BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / ckpt_name, device="cpu")
    pv_f16 = copy.deepcopy(pv_f32).half().eval()

    def _check_out(out: Dict[str, torch.Tensor], tag: str) -> None:
        for k, v in out.items():
            assert torch.isfinite(v).all(), f"{ckpt_name} [{tag}] non-finite values in {k}"
        assert ((out["q_prior"] >= 0.0) & (out["q_prior"] <= 1.0)).all(), f"{tag}: q_prior out of [0,1]"
        pl = out["policy_logits"]
        expected_neg = torch.tensor(-1e4, dtype=pl.dtype, device=pl.device)
        assert torch.all(pl[~legal_mask] == expected_neg), f"{tag}: illegal logits != {expected_neg.item()}"
        assert torch.all(pl[legal_mask].float() > -1e3), f"{tag}: legal logits collapsed"

    with torch.inference_mode():
        # 1. FP32
        _check_out(pv_f32.forward_policy_value(batch_f32, dc_f32, ai, an_f32, sim_feats=batch_f32["sim_feats"]), "fp32")

        # 2. Pure FP16 (.half()) — both FP16 sim_feats and FP32 sim_feats (auto-cast to cls_h.dtype)
        batch_f16 = {k: (v.half() if v.is_floating_point() else v) for k, v in batch_f32.items()}
        out_half = pv_f16.forward_policy_value(batch_f16, dc_f32.half(), ai, an_f32.half(), sim_feats=batch_f16["sim_feats"])
        assert out_half["policy_logits"].dtype == torch.float16
        _check_out(out_half, "half")
        out_half_f32sf = pv_f16.forward_policy_value(batch_f16, dc_f32.half(), ai, an_f32.half(), sim_feats=batch_f32["sim_feats"])
        assert out_half_f32sf["v_cond_logit"].dtype == torch.float16
        _check_out(out_half_f32sf, "half_fp32_sim_feats")
        fl_half = pv_f16.forward_full_logits(batch_f16, sim_feats=batch_f32["sim_feats"])
        assert fl_half.dtype == torch.float16 and torch.isfinite(fl_half).all()

        # 3. Autocast FP16
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            _check_out(
                pv_f32.forward_policy_value(batch_f32, dc_f32, ai, an_f32, sim_feats=batch_f32["sim_feats"]),
                "autocast_fp16",
            )

        # 4. Autocast BF16
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _check_out(
                pv_f32.forward_policy_value(batch_f32, dc_f32, ai, an_f32, sim_feats=batch_f32["sim_feats"]),
                "autocast_bf16",
            )


def test_visible_but_illegal_item_changes_legal_logits_and_stays_masked() -> None:
    """Visible-but-illegal shelf item affects legal logits via A<->A self-attn while staying -1e4."""
    torch.manual_seed(123)
    pv = BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / _V2_CKPTS[1], device="cpu")
    states = [_diverse_states()[1]]
    batch = encode_owned_states_batch(states)
    dec_ctx, act_ints, act_nums = _make_action_tensors(1, seed=29)

    # Clear slot 4+ to pure pad (flags=0)
    act_ints[:, 4:, :] = 0
    act_nums[:, 4:, :] = 0.0

    # Variant A: slot 5 is padded (flags=0) with zero features
    ai_pad_a, an_pad_a = act_ints.clone(), act_nums.clone()
    # Variant B: slot 5 is padded (flags=0) with strong features (must NOT affect legal logits!)
    ai_pad_b, an_pad_b = act_ints.clone(), act_nums.clone()
    ai_pad_b[0, 5] = torch.tensor([2, JOKER_VOCAB["j_blueprint"], 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    an_pad_b[0, 5] = 2.5
    # Variant C: slot 5 is visible-but-illegal (flags=2: visible=1, legal=0)
    ai_vis = ai_pad_b.clone()
    ai_vis[0, 5, 15] = 2

    with torch.inference_mode():
        out_a = pv.forward_policy_value(batch, dec_ctx, ai_pad_a, an_pad_a)
        out_b = pv.forward_policy_value(batch, dec_ctx, ai_pad_b, an_pad_b)
        out_c = pv.forward_policy_value(batch, dec_ctx, ai_vis, an_pad_b)

    # Padded slot must not leak into legal logits or v_fast
    assert torch.allclose(out_a["policy_logits"][0, :4], out_b["policy_logits"][0, :4], atol=1e-6)
    assert torch.equal(out_a["v_fast_logit"], out_c["v_fast_logit"])

    # Visible-but-illegal slot MUST change legal logits, while its own logit remains exact -1e4!
    diff = (out_c["policy_logits"][0, :4] - out_a["policy_logits"][0, :4]).abs().max().item()
    assert diff > 1e-4, f"Visible-but-illegal shelf item did not affect legal logits (diff={diff})"
    assert out_c["policy_logits"][0, 5].item() == -1e4


def test_entity_gathers_affect_action_logits() -> None:
    """Changing victim_j_idx, held_c_idx, and target_hand_idx each changes the action's logit."""
    torch.manual_seed(77)
    pv = BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / _V2_CKPTS[2], device="cpu")
    batch = encode_owned_states_batch([_diverse_states()[1]])
    dec_ctx = torch.zeros((1, DEC_CTX_DIM), dtype=torch.float32)
    base_ints = torch.zeros((1, A_MAX, ACT_INTS), dtype=torch.long)
    base_ints[0, 0, 0] = 5
    base_ints[0, 0, 15] = 3
    act_nums = torch.zeros((1, A_MAX, ACT_NUMS), dtype=torch.float32)

    with torch.inference_mode():
        base_logit = pv.forward_policy_value(batch, dec_ctx, base_ints, act_nums)["policy_logits"][0, 0].item()
        for col, idx_val in ((12, 2), (13, 1), (14, 6)):
            mod = base_ints.clone()
            mod[0, 0, col] = idx_val
            mod_logit = pv.forward_policy_value(batch, dec_ctx, mod, act_nums)["policy_logits"][0, 0].item()
            assert abs(mod_logit - base_logit) > 1e-4, f"Entity gather col {col} had no effect!"


def test_save_reload_roundtrip_and_v2_autowrap(tmp_path: Path) -> None:
    """Save/reload with weights_only=True is exact; loading a V2 .pt auto-wraps cleanly."""
    torch.manual_seed(99)
    v2_path = _CKPT_DIR / _V2_CKPTS[1]
    pv = BalatroPolicyValueNet.from_v2_checkpoint(v2_path, device="cpu", num_pol_layers=2, pol_dropout=0.12)
    with torch.no_grad():
        pv.temp_pol.fill_(1.35)
        pv.v_shop_head[-1].weight.fill_(0.05)
        pv.v_shop_head[-1].bias.fill_(-0.02)

    save_path = tmp_path / "v3_pv_test.pt"
    meta_in = {"epoch": 3, "val_loss": np.float32(0.42), "tags": ["v3", "test"]}
    save_policy_value_model(pv, save_path, meta=meta_in)

    raw_ckpt = torch.load(str(save_path), map_location="cpu", weights_only=True)
    assert raw_ckpt["model_kind"] == "v3_policy_value"

    pv_reloaded, meta_out = load_policy_value_model(save_path, device="cpu")
    assert meta_out["epoch"] == 3
    assert abs(float(meta_out["val_loss"]) - 0.42) < 1e-6
    assert pv_reloaded.num_pol_layers == 2
    assert pv_reloaded.pol_dropout == pytest.approx(0.12)

    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=4) for s in states]
    batch = encode_owned_states_batch(states, combats)
    dec_ctx, act_ints, act_nums = _make_action_tensors(len(states), seed=55)

    with torch.inference_mode():
        o1 = pv.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=batch["sim_feats"])
        o2 = pv_reloaded.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=batch["sim_feats"])
        for k in o1:
            assert torch.equal(o1[k], o2[k]), f"Reload mismatch on {k}"

    # Auto-wrap a real V2 checkpoint via load_policy_value_model
    v2_ref, _ = load_value_model(str(v2_path), device="cpu")
    wrapped, v2_meta = load_policy_value_model(v2_path, device="cpu")
    assert isinstance(wrapped, BalatroPolicyValueNet)
    assert isinstance(v2_meta, dict)
    assert np.allclose(wrapped.score_fast(states), v2_ref.score_fast(states), atol=1e-5)
    assert np.allclose(wrapped.score_full(list(zip(states, combats))), v2_ref.score_full(list(zip(states, combats))), atol=1e-5)


def test_autograd_backward_frozen_and_unfrozen() -> None:
    """Autograd backward flows cleanly to policy head when frozen and to backbone when unfrozen."""
    torch.manual_seed(2026)
    pv = BalatroPolicyValueNet.from_v2_checkpoint(_CKPT_DIR / _V2_CKPTS[2], device="cpu")
    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=4) for s in states]
    batch = encode_owned_states_batch(states, combats)
    # Include all-pad row + single-legal + visible-only + dense row in backward pass!
    dec_ctx, act_ints, act_nums = _make_action_tensors(len(states), seed=31, mode="edge_cases")
    legal_mask = (act_ints[..., 15] & 1) != 0

    # Phase 1: frozen backbone
    pv.train()
    pv.set_backbone_trainable(False)
    pv.zero_grad(set_to_none=True)
    out = pv.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=batch["sim_feats"])
    loss = (
        out["policy_logits"][legal_mask].pow(2).mean()
        + out["q_prior_logit"][legal_mask].pow(2).mean()
        + out["v_shop_logit"].pow(2).mean()
    )
    loss.backward()

    for name, p in pv.named_parameters():
        if name.startswith("value_net."):
            assert p.grad is None, f"Frozen backbone param {name} unexpectedly got grad"
        elif p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    for must_have in (
        pv.ctx_proj[0].weight,
        pv.act_proj[0].weight,
        pv.act_type_emb.weight,
        pv.voucher_emb.weight,
        pv.w_vic.weight,
        pv.w_hc.weight,
        pv.w_hd.weight,
        pv.pol_layers[0].cross_q.weight,
        pv.pol_layers[0].self_qkv.weight,
        pv.pol_layers[1].ff2.weight,
        pv.act_head[-1].weight,
        pv.v_shop_head[-1].weight,
    ):
        assert must_have.grad is not None and must_have.grad.abs().sum().item() > 0.0

    # Phase 2: unfrozen backbone (2 optimizer steps so zero-init v_shop_head also propagates to layer 0)
    pv.set_backbone_trainable(True)
    opt = torch.optim.SGD(pv.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out2 = pv.forward_policy_value(batch, dec_ctx, act_ints, act_nums, sim_feats=batch["sim_feats"])
        loss2 = (
            out2["policy_logits"][legal_mask].pow(2).mean()
            + out2["q_prior_logit"][legal_mask].pow(2).mean()
            + out2["v_shop_logit"].pow(2).mean()
            + out2["v_fast_logit"].pow(2).mean()
            + out2["v_cond_logit"].pow(2).mean()
        )
        loss2.backward()
        for name, p in pv.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name} (unfrozen)"
        opt.step()

    for must_have_bb in (
        pv.value_net.joker_id_emb.weight,
        pv.value_net.cons_id_emb.weight,
        pv.value_net.encoder.layers[0].qkv.weight,
        pv.value_net.fast_win_head[-1].weight,
        pv.value_net.full_win_cond_head[-1].weight,
        pv.v_shop_head[0].weight,
    ):
        assert must_have_bb.grad is not None and must_have_bb.grad.abs().sum().item() > 0.0
