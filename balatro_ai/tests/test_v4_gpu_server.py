"""RTX 4090 GPU + CPU integration tests & latency benchmarks for `balatro_ai/solver_v4/gpu_server_v4.py`."""
from __future__ import annotations

import ast
import copy
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
import torch

from balatro_ai.engine.cards import GameState
from balatro_ai.sim.env import HeadlessBalatroClient
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat
from balatro_ai.solver_v4.action_space_v4 import (
    ACT_INTS_V4,
    ACT_NUMS_V4,
    A_MAX_V4,
    DEC_CTX_V4,
    encode_decision_and_actions_v4,
    enumerate_macro_actions_v4,
    find_exit_slot_idx,
)
from balatro_ai.solver_v4.features_v4 import encode_v4_states_batch
from balatro_ai.solver_v4.gpu_server_v4 import (
    MODE_FAST,
    MODE_FULL,
    MODE_PQV,
    _PQV_BUCKETS,
    _PQV_OUT_BYTES,
    _PQV_OUT_FLOATS,
    _PQV_ROW_BYTES,
    _REQ_STRUCT,
    _ROW_BYTES,
    _VAL_BUCKETS,
    CPULiveV4Ensemble,
    GPUWorkerProxyV4Model,
    RTX4090V4Server,
    parse_lcb_mode,
    parse_v4_model_spec,
)
from balatro_ai.solver_v4.net_v4 import (
    V4_ARCH_PRESETS,
    BalatroV4Net,
    _MASK_NEG,
    save_v4_model,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GPU_SRV_V4_PATH = _REPO_ROOT / "balatro_ai" / "solver_v4" / "gpu_server_v4.py"
_PRESET_ORDER: Tuple[str, ...] = ("v4_sw192", "v4_eq160", "v4_wide224", "v4_deep128")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX 4090 CUDA GPU required")


# ---------------------------------------------------------------------------
# Helpers: Real HeadlessBalatroClient State Corpus & Nontrivial V4 Checkpoints
# ---------------------------------------------------------------------------


def _harvest_real_headless_corpus(target_min: int = 18) -> List[Tuple[GameState, CombatStats, np.ndarray, np.ndarray, np.ndarray, int, str]]:
    """Harvest real Gold Stake SHOP, PACK, and BLIND_SELECT states from `HeadlessBalatroClient`."""
    samples: List[Tuple[GameState, CombatStats, np.ndarray, np.ndarray, np.ndarray, int, str]] = []
    phase_counts = {"SHOP": 0, "PACK": 0, "BLIND_SELECT": 0}
    decks = ("b_yellow", "b_blue", "b_red", "b_checkered", "b_plasma", "b_black")

    for seed_i in range(40):
        if len(samples) >= target_min and all(v >= 4 for v in phase_counts.values()):
            break
        seed_str = f"V4GPU_{seed_i}"
        client = HeadlessBalatroClient(seed=seed_str)
        st = client.start_run(deck=decks[seed_i % len(decks)], stake=8, seed=seed_str)
        client._money += 25 + (seed_i % 4) * 10
        if seed_i % 2 == 1:
            client._vouchers.append("v_directors_cut")
            client._add_consumable("c_hermit")
        if seed_i % 3 == 0:
            client._add_consumable("c_mercury")
        st = client.get_state()

        for _ in range(24):
            if st.game_over or st.won:
                break
            sn = str(st.state_name or "")
            if sn == "BLIND_SELECT":
                if phase_counts["BLIND_SELECT"] < 6:
                    snap = copy.deepcopy(st)
                    slots = enumerate_macro_actions_v4(snap)
                    combat = evaluate_combat(snap, n_samples=4)
                    dc, ai, an = encode_decision_and_actions_v4(snap, slots, combat=combat)
                    samples.append((snap, combat, dc, ai, an, find_exit_slot_idx(slots), "BLIND_SELECT"))
                    phase_counts["BLIND_SELECT"] += 1
                st = client.select_blind()
            elif sn == "SELECTING_HAND":
                client._chips = float(client._blind.chips_needed) + 100.0
                st = client.play([1])
            elif sn == "ROUND_EVAL":
                st = client.cash_out()
            elif sn == "SHOP":
                if phase_counts["SHOP"] < 8 and st.shop_jokers:
                    snap = copy.deepcopy(st)
                    slots = enumerate_macro_actions_v4(snap)
                    combat = evaluate_combat(snap, n_samples=4)
                    dc, ai, an = encode_decision_and_actions_v4(snap, slots, combat=combat)
                    samples.append((snap, combat, dc, ai, an, find_exit_slot_idx(slots), "SHOP"))
                    phase_counts["SHOP"] += 1
                if phase_counts["PACK"] < 6 and st.shop_boosters:
                    b = st.shop_boosters[0]
                    st = client.buy_card("boosters", b.index)
                elif st.shop_jokers and len(st.jokers) < int(st.joker_slots):
                    j0 = next((it for it in st.shop_jokers if it.set == "Joker" and it.cost <= st.money), None)
                    if j0 is not None:
                        st = client.buy_card("jokers", j0.index)
                    else:
                        st = client.next_round()
                else:
                    st = client.next_round()
            elif "PACK" in sn or "BOOSTER" in sn:
                if phase_counts["PACK"] < 6:
                    snap = copy.deepcopy(st)
                    slots = enumerate_macro_actions_v4(snap)
                    combat = evaluate_combat(snap, n_samples=4)
                    dc, ai, an = encode_decision_and_actions_v4(snap, slots, combat=combat)
                    samples.append((snap, combat, dc, ai, an, find_exit_slot_idx(slots), "PACK"))
                    phase_counts["PACK"] += 1
                st = client.pack_skip()
            else:
                break

    assert all(v >= 2 for v in phase_counts.values()), f"Insufficient phase diversity: {phase_counts}"
    return samples


def _slice_corpus(
    corpus: Sequence[Tuple[GameState, CombatStats, np.ndarray, np.ndarray, np.ndarray, int, str]],
    B: int,
    include_edge_row: bool = False,
) -> Tuple[List[GameState], List[CombatStats], np.ndarray, np.ndarray, np.ndarray, List[int]]:
    n_base = len(corpus)
    states: List[GameState] = []
    combats: List[CombatStats] = []
    dcs: List[np.ndarray] = []
    ais: List[np.ndarray] = []
    ans: List[np.ndarray] = []
    exits: List[int] = []
    for i in range(B):
        st, cb, dc, ai, an, ex, _ = corpus[i % n_base]
        states.append(st)
        combats.append(cb)
        dcs.append(dc.copy())
        ais.append(ai.copy())
        ans.append(an.copy())
        exits.append(ex)
    dc_arr = np.stack(dcs, axis=0)
    ai_arr = np.stack(ais, axis=0)
    an_arr = np.stack(ans, axis=0)
    if include_edge_row and B >= 7:
        # Stress all-pad (flags=0 everywhere) row to verify zero-NaN guard across all 4 presets!
        ai_arr[-1] = 0
        an_arr[-1] = 0.0
        exits[-1] = -1
    return states, combats, dc_arr, ai_arr, an_arr, exits


def _save_nontrivial_preset(preset: str, out_path: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    model = BalatroV4Net.from_preset(preset).eval()
    with torch.no_grad():
        # Perturb zero-init v_shop_head[-1] and calibration temps so every head/temp path is exercised!
        model.v_shop_head[-1].weight.normal_(mean=0.0, std=0.12)
        model.v_shop_head[-1].bias.fill_(0.05 * ((seed % 5) - 2))
        model.temp_fast.fill_(0.90 + 0.11 * (seed % 4))
        model.temp_full.fill_(0.95 + 0.09 * ((seed + 1) % 4))
        model.temp_shop.fill_(0.88 + 0.12 * ((seed + 2) % 4))
        model.temp_pol.fill_(0.85 + 0.14 * ((seed + 3) % 4))
    save_v4_model(model, out_path, meta={"preset": preset, "seed": seed})
    return out_path


@pytest.fixture(scope="module")
def v4_test_bundle(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    ckpt_dir = tmp_path_factory.mktemp("v4_gpu_ckpts")
    ckpts_4: List[Path] = [
        _save_nontrivial_preset(preset, ckpt_dir / f"{preset}.pt", seed=100 + idx * 17)
        for idx, preset in enumerate(_PRESET_ORDER)
    ]
    ckpt_sw192_extra = _save_nontrivial_preset("v4_sw192", ckpt_dir / "v4_sw192_b.pt", seed=299)
    corpus = _harvest_real_headless_corpus(target_min=18)
    return {
        "ckpts_4": ckpts_4,
        "ckpts_5_mixed": [ckpts_4[0], ckpts_4[1], ckpts_4[2], ckpt_sw192_extra, ckpts_4[3]],
        "corpus": corpus,
    }


# ---------------------------------------------------------------------------
# 1. Static Isolation, Layout Constants, Spec Parser & CPU Ensemble Sanity
# ---------------------------------------------------------------------------


def test_v4_gpu_server_isolation_layout_and_spec_parser(v4_test_bundle: Dict[str, Any]) -> None:
    """Verify zero legacy imports, 128B SHM alignments, spec parser, and CPU ensemble API."""
    src = _GPU_SRV_V4_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_GPU_SRV_V4_PATH))
    mods: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    for mod in mods:
        for bad in ("balatro_ai.solver", "balatro_ai.train", "balatro_ai.solver_v3", "scripts"):
            assert mod != bad and not mod.startswith(bad + "."), f"Forbidden import {mod!r} in gpu_server_v4.py"

    assert _ROW_BYTES == 2688 and _ROW_BYTES % 128 == 0
    assert _PQV_ROW_BYTES == 14080 and _PQV_ROW_BYTES % 128 == 0
    assert _PQV_OUT_FLOATS == 3 + 2 * A_MAX_V4 == 99 and _PQV_OUT_BYTES == 396
    assert _VAL_BUCKETS == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    assert _PQV_BUCKETS == (1, 2, 4, 8, 16, 32, 64, 128)

    assert parse_v4_model_spec("a.pt") == (["a.pt"], 0.0, "prob")
    assert parse_v4_model_spec("a.pt, b.pt@P0.0") == (["a.pt", "b.pt"], 0.0, "prob")
    assert parse_v4_model_spec("a.pt,b.pt,c.pt@L0.0") == (["a.pt", "b.pt", "c.pt"], 0.0, "logit")
    assert parse_v4_model_spec("m0.pt,m1.pt@L-0.5") == (["m0.pt", "m1.pt"], -0.5, "logit")
    assert parse_v4_model_spec("m0.pt,m1.pt@P-0.25") == (["m0.pt", "m1.pt"], -0.25, "prob")
    assert parse_v4_model_spec("m0.pt,m1.pt@+0.35") == (["m0.pt", "m1.pt"], 0.35, "prob")
    assert parse_lcb_mode("prob") == 0 and parse_lcb_mode("logit") == 1
    with pytest.raises(ValueError):
        parse_v4_model_spec("m0.pt@")

    # Quick CPU-only test for CPULiveV4Ensemble.from_spec + empty batch handling
    spec = ",".join(str(p) for p in v4_test_bundle["ckpts_4"]) + "@L-0.35"
    cpu_ens = CPULiveV4Ensemble.from_spec(spec, device="cpu", dtype="fp32")
    assert cpu_ens.n_models == 4 and cpu_ens.lcb_mode == "logit" and cpu_ens.ucb_beta == pytest.approx(-0.35)
    assert cpu_ens.score_fast([]).shape == (0,)
    assert cpu_ens.score_fast_batch(encode_v4_states_batch([])).shape == (0,)
    assert cpu_ens.score_full([]).shape == (0,)
    e_pqv = cpu_ens.score_policy_q_value(
        [],
        np.zeros((0, DEC_CTX_V4), dtype=np.float32),
        np.zeros((0, A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
        np.zeros((0, A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
    )
    assert [a.shape for a in e_pqv] == [(0, A_MAX_V4), (0, A_MAX_V4), (0,), (0,), (0,)]

    # Direct K=1 parity: CPULiveV4Ensemble([ckpt]) == BalatroV4Net public scoring methods across all 4 presets!
    from balatro_ai.solver_v4.net_v4 import load_v4_model

    states, combats, dc, ai, an, _ = _slice_corpus(v4_test_bundle["corpus"], 3)
    mixed_c: List[Optional[CombatStats]] = [combats[0], None, combats[2]]
    for ckpt in v4_test_bundle["ckpts_4"]:
        direct, _ = load_v4_model(ckpt, device="cpu")
        ens1 = CPULiveV4Ensemble([ckpt], device="cpu", dtype="fp32")
        assert np.allclose(ens1.score_fast(states), direct.score_fast(states), atol=1e-6)
        assert np.allclose(
            ens1.score_full(list(zip(states, combats))),
            direct.score_full(list(zip(states, combats))),
            atol=1e-6,
        )
        got1 = ens1.score_policy_q_value(states, dc, ai, an, combats=mixed_c)
        ref1 = direct.score_policy_q_value(states, dc, ai, an, combats=mixed_c)
        for j in range(5):
            assert np.allclose(got1[j], ref1[j], atol=1e-6)


def test_v4_mixed_v40_v41_cpu_ensemble_and_multiarch_runner_parity(
    v4_test_bundle: Dict[str, Any], tmp_path: Path
) -> None:
    """CPU-side mixed V4.0-upgraded + native V4.1 ensemble parity across `CPULiveV4Ensemble` and `_MultiArchV4Runner`."""
    from balatro_ai.solver_v4.gpu_server_v4 import (
        _MultiArchV4Runner,
        _N_FLOATS_PAD,
        _N_INTS,
        _PQV_OFF_ACT_INTS,
        _PQV_OFF_ACT_NUMS,
        _PQV_OFF_DEC_CTX,
        _PQV_OFF_HAS_SIM,
        _ensemble_policy_logits,
        _pack_v4_pqv_slice,
        _pack_v4_state_slice,
        reduce_logits_gpu,
    )
    from balatro_ai.solver_v4.net_v4 import load_v4_model

    # Build 2 legacy V4.0 checkpoints (v4_sw192 + v4_wide224) without V4.1 dim keys in config
    v40_paths: List[Path] = []
    for si, preset in enumerate(("v4_sw192", "v4_wide224"), start=1):
        torch.manual_seed(500 + si)
        m40 = BalatroV4Net.from_preset(preset, meta_dim=48, dec_ctx_dim=24, act_nums_dim=28).eval()
        with torch.no_grad():
            m40.v_shop_head[-1].weight.normal_(std=0.15)
            m40.v_shop_head[-1].bias.fill_(0.1 * si)
        v40_cfg = m40.get_config()
        v40_cfg.pop("meta_dim", None)
        v40_cfg.pop("dec_ctx_dim", None)
        v40_cfg.pop("act_nums_dim", None)
        p40 = tmp_path / f"legacy_v40_{preset}.pt"
        torch.save(
            {
                "model_kind": "v4_joint_net",
                "feature_version": 4,
                "config": v40_cfg,
                "state_dict": {k: v.detach().cpu() for k, v in m40.state_dict().items()},
                "meta": {"src": "v40"},
            },
            str(p40),
        )
        v40_paths.append(p40)

    # Combine V4.0-upgraded (v4_sw192, v4_wide224) + native V4.1 (v4_sw192, v4_deep128) -> 4 models in 3 arch groups!
    mixed_ckpts = [v40_paths[0], v4_test_bundle["ckpts_4"][0], v40_paths[1], v4_test_bundle["ckpts_4"][3]]
    states, combats, dc, ai, an, _ = _slice_corpus(v4_test_bundle["corpus"], 3)
    mixed_c: List[Optional[CombatStats]] = [combats[0], None, combats[2]]
    B = len(states)

    cpu_ens = CPULiveV4Ensemble(mixed_ckpts, device="cpu", dtype="fp32")
    raw_models = [load_v4_model(p, device="cpu")[0].eval() for p in mixed_ckpts]
    runner = _MultiArchV4Runner(raw_models, torch.device("cpu"), torch.float32).eval()
    assert runner.K == 4 and len(runner.groups) == 3  # two v4_sw192 (V4.0 + V4.1) fused in 1 homogeneous group!

    batch_full = encode_v4_states_batch(states, combats=combats)
    batch_mix = encode_v4_states_batch(states, combats=mixed_c)

    val_u8 = np.zeros((B, _ROW_BYTES), dtype=np.uint8)
    _pack_v4_state_slice(
        batch_full,
        0,
        B,
        val_u8.view(np.float32)[:, :_N_FLOATS_PAD],
        val_u8.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS],
    )
    pqv_u8 = np.zeros((B, _PQV_ROW_BYTES), dtype=np.uint8)
    pqv_views = {
        "pqv_state_f32": pqv_u8.view(np.float32)[:, :_N_FLOATS_PAD],
        "pqv_state_i32": pqv_u8.view(np.int32)[:, _N_FLOATS_PAD : _N_FLOATS_PAD + _N_INTS],
        "pqv_dec_ctx": np.ndarray((B, DEC_CTX_V4), dtype=np.float32, buffer=pqv_u8, offset=_PQV_OFF_DEC_CTX, strides=(_PQV_ROW_BYTES, 4)),
        "pqv_act_nums": np.ndarray((B, A_MAX_V4, ACT_NUMS_V4), dtype=np.float32, buffer=pqv_u8, offset=_PQV_OFF_ACT_NUMS, strides=(_PQV_ROW_BYTES, ACT_NUMS_V4 * 4, 4)),
        "pqv_act_ints": np.ndarray((B, A_MAX_V4, ACT_INTS_V4), dtype=np.int32, buffer=pqv_u8, offset=_PQV_OFF_ACT_INTS, strides=(_PQV_ROW_BYTES, ACT_INTS_V4 * 4, 4)),
        "pqv_has_sim": np.ndarray((B,), dtype=np.int32, buffer=pqv_u8, offset=_PQV_OFF_HAS_SIM, strides=(_PQV_ROW_BYTES,)),
    }
    has_sim = np.array([1, 0, 1], dtype=np.int32)
    _pack_v4_pqv_slice(batch_mix, dc, ai, an, has_sim, 0, B, pqv_views)

    with torch.no_grad():
        vf_z = runner.forward_val_packed(torch.from_numpy(val_u8), MODE_FAST)
        vc_z = runner.forward_val_packed(torch.from_numpy(val_u8), MODE_FULL)
        vf_r = reduce_logits_gpu(vf_z).numpy()
        vc_r = reduce_logits_gpu(vc_z).numpy()
        vf2_z, vs_z, vc2_z, pl_z, q_z, leg_m = runner.forward_pqv_packed(torch.from_numpy(pqv_u8))
        vf2_r = reduce_logits_gpu(vf2_z).numpy()
        vs_r = reduce_logits_gpu(vs_z).numpy()
        vc2_r = reduce_logits_gpu(vc2_z).numpy()
        pol_r = _ensemble_policy_logits(pl_z, leg_m).numpy()
        qp_r = reduce_logits_gpu(q_z).numpy()

    ref_vf = cpu_ens.score_fast(states)
    ref_vc = cpu_ens.score_full(list(zip(states, combats)))
    ref_pol, ref_qp, ref_vf2, ref_vs, ref_vc2 = cpu_ens.score_policy_q_value(states, dc, ai, an, combats=mixed_c)

    assert np.allclose(vf_r, ref_vf, atol=1e-5)
    assert np.allclose(vc_r, ref_vc, atol=1e-5)
    assert np.allclose(vf2_r, ref_vf2, atol=1e-5)
    assert np.allclose(vs_r, ref_vs, atol=1e-5)
    assert np.allclose(vc2_r, ref_vc2, atol=1e-5)
    assert np.allclose(pol_r, ref_pol, atol=1e-5)
    assert np.allclose(qp_r, ref_qp, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. RTX 4090 Exact FP32 (<=1e-5) & FP16 (<=2e-3) Parity Across All 3 Modes & B=1,7,32,128
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("dtype,atol", [("fp32", 1e-5), ("fp16", 2e-3)])
def test_4arch_heterogeneous_parity_all_modes_and_batch_sizes(
    v4_test_bundle: Dict[str, Any],
    dtype: str,
    atol: float,
) -> None:
    """Verify 4-preset heterogeneous RTX4090V4Server vs CPULiveV4Ensemble across modes 0/1/2 and B=1,7,32,128."""
    ckpts_4 = v4_test_bundle["ckpts_4"]
    corpus = v4_test_bundle["corpus"]
    cpu_ens = CPULiveV4Ensemble(ckpts_4, device="cpu", dtype="fp32")

    with RTX4090V4Server(
        ckpt_paths=ckpts_4,
        n_workers=1,
        max_batch=512,
        max_pqv_batch=128,
        dtype=dtype,
        use_cuda_graphs=True,
    ) as srv:
        assert srv.n_models == 4
        assert len(srv._runner.groups) == 4
        shm_name, c_wrk = srv.worker_endpoints[0]
        with GPUWorkerProxyV4Model(shm_name, c_wrk, max_batch=512, max_pqv_batch=128) as proxy:
            # Empty batch checks on proxy
            assert proxy.score_fast([]).shape == (0,)
            assert proxy.score_fast_batch(encode_v4_states_batch([])).shape == (0,)
            assert proxy.score_full([]).shape == (0,)
            e_pqv = proxy.score_policy_q_value(
                [],
                np.zeros((0, DEC_CTX_V4), dtype=np.float32),
                np.zeros((0, A_MAX_V4, ACT_INTS_V4), dtype=np.int32),
                np.zeros((0, A_MAX_V4, ACT_NUMS_V4), dtype=np.float32),
            )
            assert [a.shape for a in e_pqv] == [(0, A_MAX_V4), (0, A_MAX_V4), (0,), (0,), (0,)]

            worst: Dict[str, float] = {}
            for B in (1, 7, 32, 128):
                states, combats, dc, ai, an, exits = _slice_corpus(corpus, B, include_edge_row=(B == 7))
                mixed_combats: List[Optional[CombatStats]] = [combats[i] if (i % 2 == 0) else None for i in range(B)]
                legal_mask = (ai[..., 15] & 1) != 0
                raw_batch = encode_v4_states_batch(states)

                # Reference CPU FP32 ensemble
                ref_m0 = cpu_ens.score_fast(states)
                ref_m0_b = cpu_ens.score_fast_batch(raw_batch)
                ref_m1 = cpu_ens.score_full(list(zip(states, combats)))
                ref_pl_n, ref_qp_n, ref_vf_n, ref_vs_n, ref_vc_n = cpu_ens.score_policy_q_value(
                    states, dc, ai, an, combats=None
                )
                ref_pl_f, ref_qp_f, ref_vf_f, ref_vs_f, ref_vc_f = cpu_ens.score_policy_q_value(
                    states, dc, ai, an, combats=combats
                )
                ref_pl_m, ref_qp_m, ref_vf_m, ref_vs_m, ref_vc_m = cpu_ens.score_policy_q_value(
                    states, dc, ai, an, combats=mixed_combats
                )

                # GPU server via proxy
                got_m0 = proxy.score_fast(states)
                got_m0_b = proxy.score_fast_batch(raw_batch)
                got_m1 = proxy.score_full(list(zip(states, combats)))
                got_pl_n, got_qp_n, got_vf_n, got_vs_n, got_vc_n = proxy.score_policy_q_value(
                    states, dc, ai, an, combats=None
                )
                got_pl_f, got_qp_f, got_vf_f, got_vs_f, got_vc_f = proxy.score_policy_q_value(
                    states, dc, ai, an, combats=combats
                )
                got_pl_m, got_qp_m, got_vf_m, got_vs_m, got_vc_m = proxy.score_policy_q_value(
                    states, dc, ai, an, combats=mixed_combats
                )

                for name, arr in (
                    ("m0", got_m0), ("m0_b", got_m0_b), ("m1", got_m1),
                    ("pl_n", got_pl_n), ("qp_n", got_qp_n), ("vf_n", got_vf_n), ("vs_n", got_vs_n), ("vc_n", got_vc_n),
                    ("pl_f", got_pl_f), ("qp_f", got_qp_f), ("vf_f", got_vf_f), ("vs_f", got_vs_f), ("vc_f", got_vc_f),
                    ("pl_m", got_pl_m), ("qp_m", got_qp_m), ("vf_m", got_vf_m), ("vs_m", got_vs_m), ("vc_m", got_vc_m),
                ):
                    assert np.isfinite(arr).all(), f"Non-finite in {dtype} B={B} {name}"

                # Invariants: illegal masking, has_sim_mask fallback, dueling exit baseline
                assert np.all(got_pl_f[~legal_mask] == _MASK_NEG)
                assert np.all(got_pl_n[~legal_mask] == _MASK_NEG)
                assert np.allclose(got_vc_n, got_vf_n, atol=1e-6)
                for row in range(B):
                    if mixed_combats[row] is None:
                        assert np.isclose(got_vc_m[row], got_vf_m[row], atol=1e-6)
                    else:
                        assert np.isclose(got_vc_m[row], got_vc_f[row], atol=1e-6)
                    if legal_mask[row].any():
                        assert float(np.max(got_qp_f[row, legal_mask[row]])) <= float(got_vs_f[row]) + 1e-4

                diffs = {
                    "m0_fast": float(np.max(np.abs(got_m0 - ref_m0))),
                    "m0_fast_batch": float(np.max(np.abs(got_m0_b - ref_m0_b))),
                    "m1_full": float(np.max(np.abs(got_m1 - ref_m1))),
                    "m2_pl_none": float(np.max(np.abs(got_pl_n - ref_pl_n))),
                    "m2_qp_none": float(np.max(np.abs(got_qp_n - ref_qp_n))),
                    "m2_vf_none": float(np.max(np.abs(got_vf_n - ref_vf_n))),
                    "m2_vs_none": float(np.max(np.abs(got_vs_n - ref_vs_n))),
                    "m2_vc_none": float(np.max(np.abs(got_vc_n - ref_vc_n))),
                    "m2_pl_full": float(np.max(np.abs(got_pl_f - ref_pl_f))),
                    "m2_qp_full": float(np.max(np.abs(got_qp_f - ref_qp_f))),
                    "m2_vf_full": float(np.max(np.abs(got_vf_f - ref_vf_f))),
                    "m2_vs_full": float(np.max(np.abs(got_vs_f - ref_vs_f))),
                    "m2_vc_full": float(np.max(np.abs(got_vc_f - ref_vc_f))),
                    "m2_vc_mixed": float(np.max(np.abs(got_vc_m - ref_vc_m))),
                }
                for k, v in diffs.items():
                    worst[k] = max(worst.get(k, 0.0), v)
                    assert v <= atol, f"[{dtype} B={B}] {k} max_err={v:.6e} > {atol}"

            print(f"\n[V4 4-ARCH PARITY {dtype.upper()}] worst max_abs_err across B=1,7,32,128 = {worst}")
            assert srv._runtime_err is None
            for k in ("batches", "states", "gpu_s", "pqv_batches", "pqv_states", "pqv_gpu_s"):
                assert k in srv.stats and srv.stats[k] > 0


@requires_cuda
def test_mixed_homogeneous_and_heterogeneous_k5_ucb_lcb_thompson_and_bf16(v4_test_bundle: Dict[str, Any]) -> None:
    """Verify K=5 mixed homogeneous+heterogeneous grouping (`_inv_perm`), UCB/LCB prob+logit, Thompson, and BF16."""
    ckpts_5 = v4_test_bundle["ckpts_5_mixed"]
    corpus = v4_test_bundle["corpus"]
    states, combats, dc, ai, an, exits = _slice_corpus(corpus, 9, include_edge_row=True)

    # 1. FP32 exact parity with K=2 homogeneous sw192 group + 3 distinct presets + non-identity permutation!
    with RTX4090V4Server(
        ckpt_paths=ckpts_5, n_workers=1, max_batch=64, max_pqv_batch=8, dtype="fp32", use_cuda_graphs=True
    ) as srv:
        assert srv.n_models == 5
        assert len(srv._runner.groups) == 4
        assert srv._runner._identity_order is False  # sw192_0 & sw192_b grouped across index 0 and 3!

        shm_name, c_wrk = srv.worker_endpoints[0]
        # Note max_pqv_batch=8 on B=9 also tests proxy chunking!
        with GPUWorkerProxyV4Model(shm_name, c_wrk, max_batch=64, max_pqv_batch=8) as proxy:
            for lcb_mode, beta, midx in (
                ("prob", 0.0, -1),
                ("prob", -0.5, -1),
                ("prob", 0.35, -1),
                ("logit", -0.5, -1),
                ("logit", 0.40, -1),
                ("prob", 0.0, 0),
                ("prob", 0.0, 3),
                ("prob", 0.0, 4),
            ):
                cpu_ref = CPULiveV4Ensemble(
                    ckpts_5, device="cpu", dtype="fp32", ucb_beta=beta, lcb_mode=lcb_mode, model_idx=midx
                )
                proxy.lcb_mode, proxy.ucb_beta, proxy.model_idx = lcb_mode, beta, midx

                assert np.allclose(proxy.score_fast(states), cpu_ref.score_fast(states), atol=1e-5)
                assert np.allclose(
                    proxy.score_full(list(zip(states, combats))),
                    cpu_ref.score_full(list(zip(states, combats))),
                    atol=1e-5,
                )
                got = proxy.score_policy_q_value(states, dc, ai, an, combats=combats)
                ref = cpu_ref.score_policy_q_value(states, dc, ai, an, combats=combats)
                for j in range(5):
                    assert np.allclose(got[j], ref[j], atol=1e-5), f"Mismatch head={j} cfg={(lcb_mode, beta, midx)}"
                # Bellman optimal-value Dueling invariant: exact == for single member, <= by Jensen for K>1 mean!
                leg_k5 = (ai[..., 15] & 1) != 0
                for row in range(len(states)):
                    if leg_k5[row].any():
                        max_q = float(np.max(got[1][row, leg_k5[row]]))
                        if midx >= 0:
                            assert np.isclose(max_q, float(got[3][row]), atol=1e-5)
                        elif beta == 0.0:
                            assert max_q <= float(got[3][row]) + 1e-4

        assert srv._runtime_err is None

    # 2. BF16 smoke + finite parity test across all 4 presets
    cpu_ref4 = CPULiveV4Ensemble(v4_test_bundle["ckpts_4"], device="cpu", dtype="fp32")
    with RTX4090V4Server(
        ckpt_paths=v4_test_bundle["ckpts_4"], n_workers=1, max_batch=64, max_pqv_batch=32, dtype="bf16", use_cuda_graphs=True
    ) as srv_bf16:
        shm_name, c_wrk = srv_bf16.worker_endpoints[0]
        with GPUWorkerProxyV4Model(shm_name, c_wrk, max_batch=64, max_pqv_batch=32) as proxy:
            got_m0 = proxy.score_fast(states)
            got_m1 = proxy.score_full(list(zip(states, combats)))
            got_pqv = proxy.score_policy_q_value(states, dc, ai, an, combats=combats)
            assert np.isfinite(got_m0).all() and np.isfinite(got_m1).all()
            for a in got_pqv:
                assert np.isfinite(a).all()
            assert np.allclose(got_m0, cpu_ref4.score_fast(states), atol=1.5e-2)
            assert np.allclose(got_m1, cpu_ref4.score_full(list(zip(states, combats))), atol=1.5e-2)
            ref_pqv = cpu_ref4.score_policy_q_value(states, dc, ai, an, combats=combats)
            for j in range(5):
                assert np.allclose(got_pqv[j], ref_pqv[j], atol=2e-2)
        assert srv_bf16._runtime_err is None


# ---------------------------------------------------------------------------
# 3. Multi-Worker Concurrent Stress Test (4 Spawned CPU Workers, CUDA=-1)
# ---------------------------------------------------------------------------


def _spawned_v4_worker(
    wid: int,
    shm_name: str,
    conn: Any,
    max_batch: int,
    max_pqv_batch: int,
    states: List[GameState],
    combats: List[CombatStats],
    dc: np.ndarray,
    ai: np.ndarray,
    an: np.ndarray,
    lcb_mode: str,
    ucb_beta: float,
    model_idx: int,
    out_q: Any,
) -> None:
    """Spawned CPU worker: verifies CUDA_VISIBLE_DEVICES='-1', concurrent mixed modes, zero NaN, zero BufferError."""
    try:
        cuda_avail = torch.cuda.is_available()
        mixed_combats: List[Optional[CombatStats]] = [combats[i] if (i % 2 == 0) else None for i in range(len(states))]
        raw_batch = encode_v4_states_batch(states)

        proxy = GPUWorkerProxyV4Model(
            shm_name,
            conn,
            max_batch=max_batch,
            max_pqv_batch=max_pqv_batch,
            model_idx=model_idx,
            ucb_beta=ucb_beta,
            lcb_mode=lcb_mode,
        )
        try:
            vf0 = vc1 = None
            pqv_full = pqv_mixed = pqv_none = None
            for _ in range(4):
                vf0 = proxy.score_fast(states)
                vf0_b = proxy.score_fast_batch(raw_batch)
                assert np.allclose(vf0, vf0_b, atol=1e-6)
                vc1 = proxy.score_full(list(zip(states, combats)))
                pqv_none = proxy.score_policy_q_value(states, dc, ai, an, combats=None)
                pqv_mixed = proxy.score_policy_q_value(states, dc, ai, an, combats=mixed_combats)
                pqv_full = proxy.score_policy_q_value(states, dc, ai, an, combats=combats)
        finally:
            proxy.close()  # MUST NOT raise BufferError!

        out_q.put({
            "wid": wid,
            "ok": True,
            "cuda_avail": cuda_avail,
            "vf0": vf0,
            "vc1": vc1,
            "pqv_none": pqv_none,
            "pqv_mixed": pqv_mixed,
            "pqv_full": pqv_full,
        })
    except BaseException as exc:
        out_q.put({"wid": wid, "ok": False, "err": f"{type(exc).__name__}: {exc}"})


@requires_cuda
def test_multiworker_4_spawned_cpu_stress_and_clean_shutdown(v4_test_bundle: Dict[str, Any]) -> None:
    """4 concurrent spawned workers with CUDA_VISIBLE_DEVICES='-1', heterogeneous LCB/Thompson, zero BufferError."""
    ckpts_4 = v4_test_bundle["ckpts_4"]
    corpus = v4_test_bundle["corpus"]
    states, combats, dc, ai, an, _ = _slice_corpus(corpus, 19, include_edge_row=True)
    mixed_combats: List[Optional[CombatStats]] = [combats[i] if (i % 2 == 0) else None for i in range(len(states))]
    legal_mask = (ai[..., 15] & 1) != 0

    worker_cfgs = [
        ("prob", 0.0, -1),
        ("prob", -0.4, -1),
        ("logit", -0.5, -1),
        ("prob", 0.0, 2),  # Thompson member 2 (v4_wide224)
    ]

    refs = []
    for lcb_mode, beta, midx in worker_cfgs:
        ens = CPULiveV4Ensemble(ckpts_4, device="cpu", dtype="fp32", ucb_beta=beta, lcb_mode=lcb_mode, model_idx=midx)
        refs.append({
            "vf0": ens.score_fast(states),
            "vc1": ens.score_full(list(zip(states, combats))),
            "pqv_none": ens.score_policy_q_value(states, dc, ai, an, combats=None),
            "pqv_mixed": ens.score_policy_q_value(states, dc, ai, an, combats=mixed_combats),
            "pqv_full": ens.score_policy_q_value(states, dc, ai, an, combats=combats),
        })

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs: List[Any] = []

    srv = RTX4090V4Server(
        ckpt_paths=ckpts_4,
        n_workers=4,
        max_batch=64,
        max_pqv_batch=16,  # forces proxy chunking on B=19 concurrently across 4 workers!
        microbatch_ms=0.35,
        dtype="fp16",
        use_cuda_graphs=True,
    )
    srv.start()
    try:
        old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            for wid, (shm_name, c_wrk) in enumerate(srv.worker_endpoints):
                lcb_mode, beta, midx = worker_cfgs[wid]
                p = ctx.Process(
                    target=_spawned_v4_worker,
                    args=(wid, shm_name, c_wrk, 64, 16, states, combats, dc, ai, an, lcb_mode, beta, midx, out_q),
                )
                p.start()
                procs.append(p)
        finally:
            if old_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

        results = sorted((out_q.get(timeout=45.0) for _ in procs), key=lambda d: d["wid"])
        for p in procs:
            p.join(timeout=15.0)
            assert p.exitcode == 0, f"Spawned worker exited with code {p.exitcode}"

        for r in results:
            wid = r["wid"]
            assert r["ok"], f"Worker {wid} failed: {r.get('err')}"
            assert r["cuda_avail"] is False, "Worker saw CUDA despite CUDA_VISIBLE_DEVICES='-1'"
            ref = refs[wid]
            assert np.isfinite(r["vf0"]).all() and np.isfinite(r["vc1"]).all()
            assert np.allclose(r["vf0"], ref["vf0"], atol=2e-3)
            assert np.allclose(r["vc1"], ref["vc1"], atol=2e-3)
            for tag in ("pqv_none", "pqv_mixed", "pqv_full"):
                got_t, ref_t = r[tag], ref[tag]
                for j in range(5):
                    assert np.isfinite(got_t[j]).all(), f"Worker {wid} {tag}[{j}] non-finite"
                    assert np.allclose(got_t[j], ref_t[j], atol=2e-3), (
                        f"Worker {wid} {tag}[{j}] max_err={np.max(np.abs(got_t[j] - ref_t[j])):.6e}"
                    )
                assert np.all(got_t[0][~legal_mask] == _MASK_NEG)
            assert np.allclose(r["pqv_none"][4], r["pqv_none"][2], atol=1e-6)
        assert srv._runtime_err is None
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        srv.stop()  # MUST NOT raise BufferError!


# ---------------------------------------------------------------------------
# 4. Crash-Safe `_runtime_err` Propagation & Anti-Deadlock Pipe Close
# ---------------------------------------------------------------------------


@requires_cuda
def test_crash_safe_runtime_err_and_no_worker_deadlock(v4_test_bundle: Dict[str, Any]) -> None:
    """Server exception records `_runtime_err`, closes all worker pipes immediately (no hang), and cleans SHM."""
    srv = RTX4090V4Server(
        ckpt_paths=[v4_test_bundle["ckpts_4"][0]],
        n_workers=2,
        max_batch=16,
        max_pqv_batch=8,
        dtype="fp16",
        use_cuda_graphs=False,
    )
    srv.start()
    try:
        shm0, c_wrk0 = srv.worker_endpoints[0]
        shm1, c_wrk1 = srv.worker_endpoints[1]
        with (
            GPUWorkerProxyV4Model(shm0, c_wrk0, max_batch=16, max_pqv_batch=8) as p0,
            GPUWorkerProxyV4Model(shm1, c_wrk1, max_batch=16, max_pqv_batch=8) as p1,
        ):
            # Send unsupported mode=99 from worker 0 -> triggers ValueError in _serve_loop!
            p0._conn.send_bytes(_REQ_STRUCT.pack(99, 1, -1, 0, 0.0))
            with pytest.raises((EOFError, BrokenPipeError, OSError)):
                p0._conn.recv_bytes()
            # Worker 1 must ALSO see its pipe closed promptly (never deadlock!)
            with pytest.raises((EOFError, BrokenPipeError, OSError)):
                p1._conn.recv_bytes()
        srv._thread.join(timeout=2.0)
        assert not srv._thread.is_alive()
        assert isinstance(srv._runtime_err, ValueError)
    finally:
        srv.stop()  # MUST NOT raise BufferError!


# ---------------------------------------------------------------------------
# 5. RTX 4090 FP16 Latency Benchmark (B = 1, 32, 128 across Modes 0, 1, 2)
# ---------------------------------------------------------------------------


@requires_cuda
def test_rtx4090_fp16_latency_benchmark_4arch(v4_test_bundle: Dict[str, Any]) -> None:
    """Benchmark 4-arch heterogeneous FP16 RTX4090V4Server latency for B=1, 32, 128 across modes 0, 1, 2."""
    ckpts_4 = v4_test_bundle["ckpts_4"]
    corpus = v4_test_bundle["corpus"]

    # Pre-build inputs outside timed region to measure pure IPC+GPU and pure GPU-server latency.
    prepared: Dict[int, Dict[str, Any]] = {}
    for B in (1, 32, 128):
        states, combats, dc, ai, an, _ = _slice_corpus(corpus, B)
        batch_m0 = encode_v4_states_batch(states)
        batch_m1 = encode_v4_states_batch(states, combats=combats)
        has_sim = np.ones((B,), dtype=np.int32)
        prepared[B] = {
            "states": states,
            "combats": combats,
            "batch_m0": batch_m0,
            "batch_m1": batch_m1,
            "dc": dc,
            "ai": ai,
            "an": an,
            "has_sim": has_sim,
        }

    with RTX4090V4Server(
        ckpt_paths=ckpts_4,
        n_workers=1,
        max_batch=512,
        max_pqv_batch=128,
        microbatch_ms=0.0,
        dtype="fp16",
        use_cuda_graphs=True,
    ) as srv:
        shm_name, c_wrk = srv.worker_endpoints[0]
        with GPUWorkerProxyV4Model(shm_name, c_wrk, max_batch=512, max_pqv_batch=128) as proxy:
            rows_report: List[str] = []
            warmup = 10
            iters = 60

            for B in (1, 32, 128):
                item = prepared[B]
                # Mode 0 (fast value, pre-encoded batch)
                for _ in range(warmup):
                    proxy.score_fast_batch(item["batch_m0"])
                g0 = float(srv.stats["gpu_s"])
                t0 = time.perf_counter()
                for _ in range(iters):
                    proxy.score_fast_batch(item["batch_m0"])
                e2e_m0_ms = (time.perf_counter() - t0) * 1000.0 / iters
                gpu_m0_ms = (float(srv.stats["gpu_s"]) - g0) * 1000.0 / iters

                # Mode 1 (full value, pre-encoded batch via _call_val_batch)
                for _ in range(warmup):
                    proxy._call_val_batch(item["batch_m1"], MODE_FULL)
                g0 = float(srv.stats["gpu_s"])
                t0 = time.perf_counter()
                for _ in range(iters):
                    proxy._call_val_batch(item["batch_m1"], MODE_FULL)
                e2e_m1_ms = (time.perf_counter() - t0) * 1000.0 / iters
                gpu_m1_ms = (float(srv.stats["gpu_s"]) - g0) * 1000.0 / iters

                # Mode 2 (PQV: pack pre-encoded state + action tensors -> IPC + CUDA Graph replay)
                from balatro_ai.solver_v4.gpu_server_v4 import _pack_v4_pqv_slice

                assert proxy._views is not None
                req_m2 = _REQ_STRUCT.pack(MODE_PQV, B, -1, 0, 0.0)
                for _ in range(warmup):
                    _pack_v4_pqv_slice(item["batch_m1"], item["dc"], item["ai"], item["an"], item["has_sim"], 0, B, proxy._views)
                    proxy._conn.send_bytes(req_m2)
                    proxy._conn.recv_bytes()
                g0 = float(srv.stats["pqv_gpu_s"])
                t0 = time.perf_counter()
                for _ in range(iters):
                    _pack_v4_pqv_slice(item["batch_m1"], item["dc"], item["ai"], item["an"], item["has_sim"], 0, B, proxy._views)
                    proxy._conn.send_bytes(req_m2)
                    proxy._conn.recv_bytes()
                e2e_m2_ms = (time.perf_counter() - t0) * 1000.0 / iters
                gpu_m2_ms = (float(srv.stats["pqv_gpu_s"]) - g0) * 1000.0 / iters

                rows_report.append(
                    f"  B={B:>3d} | Mode0(fast): {e2e_m0_ms:6.3f} ms e2e ({gpu_m0_ms:6.3f} ms srv) "
                    f"| Mode1(full): {e2e_m1_ms:6.3f} ms e2e ({gpu_m1_ms:6.3f} ms srv) "
                    f"| Mode2(PQV): {e2e_m2_ms:6.3f} ms e2e ({gpu_m2_ms:6.3f} ms srv)"
                )
                assert e2e_m0_ms < 50.0 and e2e_m1_ms < 50.0 and e2e_m2_ms < 100.0

            print("\n[RTX 4090 FP16 4-ARCH BENCHMARK (v4_sw192 + v4_eq160 + v4_wide224 + v4_deep128)]")
            for line in rows_report:
                print(line)
            assert srv._runtime_err is None
