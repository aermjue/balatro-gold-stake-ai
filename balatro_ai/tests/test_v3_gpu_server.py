"""RTX 4090 GPU integration tests for V3 Policy-Value Inference Server (`balatro_ai/solver_v3/gpu_server_v3.py`)."""
from __future__ import annotations

import copy
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from balatro_ai.engine.cards import ConsumableCard, GameState
from balatro_ai.solver_v2.fast_sim import CombatStats, evaluate_combat
from balatro_ai.solver_v2.features import JOKER_VOCAB, JOKER_VOCAB_SIZE
from balatro_ai.solver_v2.value_model import load_value_model
from balatro_ai.solver_v3.gpu_server_v3 import (
    _PV_BUCKETS,
    _PV_OUT_BYTES,
    _PV_OUT_FLOATS,
    _PV_ROW_BYTES,
    _REQ_STRUCT,
    _ROW_BYTES,
    _VAL_BUCKETS,
    GPUWorkerProxyPolicyValueModel,
    RTX4090PolicyValueServer,
    parse_v3_model_spec,
    reduce_logits_gpu,
)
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
    _MASK_NEG,
    load_policy_value_model,
    save_policy_value_model,
)
from balatro_ai.tests.conftest import base_state, make_card, make_joker

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX 4090 CUDA GPU required")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CKPT_DIR = _REPO_ROOT / "balatro_ai" / "solver_v2" / "checkpoints"
_V2_FILM = _CKPT_DIR / "v2_gold_r10s2_film_0.pt"
_V2_SW160 = _CKPT_DIR / "v2_gold_r11_sw160_0.pt"
_V2_SW128 = _CKPT_DIR / "v2_gold_r11_sw128_0.pt"


def _diverse_states() -> List[GameState]:
    s0 = base_state(deck="b_yellow", ante=1, money=14, stake=8, state_name="SHOP")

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

    s3 = copy.deepcopy(s1)
    hid = make_joker("j_cavendish", index=1, edition="holo", eternal=True, sell_cost=4)
    hid.hidden = True
    s3.jokers = [hid]

    s4 = base_state(deck="b_red", ante=7, money=88, stake=8, state_name="SHOP")
    s4.vouchers = ["v_retcon", "v_money_tree", "v_overstock_norm"]
    s4.jokers = [
        make_joker("j_baron", index=1, edition="polychrome"),
        make_joker("j_mime", index=2, eternal=True),
        make_joker("j_dna", index=3),
    ]
    return [s0, s1, s2, s3, s4]


def _make_action_arrays(B: int, seed: int = 42, include_edges: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dc = rng.normal(0.0, 0.5, size=(B, DEC_CTX_DIM)).astype(np.float32)
    ai = np.zeros((B, A_MAX, ACT_INTS), dtype=np.int32)
    an = rng.normal(0.0, 0.5, size=(B, A_MAX, ACT_NUMS)).astype(np.float32)

    start_b = 0
    if include_edges and B >= 3:
        # Row 0: all-pad (flags = 0 everywhere -> tests zero-NaN guard!)
        an[0] = 0.0
        # Row 1: single legal+visible action at slot 7
        ai[1, 7] = np.array([1, JOKER_VOCAB["j_joker"], 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 3], dtype=np.int32)
        # Row 2: visible-only (flags = 2, zero legal)
        for j in range(3):
            ai[2, j] = np.array([2, JOKER_VOCAB["j_blueprint"], 3, 3, 1, 0, 5, 2, 4, 2, 1, 2, 0, 1, 4, 2], dtype=np.int32)
        start_b = 3

    for b in range(start_b, B):
        for j in range(5):
            ai[b, j] = np.array(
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
                    3,
                ],
                dtype=np.int32,
            )
        # Slot 5: visible-but-illegal shelf item (flags=2)
        ai[b, 5] = np.array([2, JOKER_VOCAB["j_blueprint"], 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2], dtype=np.int32)
    return dc, ai, an


def _save_nontrivial_v3(v2_path: Path, out_path: Path, seed: int, temp_pol: float = 1.25) -> Path:
    torch.manual_seed(seed)
    pv = BalatroPolicyValueNet.from_v2_checkpoint(v2_path, device="cpu")
    with torch.no_grad():
        pv.temp_pol.fill_(temp_pol)
        pv.v_shop_head[-1].weight.normal_(mean=0.0, std=0.05)
        pv.v_shop_head[-1].bias.fill_(0.08)
    save_policy_value_model(pv, out_path, meta={"seed": seed})
    return out_path


def _expected_entropy(pl: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    t_pl = torch.from_numpy(pl).float()
    t_leg = torch.from_numpy(legal_mask)
    has_l = t_leg.any(dim=-1, keepdim=True)
    safe_l = torch.cat([t_leg[:, :1] | (~has_l), t_leg[:, 1:]], dim=-1)
    log_p = F.log_softmax(torch.where(safe_l, t_pl, torch.full_like(t_pl, -1e9)), dim=-1)
    p = log_p.exp()
    ent = (-(torch.where(t_leg, p * log_p, torch.zeros_like(p))).sum(dim=-1)).clamp(min=0.0) + 0.0
    return ent.numpy()


def _spawned_worker_main(
    wid: int,
    shm_name: str,
    conn: Any,
    max_batch: int,
    max_pv_batch: int,
    states: List[GameState],
    combats: List[CombatStats],
    dc: np.ndarray,
    ai: np.ndarray,
    an: np.ndarray,
    out_q: Any,
) -> None:
    """Spawned CPU worker process verifying CUDA_VISIBLE_DEVICES='-1', all 3 modes, and BufferError-free close."""
    try:
        cuda_avail = torch.cuda.is_available()
        proxy = GPUWorkerProxyPolicyValueModel(shm_name, conn, max_batch=max_batch, max_pv_batch=max_pv_batch)
        try:
            vf0 = proxy.score_fast(states)
            vc1 = proxy.score_full(list(zip(states, combats)))
            pl4, qp4, vf4, vs4 = proxy.score_policy_and_value(states, dc, ai, an, combats=None)
            pl5, qp5, vf5, vs5, vc5 = proxy.score_policy_and_value(states, dc, ai, an, combats=combats)
            raw5 = proxy.score_policy_and_value_raw(states, dc, ai, an, combats=combats)

            # Empty batch checks
            e4 = proxy.score_policy_and_value([], np.zeros((0, DEC_CTX_DIM)), np.zeros((0, A_MAX, ACT_INTS)), np.zeros((0, A_MAX, ACT_NUMS)))
            e5 = proxy.score_policy_and_value([], np.zeros((0, DEC_CTX_DIM)), np.zeros((0, A_MAX, ACT_INTS)), np.zeros((0, A_MAX, ACT_NUMS)), combats=[])
            assert len(e4) == 4 and e4[0].shape == (0, A_MAX) and e4[2].shape == (0,)
            assert len(e5) == 5 and e5[4].shape == (0,)
        finally:
            proxy.close()  # Must NOT raise BufferError!

        out_q.put({
            "wid": wid,
            "ok": True,
            "cuda_avail": cuda_avail,
            "vf0": vf0,
            "vc1": vc1,
            "pl4": pl4,
            "qp4": qp4,
            "vf4": vf4,
            "vs4": vs4,
            "pl5": pl5,
            "qp5": qp5,
            "vf5": vf5,
            "vs5": vs5,
            "vc5": vc5,
            "raw5": raw5,
        })
    except BaseException as exc:
        out_q.put({"wid": wid, "ok": False, "err": f"{type(exc).__name__}: {exc}"})


def test_layout_constants_and_spec_parser() -> None:
    """Verify exact pinned SHM row byte alignment, buckets, and parse_v3_model_spec."""
    assert _ROW_BYTES == 2304
    assert _PV_ROW_BYTES == 7552 and _PV_ROW_BYTES % 128 == 0
    assert _PV_OUT_FLOATS == 68 and _PV_OUT_BYTES == 272
    assert _VAL_BUCKETS == (16, 32, 64, 128, 256, 512)
    assert _PV_BUCKETS == (1, 4, 8, 16, 32, 64, 128, 256)

    assert parse_v3_model_spec("a.pt") == (["a.pt"], 0.0, "prob")
    assert parse_v3_model_spec("a.pt, b.pt@P0.0") == (["a.pt", "b.pt"], 0.0, "prob")
    assert parse_v3_model_spec("a.pt,b.pt,c.pt@L0.0") == (["a.pt", "b.pt", "c.pt"], 0.0, "logit")
    assert parse_v3_model_spec("m0.pt,m1.pt@L-0.5") == (["m0.pt", "m1.pt"], -0.5, "logit")
    assert parse_v3_model_spec("m0.pt,m1.pt@P-0.25") == (["m0.pt", "m1.pt"], -0.25, "prob")


def test_spawned_cpu_workers_v2_autowrap_fp16() -> None:
    """Start server directly with v2_gold_r10s2_film_0.pt + 2 spawned CUDA_VISIBLE_DEVICES='-1' workers."""
    assert _V2_FILM.exists(), f"Missing {_V2_FILM}"
    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=8) for s in states]
    dc, ai, an = _make_action_arrays(len(states), seed=7, include_edges=True)
    legal_mask = (ai[..., 15] & 1) != 0

    v2_ref, _ = load_value_model(str(_V2_FILM), device="cuda:0")
    ref_fast = v2_ref.score_fast(states)
    ref_full = v2_ref.score_full(list(zip(states, combats)))

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs: List[Any] = []

    srv = RTX4090PolicyValueServer(
        ckpt_paths=[_V2_FILM],
        n_workers=2,
        max_batch=512,
        max_pv_batch=64,
        dtype="fp16",
        use_cuda_graphs=True,
    )
    srv.start()
    try:
        old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            for wid, (shm_name, c_wrk) in enumerate(srv.worker_endpoints):
                p = ctx.Process(
                    target=_spawned_worker_main,
                    args=(wid, shm_name, c_wrk, 512, 64, states, combats, dc, ai, an, out_q),
                )
                p.start()
                procs.append(p)
        finally:
            if old_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

        results = [out_q.get(timeout=30.0) for _ in procs]
        for p in procs:
            p.join(timeout=15.0)
            assert p.exitcode == 0, f"Spawned worker exited with code {p.exitcode}"

        for r in results:
            assert r["ok"], f"Worker {r['wid']} failed: {r.get('err')}"
            assert r["cuda_avail"] is False, "Worker unexpectedly saw CUDA despite CUDA_VISIBLE_DEVICES='-1'"
            for k in ("vf0", "vc1", "pl4", "qp4", "vf4", "vs4", "pl5", "qp5", "vf5", "vs5", "vc5", "raw5"):
                assert np.isfinite(r[k]).all(), f"Non-finite values in {k}"
            assert np.allclose(r["vf0"], ref_fast, atol=5e-3)
            assert np.allclose(r["vc1"], ref_full, atol=5e-3)
            assert np.allclose(r["vf4"], ref_fast, atol=5e-3)
            assert np.allclose(r["vf5"], ref_fast, atol=5e-3)
            assert np.allclose(r["vs4"], r["vf4"], atol=1e-5)  # zero-init v_shop_head on V2 auto-wrap
            assert np.allclose(r["vc5"], ref_full, atol=5e-3)
            assert np.all(r["pl5"][~legal_mask] == _MASK_NEG)
            assert ((r["qp5"] >= 0.0) & (r["qp5"] <= 1.0)).all()
            assert np.allclose(r["raw5"][:, 3], _expected_entropy(r["pl5"], legal_mask), atol=1e-5)
        assert srv._runtime_err is None
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        srv.stop()  # Must NOT raise BufferError!


@pytest.mark.parametrize("dtype,atol", [("fp32", 1e-5), ("fp16", 5e-3)])
def test_single_model_exact_parity_all_3_modes(tmp_path: Path, dtype: str, atol: float) -> None:
    """Verify mode 0/1/2 exact parity against eager BalatroPolicyValueNet (<=1e-5 FP32, <=5e-3 FP16)."""
    ckpt_v3 = _save_nontrivial_v3(_V2_FILM, tmp_path / f"v3_film_{dtype}.pt", seed=101, temp_pol=1.25)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    eager, _ = load_policy_value_model(ckpt_v3, device="cuda:0")

    states = _diverse_states()  # B=5 (tests non-bucket padded CUDA graph rows 5..8 and 5..16!)
    combats = [evaluate_combat(s, n_samples=8) for s in states]
    dc, ai, an = _make_action_arrays(len(states), seed=23, include_edges=True)
    legal_mask = (ai[..., 15] & 1) != 0

    ref_fast = eager.score_fast(states)
    ref_full = eager.score_full(list(zip(states, combats)))
    ref_pl4, ref_qp4, ref_vf4, ref_vs4 = eager.score_policy_and_value(states, dc, ai, an, combats=None)
    ref_pl5, ref_qp5, ref_vf5, ref_vs5, ref_vc5 = eager.score_policy_and_value(states, dc, ai, an, combats=combats)
    ref_ent = _expected_entropy(ref_pl5, legal_mask)

    with RTX4090PolicyValueServer(
        ckpt_paths=[ckpt_v3], n_workers=1, max_batch=512, max_pv_batch=64, dtype=dtype, use_cuda_graphs=True
    ) as srv:
        shm_name, c_wrk = srv.worker_endpoints[0]
        with GPUWorkerProxyPolicyValueModel(shm_name, c_wrk, max_batch=512, max_pv_batch=64) as proxy:
            got_fast = proxy.score_fast(states)
            got_full = proxy.score_full(list(zip(states, combats)))
            got_pl4, got_qp4, got_vf4, got_vs4 = proxy.score_policy_and_value(states, dc, ai, an, combats=None)
            got_pl5, got_qp5, got_vf5, got_vs5, got_vc5 = proxy.score_policy_and_value(states, dc, ai, an, combats=combats)
            raw5 = proxy.score_policy_and_value_raw(states, dc, ai, an, combats=combats)

        assert srv._runtime_err is None

    for arr in (got_fast, got_full, got_pl4, got_qp4, got_vf4, got_vs4, got_pl5, got_qp5, got_vf5, got_vs5, got_vc5, raw5):
        assert np.isfinite(arr).all()

    diffs = {
        "m0_fast": float(np.max(np.abs(got_fast - ref_fast))),
        "m1_full": float(np.max(np.abs(got_full - ref_full))),
        "m2_pl4": float(np.max(np.abs(got_pl4 - ref_pl4))),
        "m2_qp4": float(np.max(np.abs(got_qp4 - ref_qp4))),
        "m2_vf4": float(np.max(np.abs(got_vf4 - ref_vf4))),
        "m2_vs4": float(np.max(np.abs(got_vs4 - ref_vs4))),
        "m2_pl5": float(np.max(np.abs(got_pl5 - ref_pl5))),
        "m2_qp5": float(np.max(np.abs(got_qp5 - ref_qp5))),
        "m2_vf5": float(np.max(np.abs(got_vf5 - ref_vf5))),
        "m2_vs5": float(np.max(np.abs(got_vs5 - ref_vs5))),
        "m2_vc5": float(np.max(np.abs(got_vc5 - ref_vc5))),
        "m2_ent": float(np.max(np.abs(raw5[:, 3] - ref_ent))),
    }
    print(f"\n[PARITY {dtype.upper()}] max_abs_err = {diffs}")
    for name, err in diffs.items():
        assert err <= atol, f"{dtype} parity failed on {name}: max_err={err:.6e} > {atol}"
    # Verify non-zero v_shop residual actually moved v_shop away from v_fast!
    assert float(np.max(np.abs(got_vs5 - got_vf5))) > 1e-3
    assert np.all(got_pl5[~legal_mask] == _MASK_NEG)


def test_mixed_arch_ensemble_parity_film_sw160_sw128(tmp_path: Path) -> None:
    """Verify K=4 mixed+homogeneous ensemble (film_0, sw160, film_1, sw128): K_group=2, _inv_perm, LCB, Thompson, chunking."""
    ckpts = [
        _save_nontrivial_v3(_V2_FILM, tmp_path / "m0_film.pt", seed=201, temp_pol=1.10),
        _save_nontrivial_v3(_V2_SW160, tmp_path / "m1_sw160.pt", seed=202, temp_pol=1.30),
        _save_nontrivial_v3(_V2_FILM, tmp_path / "m2_film.pt", seed=204, temp_pol=0.95),
        _save_nontrivial_v3(_V2_SW128, tmp_path / "m3_sw128.pt", seed=203, temp_pol=0.90),
    ]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    eagers = [load_policy_value_model(p, device="cuda:0")[0] for p in ckpts]
    states = _diverse_states()
    combats = [evaluate_combat(s, n_samples=8) for s in states]
    dc, ai, an = _make_action_arrays(len(states), seed=51, include_edges=True)
    legal_mask = (ai[..., 15] & 1) != 0

    from balatro_ai.solver_v2.features import encode_owned_states_batch
    raw_b = encode_owned_states_batch(states, combats)
    dev = torch.device("cuda:0")
    batch_g = {k: v.to(dev) for k, v in raw_b.items()}
    dc_g = torch.from_numpy(dc).to(dev)
    ai_g = torch.from_numpy(ai).long().to(dev)
    an_g = torch.from_numpy(an).to(dev)

    vf_zs, vc_zs, vs_zs, pls, qps = [], [], [], [], []
    with torch.inference_mode():
        for m in eagers:
            o = m.forward_policy_value(batch_g, dc_g, ai_g, an_g, sim_feats=batch_g["sim_feats"])
            tf = m.value_net.temp_fast.clamp(min=1e-3)
            tfull = m.value_net.temp_full.clamp(min=1e-3)
            vf_zs.append(o["v_fast_logit"] / tf)
            vc_zs.append(o["v_cond_logit"] / tfull)
            vs_zs.append(o["v_shop_logit"] / tf)
            pls.append(o["policy_logits"])
            qps.append(o["q_prior"])
        vf_z_kb = torch.stack(vf_zs, dim=0)
        vc_z_kb = torch.stack(vc_zs, dim=0)
        vs_z_kb = torch.stack(vs_zs, dim=0)
        pl_kba = torch.stack(pls, dim=0)
        qp_kba = torch.stack(qps, dim=0)

        leg_g = torch.from_numpy(legal_mask).to(dev)
        safe_l = torch.cat([leg_g[:, :1] | (~leg_g.any(dim=-1, keepdim=True)), leg_g[:, 1:]], dim=-1)
        ens_pl_ref = torch.where(
            leg_g,
            F.log_softmax(torch.where(safe_l.unsqueeze(0), pl_kba, torch.full_like(pl_kba, -1e9)), dim=-1).mean(dim=0),
            torch.full_like(pl_kba[0], _MASK_NEG),
        ).cpu().numpy()
        ens_qp_ref = qp_kba.mean(dim=0).cpu().numpy()

    with RTX4090PolicyValueServer(
        ckpt_paths=ckpts, n_workers=1, max_batch=512, max_pv_batch=4, dtype="fp32", use_cuda_graphs=True
    ) as srv:
        # Confirm K_group=2 homogeneous film group + non-identity permutation exercised!
        assert len(srv._runner.groups) == 3 and not srv._runner._identity_order
        shm_name, c_wrk = srv.worker_endpoints[0]
        with GPUWorkerProxyPolicyValueModel(shm_name, c_wrk, max_batch=512, max_pv_batch=4) as proxy:
            for midx, lcb_mode, beta in ((-1, "prob", 0.0), (-1, "prob", -0.5), (-1, "logit", -0.5), (1, "prob", 0.0), (2, "prob", 0.0)):
                proxy.model_idx = midx
                proxy.lcb_mode = lcb_mode
                proxy.ucb_beta = beta

                got_fast = proxy.score_fast(states)
                got_fast_b = proxy.score_fast_batch(raw_b)
                got_full = proxy.score_full(list(zip(states, combats)))
                # B=5 > max_pv_batch=4 -> also verifies multi-chunk Mode 2 slicing!
                got_pl, got_qp, got_vf, got_vs, got_vc = proxy.score_policy_and_value(states, dc, ai, an, combats=combats)

                ref_vf = reduce_logits_gpu(vf_z_kb, model_idx=midx, ucb_beta=beta, lcb_mode=lcb_mode).cpu().numpy()
                ref_vc = reduce_logits_gpu(vc_z_kb, model_idx=midx, ucb_beta=beta, lcb_mode=lcb_mode).cpu().numpy()
                ref_vs = reduce_logits_gpu(vs_z_kb, model_idx=midx, ucb_beta=beta, lcb_mode=lcb_mode).cpu().numpy()
                ref_pl = pl_kba[midx].cpu().numpy() if midx >= 0 else ens_pl_ref
                ref_qp = qp_kba[midx].cpu().numpy() if midx >= 0 else ens_qp_ref

                assert np.allclose(got_fast, ref_vf, atol=1e-5)
                assert np.allclose(got_fast_b, ref_vf, atol=1e-5)
                assert np.allclose(got_full, ref_vc, atol=1e-5)
                assert np.allclose(got_vf, ref_vf, atol=1e-5)
                assert np.allclose(got_vc, ref_vc, atol=1e-5)
                assert np.allclose(got_vs, ref_vs, atol=1e-5)
                assert np.allclose(got_pl, ref_pl, atol=1e-5)
                assert np.allclose(got_qp, ref_qp, atol=1e-5)
        assert srv._runtime_err is None


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_rtx4090_throughput_and_crash_guard() -> None:
    """Benchmark RTX 4090 Mode-2 throughput (B=1, 32, 128) and verify crash-guard prevents deadlock."""
    base_states = _diverse_states()
    states_128 = [base_states[i % len(base_states)] for i in range(128)]
    dc_128, ai_128, an_128 = _make_action_arrays(128, seed=77, include_edges=False)

    with RTX4090PolicyValueServer(
        ckpt_paths=[_V2_FILM],
        n_workers=1,
        max_batch=512,
        max_pv_batch=128,
        microbatch_ms=0.0,
        dtype="fp16",
        use_cuda_graphs=True,
    ) as srv:
        shm_name, c_wrk = srv.worker_endpoints[0]
        with GPUWorkerProxyPolicyValueModel(shm_name, c_wrk, max_batch=512, max_pv_batch=128) as proxy:
            # Warmup + measure pure GPU+IPC batch latency (pre-packed states via server stats & e2e wall time)
            timings: Dict[int, Tuple[float, float]] = {}
            for B in (1, 32, 128):
                s_b = states_128[:B]
                dc_b, ai_b, an_b = dc_128[:B], ai_128[:B], an_128[:B]
                # Pre-pack once to measure pure server+IPC roundtrip (excluding Python feature encode)
                out = proxy.score_policy_and_value(s_b, dc_b, ai_b, an_b)
                assert all(np.isfinite(x).all() for x in out)

                iters = 50
                g0_s = srv.stats["pv_gpu_s"]
                g0_b = srv.stats["pv_batches"]
                t0 = time.perf_counter()
                for _ in range(iters):
                    c_wrk.send_bytes(_REQ_STRUCT.pack(2, B, -1, 0, 0.0))
                    c_wrk.recv_bytes()
                wall_ms = (time.perf_counter() - t0) * 1e3 / iters
                gpu_ms = (srv.stats["pv_gpu_s"] - g0_s) * 1e3 / max(1, srv.stats["pv_batches"] - g0_b)
                timings[B] = (gpu_ms, wall_ms)

            print(
                "\n[RTX4090 FP16 MODE-2 THROUGHPUT] "
                + ", ".join(
                    f"B={B}: gpu={g:.3f}ms ipc={w:.3f}ms ({B / (w * 1e-3):,.0f} st/s)"
                    for B, (g, w) in timings.items()
                )
            )
            for B, (g, w) in timings.items():
                assert g < 10.0 and w < 15.0, f"Unexpectedly slow Mode-2 latency at B={B}: gpu={g:.3f}ms ipc={w:.3f}ms"

            # Crash guard: send invalid mode=99 -> server records _runtime_err & closes pipe -> client gets EOFError/OSError (no hang!)
            c_wrk.send_bytes(_REQ_STRUCT.pack(99, 1, -1, 0, 0.0))
            with pytest.raises((EOFError, OSError)):
                c_wrk.recv_bytes()
            srv._thread.join(timeout=2.0)
            assert isinstance(srv._runtime_err, ValueError)
