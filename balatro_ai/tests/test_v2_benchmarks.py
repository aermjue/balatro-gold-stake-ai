"""Tests for V2 frozen seed benchmarks, McNemar paired A/B harness, and diagnostic telemetry."""
from __future__ import annotations

import pytest

from balatro_ai.sim.env import run_headless_game
from balatro_ai.solver_v2.benchmarks import (
    CAL_SEEDS_100,
    VAL_SEEDS_500,
    make_train_seeds,
    mcnemar_exact_p,
    summarize_run_diagnostics,
)


def test_seed_splits_are_disjoint_and_sized() -> None:
    assert len(VAL_SEEDS_500) == 500
    assert len(CAL_SEEDS_100) == 100
    assert len(set(VAL_SEEDS_500)) == 500
    assert len(set(CAL_SEEDS_100)) == 100
    train_s = make_train_seeds(iteration=1, count=500)
    assert len(train_s) == 500
    assert len(set(train_s)) == 500
    assert set(VAL_SEEDS_500).isdisjoint(CAL_SEEDS_100)
    assert set(VAL_SEEDS_500).isdisjoint(train_s)
    assert set(CAL_SEEDS_100).isdisjoint(train_s)


def test_mcnemar_exact_p_detects_paired_gain() -> None:
    wins_a = [True] * 60 + [False] * 40
    wins_b = [True] * 80 + [False] * 20
    b_only, a_only, p_val = mcnemar_exact_p(wins_a, wins_b)
    assert (b_only, a_only) == (20, 0)
    assert p_val < 1e-5


def test_summarize_run_diagnostics_fields() -> None:
    recs = [
        {
            "won": True,
            "ante": 9,
            "money": 24,
            "a2_cash": 26,
            "a3_cash": 30,
            "xmult_cnt": 2,
            "blue_seals": 1,
            "steel": 2,
            "glass": 1,
            "reroll_over_pack": False,
            "shop_ms": [40.0, 60.0],
        },
        {
            "won": False,
            "ante": 6,
            "money": 3,
            "a2_cash": 14,
            "a3_cash": 20,
            "xmult_cnt": 0,
            "blue_seals": 0,
            "steel": 0,
            "glass": 0,
            "reroll_over_pack": True,
            "shop_ms": [80.0, 120.0],
        },
    ]
    s = summarize_run_diagnostics(recs)
    assert s["total_games"] == 2
    assert s["wins"] == 1
    assert s["win_rate"] == 0.5
    assert s["death_by_ante"]["A6"] == 1
    assert s["avg_a2_cash"] == 20.0
    assert s["avg_a3_cash"] == 25.0
    assert s["avg_xmult_cnt"] == 1.0
    assert s["loss_zero_xmult_rate"] == 1.0
    assert s["avg_blue_seals"] == 0.5
    assert s["avg_steel"] == 1.0
    assert s["avg_glass"] == 0.5
    assert s["reroll_over_pack_rate"] == 0.5
    assert s["mean_shop_ms"] == 75.0
    assert s["p99_shop_ms"] >= 75.0


def test_run_headless_game_emits_diagnostic_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BALATRO_AI_FAST_SIM", "1")
    rec, _ = run_headless_game(deck="b_yellow", stake=3, seed="DIAG_TEST1")
    for key in (
        "a2_cash",
        "a3_cash",
        "xmult_cnt",
        "blue_seals",
        "steel",
        "glass",
        "reroll_over_pack",
        "shop_ms",
    ):
        assert key in rec, f"Missing diagnostic key {key!r}"
    assert isinstance(rec["xmult_cnt"], int)
    assert isinstance(rec["blue_seals"], int)
    assert isinstance(rec["steel"], int)
    assert isinstance(rec["glass"], int)
    assert isinstance(rec["reroll_over_pack"], bool)
    assert isinstance(rec["shop_ms"], list) and len(rec["shop_ms"]) > 0
    assert all(isinstance(x, float) for x in rec["shop_ms"])

    rec_v2, _ = run_headless_game(deck="b_yellow", stake=3, seed="DIAG_TEST1", solver="v2")
    assert 1 <= rec_v2["ante"] <= 9
    assert isinstance(rec_v2["shop_ms"], list) and len(rec_v2["shop_ms"]) > 0
    with pytest.raises(ValueError):
        run_headless_game(deck="b_yellow", stake=3, seed="DIAG_TEST1", solver="unknown")
