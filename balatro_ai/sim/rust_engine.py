"""Adapter for `azazo1/balatro` Rust headless rule engine (`balatro_engine`).

Verified against `external_refs/azazo1_balatro/impls/py/src/lib.rs`:
- `Game(seed, deck, stake, uda=None)` accepts `"b_yellow"` / `"YELLOW"` and `stake=1..8`.
- Methods: `apply(action_json)`, `copy()`, `summary()`, `phase()`, `phase_key()`,
  `ante()`, `chips()`, `dollars()`, `hands_left()`, `discards_left()`, `target()`,
  `hand()`, `jokers()`, `consumables()`, `won()`, `over()`, `preview_shop(ante, rolls)`,
  `preview_tags(ante)`.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any, Dict, List, Optional, Tuple


def is_rust_engine_available() -> bool:
    try:
        importlib.import_module("balatro_engine")
        return True
    except ImportError:
        return False


def _load_module() -> Any:
    try:
        return importlib.import_module("balatro_engine")
    except ImportError as exc:
        raise RuntimeError(
            "balatro_engine (azazo1/balatro Rust bindings) is not compiled in this environment. "
            "Run `python -m balatro_ai.tools.build_rust_engine` on a machine with Rust + maturin."
        ) from exc


class RustEngineSession:
    """Thin ergonomic wrapper around `balatro_engine.Game` with state digests and branching."""

    def __init__(
        self,
        seed: str,
        deck: str = "b_yellow",
        stake: int = 8,
        uda: Optional[str] = None,
        _game_obj: Any = None,
    ) -> None:
        if _game_obj is not None:
            self._g = _game_obj
        else:
            be = _load_module()
            self._g = be.Game(seed, deck, int(stake), uda)
        self.seed = seed
        self.deck = deck
        self.stake = int(stake)
        self.action_log: List[str] = []

    def copy(self) -> "RustEngineSession":
        cloned = RustEngineSession(
            self.seed,
            self.deck,
            self.stake,
            _game_obj=self._g.copy(),
        )
        cloned.action_log = list(self.action_log)
        return cloned

    def apply(self, method: str, params: Optional[Dict[str, Any]] = None) -> str:
        payload: Dict[str, Any] = {"method": method}
        if params is not None:
            payload["params"] = params
        raw_json = json.dumps(payload, separators=(",", ":"))
        out = self._g.apply(raw_json)
        self.action_log.append(raw_json)
        return str(out)

    def apply_raw(self, action_json: str) -> str:
        out = self._g.apply(action_json)
        self.action_log.append(action_json)
        return str(out)

    def phase_key(self) -> str:
        return str(self._g.phase_key())

    def ante(self) -> int:
        return int(self._g.ante())

    def chips(self) -> float:
        return float(self._g.chips())

    def dollars(self) -> float:
        return float(self._g.dollars())

    def hands_left(self) -> int:
        return int(self._g.hands_left())

    def discards_left(self) -> int:
        return int(self._g.discards_left())

    def target(self) -> float:
        return float(self._g.target())

    def hand(self) -> List[Tuple[int, str]]:
        return list(self._g.hand())

    def jokers(self) -> List[str]:
        return list(self._g.jokers())

    def consumables(self) -> List[str]:
        return list(self._g.consumables())

    def won(self) -> bool:
        return bool(self._g.won())

    def over(self) -> bool:
        return bool(self._g.over())

    def summary(self) -> str:
        return str(self._g.summary())

    def preview_shop(self, ante: int, rolls: int = 1) -> List[Tuple[List[str], List[str], List[str]]]:
        return list(self._g.preview_shop(int(ante), int(rolls)))

    def preview_tags(self, ante: int) -> List[str]:
        return list(self._g.preview_tags(int(ante)))

    def snapshot_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase_key(),
            "ante": self.ante(),
            "chips": round(self.chips(), 2),
            "dollars": round(self.dollars(), 2),
            "hands_left": self.hands_left(),
            "discards_left": self.discards_left(),
            "target": round(self.target(), 2),
            "hand": self.hand(),
            "jokers": self.jokers(),
            "consumables": self.consumables(),
            "won": self.won(),
            "over": self.over(),
        }

    def digest(self) -> str:
        blob = json.dumps(self.snapshot_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]


def compare_rust_and_python_seed(
    seed: str = "PARITY01",
    deck: str = "b_yellow",
    stake: int = 8,
) -> Dict[str, Any]:
    """Compare initial invariants & blind target between Rust engine and Python simulator."""
    if not is_rust_engine_available():
        return {"available": False, "ok": True, "reason": "balatro_engine not built"}

    from balatro_ai.sim.env import HeadlessBalatroClient

    rust_g = RustEngineSession(seed=seed, deck=deck, stake=stake)
    rust_g.apply("select")

    py_c = HeadlessBalatroClient(seed=seed)
    py_c.start_run(deck=deck, stake=stake, seed=seed)
    py_st = py_c.select_blind()

    checks = {
        "ante_match": rust_g.ante() == py_st.ante,
        "target_match": int(round(rust_g.target())) == int(py_st.blind.chips_needed),
        "dollars_match": int(round(rust_g.dollars())) == int(py_st.money),
        "hands_match": rust_g.hands_left() == py_st.hands_left,
        "discards_match": rust_g.discards_left() == py_st.discards_left,
    }
    return {
        "available": True,
        "ok": all(checks.values()),
        "checks": checks,
        "rust": rust_g.snapshot_dict(),
        "python": {
            "ante": py_st.ante,
            "target": py_st.blind.chips_needed,
            "dollars": py_st.money,
            "hands_left": py_st.hands_left,
            "discards_left": py_st.discards_left,
        },
    }
