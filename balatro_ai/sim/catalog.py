"""Pure-Python accessors for extracted Balatro 1.0.1o catalog data (Linux/Colab portable)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

_CATALOG_PATH = Path(__file__).resolve().parent / "catalog_data.json"


def _load_catalog() -> Dict[str, Any]:
    if not _CATALOG_PATH.exists():
        return {
            "jokers": {},
            "vouchers": {},
            "tarots": {},
            "planets": {},
            "spectrals": {},
            "boosters": {},
            "blinds": {},
            "tags": {},
            "base_hands": {},
        }
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


_DATA = _load_catalog()

JOKERS: Dict[str, Dict[str, Any]] = _DATA["jokers"]
VOUCHERS: Dict[str, Dict[str, Any]] = _DATA["vouchers"]
TAROTS: Dict[str, Dict[str, Any]] = _DATA["tarots"]
PLANETS: Dict[str, Dict[str, Any]] = _DATA["planets"]
SPECTRALS: Dict[str, Dict[str, Any]] = _DATA["spectrals"]
BOOSTERS: Dict[str, Dict[str, Any]] = _DATA["boosters"]
BLINDS: Dict[str, Dict[str, Any]] = _DATA["blinds"]
TAGS: Dict[str, Dict[str, Any]] = _DATA["tags"]
BASE_HANDS: Dict[str, Dict[str, Any]] = _DATA["base_hands"]

JOKERS_BY_RARITY: Dict[int, List[str]] = {
    r: [k for k, v in JOKERS.items() if int(v.get("rarity", 1)) == r]
    for r in (1, 2, 3, 4)
}
PLANET_KEYS: List[str] = list(PLANETS.keys())
TAROT_KEYS: List[str] = list(TAROTS.keys())
SPECTRAL_KEYS: List[str] = list(SPECTRALS.keys())
VOUCHER_KEYS: List[str] = list(VOUCHERS.keys())
BOOSTER_KEYS: List[str] = list(BOOSTERS.keys())
BOOSTER_WEIGHTS: List[float] = [float(BOOSTERS[k].get("weight", 1.0)) for k in BOOSTER_KEYS]

# Special jokers excluded from random shop/Buffoon pools unless triggered explicitly (e.g. Cavendish, Legendaries)
LEGENDARY_JOKERS: List[str] = list(JOKERS_BY_RARITY.get(4, []))
SHOP_EXCLUDED_JOKERS = set(LEGENDARY_JOKERS) | {"j_cavendish"}
NORMAL_BOSSES: List[str] = [
    k for k, v in BLINDS.items()
    if k not in ("bl_small", "bl_big") and isinstance(v.get("boss"), dict) and not v["boss"].get("showdown")
]
SHOWDOWN_BOSSES: List[str] = [
    k for k, v in BLINDS.items()
    if isinstance(v.get("boss"), dict) and v["boss"].get("showdown")
]
