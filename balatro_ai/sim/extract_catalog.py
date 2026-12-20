"""Extract authentic Balatro 1.0.1o tables from Balatro.exe game.lua into catalog_data.json."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_EXE = Path(r"f:\SteamLibrary\steamapps\common\Balatro\Balatro.exe")
OUT_PATH = Path(__file__).resolve().parent / "catalog_data.json"


def _extract_brace_block(text: str, marker: str) -> str:
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"Marker not found: {marker}")
    brace_start = text.find("{", start)
    depth = 0
    in_str: Optional[str] = None
    i = brace_start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "-" and text[i : i + 2] == "--":
                nl = text.find("\n", i)
                i = nl if nl != -1 else n
                continue
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[brace_start : i + 1]
        i += 1
    raise ValueError(f"Unclosed block for {marker}")


class _LuaParser:
    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.i = 0

    def _skip_ws(self) -> None:
        while self.i < self.n:
            ch = self.src[self.i]
            if ch in " \t\r\n":
                self.i += 1
            elif ch == "-" and self.src[self.i : self.i + 2] == "--":
                nl = self.src.find("\n", self.i)
                self.i = nl + 1 if nl != -1 else self.n
            else:
                break

    def _peek(self) -> str:
        self._skip_ws()
        return self.src[self.i] if self.i < self.n else ""

    def _parse_string(self) -> str:
        q = self.src[self.i]
        self.i += 1
        out: List[str] = []
        while self.i < self.n:
            ch = self.src[self.i]
            if ch == "\\":
                self.i += 1
                if self.i < self.n:
                    esc = self.src[self.i]
                    out.append({"n": "\n", "t": "\t", "r": "\r"}.get(esc, esc))
                    self.i += 1
            elif ch == q:
                self.i += 1
                break
            else:
                out.append(ch)
                self.i += 1
        return "".join(out)

    def _parse_ident_or_call(self) -> Any:
        start = self.i
        while self.i < self.n and (self.src[self.i].isalnum() or self.src[self.i] in "._"):
            self.i += 1
        tok = self.src[start : self.i]
        self._skip_ws()
        if self.i < self.n and self.src[self.i] == "(":
            # skip function call args e.g. HEX('...'), localize('...')
            depth = 0
            in_str: Optional[str] = None
            arg_start = self.i
            while self.i < self.n:
                ch = self.src[self.i]
                if in_str:
                    if ch == "\\":
                        self.i += 2
                        continue
                    if ch == in_str:
                        in_str = None
                else:
                    if ch in ('"', "'"):
                        in_str = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            self.i += 1
                            break
                self.i += 1
            return f"{tok}{self.src[arg_start:self.i]}"
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok == "nil":
            return None
        return tok

    def _parse_number(self) -> Any:
        start = self.i
        if self.src[self.i] == "-":
            self.i += 1
        has_dot = False
        while self.i < self.n and (self.src[self.i].isdigit() or self.src[self.i] == "."):
            if self.src[self.i] == ".":
                has_dot = True
            self.i += 1
        s = self.src[start : self.i]
        return float(s) if has_dot else int(s)

    def _parse_atom(self) -> Any:
        ch = self._peek()
        if ch == "{":
            return self.parse_table()
        if ch in ('"', "'"):
            return self._parse_string()
        if ch == "-" or ch.isdigit():
            return self._parse_number()
        if ch.isalpha() or ch == "_":
            return self._parse_ident_or_call()
        raise ValueError(f"Unexpected char {ch!r} at pos {self.i}: {self.src[self.i:self.i+40]!r}")

    def parse_value(self) -> Any:
        val = self._parse_atom()
        self._skip_ws()
        while self.i < self.n and self.src[self.i] in "+-*/":
            # Avoid '--' comment
            if self.src[self.i : self.i + 2] == "--":
                break
            op = self.src[self.i]
            self.i += 1
            rhs = self._parse_atom()
            if isinstance(val, (int, float)) and isinstance(rhs, (int, float)):
                if op == "+":
                    val = val + rhs
                elif op == "-":
                    val = val - rhs
                elif op == "*":
                    val = val * rhs
                elif op == "/" and rhs != 0:
                    val = val / rhs
            else:
                val = f"{val}{op}{rhs}"
            self._skip_ws()
        return val

    def parse_table(self) -> Any:
        self._skip_ws()
        assert self.src[self.i] == "{"
        self.i += 1
        dict_out: Dict[str, Any] = {}
        list_out: List[Any] = []
        is_dict = False
        while True:
            ch = self._peek()
            if not ch:
                break
            if ch == "}":
                self.i += 1
                break
            if ch in (",", ";"):
                self.i += 1
                continue
            if ch == "[":
                is_dict = True
                self.i += 1
                key = self.parse_value()
                self._skip_ws()
                if self.src[self.i] == "]":
                    self.i += 1
                self._skip_ws()
                if self.src[self.i] == "=":
                    self.i += 1
                val = self.parse_value()
                dict_out[str(key)] = val
            else:
                # Lookahead for key = val
                save = self.i
                parsed_as_kv = False
                if ch.isalpha() or ch == "_":
                    start = self.i
                    while self.i < self.n and (self.src[self.i].isalnum() or self.src[self.i] == "_"):
                        self.i += 1
                    key_name = self.src[start : self.i]
                    self._skip_ws()
                    if self.i < self.n and self.src[self.i] == "=" and self.src[self.i : self.i + 2] != "==":
                        is_dict = True
                        self.i += 1
                        val = self.parse_value()
                        dict_out[key_name] = val
                        parsed_as_kv = True
                    else:
                        self.i = save
                if not parsed_as_kv:
                    val = self.parse_value()
                    list_out.append(val)
        if is_dict:
            for idx, v in enumerate(list_out, start=1):
                dict_out[str(idx)] = v
            return dict_out
        return list_out


def extract_catalog(exe_path: Path = DEFAULT_EXE, out_path: Path = OUT_PATH) -> Dict[str, Any]:
    with zipfile.ZipFile(exe_path) as zf:
        game_lua = zf.read("game.lua").decode("utf-8", errors="replace")

    p_centers = _LuaParser(_extract_brace_block(game_lua, "self.P_CENTERS = {")).parse_table()
    p_blinds = _LuaParser(_extract_brace_block(game_lua, "self.P_BLINDS = {")).parse_table()
    p_tags = _LuaParser(_extract_brace_block(game_lua, "self.P_TAGS = {")).parse_table()
    hands_tbl = _LuaParser(_extract_brace_block(game_lua, "hands = {")).parse_table()

    jokers: Dict[str, Any] = {}
    vouchers: Dict[str, Any] = {}
    tarots: Dict[str, Any] = {}
    planets: Dict[str, Any] = {}
    spectrals: Dict[str, Any] = {}
    boosters: Dict[str, Any] = {}

    for key, entry in p_centers.items():
        if not isinstance(entry, dict):
            continue
        cset = entry.get("set")
        if cset == "Joker":
            jokers[key] = {
                "key": key,
                "name": entry.get("name", key),
                "order": int(entry.get("order") or 0),
                "rarity": int(entry.get("rarity") or 1),
                "cost": int(entry.get("cost") or 4),
                "blueprint_compat": bool(entry.get("blueprint_compat", True)),
                "eternal_compat": bool(entry.get("eternal_compat", True)),
                "perishable_compat": bool(entry.get("perishable_compat", True)),
                "effect": entry.get("effect") or "",
                "config": entry.get("config") or {},
            }
        elif cset == "Voucher":
            req = entry.get("requires")
            if isinstance(req, list):
                requires = [str(r) for r in req]
            elif isinstance(req, dict):
                requires = [str(v) for v in req.values()]
            elif isinstance(req, str):
                requires = [req]
            else:
                requires = []
            vouchers[key] = {
                "key": key,
                "name": entry.get("name", key),
                "order": int(entry.get("order") or 0),
                "cost": int(entry.get("cost") or 10),
                "requires": requires,
                "config": entry.get("config") or {},
            }
        elif cset == "Tarot":
            tarots[key] = {
                "key": key,
                "name": entry.get("name", key),
                "set": "Tarot",
                "order": int(entry.get("order") or 0),
                "cost": int(entry.get("cost") or 3),
                "config": entry.get("config") or {},
            }
        elif cset == "Planet":
            planets[key] = {
                "key": key,
                "name": entry.get("name", key),
                "set": "Planet",
                "order": int(entry.get("order") or 0),
                "cost": int(entry.get("cost") or 3),
                "config": entry.get("config") or {},
            }
        elif cset == "Spectral":
            spectrals[key] = {
                "key": key,
                "name": entry.get("name", key),
                "set": "Spectral",
                "order": int(entry.get("order") or 0),
                "cost": int(entry.get("cost") or 4),
                "config": entry.get("config") or {},
            }
        elif cset == "Booster":
            cfg = entry.get("config") if isinstance(entry.get("config"), dict) else {}
            boosters[key] = {
                "key": key,
                "name": entry.get("name", key),
                "order": int(entry.get("order") or 0),
                "cost": int(entry.get("cost") or 4),
                "weight": float(entry.get("weight") or 1.0),
                "kind": entry.get("kind") or "",
                "extra": int(cfg.get("extra") or 3),
                "choose": int(cfg.get("choose") or 1),
            }

    blinds: Dict[str, Any] = {}
    for key, entry in p_blinds.items():
        if not isinstance(entry, dict):
            continue
        blinds[key] = {
            "key": key,
            "name": entry.get("name", key),
            "order": int(entry.get("order") or 0),
            "dollars": int(entry.get("dollars") or 5),
            "mult": float(entry.get("mult") or 2.0),
            "boss": entry.get("boss") or {},
            "debuff": entry.get("debuff") or {},
        }

    tags: Dict[str, Any] = {}
    for key, entry in p_tags.items():
        if not isinstance(entry, dict):
            continue
        tags[key] = {
            "key": key,
            "name": entry.get("name", key),
            "order": int(entry.get("order") or 0),
            "min_ante": entry.get("min_ante"),
            "config": entry.get("config") or {},
        }

    base_hands: Dict[str, Any] = {}
    for name, entry in hands_tbl.items():
        if not isinstance(entry, dict):
            continue
        base_hands[name] = {
            "name": name,
            "visible": bool(entry.get("visible", True)),
            "order": int(entry.get("order") or 0),
            "chips": int(entry.get("chips") or 0),
            "mult": int(entry.get("mult") or 0),
            "l_chips": int(entry.get("l_chips") or 0),
            "l_mult": int(entry.get("l_mult") or 0),
        }

    data = {
        "jokers": jokers,
        "vouchers": vouchers,
        "tarots": tarots,
        "planets": planets,
        "spectrals": spectrals,
        "boosters": boosters,
        "blinds": blinds,
        "tags": tags,
        "base_hands": base_hands,
    }
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


if __name__ == "__main__":
    cat = extract_catalog()
    print(
        "Extracted catalog:",
        {k: len(v) for k, v in cat.items()},
        "->",
        OUT_PATH,
    )
