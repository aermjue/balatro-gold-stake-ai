"""TCP JSON-line RPC client for BalatroAIBridge."""
from __future__ import annotations

import json
import socket
import time
from typing import Any, Dict, List, Optional

from balatro_ai.engine.cards import GameState


class BridgeError(RuntimeError):
    pass


class BalatroClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 12346, timeout: float = 10.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._buf = b""
        self._default_wait_timeout: float = 20.0
        self._default_poll_interval: float = 0.004

    def connect(self, retries: int = 15, retry_delay: float = 0.5) -> None:
        self.close()
        last_err: Optional[Exception] = None
        for _ in range(retries):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect((self.host, self.port))
                self._sock = s
                self._buf = b""
                return
            except OSError as exc:
                last_err = exc
                time.sleep(retry_delay)
        raise BridgeError(f"Failed to connect to BalatroAIBridge at {self.host}:{self.port}: {last_err}")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            self._buf = b""

    def __enter__(self) -> "BalatroClient":
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._sock.sendall(line)
            while b"\n" not in self._buf:
                chunk = self._sock.recv(65536)
                if not chunk:
                    raise BridgeError("BalatroAIBridge closed connection")
                self._buf += chunk
        except OSError as exc:
            self.close()
            raise BridgeError(f"Socket error: {exc}") from exc

        raw_line, self._buf = self._buf.split(b"\n", 1)
        try:
            resp = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.close()
            raise BridgeError(f"Malformed JSON response from BalatroAIBridge: {exc}") from exc
        if not resp.get("ok", False):
            raise BridgeError(resp.get("error", "Unknown bridge error"))
        return resp

    def ping(self) -> Dict[str, Any]:
        return self.call({"action": "ping"})

    def get_state(self) -> GameState:
        resp = self.call({"action": "get_state"})
        return GameState.from_dict(resp["data"])

    def wait_ready(
        self,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
        require_states: Optional[set[str]] = None,
        ignore_terminal: bool = False,
    ) -> GameState:
        eff_timeout = self._default_wait_timeout if timeout is None else timeout
        eff_poll = self._default_poll_interval if poll_interval is None else poll_interval
        deadline = time.time() + eff_timeout
        last_state_name: Optional[str] = None
        last_ready: Optional[bool] = None
        use_ping = (
            (("get_state" not in self.__dict__) and (type(self).get_state is BalatroClient.get_state))
            or ("ping" in self.__dict__)
            or (type(self).ping is not BalatroClient.ping)
        )
        while time.time() < deadline:
            if use_ping:
                try:
                    resp = self.ping()
                except BridgeError as exc:
                    if "unknown action" in str(exc).lower():
                        use_ping = False
                        continue
                    raise
                if not isinstance(resp, dict) or "ready" not in resp:
                    use_ping = False
                else:
                    p_ready = bool(resp.get("ready", False))
                    p_state = resp.get("state_name")
                    last_state_name = str(p_state) if p_state is not None else None
                    last_ready = p_ready
                    if not ignore_terminal and p_state == "GAME_OVER":
                        st = self.get_state()
                        last_state_name = st.state_name
                        last_ready = st.ready
                        return st
                    if p_ready and (require_states is None or p_state is None or p_state in require_states):
                        st = self.get_state()
                        last_state_name = st.state_name
                        last_ready = st.ready
                        if not ignore_terminal:
                            if st.game_over or st.state_name == "GAME_OVER":
                                return st
                            if st.won:
                                return st
                        if st.ready:
                            if require_states is None or st.state_name in require_states:
                                return st
                    time.sleep(eff_poll)
                    continue

            st = self.get_state()
            last_state_name = st.state_name
            last_ready = st.ready
            if not ignore_terminal:
                if st.game_over or st.state_name == "GAME_OVER":
                    return st
                if st.won:
                    return st
            if st.ready:
                if require_states is None or st.state_name in require_states:
                    return st
            time.sleep(eff_poll)
        raise BridgeError(
            f"Timed out waiting for Balatro ready state (last={last_state_name}, "
            f"ready={last_ready})"
        )

    def set_speed(self, mode: str = "turbo", speed: Optional[float] = None) -> None:
        if mode.endswith("x"):
            speed = float(mode[:-1])
            mode = "normal"
        payload: Dict[str, Any] = {"action": "set_speed", "mode": mode}
        if speed is not None:
            payload["speed"] = speed
        self.call(payload)
        if mode == "turbo":
            self._default_wait_timeout = 20.0
            self._default_poll_interval = 0.004
        elif speed is not None and speed >= 16.0:
            self._default_wait_timeout = 35.0
            self._default_poll_interval = 0.006
        elif speed is not None and speed >= 8.0:
            self._default_wait_timeout = 45.0
            self._default_poll_interval = 0.012
        else:
            self._default_wait_timeout = 90.0
            self._default_poll_interval = 0.03

    def switch_profile(self, profile: int = 3, name: str = "AI_BOT", unlock_all: bool = True) -> None:
        self.call({"action": "switch_profile", "profile": profile, "name": name, "unlock_all": unlock_all})

    def start_run(self, deck: str = "b_checkered", stake: int = 8, seed: Optional[str] = None) -> GameState:
        for _ in range(25):
            self.wait_ready(timeout=max(15.0, self._default_wait_timeout))
            try:
                payload: Dict[str, Any] = {"action": "start_run", "deck": deck, "stake": stake}
                if seed:
                    payload["seed"] = seed
                self.call(payload)
                return self.wait_ready(require_states={"BLIND_SELECT"}, ignore_terminal=True)
            except BridgeError as exc:
                if "screenwipe active" in str(exc):
                    time.sleep(0.15)
                    continue
                raise
        raise BridgeError("Timed out waiting for screenwipe to finish")

    def dismiss_win(self) -> None:
        self.call({"action": "dismiss_win"})
        self.wait_ready(timeout=max(15.0, self._default_wait_timeout), require_states={"MENU"}, ignore_terminal=True)

    def select_blind(self) -> GameState:
        self.call({"action": "select_blind"})
        return self.wait_ready(require_states={"SELECTING_HAND"})

    def skip_blind(self) -> GameState:
        self.call({"action": "skip_blind"})
        return self.wait_ready(
            require_states={
                "BLIND_SELECT",
                "BUFFOON_PACK",
                "TAROT_PACK",
                "PLANET_PACK",
                "SPECTRAL_PACK",
                "STANDARD_PACK",
                "SMODS_BOOSTER_OPENED",
            }
        )

    def reroll_boss(self) -> GameState:
        self.call({"action": "reroll_boss"})
        return self.wait_ready(require_states={"BLIND_SELECT"})

    def reorder_jokers(self, order: List[int]) -> None:
        self.call({"action": "reorder_jokers", "order": order})

    def play(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        payload: Dict[str, Any] = {"action": "play", "cards": cards}
        if joker_order is not None:
            payload["joker_order"] = joker_order
        self.call(payload)
        return self.wait_ready(require_states={"SELECTING_HAND", "ROUND_EVAL", "GAME_OVER"})

    def discard(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        payload: Dict[str, Any] = {"action": "discard", "cards": cards}
        if joker_order is not None:
            payload["joker_order"] = joker_order
        self.call(payload)
        return self.wait_ready(require_states={"SELECTING_HAND"})

    def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
        payload: Dict[str, Any] = {"action": "use_consumable", "index": index}
        if targets:
            payload["targets"] = targets
        self.call(payload)
        return self.wait_ready()

    def sell_joker(self, index: int) -> GameState:
        self.call({"action": "sell_joker", "index": index})
        return self.wait_ready()

    def sell_consumable(self, index: int) -> GameState:
        self.call({"action": "sell_consumable", "index": index})
        return self.wait_ready()

    def cash_out(self) -> GameState:
        self.call({"action": "cash_out"})
        return self.wait_ready(require_states={"SHOP"})

    def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
        self.call({"action": "buy_card", "area": area, "index": index, "buy_and_use": buy_and_use})
        if area == "boosters":
            return self.wait_ready(
                require_states={
                    "TAROT_PACK", "PLANET_PACK", "SPECTRAL_PACK",
                    "STANDARD_PACK", "BUFFOON_PACK", "SMODS_BOOSTER_OPENED",
                }
            )
        return self.wait_ready()

    def reroll_shop(self) -> GameState:
        self.call({"action": "reroll_shop"})
        return self.wait_ready(require_states={"SHOP"})

    def next_round(self) -> GameState:
        self.call({"action": "next_round"})
        return self.wait_ready(require_states={"BLIND_SELECT"})

    def pack_select(self, index: int, targets: Optional[List[int]] = None) -> GameState:
        payload: Dict[str, Any] = {"action": "pack_select", "index": index}
        if targets:
            payload["targets"] = targets
        self.call(payload)
        return self.wait_ready()

    def pack_skip(self) -> GameState:
        self.call({"action": "pack_skip"})
        return self.wait_ready()
