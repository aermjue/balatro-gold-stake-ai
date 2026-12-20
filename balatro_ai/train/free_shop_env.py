"""Free-action-space Shop RL Environment wrapping `HeadlessBalatroClient`.

Tactical hand play/discard (`solve_hand`), in-round consumables (`decide_in_round_consumable`),
and pack picking (`solve_pack`) are handled by the verified tactical solvers so the RL policy
focuses cleanly on the ~20-25 macro shop/economy/build decisions per Gold Stake run WITHOUT any
heuristic `if` bans masking its action space.
"""
from __future__ import annotations

import contextlib
import copy
import os
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

from balatro_ai.client import BalatroClient, BridgeError
from balatro_ai.engine.cards import GameState
from balatro_ai.sim.env import (
    HeadlessBalatroClient,
    _handle_verdant_leaf,
    _maybe_reorder_utility,
    _should_sell_luchador,
)
from balatro_ai.solver.consumable_solver import (
    PLANET_HAND_MAP,
    decide_in_round_consumable,
    decide_shop_consumable,
    infer_primary_hand_and_suit,
    should_use_hex,
    solve_pack,
)
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver.shop_solver import solve_blind_select
from balatro_ai.train.shop_transformer import (
    ACT_BUY_BASE,
    ACT_BUY_USE_BASE,
    ACT_NEXT_ROUND,
    ACT_SELL_BASE,
    MAX_OWNED_JOKERS,
    NUM_SHOP_ACTIONS,
    ShopStateTokenizer,
)


def _auto_use_shop_consumables(client: Any, st: GameState) -> GameState:
    """Resolve optimal held consumables inside SHOP via unified U(s) lookahead."""
    for _ in range(10):
        if st.state_name != "SHOP" or st.won or st.game_over:
            break
        cdec = decide_shop_consumable(st)
        if cdec is None:
            break
        st = client.sell_consumable(cdec.index) if cdec.action == "sell" else client.use_consumable(cdec.index)
    return st


class FreeShopEnv:
    """Gym-like episodic environment where every decision point is a `SHOP` state."""

    def __init__(
        self,
        deck: str = "b_yellow",
        stake: int = 8,
        fast_sim: bool = True,
        rl_fast: bool = False,
        max_shop_actions: int = 24,
        live_port: Optional[int] = None,
        live_client: Optional[BalatroClient] = None,
        live_speed: str = "20x",
    ) -> None:
        self.deck = deck
        self.stake = int(stake)
        self.fast_sim = bool(fast_sim)
        self.rl_fast = bool(rl_fast)
        self.max_shop_actions = int(max_shop_actions)
        self.live_port = int(live_port) if live_port is not None else None
        self.live_client = live_client
        self.live_speed = str(live_speed or "20x")
        self.client: Optional[Any] = None
        self.state: Optional[GameState] = None
        self.last_good: Optional[GameState] = None
        self.shop_actions_taken = 0
        self.peak_money = 0
        self.max_progress = 0
        self._known_jokers_cache: list = []

    def _refresh_known_jokers(self, st: GameState) -> None:
        if st.jokers and not any(j.hidden for j in st.jokers):
            self._known_jokers_cache = [copy.copy(j) for j in st.jokers]
        elif st.jokers and any(j.hidden for j in st.jokers) and self._known_jokers_cache:
            st.known_jokers = self._known_jokers_cache

    @contextlib.contextmanager
    def _sim_env_scope(self) -> Iterator[None]:
        keys = ("BALATRO_AI_FAST_SIM", "BALATRO_AI_RL_FAST")
        prev = {k: os.environ.get(k) for k in keys}
        os.environ["BALATRO_AI_FAST_SIM"] = "1" if self.fast_sim else "0"
        os.environ["BALATRO_AI_RL_FAST"] = "1" if self.rl_fast else "0"
        try:
            yield
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def _advance_until_shop_or_done(self) -> Tuple[float, bool]:
        with self._sim_env_scope():
            return self._advance_until_shop_or_done_inner()

    def _advance_until_shop_or_done_inner(self) -> Tuple[float, bool]:
        assert self.client is not None and self.state is not None
        st = self.state
        reward = 0.0
        guard = 0

        while guard < 1200:
            guard += 1
            self.peak_money = max(self.peak_money, int(st.money))
            self._refresh_known_jokers(st)

            if st.game_over or st.state_name == "GAME_OVER":
                self.state = st
                return reward, True
            if st.won:
                self.state = st
                reward += 1.5
                return reward, True

            self.last_good = st
            if st.state_name == "BLIND_SELECT":
                self.shop_actions_taken = 0
                bdec = solve_blind_select(st)
                if bdec.action == "reroll_boss":
                    st = self.client.reroll_boss()
                elif bdec.action == "skip_blind":
                    st = self.client.skip_blind()
                else:
                    _maybe_reorder_utility(
                        self.client,
                        st,
                        ["j_burglar", "j_cartomancer", "j_riff_raff", "j_certificate", "j_marble"],
                    )
                    st = self.client.select_blind()
            elif st.state_name == "SELECTING_HAND":
                if _should_sell_luchador(st):
                    luch = next((j for j in st.jokers if j.key == "j_luchador" and not j.eternal and j.can_sell), None)
                    if luch is not None:
                        st = self.client.sell_joker(luch.index)
                        continue
                vl = _handle_verdant_leaf(self.client, st)
                if vl is not None:
                    st = vl
                    continue
                cons = decide_in_round_consumable(st)
                if cons is not None and cons.action == "use":
                    st = self.client.use_consumable(cons.index, cons.targets or None)
                    continue
                if st.discards_used == 0 and st.discards_left > 0 and st.has_joker("j_burnt"):
                    _maybe_reorder_utility(self.client, st, ["j_burnt"])
                    st = self.client.get_state()
                hdec = solve_hand(st)
                if hdec.action == "discard":
                    st = self.client.discard(hdec.card_indices, hdec.joker_order)
                else:
                    st = self.client.play(hdec.card_indices, hdec.joker_order)
            elif st.state_name == "ROUND_EVAL":
                is_boss = bool(st.blind.boss)
                raw_ante = int(st.ante)
                # Real Balatro.exe increments `ante` inside `end_round` BEFORE entering `ROUND_EVAL` on Boss clear!
                cur_ante = max(1, raw_ante - 1) if (is_boss and not isinstance(self.client, HeadlessBalatroClient)) else raw_ante
                slot_rank = 3 if is_boss else (2 if st.blind_on_deck == "Big" else 1)
                cur_progress = (cur_ante - 1) * 3 + slot_rank
                st = self.client.cash_out()
                if cur_progress > self.max_progress:
                    self.max_progress = cur_progress
                    a_scale = float(cur_ante) ** 1.5
                    reward += (0.006 * a_scale) if is_boss else (0.003 * a_scale)
            elif "PACK" in st.state_name or st.pack_cards:
                pdec = solve_pack(st)
                if pdec.action == "sell_joker":
                    st = self.client.sell_joker(pdec.index)
                elif pdec.action == "pack_select":
                    st = self.client.pack_select(pdec.index, pdec.targets)
                else:
                    st = self.client.pack_skip()
            elif st.state_name == "SHOP":
                st = _auto_use_shop_consumables(self.client, st)
                self.state = st
                if st.game_over or st.state_name == "GAME_OVER":
                    return reward, True
                if st.won:
                    return reward + 1.5, True
                return reward, False
            else:
                if not isinstance(self.client, HeadlessBalatroClient) and hasattr(self.client, "wait_ready"):
                    st = self.client.wait_ready(timeout=20.0)
                else:
                    break

        self.state = st
        return reward, True

    def _make_info(self, done: bool) -> Dict[str, Any]:
        st = self.last_good or self.state
        assert st is not None
        return {
            "won": bool(self.state.won) if self.state is not None else False,
            "done": bool(done),
            "deck": self.deck,
            "stake": self.stake,
            "ante": int(self.state.ante if (self.state and self.state.won) else st.ante),
            "round": int(self.state.round if (self.state and self.state.won) else st.round),
            "money": int(self.state.money if (self.state and self.state.won) else st.money),
            "peak_money": int(self.peak_money),
        }

    def _prepare_live_client(self) -> BalatroClient:
        if self.live_client is None:
            assert self.live_port is not None
            self.live_client = BalatroClient(port=self.live_port, timeout=45.0)
        cli = self.live_client
        if cli._sock is None:
            cli.connect(retries=20, retry_delay=0.5)
        cur = cli.get_state()
        if cur.won and not cur.game_over and cur.state_name != "GAME_OVER":
            cli.dismiss_win()
        cli.wait_ready(timeout=25.0, ignore_terminal=True)
        if not getattr(cli, "_worker_profile_ready", False):
            cli.switch_profile(profile=3, name="AI_BOT", unlock_all=True)
            setattr(cli, "_worker_profile_ready", True)
        cli.set_speed(self.live_speed)
        return cli

    def reset(self, seed: Optional[str] = None) -> Tuple[Optional[Dict[str, np.ndarray]], bool, Dict[str, Any]]:
        is_live = (self.live_client is not None) or (self.live_port is not None)
        if is_live:
            for attempt in range(2):
                try:
                    cli = self._prepare_live_client()
                    self.client = cli
                    st = cli.start_run(deck=self.deck, stake=self.stake, seed=seed)
                    break
                except BridgeError:
                    if self.live_client is not None:
                        self.live_client.close()
                    if attempt == 1:
                        raise
        else:
            self.client = HeadlessBalatroClient(seed=seed)
            st = self.client.start_run(deck=self.deck, stake=self.stake, seed=seed)
        self.state = st
        self.last_good = st
        self.shop_actions_taken = 0
        self.peak_money = int(st.money)
        self.max_progress = 0
        self._known_jokers_cache = []
        try:
            _, done = self._advance_until_shop_or_done()
        except BridgeError:
            if self.live_client is not None:
                self.live_client.close()
            return None, True, self._make_info(True)
        if done or self.state is None or self.state.state_name != "SHOP":
            if is_live and self.state is not None and self.state.won and self.live_client is not None:
                try:
                    self.live_client.dismiss_win()
                except BridgeError:
                    self.live_client.close()
            return None, True, self._make_info(True)
        obs = ShopStateTokenizer.encode(
            self.state,
            shop_actions_taken=self.shop_actions_taken,
            max_shop_actions=self.max_shop_actions,
        )
        return obs, False, self._make_info(False)

    def step(
        self, action_idx: int, swap_sell_slot: int = -1
    ) -> Tuple[Optional[Dict[str, np.ndarray]], float, bool, Dict[str, Any]]:
        assert self.client is not None and self.state is not None
        st = self.state
        mask = ShopStateTokenizer.legal_mask(st, self.shop_actions_taken, self.max_shop_actions)
        if not (0 <= int(action_idx) < len(mask)) or not bool(mask[int(action_idx)]):
            action_idx = ACT_NEXT_ROUND

        a_int = int(action_idx)
        is_swap = False
        if ACT_BUY_BASE <= a_int < ACT_BUY_USE_BASE:
            sw_mask = ShopStateTokenizer.swap_sell_mask(st, a_int - ACT_BUY_BASE)
            if sw_mask.any():
                is_swap = True
                s_slot = int(swap_sell_slot)
                if not (0 <= s_slot < MAX_OWNED_JOKERS and bool(sw_mask[s_slot])):
                    s_slot = int(np.flatnonzero(sw_mask)[0])
                target_it = st.shop_jokers[a_int - ACT_BUY_BASE]
                target_sid = int(target_it.sort_id)
                target_key = str(target_it.key)
                self.shop_actions_taken += 1
                self.state = self.client.sell_joker(st.jokers[s_slot].index)
                refreshed = next(
                    (it for it in self.state.shop_jokers if it.set == "Joker" and target_sid and it.sort_id == target_sid),
                    None,
                )
                if refreshed is None and target_key:
                    refreshed = next((it for it in self.state.shop_jokers if it.set == "Joker" and it.key == target_key), None)
                if (
                    refreshed is not None
                    and (len(self.state.jokers) < self.state.joker_slots or refreshed.edition == "negative")
                    and (refreshed.cost <= 0 or (self.state.money - self.state.bankrupt_at) >= refreshed.cost)
                ):
                    self.state = self.client.buy_card("jokers", refreshed.index, buy_and_use=False)
                rew, done = self._advance_until_shop_or_done()
                if done or self.state is None or self.state.state_name != "SHOP":
                    info = self._make_info(True)
                    info["is_next_round"] = False
                    info["is_swap"] = True
                    return None, float(rew), True, info
                obs = ShopStateTokenizer.encode(
                    self.state,
                    shop_actions_taken=self.shop_actions_taken,
                    max_shop_actions=self.max_shop_actions,
                )
                info = self._make_info(False)
                info["is_next_round"] = False
                info["is_swap"] = True
                return obs, float(rew), False, info

        dec = ShopStateTokenizer.action_to_decision(st, a_int)
        step_pen = 0.0
        if dec.action == "sell_joker" and ACT_SELL_BASE <= a_int < NUM_SHOP_ACTIONS:
            slot_sold = a_int - ACT_SELL_BASE
            if 0 <= slot_sold < len(st.jokers):
                sj = st.jokers[slot_sold]
                avail_now = int(st.money) - int(st.bankrupt_at)
                credit_lost = 20 if (sj.key == "j_credit_card" and not sj.debuff) else 0
                avail_after = avail_now + int(sj.sell_cost) - credit_lost
                unlocks_purchase = any(
                    avail_now < int(it.cost) <= avail_after
                    for it in (*st.shop_jokers, *st.shop_vouchers, *st.shop_boosters)
                )
                if (
                    not sj.debuff
                    and not sj.hidden
                    and not sj.rental
                    and int(sj.sell_cost) < 6
                    and sj.key not in ("j_diet_cola", "j_luchador", "j_invisible", "j_egg")
                    and not st.has_joker("j_campfire")
                    and len(st.jokers) < st.joker_slots
                    and int(st.money) >= 6
                    and not unlocks_purchase
                ):
                    step_pen = -0.03
        self.shop_actions_taken += 1

        try:
            if dec.action == "buy_joker":
                self.state = self.client.buy_card(dec.area, dec.index, buy_and_use=False)
            elif dec.action == "buy_and_use":
                self.state = self.client.buy_card(dec.area, dec.index, buy_and_use=True)
            elif dec.action == "buy_voucher":
                self.state = self.client.buy_card(dec.area, dec.index)
            elif dec.action == "buy_booster":
                self.state = self.client.buy_card(dec.area, dec.index)
            elif dec.action == "sell_joker":
                self.state = self.client.sell_joker(dec.index)
            elif dec.action == "reroll":
                self.state = self.client.reroll_shop()
            else:
                _maybe_reorder_utility(self.client, st, ["j_perkeo"])
                self.state = self.client.next_round()

            rew, done = self._advance_until_shop_or_done()
        except BridgeError:
            if self.live_client is not None:
                self.live_client.close()
            info_err = self._make_info(True)
            info_err["is_next_round"] = bool(dec.action == "next_round")
            info_err["is_swap"] = is_swap
            return None, float(step_pen), True, info_err

        tot_rew = float(rew + step_pen)
        is_nr = bool(dec.action == "next_round")

        if done or self.state is None or self.state.state_name != "SHOP":
            if self.live_client is not None and self.state is not None and self.state.won:
                try:
                    self.live_client.dismiss_win()
                except BridgeError:
                    self.live_client.close()
            info = self._make_info(True)
            info["is_next_round"] = is_nr
            info["is_swap"] = is_swap
            return None, tot_rew, True, info

        obs = ShopStateTokenizer.encode(
            self.state,
            shop_actions_taken=self.shop_actions_taken,
            max_shop_actions=self.max_shop_actions,
        )
        info = self._make_info(False)
        info["is_next_round"] = is_nr
        info["is_swap"] = is_swap
        return obs, tot_rew, False, info
