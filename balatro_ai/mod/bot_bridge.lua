local socket = require("socket")
local json = require("json")

local M = {}

local HOST = "127.0.0.1"
local PORT = tonumber(os.getenv("BALATRO_AI_PORT")) or 12346
local WORKER_ID = tonumber(os.getenv("BALATRO_AI_WORKER_ID"))
local NOSAVE_MODE = (os.getenv("BALATRO_AI_NOSAVE") == "1") or (WORKER_ID ~= nil)
local WIN_X = tonumber(os.getenv("BALATRO_AI_WIN_X"))
local WIN_Y = tonumber(os.getenv("BALATRO_AI_WIN_Y"))
local WIN_W = tonumber(os.getenv("BALATRO_AI_WIN_W"))
local WIN_H = tonumber(os.getenv("BALATRO_AI_WIN_H"))

local server = nil
local client = nil
local rx_buf = ""
local tx_buf = ""
local settle_frames = 0
local turbo_mode = false
local fast_subticks = 0
local orig_event_init = nil
local worker_hooks_applied = false

local STATE_NAMES = {}

local function build_state_names()
    if G and G.STATES then
        for k, v in pairs(G.STATES) do
            STATE_NAMES[v] = k
        end
    end
end

local function is_queue_idle()
    if not G or not G.E_MANAGER or not G.E_MANAGER.queues then
        return false
    end
    local q = G.E_MANAGER.queues.base
    if q then
        for _, ev in ipairs(q) do
            if ev.blocking and not ev.complete then
                return false
            end
        end
    end
    if G.CONTROLLER and G.CONTROLLER.locks then
        for _, v in pairs(G.CONTROLLER.locks) do
            if v then
                return false
            end
        end
    end
    return true
end

local function is_ready()
    if not G or not G.STAGE then
        return false
    end
    if G.screenwipe then
        return false
    end
    if G.STAGE == G.STAGES.RUN then
        if G.STATE == G.STATES.GAME_OVER then
            return true
        end
        if G.GAME and G.GAME.won and G.GAME.win_notified and G.STATE ~= G.STATES.GAME_OVER and G.OVERLAY_MENU then
            return true
        end
        if not G.STATE_COMPLETE then
            return false
        end
        if not is_queue_idle() then
            return false
        end
        if G.GAME and G.GAME.STOP_USE and G.GAME.STOP_USE > 0 then
            return false
        end
        if G.CONTROLLER and G.CONTROLLER.locked then
            return false
        end
        local is_smods_pack = (G.STATES.SMODS_BOOSTER_OPENED and G.STATE == G.STATES.SMODS_BOOSTER_OPENED)
        if G.STATE == G.STATES.TAROT_PACK or G.STATE == G.STATES.SPECTRAL_PACK or is_smods_pack then
            if not (G.pack_cards and G.pack_cards.cards and #G.pack_cards.cards > 0) then
                return false
            end
            local needs_hand = (G.STATE == G.STATES.TAROT_PACK or G.STATE == G.STATES.SPECTRAL_PACK)
            if not needs_hand and is_smods_pack then
                for _, pc in ipairs(G.pack_cards.cards) do
                    local pset = (pc.ability and pc.ability.set) or (pc.config and pc.config.center and pc.config.center.set) or ""
                    if pset == "Tarot" or pset == "Spectral" then
                        needs_hand = true
                        break
                    end
                end
            end
            if needs_hand and not (G.hand and G.hand.cards and (#G.hand.cards > 0 or settle_frames >= 25)) then
                return false
            end
        elseif G.STATE == G.STATES.PLANET_PACK or G.STATE == G.STATES.STANDARD_PACK or G.STATE == G.STATES.BUFFOON_PACK then
            if not (G.pack_cards and G.pack_cards.cards and #G.pack_cards.cards > 0) then
                return false
            end
        end
        return settle_frames >= ((turbo_mode or fast_subticks > 0) and 1 or 2)
    end
    return G.STATE == G.STATES.MENU and G.MAIN_MENU_UI ~= nil and is_queue_idle()
end

local function get_edition_key(card)
    if not card or not card.edition then return nil end
    if card.edition.foil then return "foil" end
    if card.edition.holo then return "holo" end
    if card.edition.polychrome then return "polychrome" end
    if card.edition.negative then return "negative" end
    return nil
end

local function get_enhancement_key(card)
    if not card or not card.config or not card.config.center then return "none" end
    local k = card.config.center_key or card.config.center.key
    if not k or k == "c_base" then return "none" end
    return k
end

local function serialize_playing_card(card, idx, allow_hidden_check)
    local played_this_ante = (card.ability and card.ability.played_this_ante == true) or false
    if allow_hidden_check and card.facing == "back" then
        return {
            index = idx,
            sort_id = card.sort_id,
            hidden = true,
            highlighted = card.highlighted == true,
            forced_selection = (card.ability and card.ability.forced_selection == true) or false,
            debuff = card.debuff == true,
            played_this_ante = played_this_ante,
        }
    end
    local rank = card.base and card.base.value or nil
    local rank_id = card.base and card.base.id or 0
    local suit = card.base and card.base.suit or nil
    local enh = get_enhancement_key(card)
    if card.ability and card.ability.effect == "Stone Card" then
        enh = "m_stone"
    end
    return {
        index = idx,
        sort_id = card.sort_id,
        hidden = false,
        rank = rank,
        rank_id = rank_id,
        suit = suit,
        base_chips = card.base and card.base.nominal or 0,
        bonus_chips = card.ability and card.ability.perma_bonus or 0,
        enhancement = enh,
        edition = get_edition_key(card),
        seal = card.seal or nil,
        debuff = card.debuff == true,
        highlighted = card.highlighted == true,
        forced_selection = (card.ability and card.ability.forced_selection == true) or false,
        played_this_ante = played_this_ante,
    }
end

local function extract_ability(ability)
    if not ability then return {} end
    local out = {}
    for k, v in pairs(ability) do
        local tv = type(v)
        if tv == "number" or tv == "string" or tv == "boolean" then
            out[k] = v
        elseif k == "extra" and tv == "table" then
            local sub = {}
            for sk, sv in pairs(v) do
                local tsv = type(sv)
                if tsv == "number" or tsv == "string" or tsv == "boolean" then
                    sub[sk] = sv
                end
            end
            out.extra = sub
        end
    end
    return out
end

local function serialize_joker(card, idx, allow_hidden_check)
    local can_sell = false
    if card.can_sell_card then
        local ok, res = pcall(card.can_sell_card, card)
        can_sell = ok and (res == true) or false
    end
    if allow_hidden_check and card.facing == "back" then
        return {
            index = idx,
            sort_id = card.sort_id,
            hidden = true,
            can_sell = can_sell,
            edition = get_edition_key(card),
            eternal = (card.ability and card.ability.eternal == true) or false,
            perishable = (card.ability and card.ability.perishable == true) or false,
            perish_tally = card.ability and card.ability.perish_tally or nil,
            rental = (card.ability and card.ability.rental == true) or false,
            debuff = card.debuff == true,
            sell_cost = card.sell_cost or 0,
        }
    end
    local center = card.config and card.config.center or {}
    return {
        index = idx,
        sort_id = card.sort_id,
        hidden = false,
        key = card.config and card.config.center_key or center.key,
        name = center.name or (card.ability and card.ability.name) or "",
        rarity = center.rarity or 1,
        cost = card.cost or 0,
        sell_cost = card.sell_cost or 0,
        can_sell = can_sell,
        edition = get_edition_key(card),
        eternal = (card.ability and card.ability.eternal == true) or false,
        perishable = (card.ability and card.ability.perishable == true) or false,
        perish_tally = card.ability and card.ability.perish_tally or nil,
        rental = (card.ability and card.ability.rental == true) or false,
        debuff = card.debuff == true,
        ability = extract_ability(card.ability),
    }
end

local function can_use_ankh(skip_stop_use)
    if not G or not G.jokers or not G.jokers.cards or #G.jokers.cards == 0 then
        return false
    end
    if G.play and #G.play.cards > 0 then
        return false
    end
    if not skip_stop_use and G.GAME and G.GAME.STOP_USE and G.GAME.STOP_USE > 0 then
        return false
    end
    local joker_slots = (G.jokers.config and G.jokers.config.card_limit) or 5
    if joker_slots <= 1 or #G.jokers.cards >= joker_slots then
        return false
    end
    local eternal_count = 0
    for _, jc in ipairs(G.jokers.cards) do
        if jc.ability and jc.ability.eternal then
            eternal_count = eternal_count + 1
        end
    end
    return eternal_count < joker_slots
end

local function serialize_consumable(card, idx)
    local center = card.config and card.config.center or {}
    local ckey = card.config and card.config.center_key or center.key
    local cons = card.ability and card.ability.consumeable or {}
    local max_h = cons.max_highlighted or 0
    local min_h = cons.min_highlighted or (max_h > 0 and 1 or 0)
    if ckey == "c_aura" and max_h == 0 then
        min_h = 1
        max_h = 1
    end
    local can_use = false
    if ckey == "c_aura" then
        local has_editionless = false
        if G.hand and G.hand.cards then
            for _, hc in ipairs(G.hand.cards) do
                if not hc.edition then
                    has_editionless = true
                    break
                end
            end
        end
        can_use = has_editionless and not (G.play and #G.play.cards > 0)
    elseif ckey == "c_ankh" then
        can_use = can_use_ankh(false)
    elseif min_h > 0 then
        can_use = (G.hand and G.hand.cards and #G.hand.cards >= min_h) and not (G.play and #G.play.cards > 0)
    elseif card.can_use_consumeable then
        local ok, res = pcall(card.can_use_consumeable, card)
        can_use = ok and (res == true) or false
    end
    return {
        index = idx,
        sort_id = card.sort_id,
        key = ckey,
        set = card.ability and card.ability.set or center.set or "",
        name = center.name or (card.ability and card.ability.name) or "",
        cost = card.cost or 0,
        sell_cost = card.sell_cost or 0,
        edition = get_edition_key(card),
        min_highlighted = min_h,
        max_highlighted = max_h,
        can_use = can_use,
    }
end

local function serialize_shop_card(card, idx)
    local center = card.config and card.config.center or {}
    local ckey = card.config and card.config.center_key or center.key
    local set = (card.ability and card.ability.set) or center.set or ""
    local can_buy_and_use = false
    if ckey == "c_ankh" then
        can_buy_and_use = can_use_ankh(false)
    elseif card.ability and card.ability.consumeable and card.can_use_consumeable then
        local ok, res = pcall(card.can_use_consumeable, card)
        can_buy_and_use = ok and (res == true) or false
    end
    local out = {
        index = idx,
        sort_id = card.sort_id,
        key = ckey,
        set = set,
        name = center.name or (card.ability and card.ability.name) or "",
        cost = card.cost or 0,
        edition = get_edition_key(card),
        can_buy_and_use = can_buy_and_use,
    }
    if set == "Joker" then
        out.rarity = center.rarity or 1
        out.eternal = (card.ability and card.ability.eternal == true) or false
        out.perishable = (card.ability and card.ability.perishable == true) or false
        out.perish_tally = card.ability and card.ability.perish_tally or nil
        out.rental = (card.ability and card.ability.rental == true) or false
        out.ability = extract_ability(card.ability)
    elseif set == "Default" or set == "Enhanced" then
        out.card = serialize_playing_card(card, idx, false)
    elseif set == "Booster" then
        out.choose = center.config and center.config.choose or 1
        out.extra = card.ability and card.ability.extra or 0
    end
    return out
end

local function serialize_pack_card(card, idx)
    local center = card.config and card.config.center or {}
    local set = (card.ability and card.ability.set) or center.set or ""
    if set == "Default" or set == "Enhanced" then
        local c = serialize_playing_card(card, idx, false)
        c.set = set
        c.can_select = true
        return c
    elseif set == "Joker" then
        local j = serialize_joker(card, idx, false)
        j.set = set
        j.can_select = (j.edition == "negative") or (#G.jokers.cards < G.jokers.config.card_limit)
        return j
    else
        local cons = serialize_consumable(card, idx)
        if set == "Planet" then
            cons.can_select = true
        elseif cons.key == "c_aura" then
            cons.can_select = cons.can_use
        elseif cons.key == "c_ankh" then
            cons.can_select = can_use_ankh(true)
        elseif cons.min_highlighted > 0 then
            cons.can_select = (G.hand and G.hand.cards and #G.hand.cards >= cons.min_highlighted) or false
        elseif card.can_use_consumeable then
            local ok, res = pcall(card.can_use_consumeable, card, true, true)
            cons.can_select = ok and (res == true) or false
        else
            cons.can_select = cons.can_use
        end
        cons.can_use = cons.can_select
        return cons
    end
end

-- Canonical sort of deck cards: NEVER expose draw-pile order!
local function serialize_deck_multiset(cards)
    local items = {}
    if not cards then return items end
    for i, card in ipairs(cards) do
        local c = serialize_playing_card(card, 0, false)
        c.index = nil
        c.sort_id = nil
        c.highlighted = nil
        c.forced_selection = nil
        c._sort_key = string.format(
            "%s|%02d|%s|%s|%s|%d|%d",
            tostring(c.suit or "None"),
            tonumber(c.rank_id or 0),
            tostring(c.enhancement or "none"),
            tostring(c.edition or "none"),
            tostring(c.seal or "none"),
            tonumber(c.bonus_chips or 0),
            c.played_this_ante and 1 or 0
        )
        items[#items + 1] = c
    end
    table.sort(items, function(a, b) return a._sort_key < b._sort_key end)
    for _, item in ipairs(items) do
        item._sort_key = nil
    end
    return items
end

local function serialize_state()
    build_state_names()
    local profile_idx = G and G.SETTINGS and G.SETTINGS.profile or 1
    local prof = G and G.PROFILES and G.PROFILES[profile_idx] or nil
    local streak = 0
    local best_streak = 0
    if prof and prof.high_scores then
        if prof.high_scores.current_streak then
            streak = prof.high_scores.current_streak.amt or 0
        end
        if prof.high_scores.win_streak then
            best_streak = prof.high_scores.win_streak.amt or 0
        end
    end

    local res = {
        state = G and G.STATE or -1,
        state_name = (G and G.STATE and STATE_NAMES[G.STATE]) or "UNKNOWN",
        stage = G and G.STAGE or -1,
        ready = is_ready(),
        profile = profile_idx,
        profile_name = prof and prof.name or "",
        profile_streak = streak,
        profile_best_streak = best_streak,
        gamespeed = G and G.SETTINGS and G.SETTINGS.GAMESPEED or 1,
        turbo = turbo_mode,
        game_over = (G and G.STATE == G.STATES.GAME_OVER) or false,
        won = (G and G.GAME and G.GAME.won == true and G.GAME.win_notified == true and G.STATE ~= G.STATES.GAME_OVER and G.OVERLAY_MENU ~= nil) or false,
    }

    if not G or G.STAGE ~= G.STAGES.RUN or not G.GAME then
        return res
    end

    local g = G.GAME
    res.seeded = g.seeded == true
    res.deck = (type(g.selected_back_key) == "table" and g.selected_back_key.key) or (g.selected_back and g.selected_back.effect and g.selected_back.effect.center and g.selected_back.effect.center.key) or tostring(g.selected_back_key or "")
    res.stake = g.stake or 1
    res.ante = g.round_resets and g.round_resets.ante or 1
    res.round = g.round or 0
    res.money = g.dollars or 0
    res.bankrupt_at = g.bankrupt_at or 0
    res.interest_cap = g.interest_cap or 25
    res.interest_amount = g.interest_amount or 1
    res.skips = g.skips or 0
    res.probabilities_normal = (g.probabilities and g.probabilities.normal) or 1
    res.tarots_used = (g.consumeable_usage_total and g.consumeable_usage_total.tarot) or 0
    res.ecto_minus = g.ecto_minus or 1
    res.starting_deck_size = g.starting_deck_size or 52
    res.chips = g.chips or 0
    res.round_eval_dollars = (g.current_round and g.current_round.dollars) or 0
    res.hands_left = (g.current_round and g.current_round.hands_left) or 0
    res.discards_left = (g.current_round and g.current_round.discards_left) or 0
    res.base_hands = (g.round_resets and g.round_resets.hands) or nil
    res.base_discards = (g.round_resets and g.round_resets.discards) or nil
    res.hands_played = (g.current_round and g.current_round.hands_played) or 0
    res.total_hands_played = g.hands_played or 0
    res.last_tarot_planet = g.last_tarot_planet or nil
    res.discards_used = (g.current_round and g.current_round.discards_used) or 0
    res.jokers_purchased = (g.current_round and g.current_round.jokers_purchased) or 0
    res.unused_discards = g.unused_discards or 0
    res.gros_michel_extinct = (g.pool_flags and g.pool_flags.gros_michel_extinct == true) or false
    res.hand_size = (G.hand and G.hand.config and G.hand.config.card_limit) or (g.starting_params and g.starting_params.hand_size) or 8
    res.joker_slots = (G.jokers and G.jokers.config and G.jokers.config.card_limit) or 5
    res.consumable_slots = (G.consumeables and G.consumeables.config and G.consumeables.config.card_limit) or 2
    res.blind_on_deck = g.blind_on_deck or "Small"
    res.boss_rerolled = g.round_resets and g.round_resets.boss_rerolled == true or false

    if g.blind then
        local bcenter = g.blind.config and g.blind.config.blind or {}
        res.blind = {
            key = bcenter.key or "",
            name = g.blind.name or "",
            chips_needed = g.blind.chips or 0,
            mult = g.blind.mult or 1,
            disabled = g.blind.disabled == true,
            triggered = g.blind.triggered == true,
            hands_sub = g.blind.hands_sub or 0,
            discards_sub = g.blind.discards_sub or 0,
            debuff = bcenter.debuff or {},
            boss = (bcenter.boss ~= nil),
            only_hand = g.blind.only_hand or nil,
        }
    end

    res.blind_choices = {}
    if g.round_resets and g.round_resets.blind_choices then
        local bs = g.round_resets.blind_states or {}
        local ante_scale = (g.starting_params and g.starting_params.ante_scaling) or 1
        local is_shop_or_pack = (
            G.STATE == G.STATES.SHOP
            or G.STATE == G.STATES.TAROT_PACK
            or G.STATE == G.STATES.PLANET_PACK
            or G.STATE == G.STATES.SPECTRAL_PACK
            or G.STATE == G.STATES.STANDARD_PACK
            or G.STATE == G.STATES.BUFFOON_PACK
            or G.STATE == G.STATES.SMODS_BOOSTER_OPENED
        )
        if is_shop_or_pack and (bs.Boss == "Defeated" or bs.Boss == "Skipped") then
            -- Post-Boss shop (including packs opened from it): ante already incremented to A+1!
            local next_base = get_blind_amount(res.ante) * ante_scale
            res.blind_on_deck = "Small"
            res.boss_rerolled = false
            res.blind_choices = {
                Small = {
                    key = "bl_small",
                    name = "Small Blind",
                    state = "Upcoming",
                    tag_key = nil,
                    chips_needed = next_base,
                },
                Big = {
                    key = "bl_big",
                    name = "Big Blind",
                    state = "Upcoming",
                    tag_key = nil,
                    chips_needed = math.floor(next_base * 1.5 + 0.5),
                },
                Boss = {
                    key = "",
                    name = "",
                    state = "Upcoming",
                    tag_key = nil,
                    chips_needed = next_base * 2,
                },
            }
        else
            local blind_ante = g.round_resets.blind_ante or g.round_resets.ante or 1
            local base_amt = get_blind_amount(blind_ante) * ante_scale
            local oc = g.orbital_choices and g.orbital_choices[blind_ante] or nil
            for _, slot in ipairs({"Small", "Big", "Boss"}) do
                local bkey = g.round_resets.blind_choices[slot]
                local bdef = bkey and G.P_BLINDS and G.P_BLINDS[bkey] or nil
                local tkey = (slot ~= "Boss" and g.round_resets.blind_tags and g.round_resets.blind_tags[slot]) or nil
                res.blind_choices[slot] = {
                    key = bkey,
                    name = bdef and bdef.name or "",
                    state = bs[slot] or "",
                    tag_key = tkey,
                    orbital_hand = (tkey == "tag_orbital" and oc and oc[slot]) or nil,
                    chips_needed = bdef and (base_amt * (bdef.mult or 1)) or 0,
                }
            end
            if is_shop_or_pack then
                if bs.Small == "Select" or bs.Small == "Current" then
                    res.blind_on_deck = "Small"
                elseif bs.Big == "Select" or bs.Big == "Current" then
                    res.blind_on_deck = "Big"
                elseif bs.Boss == "Select" or bs.Boss == "Current" then
                    res.blind_on_deck = "Boss"
                elseif bs.Small == "Upcoming" then
                    res.blind_on_deck = "Small"
                elseif bs.Big == "Upcoming" then
                    res.blind_on_deck = "Big"
                elseif bs.Boss == "Upcoming" then
                    res.blind_on_deck = "Boss"
                end
            end
        end
    end

    res.hand = {}
    if G.hand and G.hand.cards then
        for i, c in ipairs(G.hand.cards) do
            res.hand[i] = serialize_playing_card(c, i, true)
        end
    end

    res.jokers = {}
    if G.jokers and G.jokers.cards then
        for i, c in ipairs(G.jokers.cards) do
            res.jokers[i] = serialize_joker(c, i, true)
        end
    end

    res.consumables = {}
    if G.consumeables and G.consumeables.cards then
        for i, c in ipairs(G.consumeables.cards) do
            res.consumables[i] = serialize_consumable(c, i)
        end
    end

    res.hands = {}
    if g.hands then
        for name, h in pairs(g.hands) do
            res.hands[name] = {
                visible = h.visible == true,
                level = h.level or 1,
                chips = h.chips or 0,
                mult = h.mult or 0,
                l_chips = h.l_chips or 0,
                l_mult = h.l_mult or 0,
                played = h.played or 0,
                played_this_round = h.played_this_round or 0,
            }
        end
    end

    res.hands_played_this_round = {}
    if g.hands then
        for name, h in pairs(g.hands) do
            if (h.played_this_round or 0) > 0 then
                res.hands_played_this_round[#res.hands_played_this_round + 1] = name
            end
        end
    end

    res.vouchers = {}
    if g.used_vouchers then
        for k, v in pairs(g.used_vouchers) do
            if v then
                res.vouchers[#res.vouchers + 1] = k
            end
        end
        table.sort(res.vouchers)
    end

    res.tags = {}
    if g.tags then
        for i, t in ipairs(g.tags) do
            res.tags[i] = t.key
        end
    end

    local cr = g.current_round or {}
    local todo_hand = cr.to_do_poker_hand or nil
    if not todo_hand and G.jokers and G.jokers.cards then
        for _, jc in ipairs(G.jokers.cards) do
            if jc.ability and jc.ability.to_do_poker_hand and not jc.debuff and jc.facing ~= "back" then
                todo_hand = jc.ability.to_do_poker_hand
                break
            end
        end
    end
    res.current_round_targets = {
        mail_rank = cr.mail_card and (cr.mail_card.rank or cr.mail_card.value) or nil,
        mail_rank_id = cr.mail_card and cr.mail_card.id or nil,
        idol_rank = cr.idol_card and (cr.idol_card.rank or cr.idol_card.value) or nil,
        idol_suit = cr.idol_card and cr.idol_card.suit or nil,
        ancient_suit = cr.ancient_card and cr.ancient_card.suit or nil,
        castle_suit = cr.castle_card and cr.castle_card.suit or nil,
        to_do_hand = todo_hand,
        most_played_poker_hand = cr.most_played_poker_hand or "High Card",
        current_hand_name = (cr.current_hand and cr.current_hand.handname) or "",
        discount_percent = g.discount_percent or 0,
    }

    local rr_base = (g.round_resets and (g.round_resets.temp_reroll_cost or g.round_resets.reroll_cost)) or 5
    local paid_rc = math.max(0, rr_base + (cr.reroll_cost_increase or 0))
    local eff_rc = ((cr.free_rerolls or 0) > 0) and paid_rc or (cr.reroll_cost or paid_rc)
    res.reroll_cost = eff_rc
    res.free_rerolls = cr.free_rerolls or 0

    if G.STATE == G.STATES.SHOP then
        local jokers_shop = {}
        if G.shop_jokers and G.shop_jokers.cards then
            for i, c in ipairs(G.shop_jokers.cards) do
                jokers_shop[i] = serialize_shop_card(c, i)
            end
        end
        local vouchers_shop = {}
        if G.shop_vouchers and G.shop_vouchers.cards then
            for i, c in ipairs(G.shop_vouchers.cards) do
                vouchers_shop[i] = serialize_shop_card(c, i)
            end
        end
        local boosters_shop = {}
        if G.shop_booster and G.shop_booster.cards then
            for i, c in ipairs(G.shop_booster.cards) do
                boosters_shop[i] = serialize_shop_card(c, i)
            end
        end
        res.shop = {
            jokers = jokers_shop,
            vouchers = vouchers_shop,
            boosters = boosters_shop,
            reroll_cost = eff_rc,
            free_rerolls = cr.free_rerolls or 0,
        }
    end

    if G.pack_cards and G.pack_cards.cards and (
        G.STATE == G.STATES.TAROT_PACK or
        G.STATE == G.STATES.PLANET_PACK or
        G.STATE == G.STATES.SPECTRAL_PACK or
        G.STATE == G.STATES.STANDARD_PACK or
        G.STATE == G.STATES.BUFFOON_PACK or
        (G.STATES.SMODS_BOOSTER_OPENED and G.STATE == G.STATES.SMODS_BOOSTER_OPENED)
    ) then
        local pcards = {}
        for i, c in ipairs(G.pack_cards.cards) do
            pcards[i] = serialize_pack_card(c, i)
        end
        res.pack = {
            cards = pcards,
            choices_left = g.pack_choices or 1,
            type = res.state_name,
        }
    end

    res.remaining_deck = serialize_deck_multiset(G.deck and G.deck.cards or {})
    res.full_deck = serialize_deck_multiset(G.playing_cards or {})
    res.remaining_deck_count = #res.remaining_deck
    res.full_deck_count = #res.full_deck

    return res
end

local function find_ui_button(node, button_name)
    if not node then return nil end
    if node.config and node.config.button == button_name then
        return node
    end
    if node.children then
        for _, child in pairs(node.children) do
            if type(child) == "table" then
                local found = find_ui_button(child, button_name)
                if found then return found end
            end
        end
    end
    return nil
end

local function apply_card_order(cardarea, indices)
    if not cardarea or not cardarea.cards or not indices then return false end
    local n = #cardarea.cards
    if #indices ~= n then return false end
    local seen = {}
    local reordered = {}
    for i, idx in ipairs(indices) do
        if type(idx) ~= "number" or idx < 1 or idx > n or seen[idx] then
            return false
        end
        seen[idx] = true
        reordered[i] = cardarea.cards[idx]
    end
    cardarea.cards = reordered
    cardarea:set_ranks()
    cardarea:align_cards()
    cardarea:hard_set_cards()
    return true
end

local function highlight_hand_indices(indices)
    if not G.hand or not G.hand.cards then return false end
    -- Unhighlight any unforced cards first
    for i = #G.hand.highlighted, 1, -1 do
        local c = G.hand.highlighted[i]
        if not (c.ability and c.ability.forced_selection) then
            G.hand:remove_from_highlighted(c, true)
        end
    end
    local seen = {}
    for _, idx in ipairs(indices or {}) do
        local c = G.hand.cards[idx]
        if not c then return false, "invalid hand index: " .. tostring(idx) end
        if not seen[idx] then
            seen[idx] = true
            if not c.highlighted then
                G.hand:add_to_highlighted(c, true)
            end
        end
    end
    return true
end

local function install_event_hook()
    if not orig_event_init and Event and Event.init then
        orig_event_init = Event.init
        Event.init = function(self, config)
            if config and config.delay and config.delay > 0 then
                if turbo_mode then
                    if config.trigger == "ease" then
                        config.delay = math.min(config.delay * 0.02, 0.002)
                    elseif config.timer == "REAL" then
                        config.delay = math.min(config.delay * 0.12, 0.06)
                    else
                        config.delay = 0
                    end
                elseif fast_subticks > 0 then
                    local sp = math.max(8, (G and G.SETTINGS and tonumber(G.SETTINGS.GAMESPEED)) or 20)
                    if config.trigger == "ease" then
                        config.delay = math.max(0.012, config.delay / (sp * 0.6))
                    elseif config.timer == "REAL" then
                        config.delay = math.max(0.015, config.delay / (sp * 0.5))
                    end
                end
            end
            return orig_event_init(self, config)
        end
    end
end

local function enable_turbo(enable)
    turbo_mode = enable == true
    if turbo_mode then
        fast_subticks = 0
    end
    install_event_hook()
    if G and G.SETTINGS then
        G.SETTINGS.GAMESPEED = turbo_mode and 100 or 4
    end
end

local function apply_worker_isolation()
    if not NOSAVE_MODE then
        return
    end
    compress_and_save = function(_file, _data) end
    save_run = function() end
    if love and love.audio and love.audio.setVolume then
        pcall(love.audio.setVolume, 0)
    end
    if G then
        G.FPS_CAP = 60
        G.save_settings = function() end
        G.save_progress = function() end
        G.save_metrics = function() end
        G.save_notify = function() end
        if G.SAVE_MANAGER then
            G.SAVE_MANAGER.channel = { push = function() end }
        end
        if G.SETTINGS and G.SETTINGS.SOUND then
            G.SETTINGS.SOUND.volume = 0
            G.SETTINGS.SOUND.music_volume = 0
            G.SETTINGS.SOUND.game_sounds_volume = 0
        end
        if G.SOUND_MANAGER and G.SOUND_MANAGER.channel and G.SOUND_MANAGER.channel.push then
            pcall(function()
                G.SOUND_MANAGER.channel:push({
                    type = "sound_settings",
                     volume = 0,
                    music_volume = 0,
                    game_sounds_volume = 0,
                })
            end)
        end
    end
end

local function handle_command(cmd)
    local action = cmd.action
    if action == "ping" then
        build_state_names()
        return {
            ok = true,
            ready = is_ready(),
            state_name = (G and G.STATE and STATE_NAMES[G.STATE]) or "UNKNOWN",
            port = PORT,
            worker_id = WORKER_ID,
        }
    elseif action == "get_state" then
        return { ok = true, data = serialize_state() }
    elseif action == "set_speed" then
        if cmd.mode == "turbo" then
            enable_turbo(true)
        else
            enable_turbo(false)
            local sp = tonumber(cmd.speed) or 4
            if G and G.SETTINGS then
                G.SETTINGS.GAMESPEED = sp
            end
            if sp >= 16 then
                fast_subticks = 6
            elseif sp >= 8 then
                fast_subticks = 3
            else
                fast_subticks = 0
            end
            install_event_hook()
        end
        return { ok = true }
    elseif action == "switch_profile" then
        local prof_idx = tonumber(cmd.profile) or 3
        if G.OVERLAY_MENU then
            G.FUNCS.exit_overlay_menu()
        end
        apply_worker_isolation()
        G.SETTINGS.profile = prof_idx
        G:load_profile(prof_idx)
        G.PROFILES[prof_idx] = G.PROFILES[prof_idx] or {}
        G.PROFILES[prof_idx].name = cmd.name or "AI_BOT"
        if cmd.unlock_all ~= false then
            G.PROFILES[prof_idx].all_unlocked = true
            for _, v in pairs(G.P_CENTERS) do
                if not v.demo and not v.wip then
                    v.alerted = true
                    v.discovered = true
                    v.unlocked = true
                end
            end
            for _, v in pairs(G.P_BLINDS) do
                if not v.demo and not v.wip then
                    v.alerted = true
                    v.discovered = true
                    v.unlocked = true
                end
            end
            for _, v in pairs(G.P_TAGS) do
                if not v.demo and not v.wip then
                    v.alerted = true
                    v.discovered = true
                    v.unlocked = true
                end
            end
        end
        if not NOSAVE_MODE then
            G:save_progress()
        end
        return { ok = true, profile = prof_idx }
    elseif action == "start_run" then
        if G.screenwipe then
            return { ok = false, error = "screenwipe active" }
        end
        local deck_key = cmd.deck or "b_checkered"
        local stake = tonumber(cmd.stake) or 8
        local center = G.P_CENTERS[deck_key]
        if not center then
            return { ok = false, error = "unknown deck: " .. tostring(deck_key) }
        end
        if G.OVERLAY_MENU then
            G.FUNCS.exit_overlay_menu()
        end
        G.SETTINGS.paused = false
        G.GAME = G.GAME or {}
        G.GAME.viewed_back = Back(center)
        local run_opts = { stake = stake }
        if cmd.seed and tostring(cmd.seed) ~= "" then
            run_opts.seed = tostring(cmd.seed)
        end
        G.FUNCS.start_run(nil, run_opts)
        settle_frames = 0
        return { ok = true }
    elseif action == "dismiss_win" then
        if G.FUNCS and G.FUNCS.go_to_menu then
            G.FUNCS.go_to_menu({})
        elseif G.OVERLAY_MENU then
            G.FUNCS.exit_overlay_menu()
        end
        settle_frames = 0
        return { ok = true }
    elseif action == "select_blind" then
        if G.STATE ~= G.STATES.BLIND_SELECT or not G.blind_select_opts then
            return { ok = false, error = "not in BLIND_SELECT" }
        end
        local slot = G.GAME.blind_on_deck or "Small"
        local box = G.blind_select_opts[string.lower(slot)]
        local btn = box and box:get_UIE_by_ID("select_blind_button")
        if not btn then
            local bkey = G.GAME.round_resets.blind_choices[slot]
            btn = { config = { ref_table = G.P_BLINDS[bkey] } }
        end
        G.FUNCS.select_blind(btn)
        settle_frames = 0
        return { ok = true }
    elseif action == "skip_blind" then
        if G.STATE ~= G.STATES.BLIND_SELECT or not G.blind_select_opts then
            return { ok = false, error = "not in BLIND_SELECT" }
        end
        local slot = G.GAME.blind_on_deck or "Small"
        if slot == "Boss" then
            return { ok = false, error = "cannot skip Boss blind" }
        end
        local box = G.blind_select_opts[string.lower(slot)]
        local root = box and (box.UIRoot or box)
        local btn = root and find_ui_button(root, "skip_blind")
        if not btn then
            return { ok = false, error = "skip_blind button not found for " .. tostring(slot) }
        end
        G.FUNCS.skip_blind(btn)
        settle_frames = 0
        return { ok = true }
    elseif action == "reroll_boss" then
        if G.STATE ~= G.STATES.BLIND_SELECT then
            return { ok = false, error = "not in BLIND_SELECT" }
        end
        local uv = G.GAME.used_vouchers or {}
        if not (uv.v_directors_cut or uv.v_retcon) then
            return { ok = false, error = "missing boss reroll voucher" }
        end
        if (G.GAME.round_resets and G.GAME.round_resets.boss_rerolled == true) and not uv.v_retcon then
            return { ok = false, error = "boss already rerolled" }
        end
        if ((G.GAME.dollars or 0) - (G.GAME.bankrupt_at or 0)) < 10 then
            return { ok = false, error = "insufficient funds for boss reroll" }
        end
        G.FUNCS.reroll_boss({})
        settle_frames = 0
        return { ok = true }
    elseif action == "reorder_jokers" then
        if not G.jokers or not G.jokers.cards then
            return { ok = false, error = "no jokers area" }
        end
        if not apply_card_order(G.jokers, cmd.order) then
            return { ok = false, error = "invalid joker order" }
        end
        return { ok = true }
    elseif action == "play" then
        if G.STATE ~= G.STATES.SELECTING_HAND then
            return { ok = false, error = "not in SELECTING_HAND" }
        end
        if cmd.joker_order then
            if not apply_card_order(G.jokers, cmd.joker_order) then
                return { ok = false, error = "invalid joker order" }
            end
        end
        local indices = cmd.cards or {}
        if #indices == 0 or #indices > 5 then
            return { ok = false, error = "invalid card count for play" }
        end
        -- Update T.x on played cards if explicit play order is desired (cards list order)
        local ok, err = highlight_hand_indices(indices)
        if not ok then return { ok = false, error = err } end
        -- Force exact left-to-right play order matching cmd.cards by adjusting T.x before sort
        if #indices > 1 then
            local xs = {}
            for i, idx in ipairs(indices) do
                xs[i] = G.hand.cards[idx].T.x
            end
            table.sort(xs)
            for i, idx in ipairs(indices) do
                G.hand.cards[idx].T.x = xs[i]
            end
        end
        G.FUNCS.play_cards_from_highlighted({})
        settle_frames = 0
        return { ok = true }
    elseif action == "discard" then
        if G.STATE ~= G.STATES.SELECTING_HAND then
            return { ok = false, error = "not in SELECTING_HAND" }
        end
        if (G.GAME.current_round.discards_left or 0) <= 0 then
            return { ok = false, error = "no discards left" }
        end
        if cmd.joker_order then
            if not apply_card_order(G.jokers, cmd.joker_order) then
                return { ok = false, error = "invalid joker order" }
            end
        end
        local indices = cmd.cards or {}
        if #indices == 0 or #indices > 5 then
            return { ok = false, error = "invalid card count for discard" }
        end
        local ok, err = highlight_hand_indices(indices)
        if not ok then return { ok = false, error = err } end
        G.FUNCS.discard_cards_from_highlighted({})
        settle_frames = 0
        return { ok = true }
    elseif action == "use_consumable" then
        local idx = tonumber(cmd.index)
        local card = G.consumeables and G.consumeables.cards and G.consumeables.cards[idx]
        if not card then
            return { ok = false, error = "invalid consumable index" }
        end
        if cmd.targets and #cmd.targets > 0 then
            local ok, err = highlight_hand_indices(cmd.targets)
            if not ok then return { ok = false, error = err } end
            -- Preserve explicit target order (e.g. Death: left -> right)
            if #cmd.targets > 1 then
                local xs = {}
                for i, tidx in ipairs(cmd.targets) do
                    xs[i] = G.hand.cards[tidx].T.x
                end
                table.sort(xs)
                for i, tidx in ipairs(cmd.targets) do
                    G.hand.cards[tidx].T.x = xs[i]
                end
            end
        end
        local ckey = card.config and (card.config.center_key or (card.config.center and card.config.center.key))
        local can_use = false
        if ckey == "c_ankh" then
            can_use = can_use_ankh(false)
        elseif card.can_use_consumeable then
            can_use = card:can_use_consumeable()
        end
        if not can_use then
            highlight_hand_indices({})
            return { ok = false, error = "consumable cannot be used right now" }
        end
        if card.check_use then
            local ok_chk, blocked = pcall(card.check_use, card)
            if ok_chk and blocked then
                highlight_hand_indices({})
                return { ok = false, error = "consumable blocked by check_use" }
            end
        end
        G.FUNCS.use_card({ config = { ref_table = card } })
        settle_frames = 0
        return { ok = true }
    elseif action == "sell_joker" then
        local idx = tonumber(cmd.index)
        local card = G.jokers and G.jokers.cards and G.jokers.cards[idx]
        if not card then return { ok = false, error = "invalid joker index" } end
        if not card:can_sell_card() then return { ok = false, error = "joker cannot be sold" } end
        G.FUNCS.sell_card({ config = { ref_table = card } })
        settle_frames = 0
        return { ok = true }
    elseif action == "sell_consumable" then
        local idx = tonumber(cmd.index)
        local card = G.consumeables and G.consumeables.cards and G.consumeables.cards[idx]
        if not card then return { ok = false, error = "invalid consumable index" } end
        if not card:can_sell_card() then return { ok = false, error = "consumable cannot be sold" } end
        G.FUNCS.sell_card({ config = { ref_table = card } })
        settle_frames = 0
        return { ok = true }
    elseif action == "cash_out" then
        if G.STATE ~= G.STATES.ROUND_EVAL or not G.round_eval then
            return { ok = false, error = "not in ROUND_EVAL" }
        end
        local btn = G.round_eval:get_UIE_by_ID("cash_out_button")
        if not btn then btn = { config = {} } end
        G.FUNCS.cash_out(btn)
        settle_frames = 0
        return { ok = true }
    elseif action == "buy_card" then
        if G.STATE ~= G.STATES.SHOP then
            return { ok = false, error = "not in SHOP" }
        end
        local area_name = cmd.area or "jokers"
        local idx = tonumber(cmd.index)
        local card = nil
        if area_name == "jokers" and G.shop_jokers then
            card = G.shop_jokers.cards[idx]
        elseif area_name == "vouchers" and G.shop_vouchers then
            card = G.shop_vouchers.cards[idx]
        elseif area_name == "boosters" and G.shop_booster then
            card = G.shop_booster.cards[idx]
        end
        if not card then
            return { ok = false, error = "invalid shop card " .. tostring(area_name) .. "[" .. tostring(idx) .. "]" }
        end
        if card.cost > (G.GAME.dollars - G.GAME.bankrupt_at) and card.cost > 0 then
            return { ok = false, error = "cannot afford card" }
        end
        if area_name == "jokers" then
            local id = cmd.buy_and_use and "buy_and_use" or "buy"
            local e = { config = { ref_table = card, id = id } }
            if id == "buy_and_use" then
                local ckey = card.config and (card.config.center_key or (card.config.center and card.config.center.key))
                local can_u = false
                if ckey == "c_ankh" then
                    can_u = can_use_ankh(false)
                elseif card.ability and card.ability.consumeable and card.can_use_consumeable then
                    local ok_use, res_u = pcall(card.can_use_consumeable, card)
                    can_u = ok_use and (res_u == true) or false
                end
                if not can_u then
                    return { ok = false, error = "card cannot be bought and used right now" }
                end
                if card.check_use then
                    local ok_chk, blocked = pcall(card.check_use, card)
                    if ok_chk and blocked then
                        return { ok = false, error = "card blocked by check_use" }
                    end
                end
            elseif not G.FUNCS.check_for_buy_space(card) then
                return { ok = false, error = "no buy space" }
            end
            G.FUNCS.buy_from_shop(e)
        else
            G.FUNCS.use_card({ config = { ref_table = card } })
        end
        settle_frames = 0
        return { ok = true }
    elseif action == "reroll_shop" then
        if G.STATE ~= G.STATES.SHOP then
            return { ok = false, error = "not in SHOP" }
        end
        local cr = G.GAME.current_round or {}
        local free_r = cr.free_rerolls or 0
        local rcost = cr.reroll_cost or 0
        if free_r <= 0 and rcost > 0 and ((G.GAME.dollars or 0) - (G.GAME.bankrupt_at or 0)) < rcost then
            return { ok = false, error = "insufficient funds for shop reroll" }
        end
        G.FUNCS.reroll_shop({})
        settle_frames = 0
        return { ok = true }
    elseif action == "next_round" then
        if G.STATE ~= G.STATES.SHOP then
            return { ok = false, error = "not in SHOP" }
        end
        G.FUNCS.toggle_shop({})
        settle_frames = 0
        return { ok = true }
    elseif action == "pack_select" then
        if not G.pack_cards or not G.pack_cards.cards then
            return { ok = false, error = "not in booster pack" }
        end
        local idx = tonumber(cmd.index)
        local card = G.pack_cards.cards[idx]
        if not card then
            return { ok = false, error = "invalid pack index" }
        end
        if cmd.targets and #cmd.targets > 0 then
            local ok, err = highlight_hand_indices(cmd.targets)
            if not ok then return { ok = false, error = err } end
            if #cmd.targets > 1 then
                local xs = {}
                for i, tidx in ipairs(cmd.targets) do
                    xs[i] = G.hand.cards[tidx].T.x
                end
                table.sort(xs)
                for i, tidx in ipairs(cmd.targets) do
                    G.hand.cards[tidx].T.x = xs[i]
                end
            end
        end
        local ckey = card.config and (card.config.center_key or (card.config.center and card.config.center.key))
        if ckey == "c_ankh" then
            if not can_use_ankh(true) then
                highlight_hand_indices({})
                return { ok = false, error = "pack consumable not usable on current hand" }
            end
        elseif card.ability and card.ability.consumeable and card.can_use_consumeable then
            local ok_use, can_u = pcall(card.can_use_consumeable, card, true, true)
            if ok_use and not can_u then
                highlight_hand_indices({})
                return { ok = false, error = "pack consumable not usable on current hand" }
            end
        end
        if card.check_use then
            local ok_chk, blocked = pcall(card.check_use, card)
            if ok_chk and blocked then
                highlight_hand_indices({})
                return { ok = false, error = "pack card blocked by check_use" }
            end
        end
        G.FUNCS.use_card({ config = { ref_table = card } })
        settle_frames = 0
        return { ok = true }
    elseif action == "pack_skip" then
        if not G.pack_cards then
            return { ok = false, error = "not in booster pack" }
        end
        G.FUNCS.skip_booster({})
        settle_frames = 0
        return { ok = true }
    else
        return { ok = false, error = "unknown action: " .. tostring(action) }
    end
end

function M.init()
    if not M._err_hooked and love and love.errhand then
        M._err_hooked = true
        local orig_errhand = love.errhand
        love.errhand = function(msg)
            print("[BalatroAIBridge] FATAL LOVE ERROR: " .. tostring(msg))
            if debug and debug.traceback then
                print(debug.traceback())
            end
            return orig_errhand(msg)
        end
    end
    if server then return end
    local s, err = socket.bind(HOST, PORT)
    if not s then
        print("[BalatroAIBridge] bind failed: " .. tostring(err))
        return
    end
    s:settimeout(0)
    server = s
    print("[BalatroAIBridge] listening on " .. HOST .. ":" .. tostring(PORT))
    local win_title = os.getenv("BALATRO_AI_TITLE")
    if win_title and #win_title > 0 and love and love.window and love.window.setTitle then
        pcall(love.window.setTitle, win_title)
    end
    apply_worker_isolation()
end

local WRITE_ACTIONS = {
    play = true,
    discard = true,
    buy_card = true,
    sell_joker = true,
    sell_consumable = true,
    use_consumable = true,
    pack_select = true,
    pack_skip = true,
    select_blind = true,
    skip_blind = true,
    reroll_boss = true,
    reroll_shop = true,
    cash_out = true,
    next_round = true,
    start_run = true,
    dismiss_win = true,
}

local function flush_tx()
    if not client or tx_buf == "" then
        return true
    end
    local sent, err, partial = client:send(tx_buf)
    local written = sent or partial or 0
    if written > 0 then
        if written >= #tx_buf then
            tx_buf = ""
            return true
        end
        tx_buf = string.sub(tx_buf, written + 1)
        return false
    end
    if err == "closed" then
        pcall(function() client:close() end)
        client = nil
        rx_buf = ""
        tx_buf = ""
    end
    return false
end

function M.update(dt)
    if not server then return end
    if client and tx_buf ~= "" then
        flush_tx()
    end
    if NOSAVE_MODE and not worker_hooks_applied and G and G.STAGE then
        worker_hooks_applied = true
        apply_worker_isolation()
        if WIN_W and WIN_H and love and love.window then
            if G.SETTINGS and G.SETTINGS.WINDOW then
                G.SETTINGS.WINDOW.screenmode = "Windowed"
            end
            pcall(love.window.updateMode, WIN_W, WIN_H, {
                resizable = true,
                vsync = 0,
                fullscreen = false,
                borderless = false,
            })
            if WIN_X and WIN_Y and love.window.setPosition then
                pcall(love.window.setPosition, WIN_X, WIN_Y)
            end
            if love.resize then
                pcall(love.resize, WIN_W, WIN_H)
            end
            local win_title = os.getenv("BALATRO_AI_TITLE")
            if win_title and #win_title > 0 and love.window.setTitle then
                pcall(love.window.setTitle, win_title)
            end
        end
    end

    local ran_subticks = false
    local sub_iters = turbo_mode and 14 or fast_subticks
    if sub_iters > 0 and G and G.STAGE == G.STAGES.RUN and not G.screenwipe and G.E_MANAGER and G.TIMERS and (not is_queue_idle() or (G.GAME and G.GAME.STOP_USE and G.GAME.STOP_USE > 0)) then
        local step_dt = turbo_mode and 0.05 or 0.03
        local real_dt = turbo_mode and 0.02 or 0.016
        for _ = 1, sub_iters do
            if is_queue_idle() and not G.screenwipe and not (G.GAME and G.GAME.STOP_USE and G.GAME.STOP_USE > 0) then
                break
            end
            ran_subticks = true
            G.TIMERS.TOTAL = (G.TIMERS.TOTAL or 0) + step_dt
            G.TIMERS.UPTIME = (G.TIMERS.UPTIME or 0) + step_dt
            G.TIMERS.REAL = (G.TIMERS.REAL or 0) + real_dt
            local ok_up, err_up = pcall(function()
                G.E_MANAGER:update(step_dt, true)
            end)
            if not ok_up then
                print("[BalatroAIBridge] E_MANAGER:update error: " .. tostring(err_up))
                break
            end
            if G.screenwipe or G.STAGE ~= G.STAGES.RUN then
                break
            end
        end
    end

    if not ran_subticks and G and G.STAGE == G.STAGES.RUN and G.STATE_COMPLETE and is_queue_idle() then
        settle_frames = settle_frames + 1
    else
        settle_frames = 0
    end

    local new_c = server:accept()
    if new_c then
        if client then
            pcall(function() client:close() end)
        end
        new_c:settimeout(0)
        client = new_c
        rx_buf = ""
        tx_buf = ""
    end

    if client then
        if tx_buf ~= "" then
            flush_tx()
        end
        while client and tx_buf == "" do
            local chunk, err, partial = client:receive("*l")
            if chunk then
                local line = rx_buf .. chunk
                rx_buf = ""
                local ok_dec, req = pcall(json.decode, line)
                local resp
                local is_write = false
                if not ok_dec then
                    resp = { ok = false, error = "bad json: " .. tostring(req) }
                else
                    is_write = (type(req) == "table" and WRITE_ACTIONS[req.action] == true) or false
                    local ok_h, hres = pcall(handle_command, req)
                    if ok_h then
                        resp = hres
                    else
                        resp = { ok = false, error = "lua error: " .. tostring(hres) }
                    end
                end
                local ok_enc, encoded = pcall(json.encode, resp)
                if not ok_enc then
                    encoded = json.encode({ ok = false, error = "encode error: " .. tostring(encoded) })
                end
                tx_buf = tx_buf .. encoded .. "\n"
                flush_tx()
                if ran_subticks or is_write then
                    settle_frames = 0
                    break
                end
            else
                if partial and #partial > 0 then
                    rx_buf = rx_buf .. partial
                end
                if err == "closed" then
                    client:close()
                    client = nil
                    rx_buf = ""
                    tx_buf = ""
                end
                break
            end
        end
    end
end

return M
