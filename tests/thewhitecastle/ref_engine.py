"""Pure-Python deterministic reference rules engine for The White Castle."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tests.thewhitecastle import ref_data as rd

# Game Phases
PHASE_DRAFT = 0
PHASE_MAIN = 1
PHASE_EOR = 2
PHASE_GAMEOVER = 3

# PendingKind
PEND_NONE = 0
PEND_DRAFT_PICK_PAIR = 1
PEND_GAIN_ANY_RESOURCE = 2
PEND_TURN_PRE_SEAL = 3
PEND_MAIN_PLACE_DIE = 4
PEND_TRIGGER_LANTERNS = 5
PEND_CHOOSE_MATCHING_ROW = 6
PEND_RESOLVE_CARD_BLOCK = 7
PEND_CONFIRM_SEAL_ACTION = 8
PEND_CHOOSE_CLAN_ACTION = 9
PEND_RESOLVE_WELL_TILE = 10
PEND_ACT_COURTIER = 11
PEND_CHOOSE_LIGHT_BLOCK = 12
PEND_CHOOSE_DAIMYO_SLOT = 13
PEND_ACT_WARRIOR = 14
PEND_CHOOSE_YARD_TILE_ORDER = 15
PEND_RESOLVE_YARD_TILE = 16
PEND_ACT_GARDENER = 17
PEND_OPT_PLANT_GARDEN = 18
PEND_BONUS_PERSONAL_DOMAIN = 19
PEND_CHOOSE_CASTLE_DIE_TILE = 20
PEND_CHOOSE_ANY_LIGHT_BLOCK = 21
PEND_PASSAGE_CHECKPOINT = 22
PEND_TURN_END_SEAL = 23
PEND_END_ROUND_GARDEN = 24
PEND_EOR_CHOOSE_GARDEN = 25
PEND_REFILL_CASTLE_ROOM = 26

# Card kinds & Decree IDs
CARD_NONE = 0
CARD_STARTING_ACTION = 1
CARD_STEWARD = 2
CARD_DIPLOMAT = 3
CARD_STARTING_RESOURCE = 4
CARD_DECREE = 5

DECREE_NONE = 0
DECREE_COIN = 1
DECREE_SEAL = 2
DECREE_VP = 3

# Action IDs
ACT_DRAFT_BASE = 0
ACT_GAIN_FOOD = 5
ACT_GAIN_IRON = 6
ACT_GAIN_PEARL = 7
ACT_PLACE_DIE_BASE = 8
ACT_CHOOSE_MATCHING_ROW_BASE = 74
ACT_CHOOSE_COURTIER = 77
ACT_CHOOSE_WARRIOR = 78
ACT_CHOOSE_GARDENER = 79
ACT_YARD_ORDER_LEFT_FIRST = 80
ACT_YARD_ORDER_RIGHT_FIRST = 81
ACT_COURTIER_MOVE_BASE = 82
ACT_CHOOSE_LIGHT_BLOCK_BASE = 99
ACT_CHOOSE_DAIMYO_BASE = 102
ACT_ASSIGN_WARRIOR_BASE = 105
ACT_ASSIGN_GARDENER_BASE = 108
ACT_PLANT_PAY = 114
ACT_PLANT_SKIP = 115
ACT_BONUS_DOMAIN_BASE = 116
ACT_CHOOSE_DIE_TILE_BASE = 119
ACT_CHOOSE_ANY_LIGHT_BASE = 132
ACT_PASSAGE_STOP = 140
ACT_SEAL_TO_COIN = 144
ACT_SEALS_TO_FOOD = 145
ACT_SEALS_TO_IRON = 146
ACT_SEALS_TO_PEARL = 147
ACT_CONFIRM_SEAL_END = 148
ACT_SKIP_SEAL_ACTION = 149
ACT_PAY_SEAL_ACTION = 150

SEAL_FLAG_USED_PRE_DIE = 1
SEAL_FLAG_DONE_PRE_DIE = 2
SEAL_FLAG_PLACED_DIE = 4
SEAL_FLAG_IN_END_PHASE = 8
COURTIER_FLAG_AUDIENCE_DONE = 1
COURTIER_FLAG_CLIMB_DONE = 2

MAX_RES = 7
MAX_SEALS = 5
MAX_CLAN = 5
MAX_PASSAGE = 20
NUM_SPACES = 11
NUM_REG_SPACES = 7
NUM_CASTLE_DIE_SLOTS = 13


@dataclass
class RefPlayerState:
    food: int = 0
    iron: int = 0
    pearl: int = 0
    seals: int = 0
    coins: int = 0
    vp_during_game: int = 0
    courtiers_supply: int = 5
    gardeners_supply: int = 5
    warriors_supply: int = 5
    action_card_kind: int = 0
    action_card_id: int = 0
    decree_mask: int = 0
    lantern_counts: List[int] = field(default_factory=lambda: [0] * 7)
    lantern_card_count: int = 0
    lantern_public_cards: List[int] = field(default_factory=lambda: [-1] * 16)
    domain_dice: List[int] = field(default_factory=lambda: [-1, -1, -1])
    domain_row_used_die: List[int] = field(default_factory=lambda: [0, 0, 0])
    domain_row_used_bonus: List[int] = field(default_factory=lambda: [0, 0, 0])
    passage_pos: int = 0
    passage_prio: int = 0
    seal_exchange_flags: int = 0
    seals_exchanged_this_turn: int = 0


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def _card_to_belief_class(kind: int, cid: int) -> int:
    if kind == CARD_STEWARD and 1 <= cid <= 15:
        return cid - 1
    if kind == CARD_DIPLOMAT and 1 <= cid <= 12:
        return 14 + cid
    if kind == CARD_STARTING_RESOURCE:
        if 1 <= cid <= 3:
            return 26 + cid
        if 5 <= cid <= 6:
            return 25 + cid
        if 7 <= cid <= 9:
            return 25 + cid
        return -1
    if kind == CARD_STARTING_ACTION and 1 <= cid <= 3:
        return 34 + cid
    return -1


def _encode_die(color: int, val: int) -> int:
    return color * 6 + (val - 1)


def _decode_die_color(enc: int) -> int:
    return (enc // 6) if 0 <= enc < 18 else -1


def _decode_any_light_block_slot(choice: int, steward_slots: List[int], diplomat_slots: List[int]) -> Tuple[int, int]:
    if 0 <= choice < 6:
        s_idx, light_ord = choice // 2, choice % 2
        room = rd.ROOM_STEWARD0 + s_idx
        cid = steward_slots[s_idx]
        seen = 0
        if 1 <= cid <= 15:
            rows = rd.STEWARD_CARDS[cid - 1][4]
            for r in range(3):
                if not rows[r][0]:
                    if seen == light_ord:
                        return room, r
                    seen += 1
        return room, light_ord
    if 6 <= choice < 8:
        d_idx = choice - 6
        room = rd.ROOM_DIPLOMAT0 + d_idx
        cid = diplomat_slots[d_idx]
        blk = 1 if (1 <= cid <= 12 and rd.DIPLOMAT_CARDS[cid - 1][3] == 0) else 0
        return room, blk
    return rd.ROOM_GATE, -1


class RefWhiteCastleEngine:
    """Pure-Python deterministic reference engine hydrated from get_public_state_dict."""

    def __init__(self, public_state: dict):
        self.sync_from_dict(public_state)

    def sync_from_dict(self, d: dict) -> None:
        self.num_players: int = int(d["num_players"])
        self.restrict_res4: bool = bool(d.get("restrict_res4", 1))
        self.phase: int = int(d["phase"])
        self.round: int = int(d["round"])
        self.turns_taken_in_round: int = int(d["turns_taken_in_round"])
        self.current_player: int = int(d["current_player"])
        self.game_first_player: int = int(d["game_first_player"])
        self.terminal: bool = bool(d["terminal"])
        self.winner: int = int(d["winner"])
        self.draft_step: int = int(d["draft_step"])
        self.steward_deck_len: int = int(d["steward_deck_len"])
        self.diplomat_deck_len: int = int(d["diplomat_deck_len"])
        self.daimyo_card_id: int = int(d["daimyo_card_id"])
        self.eor_bridge_idx: int = int(d["eor_bridge_idx"])
        self.eor_garden_sub: int = int(d["eor_garden_sub"])
        self.eor_turn_idx: int = int(d["eor_turn_idx"])
        self.turn_order: List[int] = list(d["turn_order"])
        self.draft_pairs: List[Dict[str, int]] = [dict(dp) for dp in d["draft_pairs"]]
        self.bridge_dice: List[List[int]] = [list(b) for b in d["bridge_dice"]]
        self.bridge_single_right_mask: int = int(d.get("bridge_single_right_mask", 0))
        self.action_space_dice: List[List[int]] = [list(sp) for sp in d["action_space_dice"]]
        self.well_dice: List[int] = list(d["well_dice"])
        self.steward_slots: List[int] = list(d["steward_slots"])
        self.diplomat_slots: List[int] = list(d["diplomat_slots"])
        self.daimyo_slot_owner: List[int] = list(d["daimyo_slot_owner"])
        self.courtiers_in_room: List[List[int]] = [list(r) for r in d["courtiers_in_room"]]
        self.die_tile_ids: List[int] = list(d["die_tile_ids"])
        self.yard_tile_ids: List[int] = list(d["yard_tile_ids"])
        self.yard_tile_sides: List[int] = list(d["yard_tile_sides"])
        self.yard_warriors: List[List[int]] = [list(y) for y in d["yard_warriors"]]
        self.garden_card_ids: List[int] = list(d["garden_card_ids"])
        self.garden_occupants: List[int] = list(d["garden_occupants"])
        self.pending: List[Dict[str, object]] = [
            {"kind": int(pf["kind"]), "player": int(pf["player"]), "params": list(pf["params"])}
            for pf in d["pending"]
        ]
        self.players: List[RefPlayerState] = []
        max_prio = 0
        for p in d["players"]:
            ps = RefPlayerState(
                food=int(p["food"]),
                iron=int(p["iron"]),
                pearl=int(p["pearl"]),
                seals=int(p["seals"]),
                coins=int(p["coins"]),
                vp_during_game=int(p["vp_during_game"]),
                courtiers_supply=int(p["courtiers_supply"]),
                gardeners_supply=int(p["gardeners_supply"]),
                warriors_supply=int(p["warriors_supply"]),
                action_card_kind=int(p["action_card_kind"]),
                action_card_id=int(p["action_card_id"]),
                decree_mask=int(p["decree_mask"]),
                lantern_counts=list(p["lantern_counts"]),
                lantern_card_count=int(p["lantern_card_count"]),
                lantern_public_cards=list(p["lantern_public_cards"]),
                domain_dice=list(p["domain_dice"]),
                domain_row_used_die=list(p["domain_row_used_die"]),
                domain_row_used_bonus=list(p["domain_row_used_bonus"]),
                passage_pos=int(p["passage_pos"]),
                passage_prio=int(p["passage_prio"]),
                seal_exchange_flags=int(p["seal_exchange_flags"]),
                seals_exchanged_this_turn=int(p["seals_exchanged_this_turn"]),
            )
            if ps.passage_prio > max_prio:
                max_prio = ps.passage_prio
            self.players.append(ps)
        self.next_passage_prio: int = max_prio
        self.final_vp: List[int] = [0] * self.num_players
        self.winner_mask: int = 0
        if self.terminal:
            self._finalize_endgame_scores()

    def sync_random_reveals(self, post_d: dict) -> None:
        """Sync only environment-revealed random outcomes (new round dice or drawn room cards)."""
        self.steward_slots = list(post_d["steward_slots"])
        self.diplomat_slots = list(post_d["diplomat_slots"])
        if self.phase == PHASE_MAIN and not self.pending and all(len(b) == 0 for b in self.bridge_dice):
            self.bridge_dice = [list(b) for b in post_d["bridge_dice"]]
            self.bridge_single_right_mask = int(post_d.get("bridge_single_right_mask", 0))
            self._begin_player_main_turn(self.turn_order[0])
            self._resolve_auto_pending()

    def _reg_cap(self) -> int:
        return 1 if self.num_players == 2 else 2

    def _matching_room_row_mask(self, room: int, die_color: int) -> int:
        if die_color < 0 or die_color > 2:
            return 0
        mask = 0
        for s in range(NUM_CASTLE_DIE_SLOTS):
            sd = rd.DIE_TILE_SLOTS[s]
            if sd[2] == room and sd[3] >= 0:
                tid = self.die_tile_ids[s]
                if 1 <= tid <= 15 and rd.DIE_TILES[tid - 1][1] == die_color:
                    mask |= (1 << sd[3])
        return mask

    def _can_place_die(self, player: int, bridge: int, from_right: bool, space: int) -> Tuple[bool, int]:
        if not (0 <= player < self.num_players and 0 <= bridge < 3 and 0 <= space < NUM_SPACES):
            return False, 0
        b_dice = self.bridge_dice[bridge]
        cnt = len(b_dice)
        if cnt <= 0:
            return False, 0
        if cnt == 1:
            single_is_right = ((self.bridge_single_right_mask >> bridge) & 1) != 0
            if from_right != single_is_right:
                return False, 0
        die_val = b_dice[-1] if from_right else b_dice[0]
        ps = self.players[player]
        if space < NUM_REG_SPACES:
            if len(self.action_space_dice[space]) >= self._reg_cap():
                return False, 0
            if space <= 2:
                if self._matching_room_row_mask(rd.ROOM_STEWARD0 + space, bridge) == 0:
                    return False, 0
            elif space <= 4:
                if self._matching_room_row_mask(rd.ROOM_DIPLOMAT0 + (space - 3), bridge) == 0:
                    return False, 0
        elif space == 7:
            if len(self.well_dice) >= 15:
                return False, 0
        else:
            row = space - 8
            if bridge != row or ps.domain_dice[row] != -1:
                return False, 0
            if ps.domain_row_used_die[row] != 0:
                return False, 0
        delta = die_val - rd.ACTION_SPACE_BASE_VALUES[space]
        if ps.coins + delta < 0:
            return False, 0
        return True, delta

    def _can_do_seal_exchange(self, ps: RefPlayerState, act: int) -> bool:
        if act == ACT_SEAL_TO_COIN:
            return ps.seals >= 1
        if act == ACT_SEALS_TO_FOOD:
            return ps.seals >= 2 and ps.food < MAX_RES
        if act == ACT_SEALS_TO_IRON:
            return ps.seals >= 2 and ps.iron < MAX_RES
        if act == ACT_SEALS_TO_PEARL:
            return ps.seals >= 2 and ps.pearl < MAX_RES
        return False

    def _has_any_seal_exchange(self, ps: RefPlayerState) -> bool:
        return any(self._can_do_seal_exchange(ps, a) for a in (ACT_SEAL_TO_COIN, ACT_SEALS_TO_FOOD, ACT_SEALS_TO_IRON, ACT_SEALS_TO_PEARL))

    def _is_inline_seal_exchange_frame(self, kind: int) -> bool:
        return kind in (
            PEND_MAIN_PLACE_DIE, PEND_CHOOSE_MATCHING_ROW, PEND_CHOOSE_CLAN_ACTION,
            PEND_ACT_COURTIER, PEND_CHOOSE_LIGHT_BLOCK, PEND_CHOOSE_DAIMYO_SLOT,
            PEND_ACT_WARRIOR, PEND_CHOOSE_YARD_TILE_ORDER, PEND_ACT_GARDENER,
            PEND_OPT_PLANT_GARDEN, PEND_BONUS_PERSONAL_DOMAIN, PEND_CHOOSE_CASTLE_DIE_TILE,
            PEND_CHOOSE_ANY_LIGHT_BLOCK, PEND_EOR_CHOOSE_GARDEN,
        )

    def _any_light_block_slot_valid(self, c: int) -> bool:
        if 0 <= c < 6:
            return 1 <= self.steward_slots[c // 2] <= 15
        if 6 <= c < 8:
            return 1 <= self.diplomat_slots[c - 6] <= 12
        return False

    def _castle_die_tile_slot_target(self, slot_idx: int, filt: int) -> Optional[Tuple[int, int, int]]:
        if not (0 <= slot_idx < NUM_CASTLE_DIE_SLOTS):
            return None
        tid = self.die_tile_ids[slot_idx]
        if not (1 <= tid <= 15) or (filt != -1 and rd.DIE_TILES[tid - 1][1] != filt):
            return None
        sd = rd.DIE_TILE_SLOTS[slot_idx]
        room, card_row = sd[2], sd[3]
        if rd.ROOM_STEWARD0 <= room <= rd.ROOM_STEWARD2:
            cid = self.steward_slots[room - rd.ROOM_STEWARD0]
            if 1 <= cid <= 15 and 0 <= card_row < 3:
                return CARD_STEWARD, cid, card_row
        elif room in (rd.ROOM_DIPLOMAT0, rd.ROOM_DIPLOMAT1):
            cid = self.diplomat_slots[room - rd.ROOM_DIPLOMAT0]
            if 1 <= cid <= 12 and 0 <= card_row < 2:
                return CARD_DIPLOMAT, cid, card_row
        return None

    def _is_courtier_move_legal(self, player: int, move_idx: int, mode_flags: int) -> bool:
        if not (0 <= move_idx < 17):
            return False
        ps = self.players[player]
        mv = rd.COURTIER_MOVES[move_idx]
        if move_idx == 0:
            return (mode_flags & COURTIER_FLAG_AUDIENCE_DONE) == 0 and ps.courtiers_supply > 0 and ps.coins >= mv[4]
        if (mode_flags & COURTIER_FLAG_CLIMB_DONE) != 0:
            return False
        from_r = mv[1]
        return 0 <= from_r < 7 and self.courtiers_in_room[from_r][player] > 0 and ps.pearl >= mv[5]

    def _is_warrior_yard_legal(self, player: int, yard_idx: int) -> bool:
        if not (0 <= yard_idx < 3):
            return False
        ps = self.players[player]
        return ps.warriors_supply > 0 and ps.iron >= rd.TRAINING_YARDS[yard_idx][2]

    def _is_gardener_slot_legal(self, player: int, g_slot: int) -> bool:
        if not (0 <= g_slot < 6):
            return False
        ps = self.players[player]
        if ps.gardeners_supply <= 0 or (self.garden_occupants[g_slot] & (1 << player)) != 0:
            return False
        cid = self.garden_card_ids[g_slot]
        return 1 <= cid <= 10 and ps.food >= rd.GARDEN_CARDS[cid - 1][2]

    def _seals_can_unlock_option(self, kind: int, player: int, params: List[int]) -> bool:
        ps = self.players[player]
        if not self._has_any_seal_exchange(ps):
            return False
        bonus_res = ps.seals // 2
        bonus_coins = ps.seals
        if kind == PEND_ACT_COURTIER:
            flags = params[0]
            if (flags & COURTIER_FLAG_AUDIENCE_DONE) == 0 and ps.courtiers_supply > 0 and ps.coins < 2 and ps.coins + bonus_coins >= 2:
                return True
            if (flags & COURTIER_FLAG_CLIMB_DONE) == 0 and bonus_res > 0 and ps.pearl < MAX_RES:
                max_p = min(MAX_RES, ps.pearl + bonus_res)
                for m in range(1, 17):
                    mv = rd.COURTIER_MOVES[m]
                    if self.courtiers_in_room[mv[1]][player] > 0 and ps.pearl < mv[5] <= max_p:
                        return True
            return False
        if kind == PEND_ACT_WARRIOR:
            if ps.warriors_supply <= 0 or bonus_res <= 0 or ps.iron >= MAX_RES:
                return False
            max_i = min(MAX_RES, ps.iron + bonus_res)
            return any(ps.iron < yd[2] <= max_i for yd in rd.TRAINING_YARDS)
        if kind == PEND_ACT_GARDENER:
            if ps.gardeners_supply <= 0 or bonus_res <= 0 or ps.food >= MAX_RES:
                return False
            max_f = min(MAX_RES, ps.food + bonus_res)
            for g in range(6):
                if (self.garden_occupants[g] & (1 << player)) != 0:
                    continue
                cost = rd.GARDEN_CARDS[self.garden_card_ids[g] - 1][2]
                if ps.food < cost <= max_f:
                    return True
            return False
        if kind == PEND_OPT_PLANT_GARDEN:
            g = params[0]
            if not (0 <= g < 6):
                return False
            cost = rd.GARDEN_CARDS[self.garden_card_ids[g] - 1][4]
            return ps.coins < cost <= ps.coins + bonus_coins
        return False

    def _clan_playable_or_unlockable(self, player: int, clan: int) -> bool:
        if clan == rd.CLAN_COURTIER:
            if any(self._is_courtier_move_legal(player, m, 0) for m in range(17)):
                return True
            return self._seals_can_unlock_option(PEND_ACT_COURTIER, player, [0, 0, 0])
        if clan == rd.CLAN_WARRIOR:
            if any(self._is_warrior_yard_legal(player, y) for y in range(3)):
                return True
            return self._seals_can_unlock_option(PEND_ACT_WARRIOR, player, [0, 0, 0])
        if clan == rd.CLAN_GARDENER:
            if any(self._is_gardener_slot_legal(player, g) for g in range(6)):
                return True
            return self._seals_can_unlock_option(PEND_ACT_GARDENER, player, [0, 0, 0])
        return False

    def legal_actions(self) -> List[int]:
        if self.terminal or not self.pending:
            return []
        pf = self.pending[-1]
        kind, p, params = int(pf["kind"]), int(pf["player"]), pf["params"]
        if not (0 <= p < self.num_players):
            return []
        ps = self.players[p]
        acts: List[int] = []
        if kind == PEND_DRAFT_PICK_PAIR:
            for k in range(self.num_players + 1):
                if self.draft_pairs[k]["taken_by"] == -1:
                    acts.append(ACT_DRAFT_BASE + k)
        elif kind == PEND_GAIN_ANY_RESOURCE:
            if params[0] > 0:
                if ps.food < MAX_RES:
                    acts.append(ACT_GAIN_FOOD)
                if ps.iron < MAX_RES:
                    acts.append(ACT_GAIN_IRON)
                if ps.pearl < MAX_RES:
                    acts.append(ACT_GAIN_PEARL)
        elif kind in (PEND_TURN_PRE_SEAL, PEND_TURN_END_SEAL):
            for a in range(ACT_SEAL_TO_COIN, ACT_SEALS_TO_PEARL + 1):
                if self._can_do_seal_exchange(ps, a):
                    acts.append(a)
            acts.append(ACT_CONFIRM_SEAL_END)
        elif kind == PEND_MAIN_PLACE_DIE:
            for b in range(3):
                for end_r in range(2):
                    for sp in range(NUM_SPACES):
                        if self._can_place_die(p, b, end_r != 0, sp)[0]:
                            acts.append(ACT_PLACE_DIE_BASE + (b * 2 + end_r) * NUM_SPACES + sp)
        elif kind == PEND_CHOOSE_MATCHING_ROW:
            for r in range(3):
                if (params[1] & (1 << r)) != 0:
                    acts.append(ACT_CHOOSE_MATCHING_ROW_BASE + r)
        elif kind == PEND_CONFIRM_SEAL_ACTION:
            acts.append(ACT_SKIP_SEAL_ACTION)
            if ps.seals >= params[2]:
                acts.append(ACT_PAY_SEAL_ACTION)
        elif kind == PEND_CHOOSE_CLAN_ACTION:
            m = params[0]
            if (m & 1) != 0 and self._clan_playable_or_unlockable(p, rd.CLAN_COURTIER):
                acts.append(ACT_CHOOSE_COURTIER)
            if (m & 4) != 0 and self._clan_playable_or_unlockable(p, rd.CLAN_WARRIOR):
                acts.append(ACT_CHOOSE_WARRIOR)
            if (m & 2) != 0 and self._clan_playable_or_unlockable(p, rd.CLAN_GARDENER):
                acts.append(ACT_CHOOSE_GARDENER)
        elif kind == PEND_ACT_COURTIER:
            for m in range(17):
                if self._is_courtier_move_legal(p, m, params[0]):
                    acts.append(ACT_COURTIER_MOVE_BASE + m)
            acts.append(ACT_CONFIRM_SEAL_END)
        elif kind == PEND_CHOOSE_LIGHT_BLOCK:
            for r in range(3):
                if (params[2] & (1 << r)) != 0:
                    acts.append(ACT_CHOOSE_LIGHT_BLOCK_BASE + r)
        elif kind == PEND_CHOOSE_DAIMYO_SLOT:
            for s in range(3):
                if self.daimyo_slot_owner[s] < 0:
                    acts.append(ACT_CHOOSE_DAIMYO_BASE + s)
        elif kind == PEND_ACT_WARRIOR:
            for y in range(3):
                if self._is_warrior_yard_legal(p, y):
                    acts.append(ACT_ASSIGN_WARRIOR_BASE + y)
            acts.append(ACT_CONFIRM_SEAL_END)
        elif kind == PEND_CHOOSE_YARD_TILE_ORDER:
            acts.extend((ACT_YARD_ORDER_LEFT_FIRST, ACT_YARD_ORDER_RIGHT_FIRST))
        elif kind == PEND_ACT_GARDENER:
            for g in range(6):
                if self._is_gardener_slot_legal(p, g):
                    acts.append(ACT_ASSIGN_GARDENER_BASE + g)
            acts.append(ACT_CONFIRM_SEAL_END)
        elif kind == PEND_OPT_PLANT_GARDEN:
            g = params[0]
            if 0 <= g < 6:
                cid = self.garden_card_ids[g]
                if 1 <= cid <= 10 and ps.coins >= rd.GARDEN_CARDS[cid - 1][4]:
                    acts.append(ACT_PLANT_PAY)
            acts.append(ACT_PLANT_SKIP)
        elif kind == PEND_BONUS_PERSONAL_DOMAIN:
            for r in range(3):
                if ps.domain_row_used_bonus[r] == 0:
                    acts.append(ACT_BONUS_DOMAIN_BASE + r)
        elif kind == PEND_CHOOSE_CASTLE_DIE_TILE:
            filt = params[0]
            for s in range(NUM_CASTLE_DIE_SLOTS):
                if self._castle_die_tile_slot_target(s, filt) is not None:
                    acts.append(ACT_CHOOSE_DIE_TILE_BASE + s)
        elif kind == PEND_CHOOSE_ANY_LIGHT_BLOCK:
            for c in range(8):
                if self._any_light_block_slot_valid(c):
                    acts.append(ACT_CHOOSE_ANY_LIGHT_BASE + c)
        elif kind == PEND_EOR_CHOOSE_GARDEN:
            mask = params[0]
            for g in range(6):
                if (mask & (1 << g)) != 0:
                    acts.append(ACT_ASSIGN_GARDENER_BASE + g)
        elif kind == PEND_PASSAGE_CHECKPOINT:
            acts.append(ACT_PASSAGE_STOP)
            cost = params[2]
            if 1 <= cost <= 3 and ps.seals >= cost:
                acts.append(ACT_PASSAGE_STOP + cost)
        if self._is_inline_seal_exchange_frame(kind):
            for a in range(ACT_SEAL_TO_COIN, ACT_SEALS_TO_PEARL + 1):
                if self._can_do_seal_exchange(ps, a):
                    acts.append(a)
        return acts

    def _push_pending(self, kind: int, player: int, p0: int = 0, p1: int = 0, p2: int = 0) -> None:
        self.pending.append({"kind": kind, "player": player, "params": [p0, p1, p2]})

    def _pop_pending(self) -> Dict[str, object]:
        return self.pending.pop()

    def _reset_turn_locks(self, player: int) -> None:
        ps = self.players[player]
        ps.domain_row_used_die = [0, 0, 0]
        ps.domain_row_used_bonus = [0, 0, 0]
        ps.seal_exchange_flags = 0
        ps.seals_exchanged_this_turn = 0

    def _grant(self, ps: RefPlayerState, kind: int, amt: int) -> None:
        if amt == 0:
            return
        if kind == rd.EFF_FOOD:
            ps.food = _clamp(ps.food + amt, 0, MAX_RES)
        elif kind == rd.EFF_IRON:
            ps.iron = _clamp(ps.iron + amt, 0, MAX_RES)
        elif kind == rd.EFF_PEARL:
            ps.pearl = _clamp(ps.pearl + amt, 0, MAX_RES)
        elif kind == rd.EFF_COIN:
            ps.coins = max(0, ps.coins + amt)
        elif kind == rd.EFF_SEAL:
            ps.seals = _clamp(ps.seals + amt, 0, MAX_SEALS)
        elif kind == rd.EFF_VP:
            ps.vp_during_game += amt

    def _advance_passage(self, player: int, new_pos: int) -> None:
        clamped = _clamp(new_pos, 0, MAX_PASSAGE)
        ps = self.players[player]
        if clamped != ps.passage_pos:
            ps.passage_pos = clamped
            self.next_passage_prio += 1
            ps.passage_prio = self.next_passage_prio

    def _step_passage(self, player: int, steps: int) -> None:
        if steps <= 0:
            return
        ps = self.players[player]
        cur = ps.passage_pos
        rem = steps
        while rem > 0 and cur < MAX_PASSAGE:
            nxt = cur + 1
            cost = rd.PASSAGE_TRACK[nxt][2]
            if cost > 0:
                if cur != ps.passage_pos:
                    self._advance_passage(player, cur)
                if ps.seals < cost:
                    return
                self._push_pending(PEND_PASSAGE_CHECKPOINT, player, rem, nxt, cost)
                return
            cur = nxt
            rem -= 1
        if cur != ps.passage_pos:
            self._advance_passage(player, cur)

    def _push_effect(self, player: int, atom: Tuple[int, int]) -> None:
        kind, amt = atom
        if kind == rd.EFF_NONE or amt <= 0:
            return
        ps = self.players[player]
        if kind in (rd.EFF_FOOD, rd.EFF_IRON, rd.EFF_PEARL, rd.EFF_COIN, rd.EFF_SEAL, rd.EFF_VP):
            self._grant(ps, kind, amt)
            return
        if kind == rd.EFF_TIME:
            self._push_pending(PEND_PASSAGE_CHECKPOINT, player, amt, 0, 0)
        elif kind == rd.EFF_ANYRESOURCE:
            if ps.food < MAX_RES or ps.iron < MAX_RES or ps.pearl < MAX_RES:
                self._push_pending(PEND_GAIN_ANY_RESOURCE, player, amt)
        elif kind == rd.EFF_LANTERN:
            for _ in range(amt):
                self._push_pending(PEND_TRIGGER_LANTERNS, player)
        elif kind == rd.EFF_WELL:
            for _ in range(amt):
                self._push_pending(PEND_RESOLVE_WELL_TILE, player, 14, 0)
                self._push_pending(PEND_RESOLVE_WELL_TILE, player, 13, 1)
        elif kind == rd.EFF_COURTIER:
            self._push_pending(PEND_ACT_COURTIER, player, 0)
        elif kind == rd.EFF_GARDENER:
            self._push_pending(PEND_ACT_GARDENER, player)
        elif kind == rd.EFF_WARRIOR:
            self._push_pending(PEND_ACT_WARRIOR, player)
        elif kind == rd.EFF_PERSONALDOMAIN:
            self._push_pending(PEND_BONUS_PERSONAL_DOMAIN, player)
        elif kind == rd.EFF_CASTLEDIETILERED:
            self._push_pending(PEND_CHOOSE_CASTLE_DIE_TILE, player, rd.COLOR_RED)
        elif kind == rd.EFF_CASTLEDIETILEBLACK:
            self._push_pending(PEND_CHOOSE_CASTLE_DIE_TILE, player, rd.COLOR_BLACK)
        elif kind == rd.EFF_CASTLEDIETILEWHITE:
            self._push_pending(PEND_CHOOSE_CASTLE_DIE_TILE, player, rd.COLOR_WHITE)
        elif kind == rd.EFF_CASTLEDIETILEANY:
            self._push_pending(PEND_CHOOSE_CASTLE_DIE_TILE, player, rd.COLOR_ANY)
        elif kind == rd.EFF_ANYLIGHTBLOCK:
            self._push_pending(PEND_CHOOSE_ANY_LIGHT_BLOCK, player)

    def _exec_card_block(self, player: int, blk: Tuple[bool, int, Tuple[Tuple[int, int], Tuple[int, int]]]) -> None:
        is_dark, seal_cost, effects = blk
        ps = self.players[player]
        if is_dark and seal_cost > 0:
            if ps.seals < seal_cost:
                return
            self._push_pending(PEND_CONFIRM_SEAL_ACTION, player, effects[0][0], effects[0][1], seal_cost)
            return
        for ef in effects:
            if ef[0] in (rd.EFF_NONE, rd.EFF_FOOD, rd.EFF_IRON, rd.EFF_PEARL, rd.EFF_COIN, rd.EFF_SEAL, rd.EFF_VP):
                self._grant(ps, ef[0], ef[1])
        for ef in reversed(effects):
            if ef[0] not in (rd.EFF_NONE, rd.EFF_FOOD, rd.EFF_IRON, rd.EFF_PEARL, rd.EFF_COIN, rd.EFF_SEAL, rd.EFF_VP):
                self._push_effect(player, ef)

    def _activate_domain_row(self, player: int, row: int) -> None:
        ps = self.players[player]
        rdef = rd.PERSONAL_DOMAIN_ROWS[row]
        supply = ps.courtiers_supply if row == 0 else (ps.gardeners_supply if row == 1 else ps.warriors_supply)
        deployed = _clamp(MAX_CLAN - supply, 0, MAX_CLAN)
        self._grant(ps, rdef[4][0], rdef[4][1])
        lantern_cnt = 0
        for i in range(deployed):
            ek, ea = rdef[5][i]
            if ek == rd.EFF_LANTERN:
                lantern_cnt += ea
            else:
                self._grant(ps, ek, ea)
        if ps.action_card_kind != CARD_NONE and ps.action_card_id > 0:
            blk_idx = 0
            if ps.action_card_kind == CARD_STEWARD:
                blk_idx = row
            elif ps.action_card_kind == CARD_DIPLOMAT:
                blk_idx = rd.DIPLOMAT_CARDS[ps.action_card_id - 1][4][row]
            self._push_pending(PEND_RESOLVE_CARD_BLOCK, player, ps.action_card_kind, ps.action_card_id, blk_idx)
        for _ in range(lantern_cnt):
            self._push_pending(PEND_TRIGGER_LANTERNS, player)

    def _add_known_lantern(self, player: int, kind: int, cid: int) -> None:
        ps = self.players[player]
        if kind == CARD_DECREE:
            bit = 1 << (cid - 1)
            if (ps.decree_mask & bit) == 0:
                ps.decree_mask |= bit
                ps.lantern_counts[rd.DECREE_CARDS[cid - 1][1]] += 1
            return
        if kind == CARD_STARTING_RESOURCE:
            rew = rd.STARTING_RESOURCE_CARDS[cid - 1][4]
        elif kind == CARD_STARTING_ACTION:
            rew = rd.STARTING_ACTION_CARDS[cid - 1][4]
        elif kind == CARD_STEWARD:
            rew = rd.STEWARD_CARDS[cid - 1][5]
        elif kind == CARD_DIPLOMAT:
            rew = rd.DIPLOMAT_CARDS[cid - 1][6]
        else:
            return
        ps.lantern_counts[rew] += 1
        cls = _card_to_belief_class(kind, cid)
        if cls >= 0 and ps.lantern_card_count < 16:
            ps.lantern_public_cards[ps.lantern_card_count] = cls
            ps.lantern_card_count += 1

    def _enter_castle_room(self, player: int, to_room: int) -> None:
        ps = self.players[player]
        if rd.ROOM_STEWARD0 <= to_room <= rd.ROOM_STEWARD2:
            su = to_room - rd.ROOM_STEWARD0
            cid = self.steward_slots[su]
            rows = rd.STEWARD_CARDS[cid - 1][4]
            mask = sum((1 << r) for r in range(3) if not rows[r][0])
            if self.steward_deck_len > 0:
                if ps.action_card_kind != CARD_NONE and ps.action_card_id > 0:
                    self._add_known_lantern(player, ps.action_card_kind, ps.action_card_id)
                ps.action_card_kind = CARD_STEWARD
                ps.action_card_id = cid
                self.steward_slots[su] = 0
                self._push_pending(PEND_REFILL_CASTLE_ROOM, player, to_room)
            self._push_pending(PEND_CHOOSE_LIGHT_BLOCK, player, CARD_STEWARD, cid, mask)
        elif to_room in (rd.ROOM_DIPLOMAT0, rd.ROOM_DIPLOMAT1):
            du = to_room - rd.ROOM_DIPLOMAT0
            cid = self.diplomat_slots[du]
            light_blk = 1 if rd.DIPLOMAT_CARDS[cid - 1][3] == 0 else 0
            if self.diplomat_deck_len > 0:
                if ps.action_card_kind != CARD_NONE and ps.action_card_id > 0:
                    self._add_known_lantern(player, ps.action_card_kind, ps.action_card_id)
                ps.action_card_kind = CARD_DIPLOMAT
                ps.action_card_id = cid
                self.diplomat_slots[du] = 0
                self._push_pending(PEND_REFILL_CASTLE_ROOM, player, to_room)
            self._push_pending(PEND_RESOLVE_CARD_BLOCK, player, CARD_DIPLOMAT, cid, light_blk)
        elif to_room == rd.ROOM_DAIMYO:
            if any(o < 0 for o in self.daimyo_slot_owner):
                self._push_pending(PEND_CHOOSE_DAIMYO_SLOT, player)
            self._push_pending(PEND_TRIGGER_LANTERNS, player)

    def _trigger_garden_card(self, player: int, g_slot: int) -> None:
        cid = self.garden_card_ids[g_slot]
        gc = rd.GARDEN_CARDS[cid - 1]
        if gc[1] == 1:  # Rock
            self._push_effect(player, gc[5])
        else:
            self._push_pending(PEND_OPT_PLANT_GARDEN, player, g_slot, 0, 0)

    def _enqueue_next_eor_player(self) -> bool:
        n = self.num_players
        while self.eor_turn_idx < n:
            p = self.turn_order[self.eor_turn_idx]
            self.eor_turn_idx += 1
            if not (0 <= p < n):
                continue
            p_bit = 1 << p
            mask = 0
            cnt = 0
            single_slot = -1
            for g_slot in range(6):
                b = g_slot // 2
                if len(self.bridge_dice[b]) <= 0:
                    continue
                if (self.garden_occupants[g_slot] & p_bit) != 0:
                    mask |= (1 << g_slot)
                    single_slot = g_slot
                    cnt += 1
            if cnt == 1:
                cid = self.garden_card_ids[single_slot]
                ps = self.players[p]
                self._push_pending(PEND_END_ROUND_GARDEN, p, single_slot, p)
                if 1 <= cid <= 10 and rd.GARDEN_CARDS[cid - 1][5][0] == rd.EFF_SEAL and ps.seals >= 4:
                    self._push_pending(PEND_TURN_PRE_SEAL, p, 0)
                return True
            if cnt >= 2:
                self._push_pending(PEND_EOR_CHOOSE_GARDEN, p, mask, 0, 0)
                return True
        return False

    def _reorder_turn_order_from_passage(self) -> None:
        order = list(range(self.num_players))
        order.sort(key=lambda p: (-self.players[p].passage_pos, -self.players[p].passage_prio, p))
        self.turn_order = order + [-1] * (4 - self.num_players)

    def _seals_can_unlock_die(self, player: int) -> bool:
        ps = self.players[player]
        if ps.seals <= 0 or ps.coins >= 5:
            return False
        for b in range(3):
            b_dice = self.bridge_dice[b]
            cnt = len(b_dice)
            if cnt <= 0:
                continue
            for end_r in range(2):
                if end_r == 1 and cnt == 1:
                    continue
                dval = b_dice[-1] if end_r else b_dice[0]
                for sp in range(NUM_SPACES):
                    if sp < NUM_REG_SPACES:
                        if len(self.action_space_dice[sp]) >= self._reg_cap():
                            continue
                        if sp <= 2 and self._matching_room_row_mask(rd.ROOM_STEWARD0 + sp, b) == 0:
                            continue
                        if 3 <= sp <= 4 and self._matching_room_row_mask(rd.ROOM_DIPLOMAT0 + (sp - 3), b) == 0:
                            continue
                    elif sp >= 8:
                        row = sp - 8
                        if b != row or ps.domain_dice[row] != -1 or ps.domain_row_used_die[row] != 0:
                            continue
                    delta = dval - rd.ACTION_SPACE_BASE_VALUES[sp]
                    if ps.coins + delta < 0 <= ps.coins + ps.seals + delta:
                        return True
        return False

    def _begin_player_main_turn(self, player: int) -> None:
        self.current_player = player
        self._reset_turn_locks(player)
        self._push_pending(PEND_MAIN_PLACE_DIE, player)

    def compute_score_breakdown(self, player: int) -> List[int]:
        ps = self.players[player]
        s0 = ps.vp_during_game
        s1 = sum(self.courtiers_in_room[r][player] * rd.CASTLE_ROOM_ENDGAME_VP[r] for r in range(7))
        p_bit = 1 << player
        s2 = sum(
            rd.GARDEN_CARDS[self.garden_card_ids[g] - 1][3]
            for g in range(6)
            if (self.garden_occupants[g] & p_bit) != 0 and 1 <= self.garden_card_ids[g] <= 10
        )
        inner = sum(self.courtiers_in_room[r][player] for r in range(1, 7))
        w_war = 2 * self.yard_warriors[0][player] + self.yard_warriors[1][player] + self.yard_warriors[2][player]
        s3 = inner * w_war
        s4 = rd.PASSAGE_TRACK[ps.passage_pos][3]
        res_vp = lambda c: 2 if c >= 7 else (1 if c >= 3 else 0)
        s5 = max(0, ps.coins + ps.seals) // 5 + res_vp(ps.food) + res_vp(ps.iron) + res_vp(ps.pearl)
        return [s0, s1, s2, s3, s4, s5]

    def _finalize_endgame_scores(self) -> None:
        self.final_vp = [sum(self.compute_score_breakdown(p)) for p in range(self.num_players)]
        best = max((self.final_vp[p], self.players[p].passage_pos, self.players[p].passage_prio) for p in range(self.num_players))
        self.winner_mask = 0
        winners = []
        for p in range(self.num_players):
            if (self.final_vp[p], self.players[p].passage_pos, self.players[p].passage_prio) == best:
                self.winner_mask |= (1 << p)
                winners.append(p)
        self.winner = winners[0] if len(winners) == 1 else -1

    def _resolve_auto_pending(self) -> None:
        while not self.terminal:
            if self.pending:
                pf = self.pending[-1]
                kind, p, params = int(pf["kind"]), int(pf["player"]), pf["params"]
                ps = self.players[p]
                self.current_player = p
                if kind == PEND_NONE:
                    self._pop_pending()
                    continue
                if kind in (PEND_DRAFT_PICK_PAIR, PEND_MAIN_PLACE_DIE, PEND_CHOOSE_YARD_TILE_ORDER):
                    return
                if kind == PEND_CHOOSE_ANY_LIGHT_BLOCK:
                    if not any(self._any_light_block_slot_valid(c) for c in range(8)):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_GAIN_ANY_RESOURCE:
                    if params[0] <= 0 or not (ps.food < MAX_RES or ps.iron < MAX_RES or ps.pearl < MAX_RES):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_TURN_PRE_SEAL:
                    if not self._has_any_seal_exchange(ps):
                        is_pre = (params[0] == 1)
                        self._pop_pending()
                        if is_pre:
                            ps.seal_exchange_flags |= SEAL_FLAG_DONE_PRE_DIE
                            self._push_pending(PEND_MAIN_PLACE_DIE, p)
                        continue
                    return
                if kind == PEND_TRIGGER_LANTERNS:
                    self._pop_pending()
                    lc = ps.lantern_counts
                    self._grant(ps, rd.EFF_FOOD, lc[rd.LANTERN_FOOD])
                    self._grant(ps, rd.EFF_IRON, lc[rd.LANTERN_IRON])
                    self._grant(ps, rd.EFF_PEARL, lc[rd.LANTERN_PEARL])
                    self._grant(ps, rd.EFF_COIN, lc[rd.LANTERN_COIN])
                    self._grant(ps, rd.EFF_SEAL, lc[rd.LANTERN_SEAL])
                    self._grant(ps, rd.EFF_VP, lc[rd.LANTERN_VP])
                    if lc[rd.LANTERN_TIME] > 0:
                        self._step_passage(p, lc[rd.LANTERN_TIME])
                    continue
                if kind == PEND_CHOOSE_MATCHING_ROW:
                    mask = params[1]
                    if mask == 0:
                        self._pop_pending()
                        continue
                    if (mask & (mask - 1)) == 0:
                        self._pop_pending()
                        row = (mask & -mask).bit_length() - 1
                        room = params[0]
                        saved_cid = params[2]
                        if rd.ROOM_STEWARD0 <= room <= rd.ROOM_STEWARD2:
                            cid = saved_cid if saved_cid > 0 else self.steward_slots[room - rd.ROOM_STEWARD0]
                            self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, CARD_STEWARD, cid, row)
                        else:
                            cid = saved_cid if saved_cid > 0 else self.diplomat_slots[room - rd.ROOM_DIPLOMAT0]
                            self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, CARD_DIPLOMAT, cid, row)
                        continue
                    return
                if kind == PEND_RESOLVE_CARD_BLOCK:
                    self._pop_pending()
                    ck, cid, blk = params
                    if ck == CARD_STARTING_ACTION and 1 <= cid <= 3:
                        self._push_effect(p, rd.STARTING_ACTION_CARDS[cid - 1][3])
                    elif ck == CARD_STEWARD and 1 <= cid <= 15 and 0 <= blk < 3:
                        self._exec_card_block(p, rd.STEWARD_CARDS[cid - 1][4][blk])
                    elif ck == CARD_DIPLOMAT and 1 <= cid <= 12 and 0 <= blk < 2:
                        self._exec_card_block(p, rd.DIPLOMAT_CARDS[cid - 1][5][blk])
                    continue
                if kind == PEND_CONFIRM_SEAL_ACTION:
                    if ps.seals < params[2]:
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_CHOOSE_CLAN_ACTION:
                    m = params[0]
                    ok = (((m & 1) and self._clan_playable_or_unlockable(p, rd.CLAN_COURTIER)) or
                          ((m & 2) and self._clan_playable_or_unlockable(p, rd.CLAN_GARDENER)) or
                          ((m & 4) and self._clan_playable_or_unlockable(p, rd.CLAN_WARRIOR)))
                    if not ok:
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_RESOLVE_WELL_TILE:
                    self._pop_pending()
                    if params[1] != 0:
                        self._grant(ps, rd.EFF_SEAL, 1)
                    s_idx = params[0]
                    if 0 <= s_idx < 15:
                        tid = self.die_tile_ids[s_idx]
                        if 1 <= tid <= 15:
                            self._push_effect(p, rd.DIE_TILES[tid - 1][2])
                    continue
                if kind in (PEND_ACT_COURTIER, PEND_ACT_WARRIOR, PEND_ACT_GARDENER, PEND_OPT_PLANT_GARDEN):
                    if kind == PEND_ACT_COURTIER:
                        has_opt = any(self._is_courtier_move_legal(p, m, params[0]) for m in range(17))
                    elif kind == PEND_ACT_WARRIOR:
                        has_opt = any(self._is_warrior_yard_legal(p, y) for y in range(3))
                    elif kind == PEND_ACT_GARDENER:
                        has_opt = any(self._is_gardener_slot_legal(p, g) for g in range(6))
                    else:
                        g = params[0]
                        has_opt = (0 <= g < 6 and 1 <= self.garden_card_ids[g] <= 10 and ps.coins >= rd.GARDEN_CARDS[self.garden_card_ids[g] - 1][4])
                    if not has_opt and not self._seals_can_unlock_option(kind, p, params):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_CHOOSE_LIGHT_BLOCK:
                    if params[2] == 0:
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_CHOOSE_DAIMYO_SLOT:
                    if not any(o < 0 for o in self.daimyo_slot_owner):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_RESOLVE_YARD_TILE:
                    self._pop_pending()
                    ys = params[0]
                    if 0 <= ys < 4:
                        tid = self.yard_tile_ids[ys]
                        if 1 <= tid <= 8:
                            yt = rd.YARD_TILES[tid - 1]
                            self._push_effect(p, yt[1] if self.yard_tile_sides[ys] == 0 else yt[2])
                    continue
                if kind == PEND_BONUS_PERSONAL_DOMAIN:
                    if params[0] == 1:
                        row = params[1]
                        self._pop_pending()
                        self._activate_domain_row(p, row)
                        continue
                    if all(ps.domain_row_used_bonus[r] != 0 for r in range(3)):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_CHOOSE_CASTLE_DIE_TILE:
                    filt = params[0]
                    if not any(self._castle_die_tile_slot_target(s, filt) is not None for s in range(NUM_CASTLE_DIE_SLOTS)):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_PASSAGE_CHECKPOINT:
                    if params[1] == 0:
                        steps = params[0]
                        self._pop_pending()
                        self._step_passage(p, steps)
                        continue
                    if ps.seals < params[2]:
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_TURN_END_SEAL:
                    if not self._has_any_seal_exchange(ps):
                        self._pop_pending()
                        continue
                    return
                if kind == PEND_END_ROUND_GARDEN:
                    self._pop_pending()
                    self._trigger_garden_card(params[1], params[0])
                    continue
                if kind == PEND_EOR_CHOOSE_GARDEN:
                    mask = params[0]
                    cnt = mask.bit_count()
                    if cnt <= 0:
                        self._pop_pending()
                        continue
                    if cnt == 1:
                        self._pop_pending()
                        single_slot = (mask & -mask).bit_length() - 1
                        cid = self.garden_card_ids[single_slot]
                        self._push_pending(PEND_END_ROUND_GARDEN, p, single_slot, p)
                        if 1 <= cid <= 10 and rd.GARDEN_CARDS[cid - 1][5][0] == rd.EFF_SEAL and ps.seals >= 4:
                            self._push_pending(PEND_TURN_PRE_SEAL, p, 0)
                        continue
                    return
                if kind == PEND_REFILL_CASTLE_ROOM:
                    self._pop_pending()
                    room = params[0]
                    if rd.ROOM_STEWARD0 <= room <= rd.ROOM_STEWARD2:
                        su = room - rd.ROOM_STEWARD0
                        if self.steward_slots[su] == 0 and self.steward_deck_len > 0:
                            self.steward_deck_len -= 1
                    elif room in (rd.ROOM_DIPLOMAT0, rd.ROOM_DIPLOMAT1):
                        du = room - rd.ROOM_DIPLOMAT0
                        if self.diplomat_slots[du] == 0 and self.diplomat_deck_len > 0:
                            self.diplomat_deck_len -= 1
                    continue
            # Pending stack is empty
            if self.phase == PHASE_DRAFT:
                self.draft_step += 1
                if self.draft_step < self.num_players:
                    next_p = self.turn_order[self.num_players - 1 - self.draft_step]
                    self.current_player = next_p
                    self._push_pending(PEND_DRAFT_PICK_PAIR, next_p)
                    continue
                for k in range(self.num_players + 1):
                    if self.draft_pairs[k]["taken_by"] == -1:
                        self.draft_pairs[k]["taken_by"] = -2
                self.phase = PHASE_MAIN
                self.turns_taken_in_round = 0
                self._begin_player_main_turn(self.turn_order[0])
                continue
            if self.phase == PHASE_MAIN:
                owner = self.turn_order[self.turns_taken_in_round % self.num_players]
                ops = self.players[owner]
                if (ops.seal_exchange_flags & SEAL_FLAG_IN_END_PHASE) == 0:
                    ops.seal_exchange_flags |= SEAL_FLAG_IN_END_PHASE
                    if self._has_any_seal_exchange(ops):
                        self._push_pending(PEND_TURN_END_SEAL, owner)
                        continue
                self.turns_taken_in_round += 1
                if self.turns_taken_in_round < 3 * self.num_players:
                    next_p = self.turn_order[self.turns_taken_in_round % self.num_players]
                    self._begin_player_main_turn(next_p)
                    continue
                self.phase = PHASE_EOR
                self._reorder_turn_order_from_passage()
                self.eor_bridge_idx = 0
                self.eor_turn_idx = 0
                self.eor_garden_sub = 0
                for i in range(self.num_players):
                    self._reset_turn_locks(i)
                continue
            if self.phase == PHASE_EOR:
                if self.round < 3 and self._enqueue_next_eor_player():
                    continue
                if self.round < 3:
                    self.action_space_dice = [[] for _ in range(NUM_REG_SPACES)]
                    self.well_dice = []
                    for i in range(self.num_players):
                        self.players[i].domain_dice = [-1, -1, -1]
                    self.round += 1
                    self.turns_taken_in_round = 0
                    self.eor_bridge_idx = 0
                    self.eor_turn_idx = 0
                    self.eor_garden_sub = 0
                    self.bridge_dice = [[], [], []]
                    self.phase = PHASE_MAIN
                    self.current_player = self.turn_order[0]
                    return  # wait for sync_random_reveals(post_d) for new round dice
                self.phase = PHASE_GAMEOVER
                self.terminal = True
                self._finalize_endgame_scores()
                return

    def _exec_seal_exchange(self, ps: RefPlayerState, act: int) -> None:
        if act == ACT_SEAL_TO_COIN:
            self._grant(ps, rd.EFF_SEAL, -1)
            self._grant(ps, rd.EFF_COIN, 1)
        elif act == ACT_SEALS_TO_FOOD:
            self._grant(ps, rd.EFF_SEAL, -2)
            self._grant(ps, rd.EFF_FOOD, 1)
        elif act == ACT_SEALS_TO_IRON:
            self._grant(ps, rd.EFF_SEAL, -2)
            self._grant(ps, rd.EFF_IRON, 1)
        elif act == ACT_SEALS_TO_PEARL:
            self._grant(ps, rd.EFF_SEAL, -2)
            self._grant(ps, rd.EFF_PEARL, 1)
        else:
            raise ValueError(f"Illegal seal exchange: {act}")

    def apply_action(self, action: int) -> None:
        if self.terminal or not self.pending:
            raise RuntimeError("Cannot apply action: terminal or no pending frame")
        pf = self.pending[-1]
        kind, p, params = int(pf["kind"]), int(pf["player"]), pf["params"]
        ps = self.players[p]
        if self._is_inline_seal_exchange_frame(kind) and ACT_SEAL_TO_COIN <= action <= ACT_SEALS_TO_PEARL:
            assert self._can_do_seal_exchange(ps, action)
            self._exec_seal_exchange(ps, action)
            ps.seals_exchanged_this_turn += 1
            if kind == PEND_MAIN_PLACE_DIE:
                ps.seal_exchange_flags |= SEAL_FLAG_USED_PRE_DIE
            self._resolve_auto_pending()
            return

        if kind == PEND_DRAFT_PICK_PAIR:
            k = action - ACT_DRAFT_BASE
            dp = self.draft_pairs[k]
            assert dp["taken_by"] == -1
            self._pop_pending()
            dp["taken_by"] = p
            rc_id = dp["res_card_id"]
            if 1 <= rc_id <= 9:
                rc = rd.STARTING_RESOURCE_CARDS[rc_id - 1]
                for ef in rc[2]:
                    if ef[0] in (rd.EFF_NONE, rd.EFF_FOOD, rd.EFF_IRON, rd.EFF_PEARL, rd.EFF_COIN, rd.EFF_SEAL, rd.EFF_VP):
                        self._grant(ps, ef[0], ef[1])
                for ef in reversed(rc[2]):
                    if ef[0] not in (rd.EFF_NONE, rd.EFF_FOOD, rd.EFF_IRON, rd.EFF_PEARL, rd.EFF_COIN, rd.EFF_SEAL, rd.EFF_VP):
                        self._push_effect(p, ef)
                if rc[3] != DECREE_NONE:
                    self._add_known_lantern(p, CARD_DECREE, rc[3])
                self._add_known_lantern(p, CARD_STARTING_RESOURCE, rc_id)
            ac_id = dp["act_card_id"]
            if 1 <= ac_id <= 3:
                ps.action_card_kind = CARD_STARTING_ACTION
                ps.action_card_id = ac_id
        elif kind == PEND_GAIN_ANY_RESOURCE:
            if action == ACT_GAIN_FOOD and ps.food < MAX_RES:
                self._grant(ps, rd.EFF_FOOD, 1)
            elif action == ACT_GAIN_IRON and ps.iron < MAX_RES:
                self._grant(ps, rd.EFF_IRON, 1)
            elif action == ACT_GAIN_PEARL and ps.pearl < MAX_RES:
                self._grant(ps, rd.EFF_PEARL, 1)
            else:
                raise ValueError(f"Illegal gain resource: {action}")
            params[0] -= 1
            if params[0] <= 0:
                self._pop_pending()
        elif kind in (PEND_TURN_PRE_SEAL, PEND_TURN_END_SEAL):
            if action == ACT_CONFIRM_SEAL_END:
                is_pre = (kind == PEND_TURN_PRE_SEAL and params[0] == 1)
                self._pop_pending()
                if is_pre:
                    ps.seal_exchange_flags |= SEAL_FLAG_DONE_PRE_DIE
                    self._push_pending(PEND_MAIN_PLACE_DIE, p)
            else:
                assert self._can_do_seal_exchange(ps, action)
                self._exec_seal_exchange(ps, action)
                ps.seals_exchanged_this_turn += 1
                if kind == PEND_TURN_PRE_SEAL and params[0] == 1:
                    ps.seal_exchange_flags |= SEAL_FLAG_USED_PRE_DIE
        elif kind == PEND_MAIN_PLACE_DIE:
            rel = action - ACT_PLACE_DIE_BASE
            sp = rel % NUM_SPACES
            be = rel // NUM_SPACES
            end_r, b = be & 1, be >> 1
            from_right = (end_r != 0)
            ok, delta = self._can_place_die(p, b, from_right, sp)
            assert ok, f"Illegal die placement: {action}"
            self._pop_pending()
            ps.seal_exchange_flags |= SEAL_FLAG_PLACED_DIE
            self._grant(ps, rd.EFF_COIN, delta)
            b_cnt = len(self.bridge_dice[b])
            dval = self.bridge_dice[b].pop(-1 if from_right else 0)
            if b_cnt == 2:
                if not from_right:
                    self.bridge_single_right_mask |= (1 << b)
                else:
                    self.bridge_single_right_mask &= ~(1 << b)
            elif b_cnt == 1:
                self.bridge_single_right_mask &= ~(1 << b)
            die_enc = _encode_die(b, dval)
            if sp < NUM_REG_SPACES:
                self.action_space_dice[sp].append(die_enc)
                if sp <= 2:
                    room = rd.ROOM_STEWARD0 + sp
                    cid = self.steward_slots[room - rd.ROOM_STEWARD0]
                    self._push_pending(PEND_CHOOSE_MATCHING_ROW, p, room, self._matching_room_row_mask(room, b), cid)
                elif sp <= 4:
                    room = rd.ROOM_DIPLOMAT0 + (sp - 3)
                    cid = self.diplomat_slots[room - rd.ROOM_DIPLOMAT0]
                    self._push_pending(PEND_CHOOSE_MATCHING_ROW, p, room, self._matching_room_row_mask(room, b), cid)
                elif sp == 5:
                    self._push_pending(PEND_CHOOSE_CLAN_ACTION, p, 1 | 2)
                else:
                    self._push_pending(PEND_CHOOSE_CLAN_ACTION, p, 1 | 4)
            elif sp == 7:
                self.well_dice.append(die_enc)
                self._push_effect(p, (rd.EFF_WELL, 1))
            else:
                row = sp - 8
                ps.domain_dice[row] = die_enc
                ps.domain_row_used_die[row] = 1
                if not from_right:
                    self._push_pending(PEND_BONUS_PERSONAL_DOMAIN, p, 1, row)
                else:
                    self._activate_domain_row(p, row)
            if not from_right:
                self._push_pending(PEND_TRIGGER_LANTERNS, p)
        elif kind == PEND_CHOOSE_MATCHING_ROW:
            row = action - ACT_CHOOSE_MATCHING_ROW_BASE
            assert 0 <= row < 3 and (params[1] & (1 << row)) != 0
            rem_mask = params[1] & ~(1 << row)
            saved_cid = params[2]
            self._pop_pending()
            room = params[0]
            if rem_mask != 0:
                self._push_pending(PEND_CHOOSE_MATCHING_ROW, p, room, rem_mask, saved_cid)
            if rd.ROOM_STEWARD0 <= room <= rd.ROOM_STEWARD2:
                cid = saved_cid if saved_cid > 0 else self.steward_slots[room - rd.ROOM_STEWARD0]
                self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, CARD_STEWARD, cid, row)
            else:
                cid = saved_cid if saved_cid > 0 else self.diplomat_slots[room - rd.ROOM_DIPLOMAT0]
                self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, CARD_DIPLOMAT, cid, row)
        elif kind == PEND_CONFIRM_SEAL_ACTION:
            if action == ACT_SKIP_SEAL_ACTION:
                self._pop_pending()
            elif action == ACT_PAY_SEAL_ACTION and ps.seals >= params[2]:
                self._pop_pending()
                self._grant(ps, rd.EFF_SEAL, -params[2])
                self._push_effect(p, (params[0], params[1]))
            else:
                raise ValueError(f"Illegal seal action confirm: {action}")
        elif kind == PEND_CHOOSE_CLAN_ACTION:
            clan = rd.CLAN_COURTIER if action == ACT_CHOOSE_COURTIER else (rd.CLAN_WARRIOR if action == ACT_CHOOSE_WARRIOR else rd.CLAN_GARDENER)
            self._pop_pending()
            if clan == rd.CLAN_COURTIER:
                self._push_pending(PEND_ACT_COURTIER, p, 0)
            elif clan == rd.CLAN_WARRIOR:
                self._push_pending(PEND_ACT_WARRIOR, p)
            else:
                self._push_pending(PEND_ACT_GARDENER, p)
        elif kind == PEND_ACT_COURTIER:
            if action == ACT_CONFIRM_SEAL_END:
                self._pop_pending()
                self._resolve_auto_pending()
                return
            m = action - ACT_COURTIER_MOVE_BASE
            assert self._is_courtier_move_legal(p, m, params[0])
            mv = rd.COURTIER_MOVES[m]
            if m == 0:
                self._grant(ps, rd.EFF_COIN, -mv[4])
                ps.courtiers_supply -= 1
                self.courtiers_in_room[rd.ROOM_GATE][p] += 1
                params[0] |= COURTIER_FLAG_AUDIENCE_DONE
                params[2] = 0
            else:
                self._grant(ps, rd.EFF_PEARL, -mv[5])
                self.courtiers_in_room[mv[1]][p] -= 1
                self.courtiers_in_room[mv[2]][p] += 1
                params[0] |= COURTIER_FLAG_CLIMB_DONE
                params[2] = 0
                self._enter_castle_room(p, mv[2])
        elif kind == PEND_CHOOSE_LIGHT_BLOCK:
            blk = action - ACT_CHOOSE_LIGHT_BLOCK_BASE
            assert 0 <= blk < 3 and (params[2] & (1 << blk)) != 0
            self._pop_pending()
            self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, params[0], params[1], blk)
        elif kind == PEND_CHOOSE_DAIMYO_SLOT:
            s = action - ACT_CHOOSE_DAIMYO_BASE
            assert 0 <= s < 3 and self.daimyo_slot_owner[s] < 0
            self._pop_pending()
            self.daimyo_slot_owner[s] = p
            if 1 <= self.daimyo_card_id <= 9:
                self._push_effect(p, rd.DAIMYO_CARDS[self.daimyo_card_id - 1][1][s])
        elif kind == PEND_ACT_WARRIOR:
            if action == ACT_CONFIRM_SEAL_END:
                self._pop_pending()
                self._resolve_auto_pending()
                return
            y = action - ACT_ASSIGN_WARRIOR_BASE
            assert self._is_warrior_yard_legal(p, y)
            self._pop_pending()
            yd = rd.TRAINING_YARDS[y]
            self._grant(ps, rd.EFF_IRON, -yd[2])
            ps.warriors_supply -= 1
            self.yard_warriors[y][p] += 1
            if yd[4] == 2:
                self._push_pending(PEND_CHOOSE_YARD_TILE_ORDER, p, y)
            elif yd[4] == 1:
                self._push_pending(PEND_RESOLVE_YARD_TILE, p, yd[5][0])
        elif kind == PEND_CHOOSE_YARD_TILE_ORDER:
            y = params[0]
            yd = rd.TRAINING_YARDS[y]
            self._pop_pending()
            if action == ACT_YARD_ORDER_LEFT_FIRST:
                self._push_pending(PEND_RESOLVE_YARD_TILE, p, yd[5][1])
                self._push_pending(PEND_RESOLVE_YARD_TILE, p, yd[5][0])
            else:
                self._push_pending(PEND_RESOLVE_YARD_TILE, p, yd[5][0])
                self._push_pending(PEND_RESOLVE_YARD_TILE, p, yd[5][1])
        elif kind == PEND_ACT_GARDENER:
            if action == ACT_CONFIRM_SEAL_END:
                self._pop_pending()
                self._resolve_auto_pending()
                return
            g = action - ACT_ASSIGN_GARDENER_BASE
            assert self._is_gardener_slot_legal(p, g)
            self._pop_pending()
            self._grant(ps, rd.EFF_FOOD, -rd.GARDEN_CARDS[self.garden_card_ids[g] - 1][2])
            ps.gardeners_supply -= 1
            self.garden_occupants[g] |= (1 << p)
            self._trigger_garden_card(p, g)
        elif kind == PEND_OPT_PLANT_GARDEN:
            g = params[0]
            gc = rd.GARDEN_CARDS[self.garden_card_ids[g] - 1]
            if action == ACT_PLANT_SKIP:
                self._pop_pending()
            elif action == ACT_PLANT_PAY and ps.coins >= gc[4]:
                self._pop_pending()
                self._grant(ps, rd.EFF_COIN, -gc[4])
                self._push_effect(p, gc[5])
            else:
                raise ValueError(f"Illegal plant garden action: {action}")
        elif kind == PEND_BONUS_PERSONAL_DOMAIN:
            r = action - ACT_BONUS_DOMAIN_BASE
            assert 0 <= r < 3 and ps.domain_row_used_bonus[r] == 0
            self._pop_pending()
            ps.domain_row_used_bonus[r] = 1
            self._activate_domain_row(p, r)
        elif kind == PEND_CHOOSE_CASTLE_DIE_TILE:
            s = action - ACT_CHOOSE_DIE_TILE_BASE
            target = self._castle_die_tile_slot_target(s, params[0])
            assert target is not None
            self._pop_pending()
            self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, target[0], target[1], target[2])
        elif kind == PEND_CHOOSE_ANY_LIGHT_BLOCK:
            c = action - ACT_CHOOSE_ANY_LIGHT_BASE
            assert self._any_light_block_slot_valid(c)
            self._pop_pending()
            room, blk = _decode_any_light_block_slot(c, self.steward_slots, self.diplomat_slots)
            if rd.ROOM_STEWARD0 <= room <= rd.ROOM_STEWARD2:
                self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, CARD_STEWARD, self.steward_slots[room - rd.ROOM_STEWARD0], blk)
            else:
                self._push_pending(PEND_RESOLVE_CARD_BLOCK, p, CARD_DIPLOMAT, self.diplomat_slots[room - rd.ROOM_DIPLOMAT0], blk)
        elif kind == PEND_EOR_CHOOSE_GARDEN:
            g = action - ACT_ASSIGN_GARDENER_BASE
            assert 0 <= g < 6 and (params[0] & (1 << g)) != 0
            rem_mask = params[0] & ~(1 << g)
            if rem_mask != 0:
                params[0] = rem_mask
            else:
                self._pop_pending()
            self._trigger_garden_card(p, g)
        elif kind == PEND_PASSAGE_CHECKPOINT:
            rem, gate_pos, cost = params
            if action == ACT_PASSAGE_STOP:
                self._pop_pending()
            elif 1 <= cost <= 3 and action == ACT_PASSAGE_STOP + cost and ps.seals >= cost:
                self._pop_pending()
                self._grant(ps, rd.EFF_SEAL, -cost)
                self._advance_passage(p, gate_pos)
                if rem - 1 > 0:
                    self._step_passage(p, rem - 1)
            else:
                raise ValueError(f"Illegal passage checkpoint action: {action}")
        else:
            raise RuntimeError(f"Unexpected pending kind: {kind}")

        self._resolve_auto_pending()
