#!/usr/bin/env python3
"""Two-Layer Field-Level Shadow Replay Auditor for DinoBoard C++ `arknova_mw`
against real BGA 2-player Marine Worlds replays (`arknova-{full,logs}-*.json`).

Layer 1 — Turn-Level & Break-Level Full-Field Diff:
  At the start of every turn (and across every break), loads BGA's exact omniscient
  ground-truth state into the C++ engine, pre-stacks all cards revealed/drawn during
  the turn onto C++ `deck` / `final_deck`, translates every BGA player decision into
  C++ options and applies them, then diffs ALL state fields at turn-end / break-end:
    - Player numerics: money, appeal, conservation, reputation, xtokens, hand_size,
      tucked_count
    - Action zone: slots (1-5 order), upgraded, action_tokens (venom/constriction/multiplier)
    - Association & board: workers, workers_out, partner_zoos, universities, tokens
      (map conservation tokens), buildings (kind/size/cells/occupied), housing,
      zoo_cards, card_tokens
    - Public & Marine Worlds: display (6 cards), display_marks, projects (base + played),
      project_tokens, break_pos, bonus_tiles, gray_tiles, rep_bonus_tile,
      camouflage_left, donations, hand_plus1

Layer 2 — Step-Level State Machine & Option Audit:
  Uses BGA `gameStateChange` (mapping state id -> name via `gamedatas.gamestates`)
  to audit every interactive step:
    - BGA state name vs C++ `stack[-1].kind` alignment & active player check
    - Multi-trigger resolution order differences (e.g. P134, ab_reef, act_animals_bonus)
    - C++ dead/extra frames not auto-popped when BGA moved on
    - BGA states pruned/skipped by C++
    - Exact BGA player choice missing from C++ `external_options()` (legality bugs)

Usage:
  PYTHONPATH=. .venv-train/bin/python tests/arknova/audit_bga_shadow.py \
      [--dumps-dir /mnt/d/cursor/bga-dinoboard/bridge/dumps] [--limit 0] [--tid TID]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/mnt/d/cursor/bga-dinoboard")
sys.path.insert(0, "/home/administrator/DinoBoard")

from bridge import arknova as an
from bridge import arknova_specs as specs
from bridge.arknova_state import (
    ACTIONS,
    BUILDING_KINDS,
    CONTINENTS,
    UNIQUE_BUILDINGS,
    UNIVERSITIES,
    building_cells,
    card_number,
    convert,
)
from bridge.arknova_track import Tracker

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

PLAN2_OUTDOOR = {(5, 1)}
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]

BGA_GRAY_MEEPLE_BITS = {
    "bonus-sponsor-gray": 0,
    "bonus-ignore-conditions": 1,
    "bonus-extra-shift": 2,
    "bonus-icon": 3,
    "sponsor_gray": 0,
    "ignore3": 1,
    "extra_shift": 2,
    "wild_icon": 3,
}

BGA_BONUS_TILE_TO_DINO = {
    "Fac": "university",
    "Partner-Zoo": "partner_zoo",
    "size-3": "enclosure3",
    "bonus-sponsor": "sponsor",
    "take-in-range-or-deck": "cards3",
    "xtoken": "xtoken3",
    "money": "money10",
    "reputation": "reputation2",
    "Multiplier": "multiplier",
    "bonus-increased-hand": "hand_plus1",
    "bonus-sponsor-gray": "sponsor_gray",
    "bonus-ignore-conditions": "ignore3",
    "bonus-extra-shift": "extra_shift",
    "bonus-icon": "wild_icon",
    "bonus-kiosk-pavilion": "posturing3",
    "bonus-scoring-cards": "adapt3",
}

BGA_ACTION_RE = re.compile(r"^(Animals|Build|Cards|Association|Sponsors)")

AUTO_BGA_STATES = frozenset({
    "turnAction", "beforeStartOfTurn", "cleanup", "confirmTurn", "confirmPartialTurn",
    "multiactiveBreak", "breakRefill", "breakIncome", "breakFinish", "resolveStack",
    "preEndOfGame", "gameEnd", "advanceBreak",
})

EXTRA_STATE_FRAMES: dict[str, frozenset[str]] = {
    "chooseActionCard": frozenset({"turn", "extra_action", "multiplier_repeat"}),
    "animals": frozenset({"act_animals", "act_animals_bonus"}),
    "sponsors": frozenset({"act_sponsors", "act_sponsors_bonus"}),
    "cards": frozenset({"act_cards", "act_cards_clever"}),
    "association": frozenset({"act_association"}),
    "build": frozenset({"act_build", "free_build", "sponsor_building", "act_build_extra"}),
    "breakDiscard": frozenset({"discard_hand"}),
    "discard": frozenset({"discard_hand"}),
    "effectPilfering": frozenset({"ab_pilfer", "ab_pilfer_pick"}),
    "effectPilferingExecute": frozenset({"ab_pilfer_pick", "ab_pilfer"}),
    "useKeptBonus": frozenset({"turn", "extra_action", "paid_sponsor", "ab_extra_shift", "act_animals", "act_association"}),
    "release": frozenset({"act_association"}),
    "effectSymbiosis": frozenset({"ab_symbiosis"}),
    "effectSymbiosisChooseEffect": frozenset({"ab_symbiosis"}),
    "effectReef": frozenset({"ab_reef"}),
    "resolveChoice": frozenset({
        "conservation_tile", "rep_bonus_tile", "upgrade_or_worker", "ab_archaeologist",
        "ab_reef", "act_animals_bonus", "act_sponsors_bonus", "act_build_extra",
        "ab_glide_bonus", "ab_trade", "act_animals", "act_sponsors", "act_build",
        "act_cards", "act_association", "free_build", "sponsor_building",
        "ab_snap", "take_card", "upgrade", "gain_partner_zoo", "gain_university",
        "clever", "place_multiplier", "ab_dig", "ab_pouch", "ab_sun", "ab_boost",
        "ab_mark", "ab_shark", "ab_glide", "ab_extra_shift", "ab_store",
        "ab_cut_down", "ab_increase_size", "ab_recon_remove", "ab_recon_place",
        "ab_symbiosis", "ab_expedition", "ab_scuba", "ab_search_pet",
        "ab_hunter", "ab_pick", "ab_resist", "ab_project", "ab_pilfer",
        "ab_pilfer_pick", "ab_hypnosis_pick", "paid_sponsor", "person_sponsor",
        "okapi_stable", "discard_final", "discard_hand", "move_animals",
        "continent_marker", "waza_kind", "extra_action", "multiplier_repeat",
    }),
}


def bga_state_aligned(bga_state: str, cpp_frame: str) -> bool:
    if bga_state in EXTRA_STATE_FRAMES:
        return cpp_frame in EXTRA_STATE_FRAMES[bga_state]
    sp = specs.get_spec(bga_state)
    if sp is not None and sp.dino_frames:
        return cpp_frame in sp.dino_frames
    return False


def base_action_name(bga_type: str) -> str | None:
    m = BGA_ACTION_RE.match(str(bga_type or ""))
    return ACTIONS.get(m.group(1)) if m else None


def fix_plan2_extra(sd: dict[str, Any]) -> None:
    if sd.get("map") in ("plan2", "plan2a"):
        for pl in sd["players"]:
            for b in pl["buildings"]:
                if b["kind"] == "enclosure" and b.get("extra_size", 0) == 0:
                    if any((q + dq, r + dr) in PLAN2_OUTDOOR for q, r in b["cells"] for dq, dr in DIRS):
                        b["extra_size"] = 2


def safe_card_num(cid: Any) -> str | None:
    try:
        return card_number(cid)
    except Exception:
        return None


def norm_cells(cells: list[Any]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((int(c[0]), int(c[1])) for c in cells))


def is_base_project_num(num: str) -> bool:
    n = int(num)
    return (101 <= n <= 112) or n == 133


def is_final_num(num: str) -> bool:
    n = int(num)
    return 1 <= n <= 17


# ---------------------------------------------------------------------------
# Packet Grouping
# ---------------------------------------------------------------------------

class MovePacket:
    __slots__ = ("move_id", "table_notifs", "player_notifs")

    def __init__(self, move_id: Any):
        self.move_id = move_id
        self.table_notifs: list[dict[str, Any]] = []
        self.player_notifs: dict[str, list[dict[str, Any]]] = defaultdict(list)


def group_gamelogs(gamelogs: list[dict[str, Any]]) -> list[MovePacket]:
    moves: list[MovePacket] = []
    cur: MovePacket | None = None
    for pkt in gamelogs:
        mid = pkt.get("move_id")
        ch = str(pkt.get("channel") or "")
        if cur is None or cur.move_id != mid:
            cur = MovePacket(mid)
            moves.append(cur)
        data = [n for n in (pkt.get("data") or []) if isinstance(n, dict)]
        if ch.startswith("/table/"):
            cur.table_notifs.extend(data)
        elif ch.startswith("/player/p"):
            pid = ch.split("/player/p", 1)[1]
            cur.player_notifs[pid].extend(data)
        else:
            cur.table_notifs.extend(data)
    return moves


# ---------------------------------------------------------------------------
# Omniscient BGA Ground-Truth Replay Tracker
# ---------------------------------------------------------------------------

class BgaReplayTracker:
    """Omniscient tracker over BGA replay packets (both players' private hands + exact counters)."""

    def __init__(self, gd: dict[str, Any], card_data: dict[str, Any], map_cells: dict[str, Any], map_infos: dict[str, Any]):
        self.gd = gd
        self.card_data = card_data
        self.map_cells = map_cells
        self.map_infos = map_infos
        self.gs_map: dict[str, str] = {
            str(k): str(v.get("name") or "")
            for k, v in (gd.get("gamestates") or {}).items()
            if isinstance(v, dict)
        }
        self.pids: list[str] = [str(p["id"]) for p in sorted(
            (gd.get("players") or {}).values(), key=lambda x: int(x.get("no") or 0)
        )]
        self.seat_of: dict[str, int] = {p: i for i, p in enumerate(self.pids)}
        self.tr = Tracker(gd)

        self.money = {p: int(gd["players"][p].get("money") or 0) for p in self.pids}
        self.appeal = {p: int(gd["players"][p].get("appeal") or 0) for p in self.pids}
        self.conservation = {p: int(gd["players"][p].get("conservation") or 0) for p in self.pids}
        self.reputation = {p: int(gd["players"][p].get("reputation") or 1) for p in self.pids}
        self.xtokens = {p: int(gd["players"][p].get("xtoken") or gd["players"][p].get("xTokens") or 0) for p in self.pids}
        self.camouflage_left = {p: 0 for p in self.pids}
        self.hand_plus1 = {p: False for p in self.pids}
        self.gray_tiles = {p: 0 for p in self.pids}
        self.tucked_count = {p: 0 for p in self.pids}
        self.landscape_xtoken_used = {p: False for p in self.pids}
        self.final_card_discarded = False
        self.end_by: int | None = None
        self.final_turns: int | None = None
        self.waza_kind: dict[str, str] = {}

        self.hands: dict[str, set[str]] = {p: set() for p in self.pids}
        self.scoring_hands: dict[str, set[str]] = {p: set() for p in self.pids}
        self.stored: dict[str, list[str]] = {p: [] for p in self.pids}
        # Track pre-move metadata (e.g. which bonus_X token was moved, which building cells were cutDown)
        self.last_move_meta: dict[str, Any] = {}

        for p in self.pids:
            for c in (gd["players"][p].get("hand") or []):
                if isinstance(c, dict) and c.get("id"):
                    self.hands[p].add(c["id"])
            for c in (gd["players"][p].get("scoringHand") or []):
                if isinstance(c, dict) and c.get("id"):
                    self.scoring_hands[p].add(c["id"])

    def _apply_card_obj(self, c: dict[str, Any]) -> None:
        cid = c.get("id")
        if not cid or not isinstance(cid, str):
            return
        self.tr.cards[cid] = {**self.tr.cards.get(cid, {}), **c}
        loc = str(c.get("location") or "")
        pid = str(c.get("pId")) if c.get("pId") not in (None, "", "0", 0) else None
        for p in self.pids:
            self.hands[p].discard(cid)
            self.scoring_hands[p].discard(cid)
            if cid in self.stored[p] and (loc != "stored" or pid != p):
                self.stored[p].remove(cid)
        if loc == "hand" and pid in self.hands:
            self.hands[pid].add(cid)
        elif loc == "scoringHand" and pid in self.scoring_hands:
            self.scoring_hands[pid].add(cid)
        elif loc == "stored" and pid in self.stored:
            if cid not in self.stored[pid]:
                self.stored[pid].append(cid)

    def apply_move(self, mv: MovePacket) -> dict[str, Any]:
        """Apply one MovePacket and return pre-mutation lookup metadata (token spaces, cutDown cells, action card map)."""
        meta: dict[str, Any] = {
            "moved_token_prev_loc": {},   # meeple_id -> old location (e.g. 'bonus_1')
            "cut_down_cells": {},         # building_id -> norm_cells
            "action_id_to_name": {
                str(aid): base_action_name(ac.get("type"))
                for aid, ac in self.tr.actions.items()
            },
        }
        # Capture pre-mutation meeple locations & cutDown building cells
        for n in mv.table_notifs:
            t = n.get("type")
            a = n.get("args") if isinstance(n.get("args"), dict) else {}
            if t == "slideMeeples":
                for m in (a.get("meeples") or []):
                    if isinstance(m, dict) and m.get("id") is not None:
                        mid = str(m["id"])
                        old = self.tr.meeples.get(mid)
                        if old:
                            meta["moved_token_prev_loc"][mid] = str(old.get("location") or "")
            elif t == "cutDown" and a.get("buildingId") is not None:
                bid = str(a["buildingId"])
                old_b = self.tr.buildings.get(bid)
                if old_b and old_b.get("type") in BUILDING_KINDS:
                    meta["cut_down_cells"][bid] = norm_cells(building_cells(old_b))

        # 1) Private card updates
        for pid, pnotifs in mv.player_notifs.items():
            for n in pnotifs:
                t = n.get("type")
                a = n.get("args") if isinstance(n.get("args"), dict) else {}
                if t in ("pDrawCards", "pDiscardCards", "pStoreCard", "pUnstoreCard"):
                    for c in (a.get("cards") or []):
                        if isinstance(c, dict) and c.get("id"):
                            if t == "pDiscardCards":
                                c2 = dict(c)
                                if a.get("pilfering"):
                                    pass
                                elif a.get("pouch"):
                                    c2.setdefault("location", "mapPouched")
                                elif str(c2.get("id", "")).startswith("F"):
                                    c2["location"] = "scoringDeck"
                                else:
                                    c2["location"] = "discard"
                                self._apply_card_obj(c2)
                            elif t == "pUnstoreCard":
                                c2 = dict(c, location="hand", pId=pid)
                                self._apply_card_obj(c2)
                            elif t == "pStoreCard":
                                c2 = dict(c, location="stored", pId=pid)
                                self._apply_card_obj(c2)
                            else:
                                self._apply_card_obj(c)
                    single = a.get("card")
                    if isinstance(single, dict) and single.get("id"):
                        self._apply_card_obj(single)

        # 2) Table notifications
        for n in mv.table_notifs:
            t = n.get("type")
            a = n.get("args") if isinstance(n.get("args"), dict) else {}
            pid = str(a.get("player_id") or "")

            if t == "getBonuses" and pid in self.pids:
                bon = a.get("bonuses") or {}
                if "money" in bon:
                    self.money[pid] += int(bon["money"])
                if "appeal" in bon:
                    self.appeal[pid] += int(bon["appeal"])
                if "conservation" in bon:
                    self.conservation[pid] += int(bon["conservation"])
                    if self.conservation[pid] >= 10:
                        self.final_card_discarded = True
                if "reputation" in bon:
                    self.reputation[pid] = max(1, min(15, self.reputation[pid] + int(bon["reputation"])))
                if "xtoken" in bon:
                    self.xtokens[pid] = max(0, min(5, self.xtokens[pid] + int(bon["xtoken"])))
                src = str(a.get("source") or "")
                if "landscape" in src.lower() and "xtoken" in bon:
                    self.landscape_xtoken_used[pid] = True
            elif t == "buyAnimal" and pid in self.pids:
                amt = int(a.get("amount_money") if a.get("amount_money") is not None else (a.get("amount") or 0))
                self.money[pid] -= amt
                if a.get("total") is not None:
                    self.money[pid] = int(a["total"])
                c = a.get("card")
                if isinstance(c, dict) and c.get("id"):
                    cnum = safe_card_num(c["id"])
                    if cnum == "549":
                        self.camouflage_left[pid] += 1
            elif t == "buyBuilding" and pid in self.pids:
                amt = int(a.get("amount_money") or 0)
                self.money[pid] -= amt
                if a.get("total") is not None:
                    self.money[pid] = int(a["total"])
            elif t == "donation" and pid in self.pids:
                bon = a.get("bonuses") or {}
                bon2 = a.get("bonuses2") or {}
                if "money" in bon:
                    self.money[pid] += int(bon["money"])
                if "conservation" in bon2:
                    self.conservation[pid] += int(bon2["conservation"])
                    if self.conservation[pid] >= 10:
                        self.final_card_discarded = True
            elif t == "discardCards" and pid in self.pids:
                bon = a.get("bonuses") or {}
                if "money" in bon:
                    self.money[pid] += int(bon["money"])
                if "appeal" in bon:
                    self.appeal[pid] += int(bon["appeal"])
                if a.get("pouch"):
                    self.tucked_count[pid] += int(a.get("n") or 0)
            elif t == "releaseAnimal" and pid in self.pids:
                bon = a.get("bonuses") or {}
                if "appeal" in bon:
                    self.appeal[pid] -= int(bon["appeal"])
            elif t == "gainMarked" and pid in self.pids:
                bon = a.get("bonuses") or {}
                if "money" in bon:
                    self.money[pid] += int(bon["money"])
            elif t == "cutDown" and pid in self.pids:
                bon = a.get("bonuses") or {}
                if "money" in bon:
                    self.money[pid] += int(bon["money"])
            elif t == "pilferingMoney":
                p1 = str(a.get("player_id") or "")
                p2 = str(a.get("player_id2") or "")
                amt = int((a.get("bonuses") or {}).get("money") or 0)
                if p1 in self.pids:
                    self.money[p1] -= amt
                if p2 in self.pids:
                    self.money[p2] += amt
            elif t == "takeBonus" and pid in self.pids:
                btype = str(((a.get("bonus_desc") or {}).get("args") or {}).get("bonus_type") or "")
                if btype == "bonus-increased-hand":
                    self.hand_plus1[pid] = True
                elif btype in BGA_GRAY_MEEPLE_BITS:
                    self.gray_tiles[pid] |= (1 << BGA_GRAY_MEEPLE_BITS[btype])
            elif t == "discardTokens":
                for m in (a.get("meeples") or []):
                    if not isinstance(m, dict):
                        continue
                    mpid = str(m.get("pId") or pid)
                    mtype = str(m.get("type") or "")
                    if mpid in self.pids and mtype in BGA_GRAY_MEEPLE_BITS:
                        self.gray_tiles[mpid] &= ~(1 << BGA_GRAY_MEEPLE_BITS[mtype])
            elif t == "midmessage":
                log_s = str(n.get("log") or "")
                if pid in self.pids and "may ignore one condition for the next animal" in log_s:
                    self.camouflage_left[pid] += 1
            elif t == "wazaSpecial" and pid in self.pids:
                wtype = str(a.get("type") or "")
                if wtype in ("small", "large"):
                    self.waza_kind[pid] = wtype
            elif t == "endOfGame" and pid in self.pids:
                if self.end_by is None:
                    self.end_by = self.seat_of[pid]
                    self.final_turns = 1
            elif t == "finishBreak":
                for p in self.pids:
                    self.landscape_xtoken_used[p] = False
            elif t == "gameStateChange":
                nm = self.gs_map.get(str(a.get("id")))
                if nm == "turnAction":
                    for p in self.pids:
                        self.camouflage_left[p] = 0

            self.tr.apply(n)

            if t in ("buyAnimal", "playSponsor", "releaseAnimal"):
                c = a.get("card")
                if isinstance(c, dict):
                    self._apply_card_obj(c)
            elif t in ("snapCard", "fillPool", "discardCardsOnDisplay", "moveProjects", "sponsorMagnet"):
                for c in (a.get("cards") or []):
                    if isinstance(c, dict):
                        self._apply_card_obj(c)

        return meta

    def build_cpp_state(
        self,
        active_pid: str,
        *,
        deck_top: list[str] | None = None,
        final_deck_top: list[str] | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        counters = {
            p: {
                "money": self.money[p],
                "appeal": self.appeal[p],
                "conservation": self.conservation[p],
                "reputation": self.reputation[p],
                "xtoken": self.xtokens[p],
                "handCount": len(self.hands[p]),
                "scoringHandCount": len(self.scoring_hands[p]),
            }
            for p in self.pids
        }
        snap = self.tr.snapshot(counters=counters)
        for p in self.pids:
            snap["players"][p]["hand"] = [
                dict(self.tr.cards.get(cid, {"id": cid, "location": "hand", "pId": p}))
                for cid in sorted(self.hands[p])
            ]
            snap["players"][p]["scoringHand"] = [
                dict(self.tr.cards.get(cid, {"id": cid, "location": "scoringHand", "pId": p}))
                for cid in sorted(self.scoring_hands[p])
            ]
            snap["players"][p]["handCount"] = len(self.hands[p])
            snap["players"][p]["scoringHandCount"] = len(self.scoring_hands[p])
            snap["players"][p]["pouchCount"] = self.tucked_count[p]
            snap["players"][p]["storedCount"] = len(self.stored[p])
            if self.hand_plus1[p]:
                snap["players"][p]["handPlus1"] = True

        known = self.tr.known(active_pid)
        if deck_top:
            known["deck_top"] = list(deck_top)
        if final_deck_top:
            known["final_deck_top"] = list(final_deck_top)

        raw_map = str(next(iter(snap["players"].values())).get("mapId") or "1a")
        map_key = {"0": "map0", "A": "plana", "T1": "plant1"}.get(raw_map, f"plan{raw_map}")
        sd, _ = convert(
            snap,
            viewer=active_pid,
            active=active_pid,
            card_data=self.card_data,
            map_cells=self.map_cells,
            known=known,
            seed=seed,
            strict=False,
            map_info=self.map_infos.get(map_key) or {},
        )
        fix_plan2_extra(sd)

        all_finals = [f"{n:03d}" for n in range(1, 18)]
        used_finals: set[str] = set()
        for p in self.pids:
            seat = self.seat_of[p]
            pl = sd["players"][seat]
            pl["hand"] = sorted(c for c in (safe_card_num(cid) for cid in self.hands[p]) if c)
            pl["public_hand"] = list(pl["hand"])  # keep visible in core_json for exact hand diff
            pl["final_cards"] = sorted(c for c in (safe_card_num(cid) for cid in self.scoring_hands[p]) if c)
            used_finals.update(pl["final_cards"])
            if p in self.waza_kind:
                pl.setdefault("card_tokens", {})["227"] = self.waza_kind[p]
            if "marine_worlds" in pl:
                pl["marine_worlds"]["gray_tiles"] = self.gray_tiles[p]
                pl["marine_worlds"]["hand_plus1"] = self.hand_plus1[p]
                pl["marine_worlds"]["camouflage_left"] = self.camouflage_left[p]
                pl["marine_worlds"]["landscape_xtoken_used"] = self.landscape_xtoken_used[p]
            if "map_pack" in pl and self.stored[p]:
                pl["map_pack"]["stored"] = [c for c in (safe_card_num(cid) for cid in self.stored[p]) if c]

        f_top = [c for c in (final_deck_top or []) if c in all_finals and c not in used_finals]
        f_rest = [c for c in all_finals if c not in used_finals and c not in f_top]
        sd["final_deck"] = f_rest + list(reversed(f_top))
        sd["final_card_discarded"] = self.final_card_discarded

        if deck_top:
            in_play_or_hand: set[str] = set()
            for pl in sd["players"]:
                in_play_or_hand.update(pl["hand"])
                in_play_or_hand.update(pl["zoo_cards"])
                in_play_or_hand.update(x for x in pl["tucked"] if x)
                in_play_or_hand.update((pl.get("map_pack") or {}).get("stored") or [])
            in_play_or_hand.update(x for x in sd["display"] if x)
            in_play_or_hand.update(sd["projects"])
            in_play_or_hand.update(sd["base_projects"])

            seen_top: list[str] = []
            for c in deck_top:
                if c not in seen_top and c not in in_play_or_hand and not is_base_project_num(c) and not is_final_num(c):
                    seen_top.append(c)
            top_set = set(seen_top)
            sd["deck"] = [c for c in sd["deck"] if c not in top_set] + list(reversed(seen_top))
            sd["discard"] = [c for c in sd["discard"] if c not in top_set]

        return sd


# ---------------------------------------------------------------------------
# Turn Event Extraction
# ---------------------------------------------------------------------------

def extract_turn_deck_draws(turn_moves: list[MovePacket], gs_map: dict[str, str]) -> tuple[list[str], list[str]]:
    deck_top: list[str] = []
    final_top: list[str] = []
    seen_deck: set[str] = set()
    seen_final: set[str] = set()

    def add_zoo(cid: Any) -> None:
        num = safe_card_num(cid)
        if num and not is_final_num(num) and not is_base_project_num(num) and num not in seen_deck:
            seen_deck.add(num)
            deck_top.append(num)

    def add_final(cid: Any) -> None:
        num = safe_card_num(cid)
        if num and is_final_num(num) and num not in seen_final:
            seen_final.add(num)
            final_top.append(num)

    for mv in turn_moves:
        from_discard = any(
            n.get("type") == "drawCards" and "from discard" in str(n.get("log") or "").lower()
            for n in mv.table_notifs
        )
        for pid, pnotifs in mv.player_notifs.items():
            for n in pnotifs:
                t = n.get("type")
                a = n.get("args") if isinstance(n.get("args"), dict) else {}
                if t == "pDrawCards" and not from_discard:
                    for c in (a.get("cards") or []):
                        cid = c.get("id") if isinstance(c, dict) else c
                        num = safe_card_num(cid)
                        if not num:
                            continue
                        if is_final_num(num):
                            add_final(cid)
                        elif not is_base_project_num(num):
                            add_zoo(cid)
                elif t == "gameStateChange":
                    nm = gs_map.get(str(a.get("id")))
                    gargs = a.get("args") if isinstance(a.get("args"), dict) else {}
                    priv = gargs.get("_private") if isinstance(gargs.get("_private"), dict) else {}
                    if nm in ("effectHunter", "effectPerception", "effectScubaDive"):
                        for cid in (priv.get("cardIds") or []):
                            add_zoo(cid)
                    elif nm in ("effectResistance", "effectAdapt"):
                        for cid in (priv.get("cardIds") or []):
                            add_final(cid)
        for n in mv.table_notifs:
            if n.get("type") == "fillPool":
                a = n.get("args") if isinstance(n.get("args"), dict) else {}
                for c in (a.get("cards") or []):
                    cid = c.get("id") if isinstance(c, dict) else c
                    add_zoo(cid)

    return deck_top, final_top


class TurnActionPlan:
    def __init__(
        self,
        turn_moves: list[MovePacket],
        move_metas: list[dict[str, Any]],
        gs_map: dict[str, str],
        seat_of: dict[str, int],
    ):
        self.moves = turn_moves
        self.move_metas = move_metas
        self.gs_map = gs_map
        self.seat_of = seat_of
        self.events: list[dict[str, Any]] = []
        self.bga_states: list[tuple[Any, str, int | None, dict[str, Any]]] = []
        self._parse()

    def _parse(self) -> None:
        cur_state_name = "chooseActionCard"
        in_break = False
        chosen_main_action: str | None = None

        for mv, meta in zip(self.moves, self.move_metas):
            priv_discards: list[tuple[str, list[str], bool, bool]] = []
            priv_draws: list[tuple[str, list[str]]] = []
            priv_stores: list[tuple[str, list[str]]] = []
            priv_unstores: list[tuple[str, list[str]]] = []

            for pid, pnotifs in mv.player_notifs.items():
                for n in pnotifs:
                    t = n.get("type")
                    a = n.get("args") if isinstance(n.get("args"), dict) else {}
                    if t == "pDiscardCards":
                        kept = a.get("card")
                        if isinstance(kept, dict) and kept.get("id"):
                            knum = safe_card_num(kept["id"])
                            if knum:
                                self.events.append({"kind": "keep_pick", "move_id": mv.move_id, "seat": self.seat_of.get(pid), "card": knum, "state": cur_state_name})
                        nums = [c for c in (safe_card_num(x.get("id") if isinstance(x, dict) else x) for x in (a.get("cards") or [])) if c]
                        if nums:
                            priv_discards.append((pid, nums, bool(a.get("pouch")), bool(a.get("pilfering"))))
                    elif t == "pDrawCards":
                        nums = [c for c in (safe_card_num(x.get("id") if isinstance(x, dict) else x) for x in (a.get("cards") or [])) if c]
                        if nums:
                            priv_draws.append((pid, nums))
                    elif t == "pStoreCard":
                        nums = [c for c in (safe_card_num(x.get("id") if isinstance(x, dict) else x) for x in (a.get("cards") or [])) if c]
                        if nums:
                            priv_stores.append((pid, nums))
                    elif t == "pUnstoreCard":
                        nums = [c for c in (safe_card_num(x.get("id") if isinstance(x, dict) else x) for x in (a.get("cards") or [])) if c]
                        if nums:
                            priv_unstores.append((pid, nums))

            tnotifs = mv.table_notifs
            xtoken_spent = 0
            has_choose_ac = any(n.get("type") == "chooseActionCard" for n in tnotifs)
            has_release_in_move: str | None = None
            breeding_token_in_move: str | None = None
            is_build_extra_msg = False
            has_xtoken_gain_1 = False
            has_money_gain = False
            sponsor_disc_kind = None
            has_rep_auto_worker = False
            is_hand_boost = False
            is_harbor_sell = False

            for n in tnotifs:
                t = n.get("type")
                a = n.get("args") if isinstance(n.get("args"), dict) else {}
                log_s = str(n.get("log") or "")
                if t == "getBonuses":
                    src = str(a.get("source") or "")
                    bon = a.get("bonuses") or {}
                    if src == "increasing card strength" and "xtoken" in bon:
                        xtoken_spent += -int(bon["xtoken"])
                    if bon.get("xtoken") == 1 and not src:
                        has_xtoken_gain_1 = True
                    if int(bon.get("money") or 0) > 0:
                        has_money_gain = True
                elif t == "midmessage":
                    if "uses Build1 effect" in log_s or "uses Build2 effect" in log_s:
                        is_build_extra_msg = True
                elif t == "takeBonus" and str(a.get("source") or "") == "reputation track bonus":
                    _bt = str(((a.get("bonus_desc") or {}).get("args") or {}).get("bonus_type") or "")
                    if _bt == "add-worker":
                        has_rep_auto_worker = True
                elif t == "discardCards":
                    ll = log_s.lower()
                    if "map t1" in ll or "tournament" in ll:
                        is_hand_boost = True
                    elif ("sells" in ll or "harbor" in ll or "silver" in ll) and cur_state_name != "effectSunbathing":
                        _bon = a.get("bonuses") if isinstance(a.get("bonuses"), dict) else {}
                        if _bon.get("money") == 3 or a.get("amount_money") == 3 or "harbor" in ll or "silver" in ll:
                            is_harbor_sell = True
                    if "increase sponsors action" in ll:
                        sponsor_disc_kind = "sponsor_disc_lvl"
                    elif "play a sponsor card" in ll:
                        sponsor_disc_kind = "sponsor_break_play"
                    elif "snap" in ll:
                        sponsor_disc_kind = "sponsor_disc_snap"
                    elif "money" in ll and cur_state_name in ("sponsorsDiscardCardGetBonus", "sponsors", "resolveChoice"):
                        sponsor_disc_kind = "sponsor_disc_m"
                elif t == "releaseAnimal":
                    c = a.get("card")
                    if isinstance(c, dict) and c.get("id"):
                        has_release_in_move = safe_card_num(c["id"])
                elif t == "discardTokens":
                    for m in (a.get("meeples") or []):
                        if isinstance(m, dict):
                            ml = str(m.get("location") or "")
                            if ml.startswith(("S215_", "S218_")):
                                breeding_token_in_move = safe_card_num(ml)
                            mt = str(m.get("type") or "")
                            if mt in BGA_GRAY_MEEPLE_BITS:
                                pid_m = str(m.get("pId") or a.get("player_id") or "")
                                self.events.append({
                                    "kind": "use_gray_tile",
                                    "move_id": mv.move_id,
                                    "seat": self.seat_of.get(pid_m),
                                    "bit": BGA_GRAY_MEEPLE_BITS[mt],
                                    "state": cur_state_name,
                                })

            for n in tnotifs:
                t = n.get("type")
                a = n.get("args") if isinstance(n.get("args"), dict) else {}
                pid = str(a.get("player_id") or "")
                seat = self.seat_of.get(pid)
                log_s = str(n.get("log") or "")

                if t == "startBreak":
                    in_break = True
                elif t == "finishBreak":
                    in_break = False

                elif t == "chooseActionCard":
                    ac = a.get("actionCard") or {}
                    aname = base_action_name(ac.get("type"))
                    owner = str(ac.get("pId") or pid)
                    chosen_main_action = aname
                    self.events.append({
                        "kind": "choose_action",
                        "move_id": mv.move_id,
                        "seat": seat,
                        "action": aname,
                        "xtokens": xtoken_spent,
                        "borrowed": (owner != pid),
                        "strength": int(a.get("strength") or ac.get("strength") or 1),
                        "state": cur_state_name,
                    })

                elif t == "actionCardCleanup" and not has_choose_ac:
                    ac = a.get("actionCard") or {}
                    aname = base_action_name(ac.get("type"))
                    pos = int(a.get("position") or 1)
                    if cur_state_name == "effectClever":
                        self.events.append({"kind": "clever", "move_id": mv.move_id, "seat": seat, "action": aname, "state": cur_state_name})
                    elif cur_state_name == "effectBoost":
                        self.events.append({"kind": "boost", "move_id": mv.move_id, "seat": seat, "action": aname, "pos": pos, "state": cur_state_name})
                    elif has_xtoken_gain_1 and not in_break and chosen_main_action is None:
                        self.events.append({"kind": "take_xtoken", "move_id": mv.move_id, "seat": seat, "action": aname, "state": "chooseActionCard"})

                elif t == "buyBuilding":
                    b = a.get("building") or {}
                    btype = str(b.get("type") or "")
                    if btype in BUILDING_KINDS or btype in UNIQUE_BUILDINGS:
                        cells = norm_cells(building_cells(b))
                        ckind = BUILDING_KINDS.get(btype, "unique")
                        cost = int(a.get("amount_money") or 0)
                        self.events.append({
                            "kind": "build",
                            "move_id": mv.move_id,
                            "seat": seat,
                            "bkind": ckind,
                            "btype": btype,
                            "size": len(cells),
                            "cells": cells,
                            "cost": cost,
                            "is_extra": is_build_extra_msg or (cost == 3 and ckind in ("kiosk", "pavilion")),
                            "state": cur_state_name,
                        })

                elif t == "buyAnimal":
                    cid = a.get("card_id") or (a.get("card") or {}).get("id")
                    cnum = safe_card_num(cid)
                    blds = [norm_cells(building_cells(b)) for b in (a.get("buildings") or []) if isinstance(b, dict) and (b.get("type") in BUILDING_KINDS or b.get("type") in UNIQUE_BUILDINGS)]
                    if cnum:
                        self.events.append({
                            "kind": "play_animal",
                            "move_id": mv.move_id,
                            "seat": seat,
                            "card": cnum,
                            "from_display": bool(a.get("fromDisplay")),
                            "building_cells": blds,
                            "cost": int(a.get("amount_money") if a.get("amount_money") is not None else (a.get("amount") or 0)),
                            "state": cur_state_name,
                        })

                elif t == "playSponsor":
                    cid = a.get("card_id") or (a.get("card") or {}).get("id")
                    cnum = safe_card_num(cid)
                    if cnum:
                        self.events.append({
                            "kind": "play_sponsor",
                            "move_id": mv.move_id,
                            "seat": seat,
                            "card": cnum,
                            "from_display": bool(a.get("fromDisplay")),
                            "state": cur_state_name,
                        })

                elif t == "advanceBreak":
                    if not in_break and (cur_state_name in ("sponsors", "resolveChoice") or (chosen_main_action == "sponsors" and has_money_gain)):
                        self.events.append({
                            "kind": "sponsor_break",
                            "move_id": mv.move_id,
                            "seat": seat,
                            "n": int(a.get("n") or 0),
                            "state": cur_state_name,
                        })

                elif t == "snapCard":
                    for c in (a.get("cards") or []):
                        cnum = safe_card_num(c.get("id") if isinstance(c, dict) else c)
                        if cnum:
                            self.events.append({"kind": "snap", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})

                elif t == "drawCards":
                    if "from discard" in log_s.lower():
                        if cur_state_name == "searchPetDiscard":
                            for dp, dnums in priv_draws:
                                for cnum in dnums:
                                    self.events.append({"kind": "search_pet", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})
                    elif "assertion" in log_s.lower() or "dominance" in log_s.lower():
                        for dp, dnums in priv_draws:
                            for cnum in dnums:
                                if is_base_project_num(cnum):
                                    self.events.append({"kind": "assertion_take", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})
                    elif cur_state_name in ("cards", "takeInRange"):
                        n_cards = int(a.get("n") or 1)
                        for _ in range(n_cards):
                            self.events.append({"kind": "draw_deck", "move_id": mv.move_id, "seat": seat, "state": cur_state_name})

                elif t == "slideMeeples":
                    for m in (a.get("meeples") or []):
                        if not isinstance(m, dict):
                            continue
                        mt = str(m.get("type") or "")
                        ml = str(m.get("location") or "")
                        mid_str = str(m.get("id") or "")
                        old_loc = meta["moved_token_prev_loc"].get(mid_str, "")
                        mpid = str(m.get("pId") or pid)
                        mseat = self.seat_of.get(mpid, seat)
                        if mt == "worker" and ml == "association_2":
                            self.events.append({"kind": "assoc_rep", "move_id": mv.move_id, "seat": mseat, "state": cur_state_name})
                        elif mt == "worker" and ml == "reserve" and cur_state_name == "effectExtraShift":
                            self.events.append({"kind": "extra_shift", "move_id": mv.move_id, "seat": mseat, "old_loc": old_loc, "state": cur_state_name})
                        elif mt == "worker" and ml == "reserve" and cur_state_name in ("resolveChoice", "upgradeCard") and not has_rep_auto_worker:
                            self.events.append({"kind": "hire_worker", "move_id": mv.move_id, "seat": mseat, "state": cur_state_name})
                        elif mt.startswith("partner-") and ml.startswith("partner_"):
                            cont = CONTINENTS.get(mt.split("-", 1)[1])
                            if cont:
                                self.events.append({"kind": "partner_zoo", "move_id": mv.move_id, "seat": mseat, "continent": cont, "state": cur_state_name})
                        elif mt in UNIVERSITIES and ml.startswith("university_"):
                            self.events.append({"kind": "university", "move_id": mv.move_id, "seat": mseat, "university": UNIVERSITIES[mt], "state": cur_state_name})
                        elif mt == "token" and ml.startswith("P") and "_" in ml:
                            pnum = safe_card_num(ml)
                            try:
                                pslot = int(ml.rsplit("_", 1)[1]) + 1
                            except Exception:
                                pslot = 1
                            map_token = None
                            if old_loc.startswith("bonus_"):
                                try:
                                    map_token = int(old_loc.split("_", 1)[1])
                                except Exception:
                                    pass
                            if pnum:
                                self.events.append({
                                    "kind": "support_project",
                                    "move_id": mv.move_id,
                                    "seat": mseat,
                                    "project": pnum,
                                    "slot": pslot,
                                    "map_token": map_token,
                                    "release": has_release_in_move,
                                    "token": breeding_token_in_move,
                                    "state": cur_state_name,
                                })
                        elif mt == "token" and ml.startswith("continent-area_"):
                            cont = ml.split("_", 1)[1].lower()
                            self.events.append({"kind": "continent_marker", "move_id": mv.move_id, "seat": mseat, "continent": cont, "state": cur_state_name})

                elif t == "donation":
                    self.events.append({"kind": "donate", "move_id": mv.move_id, "seat": seat, "state": cur_state_name})

                elif t == "upgradeCard":
                    ac = a.get("actionCard") or {}
                    aname = base_action_name(ac.get("type"))
                    if aname:
                        self.events.append({"kind": "upgrade", "move_id": mv.move_id, "seat": seat, "action": aname, "state": cur_state_name})

                elif t == "takeBonus":
                    btype = str(((a.get("bonus_desc") or {}).get("args") or {}).get("bonus_type") or "")
                    rem = str(a.get("remove") or "")
                    src = str(a.get("source") or "")
                    if rem or src == "maxing out reputation":
                        tile = BGA_BONUS_TILE_TO_DINO.get(btype)
                        if tile:
                            self.events.append({"kind": "bonus_tile", "move_id": mv.move_id, "seat": seat, "tile": tile, "remove": rem, "src": src, "state": cur_state_name})
                    elif btype == "add-worker":
                        self.events.append({"kind": "hire_worker", "move_id": mv.move_id, "seat": seat, "state": cur_state_name})

                elif t == "markCard":
                    for c in (a.get("cards") or []):
                        cnum = safe_card_num(c.get("id") if isinstance(c, dict) else c)
                        if cnum:
                            self.events.append({"kind": "mark", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})

                elif t == "discardCardsOnDisplay":
                    if cur_state_name == "expedition" or "expedition" in log_s.lower():
                        for c in (a.get("cards") or []):
                            cnum = safe_card_num(c.get("id") if isinstance(c, dict) else c)
                            if cnum:
                                self.events.append({"kind": "expedition", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})
                    elif cur_state_name in ("effectSharkAttack", "effectDigging", "effectMap10Rescue", "map10Effect") or "digs" in log_s.lower():
                        for c in (a.get("cards") or []):
                            cnum = safe_card_num(c.get("id") if isinstance(c, dict) else c)
                            if cnum:
                                self.events.append({"kind": "discard_display", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})

                elif t == "markAssign" and any("digs" in str(_n.get("log") or "").lower() for _n in tnotifs):
                    for c in (a.get("cards") or []):
                        cnum = safe_card_num(c.get("id") if isinstance(c, dict) else c)
                        if cnum:
                            self.events.append({"kind": "discard_display", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})

                elif t == "addMeeples":
                    for m in (a.get("meeples") or []):
                        if isinstance(m, dict) and str(m.get("type") or "").lower() == "multiplier":
                            loc = str(m.get("location") or "")
                            aname = None
                            if loc.startswith("actionCard_"):
                                aname = meta["action_id_to_name"].get(loc.split("_", 1)[1])
                            self.events.append({"kind": "place_multiplier", "move_id": mv.move_id, "seat": self.seat_of.get(str(m.get("pId")), seat), "action": aname, "state": cur_state_name})

                elif t == "wazaSpecial":
                    self.events.append({"kind": "waza_kind", "move_id": mv.move_id, "seat": seat, "waza": str(a.get("type") or ""), "state": cur_state_name})

                elif t == "increaseSize":
                    nb = a.get("newBuilding") or {}
                    ob = a.get("building") or {}
                    if nb.get("type") in BUILDING_KINDS:
                        self.events.append({
                            "kind": "increase_size",
                            "move_id": mv.move_id,
                            "seat": seat,
                            "old_cells": norm_cells(building_cells(ob)) if ob.get("type") in BUILDING_KINDS else (),
                            "new_cells": norm_cells(building_cells(nb)),
                            "state": cur_state_name,
                        })

                elif t == "cutDown":
                    bid = str(a.get("buildingId") or "")
                    self.events.append({"kind": "cut_down", "move_id": mv.move_id, "seat": seat, "cells": meta["cut_down_cells"].get(bid), "state": cur_state_name})

                elif t == "moveAnimal":
                    cnum = safe_card_num(a.get("card"))
                    if cnum:
                        self.events.append({"kind": "move_animal", "move_id": mv.move_id, "seat": seat, "card": cnum, "state": cur_state_name})

                elif t == "reconstructionRemove":
                    bcells = [norm_cells(building_cells(b)) for b in (a.get("buildings") or []) if isinstance(b, dict) and (b.get("type") in BUILDING_KINDS or b.get("type") in UNIQUE_BUILDINGS)]
                    for bc in bcells:
                        self.events.append({"kind": "recon_remove", "move_id": mv.move_id, "seat": seat, "cells": bc, "state": cur_state_name})

                elif t == "reconstructionPlaceBack":
                    b = a.get("building") or {}
                    if b.get("type") in BUILDING_KINDS or b.get("type") in UNIQUE_BUILDINGS:
                        self.events.append({
                            "kind": "recon_place",
                            "move_id": mv.move_id,
                            "seat": seat,
                            "bkind": BUILDING_KINDS.get(b["type"], "unique"),
                            "cells": norm_cells(building_cells(b)),
                            "state": cur_state_name,
                        })

                elif t == "hypnosis":
                    p2 = str(a.get("player_id2") or "")
                    self.events.append({"kind": "hypnosis", "move_id": mv.move_id, "seat": seat, "target": self.seat_of.get(p2), "state": cur_state_name})

                elif t == "pilferingMoney":
                    self.events.append({"kind": "pilfer_money", "move_id": mv.move_id, "seat": self.seat_of.get(str(a.get("player_id2") or "")), "state": cur_state_name})

                elif t == "pilferingCard":
                    self.events.append({"kind": "pilfer_card", "move_id": mv.move_id, "seat": self.seat_of.get(str(a.get("player_id2") or "")), "state": cur_state_name})

                elif t == "getBonuses":
                    bon = a.get("bonuses") or {}
                    if "Trade effect" in log_s:
                        self.events.append({"kind": "trade", "move_id": mv.move_id, "seat": seat, "bonuses": dict(bon), "state": cur_state_name})
                    elif cur_state_name == "resolveChoice" and bon.get("money") == -2 and "appeal" in bon:
                        self.events.append({"kind": "pay_appeal", "move_id": mv.move_id, "seat": seat, "state": cur_state_name})
                    elif cur_state_name == "effectGlide":
                        self.events.append({"kind": "glide_bonus", "move_id": mv.move_id, "seat": seat, "bonuses": dict(bon), "state": cur_state_name})

                elif t == "gameStateChange":
                    nm = self.gs_map.get(str(a.get("id")))
                    if nm:
                        ap = str(a.get("active_player") or "")
                        ap_seat = self.seat_of.get(ap)
                        gargs = a.get("args") if isinstance(a.get("args"), dict) else {}
                        cur_state_name = nm
                        if nm not in AUTO_BGA_STATES:
                            self.bga_states.append((mv.move_id, nm, ap_seat, gargs))

            for dpid, dnums, is_pouch, is_pilfer in priv_discards:
                if is_pilfer:
                    continue
                dseat = self.seat_of.get(dpid)
                for cnum in dnums:
                    if is_final_num(cnum):
                        self.events.append({"kind": "discard_final", "move_id": mv.move_id, "seat": dseat, "card": cnum, "state": cur_state_name})
                    elif is_pouch:
                        self.events.append({"kind": "tuck", "move_id": mv.move_id, "seat": dseat, "card": cnum, "state": cur_state_name})
                    else:
                        self.events.append({"kind": "discard_hand", "move_id": mv.move_id, "seat": dseat, "card": cnum, "state": cur_state_name, "in_break": in_break, "sponsor_disc_kind": sponsor_disc_kind, "hand_boost": is_hand_boost, "harbor": is_harbor_sell})
            for spid, snums in priv_stores:
                for cnum in snums:
                    self.events.append({"kind": "store", "move_id": mv.move_id, "seat": self.seat_of.get(spid), "card": cnum, "state": cur_state_name})
            for upid, unums in priv_unstores:
                for cnum in unums:
                    self.events.append({"kind": "unstore", "move_id": mv.move_id, "seat": self.seat_of.get(upid), "card": cnum, "state": cur_state_name})


# ---------------------------------------------------------------------------
# C++ Option Matcher
# ---------------------------------------------------------------------------

def match_option_for_frame(
    frame: dict[str, Any],
    cpp_state: dict[str, Any],
    opts: list[str],
    plan: TurnActionPlan,
    consumed: set[int],
) -> tuple[str | None, int | None, str]:
    fkind = frame["kind"]
    fplayer = int(frame["player"])
    parsed = [(k, json.loads(k)) for k in opts]
    heads = {p[0] for _, p in parsed}

    def find_ev(kinds: tuple[str, ...], *, seat_match: bool = True, pred=None) -> tuple[int, dict[str, Any]] | None:
        for idx, ev in enumerate(plan.events):
            if idx in consumed:
                continue
            if ev["kind"] not in kinds:
                continue
            if seat_match and ev.get("seat") is not None and ev["seat"] != fplayer:
                continue
            if pred and not pred(ev):
                continue
            return idx, ev
        return None

    def find_opt(pred) -> str | None:
        for k, obj in parsed:
            if pred(obj):
                return k
        return None

    display = cpp_state.get("display") or []
    def disp_slot(cnum: str) -> int | None:
        for i, x in enumerate(display):
            if x == cnum:
                return i
        return None

    pl_blds = (cpp_state["players"][fplayer].get("buildings") or [])
    def bld_idx_by_cells(cells: tuple[tuple[int, int], ...] | None) -> int | None:
        if not cells:
            return None
        for b in pl_blds:
            if norm_cells(b.get("cells") or []) == cells:
                return int(b["id"])
        return None

    # 1. TURN / EXTRA_ACTION / MULTIPLIER_REPEAT
    if fkind in ("turn", "extra_action", "multiplier_repeat"):
        hit = find_ev(("use_gray_tile",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "gray_tile" and o[1] == ev["bit"])
            if k:
                return k, idx, "ok"
        hit = find_ev(("unstore",))
        if hit:
            idx, ev = hit
            stored = (cpp_state["players"][fplayer].get("map_pack") or {}).get("stored") or []
            if ev["card"] in stored:
                si = stored.index(ev["card"])
                k = find_opt(lambda o: o[0] == "unstore" and o[1] == si)
                if k:
                    return k, idx, "ok"
        hit_hb = find_ev(("discard_hand",), pred=lambda e: not e.get("in_break") and e.get("hand_boost"))
        if hit_hb:
            idx, ev = hit_hb
            k = find_opt(lambda o: o[0] == "hand_boost" and len(o) >= 2 and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        hit_harb = find_ev(("discard_hand",), pred=lambda e: not e.get("in_break") and e.get("harbor"))
        if hit_harb:
            idx, ev = hit_harb
            k = find_opt(lambda o: o[0] == "harbor" and len(o) >= 2 and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        hit_xt = find_ev(("take_xtoken",))
        hit_act = find_ev(("choose_action",))
        if hit_xt and (not hit_act or hit_xt[1]["move_id"] <= hit_act[1]["move_id"]):
            idx, ev = hit_xt
            k = find_opt(lambda o: o[0] == "xtoken" and o[1] == ev["action"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_xtoken:{ev['action']}"
        if hit_act:
            idx, ev = hit_act
            want_head = "repeat" if fkind == "multiplier_repeat" else "act"
            k = find_opt(lambda o: o[0] == want_head and len(o) >= 3 and o[1] == ev["action"] and o[2] == ev["xtokens"])
            if not k and want_head == "repeat":
                k = find_opt(lambda o: o[0] == "repeat" and len(o) == 1)
            if not k and ev["xtokens"] == 0:
                k = find_opt(lambda o: o[0] == want_head and len(o) >= 2 and o[1] == ev["action"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_act:{ev['action']}@{ev['xtokens']}"
        if fkind in ("extra_action", "multiplier_repeat"):
            k = find_opt(lambda o: o[0] in ("skip", "done", "no"))
            if k:
                return k, None, "optional_skip"
        return None, None, "no_turn_event"

    # 2. ACT_BUILD / FREE_BUILD / SPONSOR_BUILDING / ACT_BUILD_EXTRA / AB_RECON_PLACE
    if fkind in ("act_build", "free_build", "sponsor_building", "act_build_extra", "ab_recon_place"):
        kinds = ("recon_place",) if fkind == "ab_recon_place" else ("build",)
        # Try matching any unconsumed build event that fits this frame!
        for idx, ev in enumerate(plan.events):
            if idx in consumed or ev["kind"] not in kinds:
                continue
            if ev.get("seat") is not None and ev["seat"] != fplayer:
                continue
            want_cells = ev["cells"]
            is_ext = bool(ev.get("is_extra"))
            if is_ext:
                k = find_opt(lambda o: o[0] == "build_extra" and len(o) >= 4 and norm_cells(o[3]) == want_cells and o[1] == ev["bkind"])
                if k:
                    return k, idx, "ok"
            k = find_opt(lambda o: o[0] in ("build", "place", "engineer") and (
                (len(o) >= 4 and norm_cells(o[3]) == want_cells and o[1] == ev["bkind"]) or
                (len(o) == 2 and isinstance(o[1], list) and norm_cells(o[1]) == want_cells)
            ))
            if k:
                return k, idx, "ok"
            if not is_ext:
                k = find_opt(lambda o: o[0] == "build_extra" and len(o) >= 4 and norm_cells(o[3]) == want_cells and o[1] == ev["bkind"])
                if k:
                    return k, idx, "ok"
        # No matching build found in opts: if frame is optional or has done/skip, check if we missed a real build for act_build
        hit = find_ev(kinds)
        if hit and fkind == "act_build":
            idx, ev = hit
            # Only flag missing_build if the build wasn't a free build from a bonus (cost > 0 or state == build)
            if ev.get("cost", 0) > 0:
                return None, idx, f"missing_build:{ev['bkind']}:{ev['size']}@{list(ev['cells'])}"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        if hit:
            idx, ev = hit
            return None, idx, f"missing_build:{ev['bkind']}:{ev['size']}@{list(ev['cells'])}"
        return None, None, "no_build_event"

    # 3. ACT_ANIMALS
    if fkind == "act_animals":
        hit = find_ev(("play_animal",))
        if hit:
            idx, ev = hit
            cnum = ev["card"]
            bidxs = [bld_idx_by_cells(bc) for bc in ev["building_cells"]]
            bidxs = [b for b in bidxs if b is not None]
            if ev["from_display"]:
                ds = disp_slot(cnum)
                if ds is not None:
                    k = find_opt(lambda o: o[0] == "play_display" and o[1] == ds and (len(o) == 2 or (bidxs and o[2] == bidxs[0])))
                    if not k and len(bidxs) >= 2:
                        k = find_opt(lambda o: o[0] == "play_display_split" and o[1] == ds and sorted(o[2:]) == sorted(bidxs))
                    if not k:
                        k = find_opt(lambda o: o[0] in ("play_display", "play_display_split") and o[1] == ds)
                    if k:
                        return k, idx, "ok"
            else:
                k = find_opt(lambda o: o[0] == "play" and o[1] == cnum and (len(o) == 2 or (bidxs and o[2] == bidxs[0])))
                if not k and len(bidxs) >= 2:
                    k = find_opt(lambda o: o[0] == "play_split" and o[1] == cnum and sorted(o[2:]) == sorted(bidxs))
                if not k:
                    k = find_opt(lambda o: o[0] in ("play", "play_split") and o[1] == cnum)
                if k:
                    return k, idx, "ok"
            return None, idx, f"missing_animal:{cnum}(disp={ev['from_display']})"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_animal_event"

    # 4. ACT_ANIMALS_BONUS
    if fkind == "act_animals_bonus":
        hit = find_ev(("pay_appeal",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "pay_appeal")
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "no", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_animals_bonus_event"

    # 5a. OKAPI_STABLE (yes/no choice -> pushes paid_sponsor if yes)
    if fkind == "okapi_stable":
        hit_sp = find_ev(("play_sponsor",), pred=lambda e: not e.get("from_display"))
        if hit_sp:
            cnum = hit_sp[1]["card"]
            # If this sponsor is in hand and we aren't inside act_sponsors, answer yes
            in_act_spon = any(fr.get("kind") == "act_sponsors" for fr in (cpp_state.get("stack") or []))
            if not in_act_spon:
                k = find_opt(lambda o: o[0] == "yes")
                if k:
                    return k, None, "okapi_yes"
        k = find_opt(lambda o: o[0] == "no")
        if k:
            return k, None, "okapi_no"

    # 5. ACT_SPONSORS / PAID_SPONSOR / PERSON_SPONSOR
    if fkind in ("act_sponsors", "paid_sponsor", "person_sponsor"):
        hit_sp = find_ev(("play_sponsor",))
        hit_brk = find_ev(("sponsor_break",)) if fkind == "act_sponsors" else None
        if hit_brk and (not hit_sp or hit_brk[1]["move_id"] < hit_sp[1]["move_id"]):
            idx, ev = hit_brk
            k = find_opt(lambda o: o[0] == "break")
            if k:
                return k, idx, "ok"
        if hit_sp:
            idx, ev = hit_sp
            cnum = ev["card"]
            if ev["from_display"]:
                ds = disp_slot(cnum)
                if ds is not None:
                    k = find_opt(lambda o: o[0] == "play_display" and o[1] == ds)
                    if k:
                        return k, idx, "ok"
            k = find_opt(lambda o: o[0] in ("play", "sponsor", "stable") and len(o) >= 2 and o[1] == cnum)
            if k:
                return k, idx, "ok"
            # If this frame is paid_sponsor / okapi_stable and sponsor belongs to act_sponsors, skip
            if fkind != "act_sponsors":
                ks = find_opt(lambda o: o[0] in ("skip", "done"))
                if ks:
                    return ks, None, "skip_other_sponsor"
            return None, idx, f"missing_sponsor:{cnum}(disp={ev['from_display']})"
        if hit_brk:
            idx, ev = hit_brk
            k = find_opt(lambda o: o[0] == "break")
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_sponsor_event"

    # 6. ACT_SPONSORS_BONUS (Sponsors 1 Trade, Sponsors 3 discard, Sponsors 4 disc+snap / break-play)
    if fkind == "act_sponsors_bonus":
        hit_tr = find_ev(("trade",))
        if hit_tr:
            tidx, tev = hit_tr
            bon = tev.get("bonuses") or {}
            wants_rep = bon.get("reputation", 0) > 0
            if bon.get("xtoken", 0) < 0:
                want_h = "trade_rep_x" if wants_rep else "trade_x"
            else:
                want_h = "trade_rep_m" if wants_rep else "trade_m"
            k = find_opt(lambda o: o[0] == want_h)
            if k:
                return k, tidx, "ok"
        hit = find_ev(("discard_hand",), pred=lambda e: not e.get("in_break") and (e.get("sponsor_disc_kind") or e["state"] in ("sponsorsDiscardCardGetBonus", "sponsors", "resolveChoice")))
        if hit:
            idx, ev = hit
            cnum = ev["card"]
            sdk = ev.get("sponsor_disc_kind")
            if sdk == "sponsor_break_play":
                sp_hit = find_ev(("play_sponsor",))
                if sp_hit:
                    sp_idx, sp_ev = sp_hit
                    k = find_opt(lambda o: o[0] == "sponsor_break_play" and len(o) >= 3 and o[1] == cnum and o[2] == sp_ev["card"])
                    if k:
                        consumed.add(sp_idx)
                        return k, idx, "ok"
            if sdk == "sponsor_disc_snap" or find_opt(lambda o: o[0] == "sponsor_disc_snap" and len(o) >= 3 and o[1] == cnum):
                sn_hit = find_ev(("snap",))
                if sn_hit:
                    sn_idx, sn_ev = sn_hit
                    ds = disp_slot(sn_ev["card"])
                    if ds is not None:
                        k = find_opt(lambda o: o[0] == "sponsor_disc_snap" and len(o) >= 3 and o[1] == cnum and o[2] == ds)
                        if k:
                            consumed.add(sn_idx)
                            return k, idx, "ok"
            if sdk:
                k = find_opt(lambda o: o[0] == sdk and len(o) >= 2 and o[1] == cnum)
                if k:
                    return k, idx, "ok"
            k = find_opt(lambda o: o[0] in ("sponsor_disc_lvl", "sponsor_disc_m", "sponsor_disc_snap", "sponsor_break_play", "discard") and len(o) >= 2 and o[1] == cnum)
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done", "no"))
        if k:
            return k, None, "skip"
        return None, None, "no_sponsors_bonus"

    # 7. ACT_CARDS / TAKE_CARD
    if fkind in ("act_cards", "take_card"):
        hit_snap = find_ev(("snap",), pred=lambda e: e["state"] in ("cards", "takeInRange", "resolveChoice"))
        hit_deck = find_ev(("draw_deck",))
        if hit_snap and (not hit_deck or hit_snap[1]["move_id"] <= hit_deck[1]["move_id"]):
            idx, ev = hit_snap
            ds = disp_slot(ev["card"])
            if ds is not None:
                k = find_opt(lambda o: o[0] in ("display", "snap", "take") and o[1] == ds)
                if k:
                    return k, idx, "ok"
            return None, idx, f"missing_display_card:{ev['card']}"
        if hit_deck:
            idx, ev = hit_deck
            k = find_opt(lambda o: o[0] == "deck")
            if k:
                return k, idx, "ok"
        hit_snap2 = find_ev(("snap",))
        if hit_snap2:
            idx, ev = hit_snap2
            ds = disp_slot(ev["card"])
            if ds is not None:
                k = find_opt(lambda o: o[0] in ("display", "snap", "take") and o[1] == ds)
                if k:
                    return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_cards_event"

    # 8. ACT_ASSOCIATION
    if fkind == "act_association":
        hit = find_ev(("assoc_rep", "partner_zoo", "university", "support_project", "donate"), pred=lambda e: e["state"] in ("association", "release", "resolveChoice"))
        if not hit:
            hit = find_ev(("assoc_rep", "partner_zoo", "university", "support_project", "donate"))
        if hit:
            idx, ev = hit
            ek = ev["kind"]
            k = None
            if ek == "assoc_rep":
                k = find_opt(lambda o: o[0] == "reputation")
            elif ek == "partner_zoo":
                k = find_opt(lambda o: o[0] == "partner_zoo" and o[1] == ev["continent"])
            elif ek == "university":
                k = find_opt(lambda o: o[0] == "university" and o[1] == ev["university"])
            elif ek == "donate":
                k = find_opt(lambda o: o[0] == "donate")
            elif ek == "support_project":
                pnum, pslot = ev["project"], ev["slot"]
                mtok = ev.get("map_token")
                rel = ev.get("release")
                tok = ev.get("token")
                ds = disp_slot(pnum)
                def _proj_match(o: list[Any], check_tok: bool) -> bool:
                    if o[0] in ("support", "play_project", "release", "play_release"):
                        if len(o) < 4 or o[1] != pnum or o[2] != pslot:
                            return False
                    elif o[0] in ("play_project_display", "play_release_display"):
                        if ds is None or len(o) < 4 or o[1] != ds or o[2] != pslot:
                            return False
                    else:
                        return False
                    if check_tok and mtok is not None and o[3] != mtok:
                        return False
                    if rel and (len(o) < 5 or o[4] != rel):
                        return False
                    if tok and (len(o) < 5 or o[4] != f"token:{tok}"):
                        return False
                    return True
                k = find_opt(lambda o: _proj_match(o, True))
                if not k:
                    k = find_opt(lambda o: _proj_match(o, False))
            if k:
                return k, idx, "ok"
            # If the matched partner_zoo/university was actually from a bonus frame (gainPartnerZoo/gainUniversity), let act_association finish!
            if ek in ("partner_zoo", "university") and ev["state"] in ("gainPartnerZoo", "gainUniversity"):
                kd = find_opt(lambda o: o[0] in ("done", "skip"))
                if kd:
                    return kd, None, "done_defer_bonus"
            return None, idx, f"missing_assoc:{ek}:{ev}"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_assoc_event"

    # 9. UPGRADE / UPGRADE_OR_WORKER
    if fkind in ("upgrade", "upgrade_or_worker"):
        want_kinds = ("upgrade",) if fkind == "upgrade" else ("upgrade", "hire_worker")
        hit = find_ev(want_kinds)
        if hit:
            idx, ev = hit
            if ev["kind"] == "upgrade":
                k = find_opt(lambda o: o[0] == "upgrade" and o[1] == ev["action"])
            else:
                k = find_opt(lambda o: o[0] in ("worker", "hire_worker"))
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_upg_wrk:{ev}"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_upg_wrk"

    # 10. GAIN_PARTNER_ZOO / GAIN_UNIVERSITY
    if fkind == "gain_partner_zoo":
        hit = find_ev(("partner_zoo",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "partner_zoo" and o[1] == ev["continent"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_pz:{ev['continent']}"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_pz"

    if fkind == "gain_university":
        hit = find_ev(("university",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "university" and o[1] == ev["university"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_uni:{ev['university']}"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_uni"

    # 11. CONSERVATION_TILE / REP_BONUS_TILE
    if fkind in ("conservation_tile", "rep_bonus_tile"):
        hit = find_ev(("bonus_tile",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "tile" and o[1] == ev["tile"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_tile:{ev['tile']}"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_tile"

    # 12. DISCARD_HAND / DISCARD_FINAL / AB_SUN / AB_POUCH / AB_GLIDE / AB_DIG
    if fkind == "discard_hand":
        hit = find_ev(("discard_hand",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] in ("discard", "discard_hand") and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_discard:{ev['card']}"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_discard"

    if fkind == "discard_final":
        hit = find_ev(("discard_final",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "discard_final" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_discard_final:{ev['card']}"
        return None, None, "no_discard_final"

    if fkind == "ab_sun":
        hit = find_ev(("discard_hand",), pred=lambda e: e["state"] == "effectSunbathing")
        if not hit:
            hit = find_ev(("discard_hand",), pred=lambda e: not e.get("in_break"))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "sell" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_sun"

    if fkind == "ab_pouch":
        hit = find_ev(("tuck",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "tuck" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_tuck:{ev['card']}"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_pouch"

    if fkind == "ab_dig":
        hit_d = find_ev(("discard_display",))
        hit_h = find_ev(("discard_hand",), pred=lambda e: not e.get("in_break"))
        if hit_d and (not hit_h or hit_d[1]["move_id"] <= hit_h[1]["move_id"]):
            idx, ev = hit_d
            ds = disp_slot(ev["card"])
            if ds is not None:
                k = find_opt(lambda o: o[0] == "discard_display" and o[1] == ds)
                if k:
                    return k, idx, "ok"
        if hit_h:
            idx, ev = hit_h
            k = find_opt(lambda o: o[0] == "discard_hand" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_dig"

    if fkind == "ab_glide":
        hit = find_ev(("discard_hand",), pred=lambda e: e["state"] == "effectGlide")
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "discard_hand" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_glide"

    if fkind == "ab_glide_bonus":
        hit = find_ev(("glide_bonus",))
        if hit:
            idx, ev = hit
            bon = ev["bonuses"]
            if "reputation" in bon:
                k = find_opt(lambda o: o[0] == "glide_rep")
            elif "appeal" in bon:
                k = find_opt(lambda o: o[0] == "glide_appeal")
            else:
                k = find_opt(lambda o: o[0] == "glide_kiosk")
            if k:
                return k, idx, "ok"
        if len(opts) == 1:
            return opts[0], None, "single_opt"
        return None, None, "no_glide_bonus"

    # 13. AB_SNAP / AB_MARK / AB_SHARK / AB_REEF / AB_CUT_DOWN / AB_EXPEDITION
    if fkind == "ab_snap":
        hit = find_ev(("snap",))
        if hit:
            idx, ev = hit
            ds = disp_slot(ev["card"])
            if ds is not None:
                k = find_opt(lambda o: o[0] in ("snap", "take") and o[1] == ds)
                if k:
                    return k, idx, "ok"
            return None, idx, f"missing_snap:{ev['card']}"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_snap"

    if fkind == "ab_mark":
        hit = find_ev(("mark",))
        if hit:
            idx, ev = hit
            ds = disp_slot(ev["card"])
            if ds is not None:
                k = find_opt(lambda o: o[0] == "mark" and o[1] == ds)
                if k:
                    return k, idx, "ok"
            return None, idx, f"missing_mark:{ev['card']}"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_mark"

    if fkind == "ab_shark":
        hit = find_ev(("discard_display",), pred=lambda e: e["state"] == "effectSharkAttack")
        if hit:
            idx, ev = hit
            ds = disp_slot(ev["card"])
            if ds is not None:
                k = find_opt(lambda o: o[0] == "shark" and o[1] == ds)
                if k:
                    return k, idx, "ok"
            return None, idx, f"missing_shark:{ev['card']}"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_shark"

    if fkind == "ab_reef":
        # Reef triggers all owned reef dwellers in any order (all resolve!)
        k = find_opt(lambda o: o[0] == "reef")
        if k:
            return k, None, "reef_any"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
        return None, None, "no_reef"

    if fkind == "ab_cut_down":
        hit = find_ev(("cut_down",))
        if hit:
            idx, ev = hit
            bidx = bld_idx_by_cells(ev.get("cells"))
            if bidx is not None:
                k = find_opt(lambda o: o[0] == "cut_down" and o[1] == bidx)
                if k:
                    return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_cut_down"

    if fkind == "ab_expedition":
        hit = find_ev(("expedition",))
        if not hit:
            hit = find_ev(("discard_hand",), pred=lambda e: e["state"] == "expedition")
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "expedition" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_expedition"

    # 14. CLEVER / ACT_CARDS_CLEVER / AB_BOOST / PLACE_MULTIPLIER
    if fkind in ("clever", "act_cards_clever"):
        hit = find_ev(("clever",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "clever" and o[1] == ev["action"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_clever:{ev['action']}"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_clever"

    if fkind == "ab_boost":
        hit = find_ev(("boost",))
        if hit:
            idx, ev = hit
            want_pos = int(ev.get("pos") or 5)
            k = find_opt(lambda o: o[0] == "boost" and o[1] == want_pos)
            if not k:
                k = find_opt(lambda o: o[0] == "boost")
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_boost"

    if fkind == "place_multiplier":
        hit = find_ev(("place_multiplier",))
        if hit:
            idx, ev = hit
            if ev.get("action"):
                k = find_opt(lambda o: o[0] == "multiplier" and o[1] == ev["action"])
                if k:
                    return k, idx, "ok"
            if len(opts) == 1:
                return opts[0], idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_mult"

    # 15. AB_TRADE
    if fkind == "ab_trade":
        hit = find_ev(("trade",))
        if hit:
            idx, ev = hit
            bon = ev["bonuses"]
            wants_rep = bon.get("reputation", 0) > 0
            if bon.get("xtoken", 0) < 0:
                want_h = "trade_rep_x" if wants_rep else "trade_x"
            else:
                want_h = "trade_rep_m" if wants_rep else "trade_m"
            k = find_opt(lambda o: o[0] == want_h)
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, "no_trade"

    # 16. AB_HUNTER / AB_PICK / AB_RESIST / AB_PROJECT / AB_SCUBA / AB_SEARCH_PET
    if fkind in ("ab_hunter", "ab_pick", "ab_resist", "ab_scuba", "ab_search_pet", "ab_project"):
        hit = find_ev(("keep_pick", "assertion_take", "search_pet"))
        if hit:
            idx, ev = hit
            cnum = ev["card"]
            k = find_opt(lambda o: len(o) >= 2 and o[1] == cnum)
            if k:
                return k, idx, "ok"
        discarded_in_turn = {e["card"] for e in plan.events if e["kind"] in ("discard_hand", "discard_final")}
        for k, o in parsed:
            if o[0] in ("pick", "take", "keep", "scuba") and len(o) >= 2 and o[1] not in discarded_in_turn:
                return k, None, "inferred_keep"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
        return None, None, f"no_{fkind}"

    # 17. MISC FRAMES
    if fkind == "waza_kind":
        hit = find_ev(("waza_kind",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "kind" and o[1] == ev["waza"])
            if k:
                return k, idx, "ok"
    if fkind == "ab_store":
        hit = find_ev(("store",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "store" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
    if fkind == "ab_increase_size":
        hit = find_ev(("increase_size",))
        if hit:
            idx, ev = hit
            old_idx = bld_idx_by_cells(ev["old_cells"])
            k = find_opt(lambda o: o[0] == "enlarge" and (old_idx is None or o[1] == old_idx) and norm_cells(o[2]) == ev["new_cells"])
            if k:
                return k, idx, "ok"
            return None, idx, f"missing_enlarge:{ev['new_cells']}"
    if fkind == "ab_recon_remove":
        hit = find_ev(("recon_remove",))
        if hit:
            idx, ev = hit
            bidx = bld_idx_by_cells(ev["cells"])
            if bidx is not None:
                k = find_opt(lambda o: o[0] == "recon_remove" and o[1] == bidx)
                if k:
                    return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
    if fkind == "ab_extra_shift":
        hit = find_ev(("extra_shift",))
        if hit:
            idx, ev = hit
            old_loc = str(ev.get("old_loc") or "")
            task_map = {"association_2": "reputation", "association_3": "partner_zoo", "association_4": "university", "association_5": "project"}
            want_task = task_map.get(old_loc)
            if want_task:
                k = find_opt(lambda o: o[0] == "shift" and o[1] == want_task)
                if k:
                    return k, idx, "ok"
            k = find_opt(lambda o: o[0] == "shift")
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
    if fkind == "move_animals":
        hit = find_ev(("move_animal",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "move" and o[1] == ev["card"])
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("done", "skip"))
        if k:
            return k, None, "done"
    if fkind == "ab_hypnosis_pick":
        hit = find_ev(("hypnosis",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "target" and o[1] == ev["target"])
            if k:
                return k, idx, "ok"
    if fkind == "ab_pilfer_pick":
        hit = find_ev(("pilfer_money", "pilfer_card"), seat_match=False)
        if hit:
            k = find_opt(lambda o: o[0] == "target")
            if k:
                return k, None, "ok"
    if fkind == "ab_pilfer":
        hit = find_ev(("pilfer_money", "pilfer_card"), seat_match=False)
        if hit:
            idx, ev = hit
            want = "money" if ev["kind"] == "pilfer_money" else "card"
            k = find_opt(lambda o: o[0] == want)
            if k:
                return k, idx, "ok"
        k = find_opt(lambda o: o[0] in ("money", "card"))
        if k:
            return k, None, "fallback_pilfer"
    if fkind == "ab_symbiosis":
        k = find_opt(lambda o: o[0] == "symbiosis")
        if k:
            return k, None, "symbiosis_any"
        k = find_opt(lambda o: o[0] in ("skip", "done"))
        if k:
            return k, None, "skip"
    if fkind == "continent_marker":
        hit = find_ev(("continent_marker",))
        if hit:
            idx, ev = hit
            k = find_opt(lambda o: o[0] == "continent" and o[1] == ev["continent"])
            if k:
                return k, idx, "ok"
    if fkind == "ab_archaeologist":
        k = find_opt(lambda o: o[0] == "bonus")
        if k:
            return k, None, "arch_bonus"

    if len(opts) == 1:
        return opts[0], None, "forced_single"
    return None, None, f"unhandled_{fkind}"


# ---------------------------------------------------------------------------
# Layer 1: Full Field-by-Field Diff
# ---------------------------------------------------------------------------

def extract_unmasked_hand_sizes(sess: Any, lay_cache: dict[str, Any]) -> tuple[int, int]:
    """Read exact unmasked `hand_size` for seat 0 and seat 1 via encoder player tokens."""
    if not lay_cache:
        lay = json.loads(sess.get_state_dict()["encoder_layout"])
        lay_cache["tdim"] = int(lay["token_dim"])
        lay_cache["hdr"] = int(lay["header"])
        lay_cache["pfeats"] = {f[0]: f[1] for t in lay["types"] if t["name"] == "player" for f in t["features"]}
    tdim, hdr, pf = lay_cache["tdim"], lay_cache["hdr"], lay_cache["pfeats"]
    toks = np.asarray(sess._encode(0)["features"], dtype=np.float32).reshape(-1, tdim)
    hs0 = hs1 = 0
    for t in toks:
        if t[0] == 1.0 and t[3] == 2.0:  # active player token
            hs = int(round(float(t[hdr + pf["hand_size"]]) * 20.0))
            if t[hdr + pf["me"]] == 1.0:
                hs0 = hs
            else:
                hs1 = hs
    return hs0, hs1


def _norm_buildings(blds: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return sorted(
        (b["kind"], int(b["size"]), norm_cells(b["cells"]), bool(b.get("occupied")))
        for b in blds
    )


def _norm_housing(pl: dict[str, Any]) -> dict[str, tuple[tuple[int, int], ...]]:
    by_id = {int(b["id"]): norm_cells(b["cells"]) for b in (pl.get("buildings") or [])}
    out = {}
    for cnum, val in (pl.get("housing") or {}).items():
        bid = int(val[0]) if isinstance(val, list) else int(val)
        out[str(cnum)] = by_id.get(bid, ())
    return out


def diff_states(cpp: dict[str, Any], bga: dict[str, Any], cpp_hand_sizes: tuple[int, int]) -> dict[str, tuple[Any, Any]]:
    diffs: dict[str, tuple[Any, Any]] = {}

    for seat in (0, 1):
        cp = cpp["players"][seat]
        bp = bga["players"][seat]
        pfx = f"p{seat}"

        # 1. Player numerics
        for fld in ("money", "appeal", "conservation", "reputation", "xtokens"):
            if int(cp[fld]) != int(bp[fld]):
                diffs[f"{pfx}.{fld}"] = (int(bp[fld]), int(cp[fld]))
        if cpp_hand_sizes[seat] != len(bp["hand"]):
            diffs[f"{pfx}.hand_size"] = (len(bp["hand"]), cpp_hand_sizes[seat])
        if len(cp["tucked"]) != len(bp["tucked"]):
            diffs[f"{pfx}.tucked_count"] = (len(bp["tucked"]), len(cp["tucked"]))

        # 2. Action zone
        if cp["slots"] != bp["slots"]:
            diffs[f"{pfx}.slots"] = (bp["slots"], cp["slots"])
        if sorted(cp["upgraded"]) != sorted(bp["upgraded"]):
            diffs[f"{pfx}.upgraded"] = (sorted(bp["upgraded"]), sorted(cp["upgraded"]))
        c_at = {k: sorted(v) for k, v in (cp.get("action_tokens") or {}).items() if v}
        b_at = {k: sorted(v) for k, v in (bp.get("action_tokens") or {}).items() if v}
        if c_at != b_at:
            diffs[f"{pfx}.action_tokens"] = (b_at, c_at)

        # 3. Association & board
        if int(cp["workers"]) != int(bp["workers"]):
            diffs[f"{pfx}.workers"] = (int(bp["workers"]), int(cp["workers"]))
        c_wo = {k: int(v) for k, v in (cp.get("workers_out") or {}).items() if int(v) > 0}
        b_wo = {k: int(v) for k, v in (bp.get("workers_out") or {}).items() if int(v) > 0}
        if c_wo != b_wo:
            diffs[f"{pfx}.workers_out"] = (b_wo, c_wo)
        if sorted(cp["partner_zoos"]) != sorted(bp["partner_zoos"]):
            diffs[f"{pfx}.partner_zoos"] = (sorted(bp["partner_zoos"]), sorted(cp["partner_zoos"]))
        if sorted(cp["universities"]) != sorted(bp["universities"]):
            diffs[f"{pfx}.universities"] = (sorted(bp["universities"]), sorted(cp["universities"]))
        if list(cp["tokens"]) != list(bp["tokens"]):
            diffs[f"{pfx}.tokens"] = (list(bp["tokens"]), list(cp["tokens"]))
        if _norm_buildings(cp["buildings"]) != _norm_buildings(bp["buildings"]):
            diffs[f"{pfx}.buildings"] = (_norm_buildings(bp["buildings"]), _norm_buildings(cp["buildings"]))
        if _norm_housing(cp) != _norm_housing(bp):
            diffs[f"{pfx}.housing"] = (_norm_housing(bp), _norm_housing(cp))
        if sorted(cp["zoo_cards"]) != sorted(bp["zoo_cards"]):
            diffs[f"{pfx}.zoo_cards"] = (sorted(bp["zoo_cards"]), sorted(cp["zoo_cards"]))
        c_ct = {str(k): v for k, v in (cp.get("card_tokens") or {}).items() if v}
        b_ct = {str(k): v for k, v in (bp.get("card_tokens") or {}).items() if v}
        if c_ct != b_ct:
            diffs[f"{pfx}.card_tokens"] = (b_ct, c_ct)

        cmw = cp.get("marine_worlds") or {}
        bmw = bp.get("marine_worlds") or {}
        if int(cmw.get("gray_tiles") or 0) != int(bmw.get("gray_tiles") or 0):
            diffs[f"{pfx}.gray_tiles"] = (int(bmw.get("gray_tiles") or 0), int(cmw.get("gray_tiles") or 0))
        if bool(cmw.get("hand_plus1")) != bool(bmw.get("hand_plus1")):
            diffs[f"{pfx}.hand_plus1"] = (bool(bmw.get("hand_plus1")), bool(cmw.get("hand_plus1")))
        if int(cmw.get("camouflage_left") or 0) != int(bmw.get("camouflage_left") or 0):
            diffs[f"{pfx}.camouflage_left"] = (int(bmw.get("camouflage_left") or 0), int(cmw.get("camouflage_left") or 0))

    # 4. Public & Marine Worlds shared fields
    if cpp.get("display") != bga.get("display"):
        diffs["display"] = (bga.get("display"), cpp.get("display"))
    if cpp.get("display_marks") != bga.get("display_marks"):
        diffs["display_marks"] = (bga.get("display_marks"), cpp.get("display_marks"))
    if sorted(cpp.get("projects") or []) != sorted(bga.get("projects") or []):
        diffs["projects"] = (sorted(bga.get("projects") or []), sorted(cpp.get("projects") or []))
    c_pt = {k: {sk: sv for sk, sv in v.items()} for k, v in (cpp.get("project_tokens") or {}).items() if v}
    b_pt = {k: {sk: sv for sk, sv in v.items()} for k, v in (bga.get("project_tokens") or {}).items() if v}
    if c_pt != b_pt:
        diffs["project_tokens"] = (b_pt, c_pt)
    if int(cpp.get("break_pos") or 0) != int(bga.get("break_pos") or 0):
        diffs["break_pos"] = (int(bga.get("break_pos") or 0), int(cpp.get("break_pos") or 0))
    if int(cpp.get("donations") or 0) != int(bga.get("donations") or 0):
        diffs["donations"] = (int(bga.get("donations") or 0), int(cpp.get("donations") or 0))
    c_bt = {str(k): sorted(v) for k, v in (cpp.get("bonus_tiles") or {}).items() if v}
    b_bt = {str(k): sorted(v) for k, v in (bga.get("bonus_tiles") or {}).items() if v}
    if c_bt != b_bt:
        diffs["bonus_tiles"] = (b_bt, c_bt)
    cmw_pub = cpp.get("marine_worlds") or {}
    bmw_pub = bga.get("marine_worlds") or {}
    if cmw_pub.get("rep_bonus_tile") != bmw_pub.get("rep_bonus_tile"):
        diffs["rep_bonus_tile"] = (bmw_pub.get("rep_bonus_tile"), cmw_pub.get("rep_bonus_tile"))

    return diffs


# ---------------------------------------------------------------------------
# Turn Segmentation & Main Driver
# ---------------------------------------------------------------------------

def segment_turns(moves: list[MovePacket], gs_map: dict[str, str]) -> list[tuple[int, int, str, bool]]:
    starts: list[tuple[int, str]] = []
    for i, mv in enumerate(moves):
        has_ta = False
        ap = None
        for n in mv.table_notifs:
            if n.get("type") == "gameStateChange":
                a = n.get("args") if isinstance(n.get("args"), dict) else {}
                nm = gs_map.get(str(a.get("id")))
                if nm == "turnAction":
                    has_ta = True
                elif nm == "chooseActionCard" and has_ta:
                    ap = str(a.get("active_player") or "")
        if has_ta and ap:
            starts.append((i + 1, ap))

    turns: list[tuple[int, int, str, bool]] = []
    for ti, (s_idx, ap) in enumerate(starts):
        e_idx = starts[ti + 1][0] if ti + 1 < len(starts) else len(moves)
        if s_idx >= e_idx:
            continue
        has_break = False
        has_end = False
        for j in range(s_idx, e_idx):
            for n in moves[j].table_notifs:
                t = n.get("type")
                if t == "startBreak":
                    has_break = True
                elif t in ("finalScoring", "playerConcedeGame"):
                    has_end = True
                    break
            if has_end:
                break
        if has_end:
            continue
        turns.append((s_idx, e_idx, ap, has_break))
    return turns


def run_audit(dumps_dir: Path, limit: int = 0, only_tid: str | None = None, include_base: bool = False, json_out: str | None = None) -> None:
    t0 = time.time()
    card_data = an.card_data()
    map_cells = an.maps()
    map_infos = an.map_infos()

    all_files = list(dumps_dir.iterdir())
    full_by_tid: dict[str, list[Path]] = defaultdict(list)
    log_by_tid: dict[str, list[Path]] = defaultdict(list)
    for p in all_files:
        name = p.name
        if name.startswith("arknova-full-") and name.endswith(".json"):
            full_by_tid[name.split("-")[2]].append(p)
        elif name.startswith("arknova-logs-") and name.endswith(".json"):
            log_by_tid[name.split("-")[2]].append(p)

    pairs: list[tuple[str, Path, Path, dict[str, Any]]] = []
    for tid, lps in sorted(log_by_tid.items()):
        if only_tid and tid != only_tid:
            continue
        fps = full_by_tid.get(tid)
        if not fps:
            continue
        fp, lp = sorted(fps)[0], sorted(lps)[0]
        jf = json.loads(fp.read_text(encoding="utf-8"))
        gd = jf.get("gamedatas") or {}
        if not gd or len(gd.get("players") or {}) != 2:
            continue
        if not include_base and not gd.get("isMarine"):
            continue
        pairs.append((tid, fp, lp, gd))
        if limit and len(pairs) >= limit:
            break

    print(f"Loaded {len(pairs)} paired replays in {time.time() - t0:.1f}s")

    turns_total = 0
    turns_replayed = 0
    turns_exact_zero_diff = 0
    turns_with_diff = 0
    turns_aborted = 0
    breaks_replayed = 0
    breaks_zero_diff = 0

    abort_reasons = Counter()
    abort_samples: dict[str, list[Any]] = defaultdict(list)
    field_diff_counts = Counter()
    field_diff_samples: dict[str, list[Any]] = defaultdict(list)

    l2_steps_total = 0
    l2_aligned = 0
    l2_reorder = Counter()
    l2_cpp_extra_frame = Counter()
    l2_bga_extra_state = Counter()
    l2_option_missing = Counter()
    l2_option_missing_samples: dict[str, list[Any]] = defaultdict(list)

    lay_cache: dict[str, Any] = {}

    with an._Session("", game_id="arknova_mw") as sess:
        for tid, fp, lp, gd in pairs:
            jl = json.loads(lp.read_text(encoding="utf-8"))
            gamelogs = jl.get("gamelogs") or []
            if not gamelogs:
                continue
            moves = group_gamelogs(gamelogs)
            tracker = BgaReplayTracker(gd, card_data, map_cells, map_infos)
            turns = segment_turns(moves, tracker.gs_map)

            cursor = 0
            for (s_idx, e_idx, active_pid, has_break) in turns:
                while cursor < s_idx:
                    tracker.apply_move(moves[cursor])
                    cursor += 1

                turn_moves = moves[s_idx:e_idx]
                if not turn_moves:
                    continue
                turns_total += 1

                next_ap = None
                for n in reversed(moves[e_idx - 1].table_notifs):
                    if n.get("type") == "gameStateChange":
                        a = n.get("args") if isinstance(n.get("args"), dict) else {}
                        if tracker.gs_map.get(str(a.get("id"))) == "chooseActionCard":
                            next_ap = str(a.get("active_player") or "")
                            break
                if not next_ap:
                    next_ap = tracker.pids[1 - tracker.seat_of[active_pid]]

                deck_top, final_top = extract_turn_deck_draws(turn_moves, tracker.gs_map)
                try:
                    pre_sd = tracker.build_cpp_state(active_pid, deck_top=deck_top, final_deck_top=final_top)
                except Exception as e:
                    turns_aborted += 1
                    r = f"pre_convert_err:{type(e).__name__}"
                    abort_reasons[r] += 1
                    continue

                move_metas: list[dict[str, Any]] = []
                while cursor < e_idx:
                    move_metas.append(tracker.apply_move(moves[cursor]))
                    cursor += 1
                try:
                    post_bga = tracker.build_cpp_state(next_ap)
                except Exception as e:
                    turns_aborted += 1
                    abort_reasons[f"post_convert_err:{type(e).__name__}"] += 1
                    continue

                plan = TurnActionPlan(turn_moves, move_metas, tracker.gs_map, tracker.seat_of)

                try:
                    sess.load_external_state(json.dumps(pre_sd))
                except Exception as e:
                    turns_aborted += 1
                    r = f"load_err:{str(e)[:60]}"
                    abort_reasons[r] += 1
                    if len(abort_samples[r]) < 5:
                        abort_samples[r].append((tid, turn_moves[0].move_id, str(e)[:140]))
                    continue

                consumed: set[int] = set()
                cpp_frames_seen: list[str] = []
                # Filter out chooseActionCard (root turn choice) from inside-turn interactive bga_states
                turn_bga_states = [x for x in plan.bga_states if x[1] != "chooseActionCard"]
                bga_state_idx = 0
                start_seat = tracker.seat_of[active_pid]
                main_action_taken = False
                aborted = False
                abort_tag = ""

                for step_i in range(60):
                    st = json.loads(sess.get_state_dict()["core_json"])
                    stack = st.get("stack") or []
                    if st.get("over") or not stack:
                        break
                    top = stack[-1]
                    fkind = top["kind"]
                    fplayer = int(top["player"])

                    if step_i > 0 and fkind == "turn" and len(stack) == 1 and (main_action_taken or fplayer != start_seat):
                        break

                    cpp_frames_seen.append(fkind)
                    opts = [k for k, _ in sess.external_options()]
                    if not opts:
                        aborted = True
                        abort_tag = f"zero_opts:{fkind}"
                        break

                    # Layer 2 state alignment check (steps inside the turn)
                    if step_i > 0 and bga_state_idx < len(turn_bga_states):
                        bmid, bname, bseat, bargs = turn_bga_states[bga_state_idx]
                        l2_steps_total += 1
                        if bga_state_aligned(bname, fkind) and (bseat is None or bseat == fplayer):
                            l2_aligned += 1
                            bga_state_idx += 1
                        else:
                            later = next(
                                (j for j in range(bga_state_idx + 1, len(turn_bga_states))
                                 if bga_state_aligned(turn_bga_states[j][1], fkind)),
                                None,
                            )
                            if later is not None:
                                l2_reorder[(bname, fkind)] += 1
                            else:
                                l2_cpp_extra_frame[(fkind, bname)] += 1

                    opt_key, ev_idx, tag = match_option_for_frame(top, st, opts, plan, consumed)
                    if opt_key is None:
                        aborted = True
                        abort_tag = f"{fkind}:{tag}"
                        if tag.startswith("missing_"):
                            l2_option_missing[tag.split(":")[0]] += 1
                            if len(l2_option_missing_samples[tag.split(":")[0]]) < 8:
                                l2_option_missing_samples[tag.split(":")[0]].append((
                                    tid, turn_moves[0].move_id, pre_sd["map"], fkind, tag, opts[:5]
                                ))
                        break

                    if ev_idx is not None:
                        consumed.add(ev_idx)
                        if plan.events[ev_idx]["kind"] in ("choose_action", "take_xtoken"):
                            main_action_taken = True
                    pre_zoo = set((st["players"][fplayer].get("zoo_cards") or []))
                    try:
                        an.apply_key(sess, opt_key)
                    except Exception as e:
                        aborted = True
                        abort_tag = f"apply_err:{fkind}:{str(e)[:50]}"
                        break
                    # Mark any card auto-played by C++ settle() as consumed so the cursor stays aligned
                    post_st = json.loads(sess.get_state_dict()["core_json"])
                    added_cards = set((post_st["players"][fplayer].get("zoo_cards") or [])) - pre_zoo
                    for ac in added_cards:
                        for idx_e, ev_e in enumerate(plan.events):
                            if idx_e not in consumed and ev_e["kind"] in ("play_animal", "play_sponsor") and ev_e.get("card") == ac and ev_e.get("seat") == fplayer:
                                consumed.add(idx_e)
                                break
                else:
                    aborted = True
                    abort_tag = "max_steps_60"

                if aborted:
                    turns_aborted += 1
                    parts = abort_tag.split(":")
                    short_tag = f"{parts[0]}:{parts[1]}" if len(parts) >= 2 else abort_tag
                    abort_reasons[short_tag] += 1
                    if len(abort_samples[short_tag]) < 5:
                        abort_samples[short_tag].append((tid, turn_moves[0].move_id, pre_sd["map"], abort_tag[:120]))
                    continue

                for j in range(bga_state_idx, len(turn_bga_states)):
                    _, bname, _, _ = turn_bga_states[j]
                    if bname not in ("chooseActionCard", "resolveChoice"):
                        if not any(bga_state_aligned(bname, cf) for cf in cpp_frames_seen):
                            l2_bga_extra_state[bname] += 1

                post_cpp = json.loads(sess.get_state_dict()["core_json"])
                cpp_hs = extract_unmasked_hand_sizes(sess, lay_cache)
                turns_replayed += 1
                if has_break:
                    breaks_replayed += 1

                diffs = diff_states(post_cpp, post_bga, cpp_hs)
                if not diffs:
                    turns_exact_zero_diff += 1
                    if has_break:
                        breaks_zero_diff += 1
                else:
                    turns_with_diff += 1
                    for fld, (bv, cv) in diffs.items():
                        agg_fld = "player." + fld.split(".", 1)[1] if fld.startswith(("p0.", "p1.")) else fld
                        field_diff_counts[agg_fld] += 1
                        if len(field_diff_samples[agg_fld]) < 12:
                            field_diff_samples[agg_fld].append((
                                tid,
                                turn_moves[0].move_id,
                                pre_sd["map"],
                                "BREAK" if has_break else "TURN",
                                f"bga={bv!r} vs cpp={cv!r}",
                                [e["kind"] for e in plan.events[:6]],
                            ))

    elapsed = time.time() - t0
    print("\n" + "=" * 78)
    print(f"FIELD-LEVEL SHADOW REPLAY AUDIT REPORT  ({len(pairs)} games, {elapsed:.1f}s)")
    print("=" * 78)
    print(f"Turns total:        {turns_total}")
    print(f"Turns replayed:     {turns_replayed} ({100 * turns_replayed / max(1, turns_total):.2f}%)")
    print(f"  Zero-diff exact:  {turns_exact_zero_diff}/{turns_replayed} ({100 * turns_exact_zero_diff / max(1, turns_replayed):.2f}%)")
    print(f"  With field diffs: {turns_with_diff}/{turns_replayed} ({100 * turns_with_diff / max(1, turns_replayed):.2f}%)")
    print(f"  Breaks replayed:  {breaks_replayed} (zero-diff: {breaks_zero_diff}/{breaks_replayed})")
    print(f"Turns aborted:      {turns_aborted} ({100 * turns_aborted / max(1, turns_total):.2f}%)")

    print("\n--- LAYER 1: FIELD-LEVEL DIFFS (BGA vs C++) ---")
    for fld, cnt in field_diff_counts.most_common(40):
        print(f"  {fld:28s} {cnt:5d}")
        for s in field_diff_samples[fld][:4]:
            print(f"      sample: tid={s[0]} mid={s[1]} map={s[2]} {s[3]} | {s[4]} | evs={s[5]}")

    print("\n--- LAYER 2: STATE MACHINE & OPTION AUDIT ---")
    print(f"  Aligned steps: {l2_aligned}/{l2_steps_total} ({100 * l2_aligned / max(1, l2_steps_total):.2f}%)")
    print("  Top Option Missing (C++ rejected a real BGA move!):")
    for k, cnt in l2_option_missing.most_common(25):
        print(f"    {k:28s} {cnt:5d}")
        for s in l2_option_missing_samples[k][:4]:
            print(f"      sample: tid={s[0]} mid={s[1]} map={s[2]} frame={s[3]} {s[4]} opts={s[5][:3]}")
    print("  Top State Reorder Pairs (BGA state vs C++ frame):")
    for (bn, cf), cnt in l2_reorder.most_common(20):
        print(f"    BGA={bn:28s} vs C++={cf:24s} : {cnt:5d}")
    print("  Top C++ Extra/Dead Frames (C++ asked frame not aligned with BGA):")
    for (cf, bn), cnt in l2_cpp_extra_frame.most_common(20):
        print(f"    C++={cf:24s} while BGA={bn:28s} : {cnt:5d}")
    print("  Top BGA Extra States (C++ never pushed this state):")
    for bn, cnt in l2_bga_extra_state.most_common(20):
        print(f"    BGA={bn:30s} : {cnt:5d}")

    print("\n--- ABORT BREAKDOWN ---")
    for k, cnt in abort_reasons.most_common(25):
        print(f"  {k:34s} {cnt:5d}")
        for s in abort_samples[k][:2]:
            print(f"      sample: {s}")

    if json_out:
        summary = {
            "games": len(pairs),
            "elapsed_s": round(elapsed, 2),
            "turns_total": turns_total,
            "turns_replayed": turns_replayed,
            "turns_exact_zero_diff": turns_exact_zero_diff,
            "turns_with_diff": turns_with_diff,
            "turns_aborted": turns_aborted,
            "breaks_replayed": breaks_replayed,
            "breaks_zero_diff": breaks_zero_diff,
            "field_diff_counts": dict(field_diff_counts.most_common()),
            "field_diff_samples": {k: v for k, v in field_diff_samples.items()},
            "l2_steps_total": l2_steps_total,
            "l2_aligned": l2_aligned,
            "l2_option_missing": dict(l2_option_missing.most_common()),
            "l2_option_missing_samples": {k: v for k, v in l2_option_missing_samples.items()},
            "l2_reorder": {f"{k[0]} -> {k[1]}": v for k, v in l2_reorder.most_common(40)},
            "l2_cpp_extra_frame": {f"{k[0]} @ {k[1]}": v for k, v in l2_cpp_extra_frame.most_common(40)},
            "l2_bga_extra_state": dict(l2_bga_extra_state.most_common(40)),
            "abort_reasons": dict(abort_reasons.most_common(40)),
            "abort_samples": {k: v for k, v in abort_samples.items()},
        }
        Path(json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote structured report to {json_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps-dir", default="/mnt/d/cursor/bga-dinoboard/bridge/dumps")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tid", default=None)
    ap.add_argument("--include-base", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    run_audit(Path(args.dumps_dir), limit=args.limit, only_tid=args.tid, include_base=args.include_base, json_out=args.json_out)
