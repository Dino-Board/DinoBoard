from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
ORACLE_PHP = THIS_DIR / "bga_4mode_oracle.php"
ORACLE_CPP_SRC = THIS_DIR / "swd_cpp_4mode_oracle.cpp"
ORACLE_CPP_BIN = Path(f"/tmp/swd_cpp_4mode_oracle_{os.getuid()}")

MODES = (
    ("base", 0, 0, 0),
    ("pantheon", 1, 0, 1),
    ("agora", 0, 1, 2),
    ("pa", 1, 1, 3),
)

MATERIAL_KINDS = (
    "wonder",
    "building",
    "progress_token",
    "divinity",
    "conspiracy",
    "decree",
    "mythology_token",
    "offering_token",
)
MATERIAL_COUNTS = (16, 91, 15, 16, 16, 16, 10, 3)
MATERIAL_OFFSETS = (0, 16, 107, 122, 138, 154, 170, 180)
FLAG_NAMES = ("face_up", "constructed", "prepared", "triggered", "locked", "snake_marked")
ZONE_NAMES = (
    "box",
    "deck",
    "selection",
    "board",
    "draft_pool",
    "discard",
    "player_area",
    "wonder_foundation",
    "conspiracy_foundation",
    "pantheon",
    "senate",
    "excluded",
)

PHP_PHASES = {
    1: "game_setup",
    5: "select_wonder",
    10: "wonder_selected",
    15: "next_age",
    20: "select_start_player",
    25: "start_player_selected",
    30: "player_turn",
    31: "choose_conspirator_action",
    32: "choose_conspiracy",
    33: "choose_conspire_remnant_position",
    34: "senate_actions",
    35: "place_influence",
    36: "move_influence",
    37: "remove_influence",
    38: "trigger_unprepared_conspiracy",
    39: "construct_building_from_box",
    40: "construct_last_row_building",
    41: "destroy_constructed_wonder",
    42: "discard_available_card",
    43: "lock_progress_token",
    44: "move_decree",
    45: "choose_progress_token",
    46: "swap_building",
    47: "take_building",
    48: "take_unconstructed_wonder",
    49: "player_switch",
    50: "choose_and_place_divinity",
    51: "deconstruct_wonder",
    52: "construct_wonder_with_discarded_building",
    53: "choose_enki_progress_token",
    54: "place_snake_token",
    55: "discard_age_card",
    56: "place_minerva_token",
    57: "discard_military_token",
    58: "apply_military_token",
    59: "choose_divinity_from_top_cards",
    61: "choose_divinity_deck",
    62: "choose_divinity_from_deck",
    65: "choose_opponent_building",
    75: "choose_progress_token_from_box",
    85: "choose_discarded_building",
    95: "next_player_turn",
    98: "game_end_debug",
    99: "terminal",
}

CPP_PHASES = (
    "game_setup",
    "chance",
    "select_wonder",
    "terminal",
    "choose_progress_token",
    "select_start_player",
    "player_turn",
    "choose_discarded_building",
    "choose_progress_token_from_box",
    "choose_and_place_divinity",
    "choose_opponent_building",
    "choose_conspiracy",
    "choose_conspire_remnant_position",
    "trigger_prepared_conspiracy",
    "trigger_unprepared_conspiracy",
    "choose_conspirator_action",
    "senate_actions_left",
    "senate_actions_center",
    "senate_actions_right",
    "place_influence",
    "place_influence_forced",
    "move_influence",
    "choose_divinity_deck",
    "choose_divinity_from_deck",
    "choose_enki_progress_token",
    "place_snake_token",
    "take_building",
    "discard_age_card",
    "deconstruct_wonder",
    "construct_wonder_with_discarded_building",
    "take_unconstructed_wonder",
    "place_minerva_token",
    "discard_military_token",
    "apply_military_token",
    "choose_divinity_from_top_cards",
    "remove_influence",
    "construct_building_from_box",
    "construct_last_row_building",
    "discard_available_card_required",
    "discard_available_card_optional",
    "lock_progress_token",
    "move_decree",
    "swap_building",
    "destroy_constructed_wonder",
    "resolve_military_step",
    "end_military_batch",
    "check_immediate_terminal",
    "reveal_draft_after_conspiracy_discard",
    "choose_payment_plan",
)

AGORA_ROWS = {
    1: ((5, 7, 9), (4, 6, 8, 10), (3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), (1, 3, 5, 7, 9, 11, 13)),
    2: ((1, 3, 5, 7, 9, 11, 13), (2, 4, 6, 8, 10, 12), (3, 5, 7, 9, 11), (4, 6, 8, 10), (5, 7, 9)),
    3: ((6, 8), (5, 7, 9), (4, 6, 8, 10), (3, 5, 7, 9, 11), (4, 6, 8, 10), (5, 7, 9), (6, 8)),
}
BASE_ROWS = {
    1: ((5, 7), (4, 6, 8), (3, 5, 7, 9), (2, 4, 6, 8, 10), (1, 3, 5, 7, 9, 11)),
    2: ((1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10), (3, 5, 7, 9), (4, 6, 8), (5, 7)),
    3: ((5, 7), (4, 6, 8), (3, 5, 7, 9), (4, 8), (3, 5, 7, 9), (4, 6, 8), (5, 7)),
}
TOKEN_POSITIONS_AGORA = {"mythology_token": (4, 6, 12, 14, 17), "offering_token": (7, 9, 12)}
TOKEN_POSITIONS_BASE = {"mythology_token": (2, 4, 9, 11, 13), "offering_token": (6, 8, 10)}


def material_index(kind: str, material_id: int) -> int:
    return MATERIAL_OFFSETS[MATERIAL_KINDS.index(kind)] + material_id - 1


def material_ref(index: int) -> tuple[str, int]:
    for kind, offset, count in zip(MATERIAL_KINDS, MATERIAL_OFFSETS, MATERIAL_COUNTS):
        if offset <= index < offset + count:
            return kind, index - offset + 1
    raise ValueError(f"Unknown material index: {index}")


def draft_position(age: int, slot: int, has_agora: bool) -> int:
    rows = AGORA_ROWS[age] if has_agora else BASE_ROWS[age]
    rem = slot
    for row, columns in enumerate(rows, 1):
        if rem < len(columns):
            return age * 1000 + row * 100 + columns[rem]
        rem -= len(columns)
    raise ValueError(f"Unknown draft slot: age={age} slot={slot} agora={has_agora}")


def flags_list(mask: int) -> list[str]:
    return [name for bit, name in enumerate(FLAG_NAMES) if mask & (1 << bit)]


def seat(player_id) -> int | None:
    if player_id in (1, "1"):
        return 0
    if player_id in (2, "2"):
        return 1
    return None


def first_difference(left, right, pointer: str = ""):
    if type(left) is not type(right):
        return pointer or "/", left, right
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right), key=str):
            child = f"{pointer}/{key}"
            if key not in left:
                return child, "<missing>", right[key]
            if key not in right:
                return child, left[key], "<missing>"
            diff = first_difference(left[key], right[key], child)
            if diff is not None:
                return diff
        return None
    if isinstance(left, (list, tuple)):
        for idx in range(min(len(left), len(right))):
            diff = first_difference(left[idx], right[idx], f"{pointer}/{idx}")
            if diff is not None:
                return diff
        if len(left) != len(right):
            idx = min(len(left), len(right))
            return f"{pointer}/{idx}", (left[idx] if idx < len(left) else "<missing>"), (right[idx] if idx < len(right) else "<missing>")
        return None
    if left != right:
        return pointer or "/", left, right
    return None


def canonical_observation(state: dict, player: int, legal_actions: list[str]) -> dict:
    materials = []
    for index, mat in enumerate(state["materials"]):
        known = bool(mat["known_to"] & (1 << player))
        vis_flags = [f for f in mat["flags"] if f != "locked" or known]
        materials.append({
            "identity": f'{mat["kind"]}:{mat["id"]}' if known else None,
            "zone": mat["zone"],
            "position": mat["position"],
            "owner": mat["owner"],
            "flags": vis_flags,
            "_sort_id": index + 1 if known else 0,
        })
    materials.sort(key=lambda m: (
        ZONE_NAMES.index(m["zone"]),
        -1 if m["owner"] is None else m["owner"],
        m["position"],
        sum(1 << FLAG_NAMES.index(f) for f in m["flags"]),
        m["_sort_id"],
    ))
    for m in materials:
        del m["_sort_id"]
    return {
        "player": player,
        "phase": state["phase"],
        "actor": state["actor"],
        "pending": state["pending"],
        "players": state["players"],
        "tracks": state["tracks"],
        "senate_influence": state["senate_influence"],
        "senate_reserve": state["senate_reserve"],
        "materials": materials,
        "terminal": state["terminal"],
        "legal_actions": sorted(legal_actions) if state["actor"] == player else [],
    }


def cpp_canonical_state(raw: dict) -> dict:
    raw_mats = raw["materials"]
    age, game_start, age_start, conflict, minerva, military = raw["tracks"]
    pending = [
        {"select_wonder": "wonder_selection", "next_player_turn": "turn_end"}.get(CPP_PHASES[node[0]], CPP_PHASES[node[0]])
        for node in reversed(raw["pending"])
        if CPP_PHASES[node[0]] not in (
            "resolve_military_step",
            "end_military_batch",
            "check_immediate_terminal",
            "reveal_draft_after_conspiracy_discard",
        )
    ]
    if raw["pending_turn"] is not None:
        pending.append("turn_end")
    if CPP_PHASES[raw["current"][0]] == "discard_military_token" and sum(v == 0 for v in military) > 1:
        pending.insert(0, "apply_military_token")
    reason = ("ongoing", "military", "scientific", "political", "civilian", "draw")[raw["terminal"][0]]
    winner = None if raw["terminal"][1] < 0 else raw["terminal"][1]

    mats_out = []
    for index, pl in enumerate(raw_mats):
        kind, mat_id = material_ref(index)
        zone = ZONE_NAMES[pl[0]]
        pos = pl[1]
        if zone == "selection" and kind != "wonder" and pos >= 100:
            pos = 0 if pos // 100 == 28 else pos % 100
        if zone == "deck":
            group = pos // 10 if kind == "divinity" else 0
            offset = MATERIAL_OFFSETS[MATERIAL_KINDS.index(kind)]
            count = MATERIAL_COUNTS[MATERIAL_KINDS.index(kind)]
            ordered = sorted(
                (
                    cand for cand in range(offset, offset + count)
                    if raw_mats[cand][0] == 1 and (raw_mats[cand][1] // 10 if kind == "divinity" else 0) == group
                ),
                key=lambda cand: (raw_mats[cand][1], cand),
            )
            pos = (group * 10 if kind == "divinity" else 0) + ordered.index(index) + 1
        if zone in ("discard", "player_area", "excluded"):
            pos = 0
        mats_out.append({
            "kind": kind,
            "id": mat_id,
            "zone": zone,
            "position": pos,
            "owner": None if pl[2] == -1 else pl[2],
            "known_to": pl[3],
            "flags": flags_list(pl[4]),
        })
    return {
        "phase": CPP_PHASES[raw["current"][0]],
        "actor": None if raw["current"][0] == 3 else raw["current"][1],
        "pending": pending,
        "players": [
            {"coins": p[0], "astarte_coins": p[1], **raw["referee_players"][idx]}
            for idx, p in enumerate(raw["players"])
        ],
        "tracks": {
            "age": age,
            "game_start_player": game_start,
            "age_start_player": None if age == 0 else age_start,
            "conflict_position": conflict,
            "minerva_position": minerva,
            "military_tokens": ["available" if v == 0 else "taken" for v in military],
        },
        "senate_influence": raw["senate_influence"],
        "senate_reserve": raw["senate_reserve"],
        "materials": mats_out,
        "terminal": {"reason": reason, "winner": winner, "returns": raw["returns"]},
    }


def visible_materials(gamedatas: dict) -> set[tuple[str, int]]:
    vis: set[tuple[str, int]] = set()

    def add(kind: str, val):
        if isinstance(val, bool) or not isinstance(val, int):
            return
        if 1 <= val <= MATERIAL_COUNTS[MATERIAL_KINDS.index(kind)]:
            vis.add((kind, val))

    def add_rows(kind: str, rows, keys=("id",)):
        if isinstance(rows, dict):
            rows = list(rows.values())
        if not isinstance(rows, (list, tuple)):
            return
        for r in rows:
            if isinstance(r, int):
                add(kind, r)
            elif isinstance(r, dict):
                for k in keys:
                    if k in r:
                        add(kind, r[k])
                        break

    wonders = gamedatas.get("wondersSituation", {})
    if isinstance(wonders, dict):
        add_rows("wonder", wonders.get("selection", []))
        for pid in ("1", "2", 1, 2):
            add_rows("wonder", wonders.get(pid, []), ("wonder", "id"))
    args = gamedatas.get("gamestate", {}).get("args", {})
    if not isinstance(args, dict):
        args = {}
    dp = args.get("draftpool", gamedatas.get("draftpool", {}))
    if isinstance(dp, dict):
        add_rows("building", dp.get("cards", []), ("building",))
    add_rows("building", gamedatas.get("discardedBuildings", []))
    pb = gamedatas.get("playerBuildings", {})
    if isinstance(pb, dict):
        for rows in pb.values():
            add_rows("building", rows)
    for kind, key in (
        ("progress_token", "progressTokensSituation"),
        ("mythology_token", "mythologyTokensSituation"),
        ("offering_token", "offeringTokensSituation"),
    ):
        sit = gamedatas.get(key, {})
        if isinstance(sit, dict):
            add_rows(kind, sit.get("board", []))
            for pid in ("1", "2", 1, 2):
                add_rows(kind, sit.get(pid, []))
    divs = gamedatas.get("divinitiesSituation", {})
    if isinstance(divs, dict):
        spaces = divs.get("spaces", {})
        add_rows("divinity", spaces)
        for pid in ("1", "2", 1, 2):
            add_rows("divinity", divs.get(pid, []))
        for sp in (spaces.values() if isinstance(spaces, dict) else spaces):
            if isinstance(sp, dict):
                add_rows("progress_token", sp.get("enkiProgressTokenIds", []))
    add_rows("divinity", args.get("divinities", []))
    add_rows("divinity", args.get("divinityIds", []))
    add_rows("progress_token", args.get("enkiProgressTokenIds", []))
    cons = gamedatas.get("conspiraciesSituation", {})
    if isinstance(cons, dict):
        for pid in ("1", "2", 1, 2):
            add_rows("conspiracy", cons.get(pid, []), ("conspiracy",))
    add_rows("conspiracy", gamedatas.get("myConspiracies", []))
    add_rows("decree", gamedatas.get("decreesSituation", []))
    priv = args.get("_private", {})
    if isinstance(priv, dict):
        add_rows("divinity", priv.get("divinities", []))
        add_rows("divinity", priv.get("divinityIds", []))
        add_rows("progress_token", priv.get("enkiProgressTokenIds", []))
        add_rows("progress_token", priv.get("progressTokensFromBox", []))
        add_rows("conspiracy", priv.get("conspiracies", []))
        add("conspiracy", priv.get("conspiracyId"))
        add_rows("conspiracy", priv.get("myConspiracies", []))
        bfb = priv.get("buildingsFromBox", [])
        if isinstance(bfb, dict):
            for bs in bfb.values():
                add_rows("building", bs)
        else:
            add_rows("building", bfb)
    return vis


def parse_canonical_args(canonical: str) -> tuple[str, dict]:
    name, _, body = canonical.partition("(")
    body = body[:-1]
    if not body:
        return name, {}
    fields, start, depth = [], 0, 0
    for idx, ch in enumerate(body):
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            fields.append(body[start:idx])
            start = idx + 1
    fields.append(body[start:])
    out = {}
    for f in fields:
        k, v = f.split("=", 1)
        if v == "_":
            continue
        if v.startswith("["):
            out[k] = [int(x) for x in v[1:-1].split(",") if x]
        else:
            out[k] = int(v)
    return name, out


class PhpOracle:
    def __init__(self):
        self.proc = subprocess.Popen(
            ["php", "-d", "display_errors=0", "-d", "error_reporting=24575", str(ORACLE_PHP)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.resp = None
        self.knowledge: dict[tuple[str, int], int] = {}
        self.has_pantheon = True
        self.has_agora = True

    def close(self):
        if self.proc is not None:
            for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    s.close()
                except Exception:
                    pass
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None

    def _req(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(err or "PHP oracle exited unexpectedly")
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(f"PHP oracle error: {out.get('error')}\n{out.get('trace', '')}")
        return out

    def init_game(self, seed: int, pantheon: int, agora: int) -> list[dict]:
        self.has_pantheon = bool(pantheon)
        self.has_agora = bool(agora)
        self.knowledge = {}
        self.resp = self._req({"type": "init", "seed": seed, "pantheon": pantheon, "agora": agora})
        self._remember_public()
        self._remember_active()
        return self.resp["consumed_chance_events"]

    def _remember_public(self):
        decks = self.resp["snapshot"]["decks"]
        for c in decks["wonder"]:
            if seat(c["location"]) is not None:
                ident = ("wonder", c["id"])
                self.knowledge[ident] = self.knowledge.get(ident, 0) | 3
        for c in decks["progress_token"]:
            if c["location"] == "enki":
                ident = ("progress_token", c["id"])
                self.knowledge[ident] = self.knowledge.get(ident, 0) | 3

    def _remember_active(self):
        for c in self.resp["snapshot"]["decks"]["conspiracy"]:
            owner_seat = seat(c["location"])
            if owner_seat is not None and not c["type_arg"]:
                self.knowledge[("conspiracy", c["id"])] = 1 << owner_seat
        act_id = self.resp["snapshot"]["activePlayerId"]
        if act_id not in (1, 2):
            return
        gd = self.resp["views"][act_id - 1]
        p = act_id - 1
        for ident in visible_materials(gd):
            self.knowledge[ident] = self.knowledge.get(ident, 0) | (1 << p)
        # Cards currently in conspire selection are known strictly to the active player;
        # prior opponent knowledge from when the card sat in the deck is invalidated.
        for c in self.resp["snapshot"]["decks"]["conspiracy"]:
            if c["location"] == "conspire":
                self.knowledge[("conspiracy", c["id"])] = 1 << p

    def _forget_hidden_progress(self):
        for ev in self.resp["consumed_chance_events"]:
            sc = ev["scope"]
            if sc["deck"] == "progress_token" and sc["reason"] in {"great_library", "obscurantism", "espionage"}:
                for mid in ev["candidates"]:
                    self.knowledge.pop(("progress_token", mid), None)

    def step(self, canonical: str) -> list[dict]:
        was_pending_payment = self.resp["pending_payment"]
        snap = self.resp["snapshot"]
        actor = seat(snap["activePlayerId"])
        act_gd = self.resp["views"][snap["activePlayerId"] - 1]
        priv_args = act_gd.get("gamestate", {}).get("args", {})
        if not isinstance(priv_args, dict):
            priv_args = {}
        priv = priv_args.get("_private", {}) if isinstance(priv_args.get("_private"), dict) else {}

        treason_cands: set[int] = set()
        prog_box_cands: set[int] = set()
        kind_name, data = ("choose_payment_symbol", {}) if was_pending_payment else parse_canonical_args(canonical)

        if not was_pending_payment:
            if kind_name == "construct_building_from_box":
                bfb = priv.get("buildingsFromBox", [])
                groups = bfb.values() if isinstance(bfb, dict) else (bfb,)
                for cs in groups:
                    if isinstance(cs, (list, tuple)):
                        treason_cands.update(x for x in cs if isinstance(x, int))
            if kind_name in ("choose_progress_token_from_box", "lock_progress_token"):
                rows = priv.get("progressTokensFromBox", [])
                cands = rows.values() if isinstance(rows, dict) else rows
                if isinstance(cands, (list, tuple)) or isinstance(rows, dict):
                    for r in cands:
                        if isinstance(r, int):
                            prog_box_cands.add(r)
                        elif isinstance(r, dict) and isinstance(r.get("id"), int):
                            prog_box_cands.add(r["id"])

        new_resp = self._req({"type": "step", "action": canonical})
        if not was_pending_payment and new_resp["pending_payment"]:
            self.resp = new_resp
            return []

        if not was_pending_payment:
            if kind_name in ("choose_and_place_divinity", "choose_conspiracy"):
                dk = "divinity" if kind_name == "choose_and_place_divinity" else "conspiracy"
                locs = ("selection",) if dk == "divinity" else ("conspire",)
                for c in snap["decks"][dk]:
                    if c["location"] in locs:
                        if dk == "conspiracy":
                            self.knowledge[(dk, c["id"])] = 1 << actor
                        else:
                            self.knowledge[(dk, c["id"])] = self.knowledge.get((dk, c["id"]), 0) | (1 << actor)
            if kind_name == "lock_progress_token":
                card = next(c for c in snap["decks"]["progress_token"] if c["id"] == data["progressTokenId"])
                kt = 3 if card["location"] == "board" else (1 << actor)
                self.knowledge[("progress_token", card["id"])] = self.knowledge.get(("progress_token", card["id"]), 0) | kt
            if kind_name in ("choose_divinity_from_deck", "choose_divinity_from_top_cards"):
                for c in snap["decks"]["divinity"]:
                    if c["location"] == "selection":
                        self.knowledge[("divinity", c["id"])] = 3
                for c in snap["decks"]["progress_token"]:
                    if c["location"] == "enki":
                        self.knowledge[("progress_token", c["id"])] = 3
            if kind_name in ("construct_wonder", "prepare_conspiracy"):
                self.knowledge[("building", data["buildingId"])] = 3
            if kind_name == "activate_divinity":
                for oid in data.get("offeringTokenIds", []):
                    self.knowledge[("offering_token", oid)] = 3

        self.resp = new_resp
        for bid in treason_cands:
            self.knowledge.pop(("building", bid), None)
        if prog_box_cands and "progressTokenId" in data:
            for pid in prog_box_cands - {data["progressTokenId"]}:
                self.knowledge.pop(("progress_token", pid), None)
        self._forget_hidden_progress()
        self._remember_public()
        self._remember_active()
        if not was_pending_payment and kind_name == "conspire":
            for c in self.resp["snapshot"]["decks"]["conspiracy"]:
                if c["location"] == "conspire":
                    self.knowledge[("conspiracy", c["id"])] = 1 << actor
        return self.resp["consumed_chance_events"]

    def _material_owner(self, kind: str, mid: int) -> int | None:
        for c in self.resp["snapshot"]["decks"][kind]:
            if c["id"] == mid:
                return seat(c["location"])
        return None

    def _senate_influence(self) -> list[list[int]]:
        res = [[0] * 6 for _ in range(2)]
        for cube in self.resp["snapshot"]["decks"]["influence_cube"]:
            loc = str(cube["location"])
            if loc.startswith("chamber"):
                res[seat(cube["type"])][int(loc[7:]) - 1] += 1
        return res

    def _senate_reserve(self) -> list[int]:
        res = [0, 0]
        for cube in self.resp["snapshot"]["decks"]["influence_cube"]:
            ow = seat(cube["type"])
            if seat(cube["location"]) == ow:
                res[ow] += 1
        return res

    def _pending(self) -> list[str]:
        snap = self.resp["snapshot"]
        if snap["stateId"] == 99:
            return []
        gv = snap["globalVarchars"]
        stack = json.loads(gv.get("36", gv.get(36, "[]")))
        gl = snap["globals"]
        senate_phase = {1: "senate_actions_left", 2: "senate_actions_center", 3: "senate_actions_right"}.get(gl["senate_actions_section"])
        mapping = {
            "wonderSelected": "wonder_selection",
            "selectWonder": "wonder_selection",
            "moveInfluence": "move_influence",
            "removeInfluence": "remove_influence",
            "applyMilitaryToken": "apply_military_token",
            "discardAvailableCard": "discard_available_card_optional",
            "placeInfluenceForced": "place_influence_forced",
            "nextPlayerTurn": "turn_end",
            "playerTurn": "player_turn",
        }
        actor = seat(snap["activePlayerId"])
        opp_has_inf = actor is not None and any(self._senate_influence()[1 - actor])
        avail_mil = sum(bool(gl[f"military_token{i}"]) for i in range(1, 5))
        pending = []
        for name in stack:
            if name == "playerSwitch" or name.startswith("resumeMilitaryMovement:"):
                continue
            if name == "removeInfluence" and not opp_has_inf:
                continue
            if name == "applyMilitaryToken" and avail_mil <= 1:
                continue
            pending.append(senate_phase if name == "senateActions" else mapping.get(name, name))
        if snap["stateId"] == 34:
            pending = [senate_phase] * (gl["senate_actions_left"] - 1) + pending
        if snap["stateId"] in (32, 33):
            cont = {10: "wonder_selection", 95: "turn_end"}.get(gl["conspire_return_state"])
            if cont is not None:
                pending.append(cont)
        turn_eff = snap["stateId"] in range(31, 60) or snap["stateId"] in (61, 62, 65, 75, 85)
        if turn_eff and gl["current_age"] > 0 and "player_turn" not in pending and "turn_end" not in pending:
            pending.append("turn_end")
        return pending

    def _placement(self, kind: str, mid: int, card: dict | None) -> dict:
        if card is None:
            return {"kind": kind, "id": mid, "zone": "excluded", "position": 0, "owner": None, "known_to": 3, "flags": []}
        snap = self.resp["snapshot"]
        decks = snap["decks"]
        gl = snap["globals"]
        gv = snap["globalVarchars"]
        loc = card["location"]
        pos = card["location_arg"]
        owner = seat(loc)
        known_to = 0
        mask = 0
        token_pos = TOKEN_POSITIONS_AGORA if self.has_agora else TOKEN_POSITIONS_BASE

        if kind == "offering_token" and loc == "box":
            zone, pos, known_to, mask = "discard", 0, 3, 1
        elif loc == "box":
            zone, pos = "box", 0
            if kind == "wonder" and self.knowledge.get((kind, mid), 0) == 3:
                known_to, mask = 3, 1
        elif kind == "wonder" and loc in ("selection1", "selection2"):
            zone = "selection"
            pos += 1 if loc == "selection1" else 5
            if loc == f"selection{gl['current_wonder_selection_round']}":
                known_to, mask = 3, 1
        elif kind == "building" and isinstance(loc, str) and loc.startswith("age"):
            zone = "draft_pool"
            age = int(loc[3:])
            pos = draft_position(age, pos, self.has_agora)
            row = (pos // 100) % 10
            revealed = json.loads(gv.get("23", gv.get(23, "[]")))
            cur_age = gl["current_age"] or (1 if (self.has_pantheon or self.has_agora) else 0)
            if age == cur_age and (row % 2 == 1 or mid in revealed):
                known_to, mask = 3, 1
        elif kind == "divinity" and isinstance(loc, str) and loc.startswith("mythology"):
            zone = "deck"
            ordered = sorted((x for x in decks[kind] if x["location"] == loc), key=lambda x: (x["location_arg"], x["id"]))
            pos = int(loc[9:]) * 10 + next(i for i, x in enumerate(ordered, 1) if x["id"] == mid)
            known_to = self.knowledge.get((kind, mid), 0)
        elif kind == "divinity" and loc == "deck":
            zone = "deck"
            ordered = sorted((x for x in decks[kind] if x["location"] == loc), key=lambda x: (x["location_arg"], x["id"]))
            pos = 60 + next(i for i, x in enumerate(ordered, 1) if x["id"] == mid)
        elif kind == "divinity" and isinstance(loc, str) and loc.startswith("space"):
            zone, pos = "pantheon", int(loc[5:])
            if gl["current_age"] >= 2:
                known_to, mask = 3, 1
            else:
                known_to = self.knowledge.get((kind, mid), 0)
        elif kind == "progress_token" and loc == "enki":
            zone, pos, known_to, mask = "selection", 0, 3, 1
        elif kind == "conspiracy" and loc == "conspire":
            zone = "selection"
            cnt = sum(x["location"] == "conspire" for x in decks[kind])
            pos = 1 if cnt == 1 else cnt - pos
            known_to = 1 << seat(snap["activePlayerId"])
        elif kind == "divinity" and loc == "selection" and snap["stateId"] == 59:
            zone, pos, known_to, mask = "selection", int(card["type"]), 3, 1
        elif kind == "divinity" and loc == "selection" and snap["stateId"] == 62:
            sel = [x for x in decks[kind] if x["location"] == "selection"]
            zone, pos, known_to, mask = "selection", len(sel) - pos, 3, 1
        elif loc == "selection":
            sel = [x for x in decks[kind] if x["location"] == "selection"]
            zone = "selection"
            pos = len(sel) - pos if kind == "divinity" else pos + 1
            known_to = 1 << seat(snap["activePlayerId"])
        elif kind == "building" and isinstance(loc, str) and loc.startswith("wonder"):
            wid = int(loc[6:])
            zone, pos, owner, known_to, mask = "wonder_foundation", wid, self._material_owner("wonder", wid), 3, 1
        elif kind in ("building", "progress_token") and isinstance(loc, str) and loc.startswith("conspiracy"):
            cid = int(loc[10:])
            consp = next(x for x in decks["conspiracy"] if x["id"] == cid)
            zone, pos, owner = "conspiracy_foundation", consp["location_arg"], seat(consp["location"])
            known_to = 3 if kind == "building" else self.knowledge.get((kind, mid), 1 << owner)
            mask = 1 if kind == "building" else (1 << 4)
        elif kind == "conspiracy" and loc == "deck":
            zone = "deck"
            ordered = sorted((x for x in decks[kind] if x["location"] == "deck"), key=lambda x: (x["location_arg"], x["id"]))
            pos = next(i for i, x in enumerate(ordered, 1) if x["id"] == mid)
            known_to = self.knowledge.get((kind, mid), 0)
        elif loc == "discard":
            zone, pos, known_to, mask = "discard", 0, 3, 1
        elif kind == "conspiracy" and owner is not None:
            zone, pos = "player_area", 0
            prep = any(x["location"] == f"conspiracy{mid}" for x in decks["building"])
            trig = bool(card["type_arg"])
            known_to = 3 if trig else (1 << owner)
            mask = ((1 << 2) if prep else 0) | (((1 << 0) | (1 << 3)) if trig else 0)
        elif owner is not None:
            zone, pos, known_to, mask = "player_area", 0, 3, (3 if kind == "building" else 1)
            if kind == "building" and mid == gl["snake_token_building_id"]:
                mask |= 1 << 5
            if kind == "wonder" and any(x["location"] == f"wonder{mid}" for x in decks["building"]):
                mask |= 1 << 1
        elif loc == "deck":
            zone = "deck"
        elif loc == "board":
            zone = "board"
            if kind in token_pos:
                pos = token_pos[kind][pos]
            age = gl["current_age"]
            if kind in ("progress_token", "mythology_token") or (kind == "offering_token" and age >= 2) or (kind == "decree" and card["type_arg"]):
                known_to, mask = 3, 1
        else:
            raise ValueError(f"Unsupported PHP placement: {kind}:{mid}:{loc}")

        known_to |= self.knowledge.get((kind, mid), 0)
        return {"kind": kind, "id": mid, "zone": zone, "position": pos, "owner": owner, "known_to": known_to, "flags": flags_list(mask)}

    def canonical_state(self) -> dict:
        snap = self.resp["snapshot"]
        gl = snap["globals"]
        players = snap["players"]
        age = gl["current_age"]
        astarte_owner = self._material_owner("divinity", 4)
        game_start = seat(self.resp["views"][0]["startPlayerId"])
        age_start = seat(gl["age_start_player"])
        cond = gl["end_game_condition"]
        if cond == 0:
            term = {"reason": "ongoing", "winner": None, "returns": [0, 0]}
        else:
            reason = {1: "scientific", 2: "military", 3: "civilian", 4: "civilian", 5: "draw", 6: "political"}[cond]
            winner = None
            if reason != "draw":
                winner = next(
                    idx for idx, pid in enumerate((1, 2))
                    if players.get(str(pid), players.get(pid))["player_score"] == 1
                )
            rets = [0, 0] if winner is None else ([1, -1] if winner == 0 else [-1, 1])
            term = {"reason": reason, "winner": winner, "returns": rets}

        phase = PHP_PHASES[snap["stateId"]]
        if snap["stateId"] == 42:
            phase = "discard_available_card_required" if gl["discard_available_card_round"] == 1 else "discard_available_card_optional"
        if snap["stateId"] == 35 and not gl["optional_place_influence"]:
            phase = "place_influence_forced"
        if snap["stateId"] == 34:
            phase = {1: "senate_actions_left", 2: "senate_actions_center", 3: "senate_actions_right"}[gl["senate_actions_section"]]
        if self.resp["pending_payment"]:
            phase = "choose_payment_plan"

        decks = snap["decks"]
        mats = []
        for kind, count in zip(MATERIAL_KINDS, MATERIAL_COUNTS):
            cards = {c["id"]: c for c in decks[kind]}
            for mid in range(1, count + 1):
                mats.append(self._placement(kind, mid, cards.get(mid)))

        return {
            "phase": phase,
            "actor": None if snap["stateId"] == 99 else seat(snap["activePlayerId"]),
            "pending": self._pending(),
            "players": [
                {
                    "coins": players.get(str(pid), players.get(pid))["player_coins"],
                    "astarte_coins": gl["astarte_coins"] if astarte_owner == idx else 0,
                    **self.resp["referee_state"][idx],
                }
                for idx, pid in enumerate((1, 2))
            ],
            "tracks": {
                "age": age,
                "game_start_player": game_start,
                "age_start_player": None if age == 0 else (age_start if age_start is not None else game_start),
                "conflict_position": gl["conflict_pawn_position"],
                "minerva_position": None if gl["minerva_pawn_position"] == -999 else gl["minerva_pawn_position"],
                "military_tokens": ["available" if gl[f"military_token{i}"] else "taken" for i in range(1, 5)],
            },
            "senate_influence": self._senate_influence(),
            "senate_reserve": self._senate_reserve(),
            "materials": mats,
            "terminal": term,
        }

    def observe(self, player: int, state: dict) -> dict:
        gd = self.resp["views"][player]
        if seat(gd["me_id"]) != player:
            raise AssertionError(f"Wrong viewer in PHP view for player {player}")
        expected = {
            (m["kind"], m["id"])
            for m in state["materials"]
            if m["zone"] != "excluded" and (m["known_to"] & (1 << player))
        }
        vis = visible_materials(gd)
        vis.update(ident for ident, kt in self.knowledge.items() if kt & (1 << player))
        if vis != expected:
            raise AssertionError(
                f"PHP view visibility mismatch p={player}: missing={sorted(expected - vis)}, leaked={sorted(vis - expected)}"
            )
        return canonical_observation(state, player, self.resp["legal_actions"])


class CppOracle:
    def __init__(self, bin_path: Path):
        self.proc = subprocess.Popen(
            [str(bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.raw = None

    def close(self):
        if self.proc is not None:
            for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    s.close()
                except Exception:
                    pass
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.proc = None

    def _send(self, header: str, chance_events: list[dict]) -> dict:
        lines = [f"{header}\t{len(chance_events)}"]
        for ev in chance_events:
            kind = ev["scope"]["deck"]
            cands = ",".join(str(material_index(kind, v)) for v in ev["candidates"])
            out = ",".join(str(material_index(kind, v)) for v in ev["outcome"])
            lines.append(f"{ev['semantic_scope_id']}\t{ev['invocation_index']}\t{cands}\t{out}")
        self.proc.stdin.write("\n".join(lines) + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            err = self.proc.stderr.read()
            raise RuntimeError(err or "C++ oracle exited unexpectedly")
        out = json.loads(resp_line)
        if not out.get("ok"):
            raise RuntimeError(f"C++ oracle error: {out.get('error')}")
        self.raw = out
        return out


def ensure_cpp_oracle_binary() -> Path:
    swd_dir = REPO_ROOT / "games/sevenwondersduel"
    cpp_srcs = [
        ORACLE_CPP_SRC,
        swd_dir / "core/swd_material_data.cpp",
        swd_dir / "core/swd_action_registry.cpp",
        swd_dir / "core/swd_core_rules.cpp",
        swd_dir / "core/swd_core.cpp",
        swd_dir / "core/swd_core_heuristic.cpp",
        swd_dir / "swd_actions.cpp",
        swd_dir / "swd_state.cpp",
        swd_dir / "swd_rules.cpp",
        REPO_ROOT / "engine/core/mask_state_impl.cpp",
        REPO_ROOT / "engine/core/action_constraint.cpp",
    ]
    deps = list(cpp_srcs) + sorted(swd_dir.rglob("*.h")) + sorted((REPO_ROOT / "engine/core").rglob("*.h"))
    need_build = not ORACLE_CPP_BIN.exists() or any(
        ORACLE_CPP_BIN.stat().st_mtime < d.stat().st_mtime for d in deps
    )
    if need_build:
        tmp_bin = ORACLE_CPP_BIN.with_suffix(f".tmp.{os.getpid()}")
        subprocess.run(
            [
                "g++", "-std=c++20", "-O2",
                f"-I{swd_dir}",
                f"-I{REPO_ROOT}",
                *(str(s) for s in cpp_srcs),
                "-o", str(tmp_bin),
            ],
            check=True,
        )
        tmp_bin.replace(ORACLE_CPP_BIN)
    return ORACLE_CPP_BIN


def verify_single_game(php: PhpOracle, cpp: CppOracle, mode_name: str, pantheon: int, agora: int, mask: int, seed: int) -> dict:
    rng = random.Random(seed + 100_003 + mask * 10_007)
    init_events = php.init_game(seed, pantheon, agora)
    cpp._send(f"INIT\t{mask}", init_events)

    for ply in range(512):
        php_state = php.canonical_state()
        cpp_state = cpp_canonical_state(cpp.raw)
        php_legal = sorted(php.resp["legal_actions"])
        cpp_legal = sorted(cpp.raw["legal_actions"])

        if php.resp["chance_cursor"] != cpp.raw["chance_cursor"]:
            raise AssertionError(f"[{mode_name} seed={seed} ply={ply}] chance_cursor php={php.resp['chance_cursor']} cpp={cpp.raw['chance_cursor']}")

        diff_legal = first_difference(php_legal, cpp_legal)
        if diff_legal is not None:
            raise AssertionError(f"[{mode_name} seed={seed} ply={ply} phase={php_state['phase']}] legal_actions diff at {diff_legal[0]}: php={diff_legal[1]} cpp={diff_legal[2]}")

        diff_state = first_difference(php_state, cpp_state)
        if diff_state is not None:
            raise AssertionError(f"[{mode_name} seed={seed} ply={ply} phase={php_state['phase']}] state diff at {diff_state[0]}: php={diff_state[1]} cpp={diff_state[2]}")

        for p in (0, 1):
            php_obs = php.observe(p, php_state)
            cpp_obs = canonical_observation(cpp_state, p, cpp_legal)
            diff_obs = first_difference(php_obs, cpp_obs)
            if diff_obs is not None:
                raise AssertionError(f"[{mode_name} seed={seed} ply={ply}] obs:{p} diff at {diff_obs[0]}: php={diff_obs[1]} cpp={diff_obs[2]}")

        if php_state["terminal"]["reason"] != "ongoing":
            if php_legal:
                raise AssertionError(f"[{mode_name} seed={seed} ply={ply}] terminal state has legal actions")
            return {"mode": mode_name, "seed": seed, "plies": ply, "reason": php_state["terminal"]["reason"], "winner": php_state["terminal"]["winner"]}

        if not php_legal:
            raise AssertionError(f"[{mode_name} seed={seed} ply={ply} phase={php_state['phase']}] non-terminal state has 0 legal actions")

        chosen = php_legal[rng.randrange(len(php_legal))]
        step_events = php.step(chosen)
        cpp._send(f"STEP\t{chosen}", step_events)

    raise AssertionError(f"[{mode_name} seed={seed}] exceeded 512 plies")


def _worker_batch(args: tuple[str, list[tuple[str, int, int, int, int]]]) -> list[dict]:
    bin_str, tasks = args
    php = PhpOracle()
    cpp = CppOracle(Path(bin_str))
    results = []
    try:
        for mode_name, pantheon, agora, mask, seed in tasks:
            results.append(verify_single_game(php, cpp, mode_name, pantheon, agora, mask, seed))
        return results
    finally:
        php.close()
        cpp.close()


def run_4mode_sweep(games_per_mode: int = 20, seed_start: int = 10000, jobs: int = 16) -> dict:
    bin_path = ensure_cpp_oracle_binary()
    all_tasks: list[tuple[str, int, int, int, int]] = []
    for mode_name, pantheon, agora, mask in MODES:
        for idx in range(games_per_mode):
            all_tasks.append((mode_name, pantheon, agora, mask, seed_start + idx))

    workers = max(1, min(jobs, len(all_tasks)))
    buckets: list[list[tuple[str, int, int, int, int]]] = [[] for _ in range(workers)]
    for i, t in enumerate(all_tasks):
        buckets[i % workers].append(t)

    t0 = time.time()
    all_results: list[dict] = []
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = [pool.submit(_worker_batch, (str(bin_path), b)) for b in buckets if b]
        for f in as_completed(futs):
            all_results.extend(f.result())
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in list(getattr(pool, "_processes", {}).values()):
            try:
                proc.terminate()
            except OSError:
                pass
        raise
    else:
        pool.shutdown(wait=True)
    elapsed = time.time() - t0

    summary = {"elapsed_sec": round(elapsed, 2), "total_games": len(all_results), "total_plies": sum(r["plies"] for r in all_results), "modes": {}}
    for mode_name, _, _, _ in MODES:
        mres = [r for r in all_results if r["mode"] == mode_name]
        reasons = {}
        for r in mres:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        summary["modes"][mode_name] = {"games": len(mres), "plies": sum(r["plies"] for r in mres), "terminals": reasons}
    return summary


def test_bga_4mode_differential_parity():
    games_per_mode = int(os.environ.get("SWD_BGA_DIFF_GAMES", "20"))
    jobs = int(os.environ.get("SWD_BGA_DIFF_JOBS", "16"))
    summary = run_4mode_sweep(games_per_mode=games_per_mode, seed_start=10000, jobs=jobs)
    assert summary["total_games"] == 4 * games_per_mode
    for mode_name, _, _, _ in MODES:
        assert summary["modes"][mode_name]["games"] == games_per_mode
        assert summary["modes"][mode_name]["plies"] > 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-per-mode", type=int, default=250)
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--jobs", type=int, default=24)
    ns = ap.parse_args()
    res = run_4mode_sweep(games_per_mode=ns.games_per_mode, seed_start=ns.seed_start, jobs=ns.jobs)
    print(json.dumps(res, indent=2))
