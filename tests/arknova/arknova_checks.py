"""Decodes an Ark Nova encoding token by token and compares every feature with an independent source.

Sources: the UI serialization of the same state (core_json), the players' own private slots (from the
ground truth session), the card table / map parsed from the sources (arknova_reference) and, for the
"can I do this now" features, the rules themselves (legal actions of the same state).
"""
from __future__ import annotations

import collections
import itertools
import json
import math

import numpy as np

import dinoboard_engine as engine

from arknova_reference import (ACTIONS, BUILD_ACTION, BUILDING_TYPES, DONATION_COSTS, GAME, SPONSOR_TRIGGERS,
                               TRIGGER_GAINS,
                               TASKS, adjacent_terrain, animal_cost, appeal_income, atom_index, atom_names,
                               PLACEMENT_BONUS_EFFECT, building_cells, building_type, card_index, cards, decode,
                               effect_vector, enums, final_card_points, final_scoring_cards, kiosk_income_of, known_to,
                               layout, map_rule_state, neighbors, own_slots, pool_composition, project_count,
                               regular_cards, reputation_folders, slot_strength, sponsor_endgame, sponsor_immediate,
                               sponsor_income,
                               sponsor_level, strength_short, target_appeal, unmet_requirements, zoo_icons, zoo_map)

AUTO_FRAMES = {"break", "extra_end", "final_scoring", "next_turn", "turn_end"}
HOUSING = ("enclosure", "petting_zoo", "reptile_house", "aviary", "small_aquarium", "large_aquarium")
LOCATIONS = ["my_hand", "opp_hand", "display", "my_zoo", "opp_zoo", "public_list", "private_list", "my_final",
             "in_play", "opp_maybe_tucked", "opp_tucked", "my_stored"]
# The locations each token type has a feature for (a project is never in a zoo or a final card, only
# projects are in play).
TYPE_LOCATIONS = {"card": [loc for loc in LOCATIONS if loc != "in_play"],
                  "project": [loc for loc in LOCATIONS if loc not in ("my_zoo", "opp_zoo", "my_final")]}
# Effect flags (immediate, icon trigger, income, endgame) of a few sponsors, from their card texts.
EFFECT_SPOT = {201: (1, 0, 1, 1), 220: (1, 0, 1, 1), 243: (0, 1, 0, 1), 227: (1, 0, 0, 0), 253: (1, 1, 0, 0),
               203: (1, 0, 0, 1), 257: (0, 0, 1, 1), 236: (0, 1, 0, 0)}
SIDE_EFFECT_KINDS = ["money", "conservation", "reputation", "xtoken", "worker", "upgrade", "card", "clever",
                     "extra_shift", "strength"]
MW_FINAL_THRESHOLDS = {1: (1, 2, 3, 4), 3: (3, 4, 5, 7), 5: (2, 3, 4, 5),
                       8: (3, 5, 7, 9), 10: (1, 3, 5, 6), 11: (2, 4, 6, 7)}
REEF_SCALAR_VALUES = {
    "kReefMoney3": 1.5, "kReefAppeal2": 2.0, "kReefReputation1": 2.0, "kReefConservation1": 3.0,
    "kReefDraw1": 2.0, "kReefInventive1": 1.5, "kReefClever": 1.5, "kReefMark": 1.5,
    "kReefBoostSponsors": 1.5, "kReefPosturing1": 1.5, "kReefDigging1": 1.5,
    "kReefExtraShift": 1.5, "kReefSharkAttack1": 1.5, "kReefTrade": 1.0,
}


def side_effect_vector(effect) -> list[float]:
    v = [0.0] * len(SIDE_EFFECT_KINDS)
    if effect:
        kind, amount = effect
        if amount > 0:
            v[SIDE_EFFECT_KINDS.index(kind)] = amount / (10.0 if kind == "money" else 3.0)
    return v


def effective_icons_of(c: dict, marine_worlds: bool) -> collections.Counter:
    ic = collections.Counter(c["icons"])
    if marine_worlds and c["id"] == 250:
        ic["sea_animal"] += 1
        ic["water"] = 2
    return ic


def card_in_game_ref(c: dict, marine_worlds: bool, promos: bool = True) -> bool:
    if c["id"] == 274:
        return marine_worlds or promos
    if c["id"] == 281:
        return promos
    return marine_worlds or not c["marine_world"]


def pool_composition_v2(indices, marine_worlds: bool, promos: bool = True) -> dict:
    from arknova_reference import POOL_FEATURES
    table, e = cards(), enums()

    def row_of(c):
        out = {name: np.zeros(w, dtype=np.float64) for name, w in POOL_FEATURES.items()}
        ic = effective_icons_of(c, marine_worlds)
        out["icons"] = np.array([ic[i] for i in e["icons"]], dtype=np.float64)
        if c["type"] == "animal":
            out["type"][0] = 1.0
            out["animal_size"][c["size"] - 1] = 1.0
            out["appeal"][0], out["conservation"][0] = c["appeal"], c["conservation"]
        elif c["type"] == "sponsor":
            out["type"][1] = 1.0
            out["sponsor_level"][min(max(c["level"], 3), 6) - 3] = 1.0
        elif c["type"] == "project":
            out["type"][2] = 1.0
            out["project_category"][e["proj_categories"].index(c["proj_category"])] = 1.0
        return out

    in_pool = [i for i in regular_cards() if card_in_game_ref(table[i], marine_worlds, promos)]
    totals = {name: np.zeros(w, dtype=np.float64) for name, w in POOL_FEATURES.items()}
    for i in in_pool:
        r = row_of(table[i])
        for name in totals:
            totals[name] += r[name]
    acc = {name: np.zeros(w, dtype=np.float64) for name, w in POOL_FEATURES.items()}
    for i in indices:
        if not card_in_game_ref(table[i], marine_worlds, promos):
            continue
        r = row_of(table[i])
        for name in acc:
            acc[name] += r[name]
    out = {name: np.divide(v, totals[name], out=np.zeros_like(v), where=totals[name] > 0) for name, v in acc.items()}
    return {name: float(v[0]) if len(v) == 1 else v for name, v in out.items()}


def is_housing_building(b: dict) -> bool:
    return b["kind"] in HOUSING or (b["kind"] == "unique" and b.get("name") == "279")


def effective_capacity_ref(pl: dict, b: dict, map_key: str) -> int:
    cells = zoo_map(map_key)["cells"]
    base = b["size"]
    if b["kind"] == "enclosure" and b["size"] == 3 and "272" in pl["zoo_cards"]:
        if any(cells[tuple(qr)]["border"] for qr in b["cells"]):
            base = 5
    return base + b.get("extra_size", 0)


def total_map_income_ref(pl: dict, map_key: str) -> int:
    zm = zoo_map(map_key)
    inc = map_rule_state(pl, map_key)["map_income"]
    if zm["rule"] == "caves":
        inc += 2 * len(pl["map_pack"]["stored"])
    if zm["rule"] == "drawingboard" and 0 in pl["map_pack"]["quarters"]:
        inc += 3
    return inc


def final_card_ladder_v2(core: dict, p: int, card_id: int) -> tuple[int, int, int, int]:
    from arknova_reference import is_large, is_small, map_facts
    table, idx, e = cards(), card_index(), enums()
    mw = bool(core.get("marine_worlds"))
    pl, foe = core["players"][p], core["players"][1 - p]
    zoo = [table[idx[cid]] for cid in pl["zoo_cards"]]
    ic, foe_ic = zoo_icons(pl), zoo_icons(foe)
    if mw and "250" in pl["zoo_cards"]:
        ic["sea_animal"] += 1
        ic["water"] += 1
    if mw and "250" in foe["zoo_cards"]:
        foe_ic["sea_animal"] += 1
        foe_ic["water"] += 1
    facts = map_facts(pl, core["map"])

    def supp_base(picon):
        for cid in core["base_projects"]:
            if table[idx[cid]]["proj_icon"] == picon:
                pt = core["project_tokens"].get(cid, {})
                if any(pt.get(str(k)) == p for k in (1, 2, 3)):
                    return True
        return False

    if card_id == 1:
        metric = sum(is_large(c) for c in zoo)
    elif card_id == 2:
        metric = sum(is_small(c) for c in zoo)
    elif card_id == 3:
        metric = ic["science"]
    elif card_id == 4:
        metric = (facts["water_unconnected"] == 0) + (facts["rock_unconnected"] == 0) + facts["all_border_connected"] + facts["fully_covered"]
    elif card_id == 5:
        metric = sum(not t for t in pl["tokens"])
    elif card_id == 6:
        metric = facts["empty"]
    elif card_id == 7:
        metric = pl["reputation"]
    elif card_id == 8:
        metric = sum(c["type"] == "sponsor" for c in zoo)
    elif card_id == 9:
        cats = e["icons"][:7] + (["sea_animal"] if mw else [])
        metric = sum(ic[k] > foe_ic[k] for k in cats)
    elif card_id == 10:
        metric = ic["rock"]
    elif card_id == 11:
        metric = ic["water"]
    elif card_id == 12:
        shapes = set()
        for b in pl["buildings"]:
            pts = [tuple(qr) for qr in b["cells"]]
            best = None
            for refl in (0, 1):
                cur = [(r, q) if refl else (q, r) for q, r in pts]
                for _ in range(6):
                    norm = sorted(cur)
                    if norm:
                        q0, r0 = norm[0]
                        norm = tuple((q - q0, r - r0) for q, r in norm)
                    else:
                        norm = ()
                    if best is None or norm < best:
                        best = norm
                    cur = [(q + r, -q) for q, r in cur]
            shapes.add(best)
        metric = len(shapes)
    elif card_id == 13:
        metric = max((ic[cont] for cont in e["continents"] if not supp_base("kPIcon_" + cont)), default=0)
    elif card_id == 14:
        cats = [("bird", "kPIcon_bird"), ("herbivore", "kPIcon_herbivore"), ("predator", "kPIcon_predator"),
                ("primate", "kPIcon_primate"), ("reptile", "kPIcon_reptile"), ("bear", None), ("pet", None)]
        if mw:
            cats.append(("sea_animal", "kPIcon_sea_animal"))
        metric = max((ic[k] for k, pi in cats if pi is None or not supp_base(pi)), default=0)
    elif card_id == 15:
        metric = min(sum(b["kind"] == "kiosk" for b in pl["buildings"]), sum(b["kind"] == "pavilion" for b in pl["buildings"]))
    elif card_id == 16:
        metric = sum(sum(c["req"].values()) for c in zoo)
    elif card_id == 17:
        metric = sum((ic[cont] + pl["partner_zoos"].count(cont)) > foe_ic[cont] for cont in e["continents"])
    else:
        metric = 0

    cdef = table[idx[str(card_id)]]
    cur_cp = needed = delta = 0
    if mw and card_id in MW_FINAL_THRESHOLDS:
        ts = MW_FINAL_THRESHOLDS[card_id]
        cur_cp = sum(metric >= t for t in ts)
        if cur_cp < 4:
            needed, delta = ts[cur_cp] - metric, 1
    elif cdef["scoring"]:
        for _, (th, pts) in sorted(cdef["scoring"].items()):
            if metric >= th:
                cur_cp = pts
            else:
                needed, delta = th - metric, pts - cur_cp
                break
    else:
        cur_cp = min(4, metric)
        if cur_cp < 4:
            needed, delta = 1, 1
    return metric, min(4, cur_cp), needed, delta


def onehot(n, i):
    v = [0.0] * n
    v[i] = 1.0
    return v


def binding() -> dict:
    """atom -> (anchor id, head) for the pointer atoms."""
    lay = engine.game_metadata(GAME)["token_layout"]
    heads = lay["num_pointer_heads"]
    return {a: (i // heads + 1, i % heads) for i, a in enumerate(lay["anchor_action"]) if a >= 0}


class Checker:
    """Collects which features were compared, and which were compared with a non-zero value."""

    def __init__(self):
        self.checked = collections.Counter()
        self.nonzero = collections.Counter()
        self.frames = collections.Counter()
        self.decisions = 0
        self.tokens = []
        self.context = ""

    def eq(self, tok, name, expected):
        got = tok[name]
        if isinstance(got, float):  # a feature of width 1
            expected = float(expected)
            if abs(got - expected) > 1e-5:
                raise AssertionError(f"{tok.type}.{name}: encoder {got} != reference {expected} [{self.context}]")
            self.mark(tok.type, name, expected != 0.0)
            return
        exp = np.asarray(expected, dtype=np.float64)
        assert got.shape == exp.shape, f"{tok.type}.{name}: width {got.shape} vs {exp.shape}"
        if not np.allclose(got, exp, atol=1e-5):
            raise AssertionError(f"{tok.type}.{name}: encoder {got.tolist()} != reference {exp.tolist()} [{self.context}]")
        self.mark(tok.type, name, bool(exp.any()))

    def mark(self, type_name, name, nonzero):
        self.checked[(type_name, name)] += 1
        self.nonzero[(type_name, name)] += bool(nonzero)

    def unchecked(self):
        return [(t, n) for t, feats in layout().features.items() for n in feats if not self.checked[(t, n)]]

    def never_nonzero(self):
        return [(t, n) for t, feats in layout().features.items() for n in feats if not self.nonzero[(t, n)]]


class HandTracker:
    """What each player publicly knows about the other's hand, rebuilt from the moves: a card is
    known when it entered the hand from a public place; a face-down Pouch tuck or Caves store turns
    the known cards into ambiguous `maybe`, and `known_tucked` / `known` converge deterministically."""

    def __init__(self, own):
        self.known = {0: set(), 1: set()}
        self.maybe = {0: set(), 1: set()}
        self.known_tucked = {0: set(), 1: set()}
        self.scav_pool = {0: set(), 1: set()}
        self.hand = {q: own[q]["hand"] for q in (0, 1)}
        self.private = {q: list(own[q]["private"]) for q in (0, 1)}
        self.mem = {
            "dark_discards": [0, 0],
            "active_discards": [0, 0],
            "display_takes": [0, 0],
            "discard_type_0": [0, 0],
            "discard_cost_sum": [0, 0],
        }

    def _reconcile(self, q, own_q):
        shown_hand = len(self.shown(q))
        hidden_hand = len(own_q["hand"]) - shown_hand
        unknown_tuck = len(own_q["tucked"]) - len(self.known_tucked[q])
        n_stored = len(own_q["stored"])
        if hidden_hand == 0 and n_stored == 0:
            self.known_tucked[q] |= self.maybe[q]
            self.maybe[q].clear()
        elif unknown_tuck == 0 and n_stored == 0:
            self.known[q] |= self.maybe[q]
            self.maybe[q].clear()

    def update(self, own_after, core_before, actor, name, revealed=False, harbor=False, shown=frozenset(),
               core_after=None, scavenging=False):
        """revealed: the move turned deck cards face up until one went to the hand (Waza, Hollywood);
        harbor: the move completes a harbour trade (the card goes face up to the discard pile);
        shown: cards that entered a hand face up (Lagoon's person sponsors)."""
        idx = card_index()
        table = cards()
        top = core_before["stack"][-1]["kind"]
        if name.startswith(("display:", "snap:")):
            self.mem["display_takes"][actor] += 1
        elif name.startswith("hand_discard:"):
            if top == "ab_glide":
                cid = int(name.split(":")[1])
                c = table[cid]
                self.mem["active_discards"][actor] += 1
                if c["type"] == "animal":
                    self.mem["discard_type_0"][actor] += 1
                self.mem["discard_cost_sum"][actor] += max(0, c["cost"])
            elif harbor or top not in ("setup_draft", "ab_pouch", "ab_store", "ab_pilfer", "ab_pilfer_pick"):
                self.mem["dark_discards"][actor] += 1
                self.mem["active_discards"][actor] += 1
        elif name.startswith("display_discard:"):
            di = int(name.split(":")[1])
            dc = core_before["display"][di]
            if dc is not None:
                c = table[idx[dc]]
                self.mem["active_discards"][actor] += 1
                if c["type"] == "animal":
                    self.mem["discard_type_0"][actor] += 1
                self.mem["discard_cost_sum"][actor] += max(0, c["cost"])
        public = set(core_before["display"]) | set(core_before["base_project_deck"])
        for f in core_before["stack"]:
            if f["kind"] == "ab_hunter":
                public |= set(f["data"]["cards"])
        public = {idx[c] for c in public if c is not None}
        disc_before = {idx[c] for c in core_before["discard"] if c is not None}
        reshuffled = core_after is not None and (
            len(core_after["deck"]) > len(core_before["deck"])
            or (not core_before["deck"] and bool(core_before["discard"]) and not core_after["discard"] and not scavenging)
        )
        after = {q: own_after[q]["hand"] for q in (0, 1)}
        for q in (0, 1):
            left, entered = self.hand[q] - after[q], after[q] - self.hand[q]
            face_down_store = actor == q and top in ("ab_pouch", "ab_store") and name.startswith("hand_discard:") and not harbor
            dark_discard = actor == q and name.startswith("hand_discard:") and not face_down_store
            if face_down_store:
                seen = left & (self.known[q] | self.maybe[q])
                self.maybe[q] |= self.known[q] & after[q]
                self.maybe[q] = (self.maybe[q] - left) | seen
            elif dark_discard:
                self.known[q].clear()
                self.maybe[q].clear()
            else:
                self.maybe[q] -= left
            if not dark_discard:
                self.known[q] -= left
            for c in entered:
                if c in public or c in self.hand[1 - q] or revealed or c in shown or (top == "ab_search_pet" and c in disc_before):
                    self.known[q].add(c)
            if left or face_down_store or (actor == q and name.startswith("stored:")):
                self._reconcile(q, own_after[q])
            if core_after is not None and not any(
                    f["kind"] == "ab_pick" and f["player"] == q for f in core_after["stack"]):
                self.scav_pool[q].clear()
        self.hand = after
        self.private = {q: list(own_after[q]["private"]) for q in (0, 1)}

    def shown(self, q):
        return (self.known[q] & self.hand[q]) - self.maybe[q]


def hunter_reveals(before, after, p) -> bool:
    """The move ran a Hunter (an animal with it, or Spotted Hyena Compound and a predator icon): the
    revealed cards are public, and with one Animal card among them the engine plays its taking at once."""
    table, idx = cards(), card_index()
    new = [table[idx[c]] for c in set(after["players"][p]["zoo_cards"]) - set(before["players"][p]["zoo_cards"])]
    hyena = "252" in before["players"][p]["zoo_cards"] and any("predator" in c.get("tags", []) for c in new)
    triggers = int(hyena) + sum(1 for c in new if "HUNTER" in c.get("abilities", []))
    pending = sum(1 for f in after["stack"] if f["kind"] == "ab_hunter") - sum(
        1 for f in before["stack"] if f["kind"] == "ab_hunter")
    return triggers > max(0, pending)


def hollywood_reveals(before, after, p) -> bool:
    """Hollywood Hills (Map 8): every H space a building covers reveals deck cards until a sponsor,
    which goes to the hand."""
    m = zoo_map(before["map"])
    if m["rule"] != "hollywood":
        return False

    def covered(core):
        return {tuple(c) for b in core["players"][p]["buildings"] for c in b["cells"]} & m["rule_cells"]
    return bool(covered(after) - covered(before))


def map_pack_draws(before, after) -> tuple[bool, bool, set]:
    """(revealed, random, shown) for the map rules that draw: the Drawing Board's Hunter 4 area
    (covered now, or paying at a break) reveals deck cards, Tournament 1's Scavenging 3 space
    shuffles the discard pile, Lagoon's new worker finds a person sponsor face up (shown: the
    person sponsors that entered a hand)."""
    m = zoo_map(before["map"])
    table, idx = cards(), card_index()
    revealed = random_ = False
    shown = set()
    # Lagoon's search runs when the worker comes, or later when it waited under another decision.
    waiting = {f["player"] for f in before["stack"] if f["kind"] == "drawn_effect"}
    for p in (0, 1):
        b, a = before["players"][p], after["players"][p]
        if m["rule"] == "lagoon" and (a["workers"] > b["workers"] or p in waiting):
            shown |= {idx[c] for c in set(a["public_hand"]) - set(b["public_hand"]) if table[idx[c]]["human"]}
        if m["rule"] == "drawingboard":
            hunter_before, hunter_after = 3 in b["map_pack"]["quarters"], 3 in a["map_pack"]["quarters"]
            if (hunter_after and not hunter_before) or (hunter_before and after["break_pos"] < before["break_pos"]):
                revealed = True
        covered_before = {tuple(c) for x in b["buildings"] for c in x["cells"]}
        new = {tuple(c) for x in a["buildings"] for c in x["cells"]} - covered_before
        if any(m["cells"][qr]["bonus"] == "scavenging3" for qr in new):
            random_ = True
    return revealed, random_, shown


def turn_chain(core):
    t = core["turn"]
    while t:
        yield t
        t = t.get("outer")


def check_state(ck: Checker, toks, me, core, own, state_dict, tracker, legal, mover_discards=()):
    """Every token of `toks` (the encoding for player `me`) against the references. `own` are both
    players' private slots (truth), `legal` the names of the legal atoms (the mover's)."""
    lay, e, table, idx = layout(), enums(), cards(), card_index()
    opp = 1 - me
    pls = core["players"]
    mine, theirs = pls[me], pls[opp]
    stack = core["stack"]
    top = stack[-1]
    prefix = state_dict["prefix"].split()
    by_type = collections.defaultdict(list)
    for t in toks:
        by_type[t.type].append(t)
    assert [t.type for t in toks[:14]] == ["global", "decision", "player", "player"] + ["action_card"] * 10
    assert len(by_type["global"]) == 1 and len(by_type["decision"]) == 1 and len(by_type["cell"]) == 58
    ck.decisions += 1
    ck.frames[top["kind"]] += 1
    ck.tokens.append(len(toks))

    # ---- global ----
    mw_g = core.get("marine_worlds")
    known = known_to(me, core, own, tracker.shown(opp)) | tracker.maybe[opp] | tracker.known_tucked[opp]

    def lround(x: float) -> int:
        return int(math.copysign(math.floor(abs(x) + 0.5), x))

    def endgame_of(p: int) -> tuple[float, float, float]:
        pl = pls[p]
        sponsors = [table[idx[cid]] for cid in pl["zoo_cards"] if table[idx[cid]]["type"] == "sponsor"]
        ends = [sponsor_endgame(pl, c, core["map"], opp_appeal=pls[1 - p]["appeal"]) for c in sponsors]
        card_cp, card_appeal = sum(cp for cp, _ in ends), sum(a for _, a in ends)
        one_to_go = not core["final_card_discarded"]
        if p == me:
            ys = [final_card_ladder_v2(core, p, table[c]["id"])[1] for c in own[p]["final"]]
            final_cp = float(sum(ys) - (min(ys) if one_to_go and len(ys) >= 2 else 0))
        else:
            ys = [final_card_ladder_v2(core, p, table[c]["id"])[1] for c in final_scoring_cards() if c not in known]
            held = len(own[p]["final"])
            if not held or not ys:
                final_cp = 0.0
            elif len(ys) >= 2 and (held >= 2 if one_to_go else held >= 1):
                pairs = list(itertools.combinations(ys, 2))
                final_cp = sum(max(a, b) for a, b in pairs) / len(pairs) + (held - (2 if one_to_go else 1)) * sum(ys) / len(ys)
            else:
                final_cp = held * sum(ys) / len(ys)
        return final_cp, float(card_cp), float(card_appeal)

    endgames = {p: endgame_of(p) for p in (0, 1)}
    proj_vps = {p: (pls[p]["appeal"] + lround(endgames[p][2])) -
                   target_appeal(pls[p]["conservation"] + lround(endgames[p][0] + endgames[p][1])) for p in (0, 1)}

    g = by_type["global"][0]
    assert g.entity == 0 and g.anchor == 0 and g.pos is None
    ck.eq(g, "break_pos", core["break_pos"] / 9)
    ck.eq(g, "break_by", [core["break_by"] == me, core["break_by"] == opp])
    ck.eq(g, "deck", len(core["deck"]) / 200)
    ck.eq(g, "discard", len(core["discard"]) / 200)
    ck.eq(g, "final_deck", len(core["final_deck"]) / 12)
    ck.eq(g, "donations", core["donations"] / 5)
    ck.eq(g, "donation_cost", (DONATION_COSTS[core["donations"]] if core["donations"] < 4 else 12) / 12)
    ck.eq(g, "end_by", [core["end_by"] == me, core["end_by"] == opp])
    ck.eq(g, "final_turns", (core["final_turns"] or 0) / 2)
    ck.eq(g, "final_card_discarded", core["final_card_discarded"])
    ck.eq(g, "my_turn", core["current"] == me)
    ck.eq(g, "partner_zoo_available", [c in core["partner_zoos_available"] for c in e["continents"]])
    uni_avail = [u in core["universities_available"] for u in e["universities"][:3]] + [
        bool(mw_g and mw_g.get("generic_uni_available") and u in mw_g.get("new_unis_available", []))
        for u in e["universities"][3:]]
    ck.eq(g, "university_available", uni_avail)
    n_tiles = len(e["bonus_tiles"])
    tiles = [0.0] * (2 * n_tiles)
    for sp, space in enumerate(("5", "8")):
        for name in core["bonus_tiles"][space]:
            tiles[sp * n_tiles + e["bonus_tiles"].index(name)] = 1.0
    ck.eq(g, "bonus_tiles", tiles)
    ck.eq(g, "base_pile", len(core["base_project_deck"]) / 10)
    ck.eq(g, "stack_depth", min(len(stack), 10) / 10)
    below = collections.Counter(f["kind"] for f in stack[:-1])
    ck.eq(g, "pending", [min(below[k], 4) / 4 for k in e["frames"]])
    ck.eq(g, "pending_opponent", any(f["player"] == opp and f["kind"] not in AUTO_FRAMES for f in stack[:-1]))
    after = collections.Counter(a[0] for t in turn_chain(core) for a in t["after"])
    assert set(after) <= {"clever", "act_cards_clever", "ab_boost", "extra_action", "ab_mark",
                          "act_animals_bonus", "act_sponsors_bonus", "act_build_extra"}
    ck.eq(g, "after_clever", min(after["clever"] + after["act_cards_clever"], 4) / 4)
    ck.eq(g, "after_boost", min(after["ab_boost"], 4) / 4)
    ck.eq(g, "after_extra_action", min(after["extra_action"], 4) / 4)
    ck.eq(g, "after_mark", min(after["ab_mark"], 4) / 4)
    ck.eq(g, "after_mw_bonus", min(after["act_animals_bonus"] + after["act_sponsors_bonus"] + after["act_build_extra"], 4) / 4)
    for name, v in pool_composition_v2(sorted(own[me]["discard"]), bool(mw_g), bool(core.get("promos"))).items():
        ck.eq(g, "discard_" + name, v)
    ck.eq(g, "trade_used", core["turn_flags"].get("harbor", False))
    ck.eq(g, "marine_worlds", bool(mw_g))
    ck.eq(g, "generic_uni_available", bool(mw_g and mw_g.get("generic_uni_available", False)))
    ck.eq(g, "new_unis_available", [False] * 6 if not mw_g else [u in mw_g.get("new_unis_available", []) for u in e["universities"][3:]])
    ck.eq(g, "rep_bonus_tile", [bool(mw_g and mw_g.get("rep_bonus_tile") == bt) for bt in e["bonus_tiles"]])
    ck.eq(g, "partner_zoo_supply", [0] * 5 if not mw_g else [v / 3 for v in mw_g["partner_zoo_supply"]])
    ck.eq(g, "base_uni_supply", [0] * 3 if not mw_g else [v / 3 for v in mw_g["base_uni_supply"]])
    ck.eq(g, "mw_turn_flags", [0] * 5 if not mw_g else [
        mw_g.get("sponsors2_money_gained", False), mw_g.get("sponsors3_discount", 0) / 2,
        mw_g.get("ignore3_active", False), mw_g.get("wild_icon_active", False),
        mw_g.get("build4_terrain_used", False)])
    from arknova_reference import action_strength
    steps_raw = 9 - core["break_pos"]
    steps = max(1, steps_raw)
    ck.eq(g, "steps_to_break", steps_raw / 9)
    for key_name, qp in (("me_can_break_now", me), ("opp_can_break_now", opp)):
        x = pls[qp]["xtokens"]
        can_b = ((steps <= 2 and action_strength(pls[qp], "cards", core["map"]) + x >= 1) or
                 (action_strength(pls[qp], "sponsors", core["map"]) + x >= steps))
        ck.eq(g, key_name, can_b)
    lead_vp = max(pls[0]["appeal"] - target_appeal(pls[0]["conservation"]),
                  pls[1]["appeal"] - target_appeal(pls[1]["conservation"]))
    ck.eq(g, "est_breaks_left", min(max(-lead_vp / 22.0, 0.0), 5.0) / 5.0)
    ck.eq(g, "projected_vp_diff", min(max((proj_vps[me] - proj_vps[opp]) / 30.0, -1.0), 1.0))
    zm_g = zoo_map(core["map"])
    ck.eq(g, "linked_slots", [v for sl in zm_g["linked_slots"] for v in side_effect_vector(sl)])

    # ---- decision ----
    d = by_type["decision"][0]
    kind, data, mover = top["kind"], top["data"], top["player"]
    ck.eq(d, "frame", onehot(len(e["frames"]), e["frames"].index(kind)))
    ck.eq(d, "to_move", state_dict["current_player"] == me)
    ck.eq(d, "prefix_len", len(prefix) / 8)
    turn = core["turn"]
    ck.eq(d, "turn_action", onehot(5, ACTIONS.index(turn["action"])) if turn else [0] * 5)
    ck.eq(d, "turn_strength", turn.get("strength", 0) / 10 if turn else 0)
    ck.eq(d, "turn_xtoken", bool(turn) and turn["xtoken"])
    ck.eq(d, "turn_depth", len(list(turn_chain(core))) / 4)
    ck.eq(d, "turn_borrowed", core["borrowed"] is not None)

    def side2(action):  # the side of the action card in use, which may be the opponent's (Hypnosis)
        if core["borrowed"] and core["borrowed"][0] == action:
            return core["borrowed"][1]
        return action in pls[mover]["upgraded"]

    exp = dict(budget=0, remaining=0, done_count=0, side2=0, discard_after=0, may_snap=0, snap_left=0,
               mid_multi_snap=0, normal_done=0, engineer_used=0, build_extra_used=0, animals_phase=[0] * 3,
               all_small=0, tasks_used=[0] * 4, donated=0, optional=0, extra_actions=[0] * 5, extra_from_opponent=0,
               boost_action=[0] * 5, tile_space=[0, 0], can_replenish=0, replenish_between=0, only_one=0,
               built=[0] * len(BUILDING_TYPES), offered=[0] * len(BUILDING_TYPES), list_len=0, pilfer_money=0,
               dig_rescue=0, shark_active=0, shark_appeal=0, shark_appeal_odd=0, no_multiplier=0,
               marker_any=0, marker_areas=[0] * 5, hypnosis_reach=0, free_build_extra_appeal=0, from_gray=0)
    for fr in reversed(stack):
        if fr["kind"] in ("turn_end", "extra_end"):
            exp["no_multiplier"] = bool(fr["data"].get("no_multiplier", False))
            break
    if kind == "act_cards":
        mid_snap = data["may_snap"] == 2
        exp.update(remaining=(data["draw"] - data["drawn"]) / 5, done_count=data["drawn"] / 5, side2=data["upgraded"],
                   discard_after=data["discard"] / 2, may_snap=(bool(data["may_snap"]) and data["drawn"] == 0) or mid_snap,
                   snap_left=data.get("snap_left", 0) / 2, mid_multi_snap=mid_snap)
    elif kind == "act_build":
        exp.update(budget=data["budget"] / 10, done_count=len(data["built"]) / 5, side2=data["upgraded"],
                   normal_done=data["normal_done"], engineer_used=data["engineer_used"],
                   build_extra_used=data.get("extra_used", False))
        for k, size in data["built"]:
            exp["built"][building_type(k, size)] = 1
    elif kind == "act_animals":
        exp.update(remaining=data["remaining"] / 5, done_count=data["played"] / 5, side2=side2("animals"),
                   animals_phase=onehot(3, ["play", "bonus", "take"].index(data["phase"])), all_small=data["all_small"])
    elif kind == "act_association":
        exp.update(budget=data["remaining"] / 10, side2=data["side2"], donated=data["donated"],
                   tasks_used=[t in data["used"] for t in TASKS])
    elif kind == "act_sponsors":
        exp.update(budget=data["budget"] / 10, done_count=data["played"] / 5, side2=side2("sponsors"))
    elif kind in ("ab_sun", "ab_pouch", "ab_glide_bonus"):
        exp.update(remaining=data["left"] / 5)
    elif kind == "ab_dig":
        exp.update(remaining=data["left"] / 5, dig_rescue=bool(data.get("rescue", False)))
    elif kind == "ab_shark":
        app = data.get("appeal", 0)
        exp.update(shark_active=1, remaining=data["left"] / 5, shark_appeal=app / 20, shark_appeal_odd=bool(app & 1))
    elif kind == "continent_marker":
        areas = data.get("areas", 0)
        exp.update(marker_any=bool(data.get("any", False)), marker_areas=[(areas >> c) & 1 for c in range(5)])
    elif kind == "ab_hypnosis_pick":
        exp.update(list_len=len(data.get("candidates", [])) / 10, hypnosis_reach=data.get("reach", 0) / 5)
    elif kind == "ab_pilfer_pick":
        exp.update(list_len=len(data.get("candidates", [])) / 10)
    elif kind == "ab_snap":
        exp.update(remaining=data["left"] / 5, can_replenish=data["can_replenish"],
                   replenish_between=data["replenish_between"])
    elif kind == "ab_pick":
        exp.update(remaining=data["count"] / 5, list_len=len(data["cards"]) / 10)
    elif kind in ("ab_hunter", "ab_scuba", "ab_resist", "ab_reef"):
        exp.update(list_len=len(data["cards"]) / 10)
    elif kind == "ab_project":
        exp.update(list_len=len(core["base_project_deck"]) / 10, only_one="only" in data)
    elif kind == "ab_search_pet":
        dvis = core.get("discard_vis")
        pets = {
            c for i, c in enumerate(core["discard"])
            if c is not None
            and (dvis is None or i >= len(dvis) or dvis[i] == 3)
            and table[idx[c]]["type"] == "animal"
            and table[idx[c]]["tags"]["pet"] > 0
        }
        exp.update(list_len=len(pets) / 10)
    elif kind == "discard_hand":
        hand = len(own[mover]["hand"])
        left = max(0, hand - data["limit"]) if "limit" in data else data.get("count", 1)
        exp.update(remaining=min(left, hand) / 5)
    elif kind == "extra_action":
        exp.update(optional=data["optional"], extra_actions=[a in data["actions"] for a in ACTIONS],
                   extra_from_opponent=data["owner"] != mover)
    elif kind == "ab_boost":
        exp.update(boost_action=onehot(5, ACTIONS.index(data["action"])))
    elif kind == "conservation_tile":
        exp.update(tile_space=[data["space"] == 5, data["space"] == 8])
    elif kind == "ab_pilfer":
        exp.update(pilfer_money=min(5, pls[mover]["money"]) / 5)
    elif kind == "free_build":
        for k, size in data["kinds"]:
            exp["offered"][building_type(k, size)] = 1
        exp["free_build_extra_appeal"] = bool(data.get("extra_appeal", False))
    elif kind == "paid_sponsor":
        exp.update(from_gray=bool(data.get("from_gray", False)))
    elif kind == "ab_trade":
        exp.update(side2=data["side2"])
    elif kind == "ab_glide":
        exp.update(remaining=data["left"] / 5, done_count=data["icons"] / 5)
    elif kind == "ab_recon_remove":
        exp.update(done_count=data["left"] / 3, remaining=max(0, 3 - data["left"]) / 3)
    elif kind == "ab_recon_place":
        exp.update(remaining=data["n"] / 3)
    elif kind == "act_sponsors_bonus":
        exp.update(side2=bool(data.get("side2", False)))
    elif kind == "act_animals_bonus":
        exp.update(side2="animals" in pls[mover]["upgraded"])
    elif kind == "act_cards_clever":
        exp.update(side2="cards" in pls[mover]["upgraded"])
    for name, value in exp.items():
        ck.eq(d, name, value)
    chosen = dict(chosen_verb=[0] * 4, chosen_type=[0] * len(BUILDING_TYPES), chosen_position=[0] * 3, chosen_map_token=[0] * 7,
                  chosen_harbor=0, draft_phase=[0] * 3, my_draft_pool=[0] * 20, my_draft_kept=[0] * 20,
                  mw_stage=[0] * 3, mw_variant=[0] * 5, mw_extra_cost=0)
    if kind == "act_sponsors_bonus":
        chosen["mw_variant"] = onehot(5, data["variant"])
        chosen["mw_stage"] = onehot(3, data["stage"])
    elif kind == "act_build_extra":
        bkind = e["building_kinds"][data["kind"]]
        exp["offered"][building_type(bkind, 1)] = 1
        ck.eq(d, "offered", exp["offered"])
        chosen["mw_extra_cost"] = data["cost"] / 10
    elif kind == "act_animals_bonus":
        av = (pls[mover].get("marine_worlds") or {}).get("action_variant", [0] * 5)[0]
        chosen["mw_variant"] = onehot(5, av)
    elif kind == "act_cards_clever":
        av = (pls[mover].get("marine_worlds") or {}).get("action_variant", [0] * 5)[2]
        chosen["mw_variant"] = onehot(5, av)
    if kind == "setup_draft":
        if 0 <= data.get("round", -1) < 3:
            chosen["draft_phase"] = onehot(3, data["round"])
        chosen["my_draft_pool"] = [1 if i in own[me]["draft_pool"] else 0 for i in range(20)]
        chosen["my_draft_kept"] = [1 if i in own[me]["draft_kept"] else 0 for i in range(20)]
    for atom in prefix:
        head, _, arg = atom.partition(":")
        if head == "harbor":
            chosen["chosen_harbor"] = 1
        elif head in ("build", "engineer", "place", "build_extra"):
            chosen["chosen_verb"][("build", "engineer", "place", "build_extra").index(head)] = 1
            chosen["chosen_type"][BUILDING_TYPES.index(arg)] = 1
        elif head == "position":
            chosen["chosen_position"][int(arg) - 1] = 1
        elif head == "map_token":
            chosen["chosen_map_token"][int(arg)] = 1
    for name, value in chosen.items():
        ck.eq(d, name, value)

    # ---- players ----
    for tok, p in zip(by_type["player"], (me, opp)):
        pl = pls[p]
        mw_p = pl.get("marine_worlds")
        vp = pl["appeal"] - target_appeal(pl["conservation"])
        hand_lim = 3 + (2 if "hand" in pl["universities"] else 0) + (1 if mw_p and mw_p.get("hand_plus1") else 0)
        ck.eq(tok, "me", p == me)
        ck.eq(tok, "opponent", p == opp)
        ck.eq(tok, "to_move", state_dict["current_player"] == p)
        ck.eq(tok, "appeal", pl["appeal"] / 60)
        ck.eq(tok, "money", min(pl["money"], 50) / 50)
        ck.eq(tok, "money_extra", min(max(0, pl["money"] - 50), 100) / 100)
        ck.eq(tok, "conservation", pl["conservation"] / 30)
        ck.eq(tok, "reputation", pl["reputation"] / 15)
        ck.eq(tok, "xtokens", pl["xtokens"] / 5)
        ck.eq(tok, "workers", pl["workers"] / 4)
        out = [pl["workers_out"].get(t, 0) for t in TASKS]
        ck.eq(tok, "active_workers", (pl["workers"] - sum(out)) / 4)
        ck.eq(tok, "workers_out", [n / 4 for n in out])
        ck.eq(tok, "hand_size", len(own[p]["hand"]) / 20)
        ck.eq(tok, "hand_limit", hand_lim / 5)
        ck.eq(tok, "zoo_cards", len(pl["zoo_cards"]) / 30)
        ck.eq(tok, "tucked", len(own[p]["tucked"]) / 10)
        ck.eq(tok, "final_cards", len(own[p]["final"]) / 6)
        ck.eq(tok, "partner_zoos", [c in pl["partner_zoos"] for c in e["continents"]])
        ck.eq(tok, "universities", [u in pl["universities"] for u in e["universities"]])
        icons = zoo_icons(pl)
        if mw_g and "250" in pl["zoo_cards"]:
            icons["sea_animal"] += 1
            icons["water"] += 1
        ck.eq(tok, "icons", [icons[i] / 10 for i in e["icons"]])
        ck.eq(tok, "victory_points", min(max(vp / 100.0, -1.0), 1.0))
        ck.eq(tok, "poisoned", any("venom" in v for v in pl["action_tokens"].values()))
        ck.eq(tok, "covered_cells", sum(len(b["cells"]) for b in pl["buildings"]) / 50)
        kinds = collections.Counter(b["kind"] for b in pl["buildings"])
        ck.eq(tok, "buildings", [kinds[k] / 10 for k in e["building_kinds"]])
        kiosks = [k for k, b in enumerate(pl["buildings"]) if b["kind"] == "kiosk"]
        ck.eq(tok, "kiosk_income", sum(kiosk_income_of(pl["buildings"], k) for k in kiosks) / 10)
        ck.eq(tok, "appeal_income", appeal_income(pl["appeal"]) / 40)
        ck.eq(tok, "display_range", reputation_folders(pl["reputation"]) / 6)
        placeable = tok["placeable"]
        built_kinds = {b["kind"] for b in pl["buildings"]}
        build_up = (core["borrowed"][1] if (p == core["current"] and core["borrowed"] and core["borrowed"][0] == "build")
                    else ("build" in pl["upgraded"]))
        for i, (name, _, side2_only) in enumerate(BUILD_ACTION):
            if (side2_only and not build_up) or (i >= 7 and name in built_kinds):
                assert placeable[i] == 0.0, f"player {p}: {name} placeable"
        assert placeable[BUILDING_TYPES.index("unique")] == 0.0
        ck.mark("player", "placeable", placeable.any())
        zm = zoo_map(core["map"])
        n_pz, n_uni = len(pl["partner_zoos"]), len(pl["universities"])
        ck.eq(tok, "next_partner_zoo", side_effect_vector(zm["partner_zoo_slots"][n_pz] if n_pz < 4 else None))
        ck.eq(tok, "next_university", side_effect_vector(zm["university_slots"][n_uni] if n_uni < 3 else None))
        ck.eq(tok, "next_worker", side_effect_vector(zm["worker_slots"][pl["workers"]] if pl["workers"] < 4 else None))
        rs = map_rule_state(pl, core["map"])
        map_inc = total_map_income_ref(pl, core["map"])
        ck.eq(tok, "map_income", map_inc / 5)
        ck.eq(tok, "can_trade", rs["can_trade"])
        ck.eq(tok, "ignore_conditions", rs["ignore_conditions"])
        ck.eq(tok, "sponsor_discount", rs["sponsor_discount"])
        ck.eq(tok, "group_left", rs["group_left"] / 3)
        sponsors = [table[idx[cid]] for cid in pl["zoo_cards"] if table[idx[cid]]["type"] == "sponsor"]
        final_cp, card_cp, card_appeal = endgames[p]
        ck.eq(tok, "endgame_final", final_cp / 4)
        ck.eq(tok, "endgame_cards", card_cp / 4)
        ck.eq(tok, "endgame_appeal", card_appeal / 10)
        ck.eq(tok, "projected_vp", min(max(proj_vps[p] / 100.0, -1.0), 1.0))
        # best_project / best_animals search one action; here what they must satisfy: a project level
        # gives 1-5 conservation, nothing without a free worker, a release takes at most the appeal
        # there is, and best_turn_vp is at least what either would add (the animals' own
        # conservation only adds to it).
        project, animals = round(tok["best_project"] * 5), round(tok["best_animals"] * 15)
        released = round(tok["best_project_release"] * 10)
        assert 0 <= project <= 5 and animals >= 0, f"player {p}: best_project {project}, best_animals {animals}"
        assert 0 <= released <= pl["appeal"] and (project or not released), f"player {p}: release {released}"
        if pl["workers"] - sum(out) == 0:
            assert project == 0, f"player {p}: a project with no worker free"
        gain = max(pl["appeal"] - released - target_appeal(pl["conservation"] + project),
                   pl["appeal"] + animals - target_appeal(pl["conservation"])) - vp
        assert tok["best_turn_vp"] * 15 >= gain - 1e-4, f"player {p}: best_turn_vp below {gain}"
        for name in ("best_project", "best_project_release", "best_animals", "best_turn_vp"):
            ck.mark("player", name, tok[name])
        ck.eq(tok, "conservation_to_bonus",
              next((t - pl["conservation"] for t in (2, 5, 8, 10) if pl["conservation"] < t), 0) / 5)
        reputation_top = 15 if "cards" in pl["upgraded"] else 9
        ck.eq(tok, "reputation_to_bonus",
              next((r - pl["reputation"] for r in (5, 8, 10, 11, 12, 13, 14, 15)
                    if pl["reputation"] < r <= reputation_top), 0) / 5)
        ck.eq(tok, "reputation_capped", "cards" not in pl["upgraded"] and pl["reputation"] >= 9)
        tokens = sum(effect[1] for i, (effect, repeats) in enumerate(zm["tokens"])
                     if repeats and not pl["tokens"][i] and effect and effect[0] == "money")
        cur_appeal, sp_money = pl["appeal"], 0
        for c in reversed(sponsors):
            if c["id"] == 274:
                cur_appeal = min(cur_appeal + 1, 113)
            elif c["id"] == 281:
                sp_money += int(cur_appeal / 10)
            else:
                sp_money += sponsor_income(pl, c, True)["money"]
        income = appeal_income(pl["appeal"]) + sum(kiosk_income_of(pl["buildings"], k) for k in kiosks) + tokens + \
            sp_money + map_inc
        ck.eq(tok, "break_income", income / 40)
        pack = pl["map_pack"]
        ck.eq(tok, "continent_markers", [c in pack["continent_markers"] for c in e["continents"]])
        ck.eq(tok, "rescued", len(pack["rescued"]) / 3)
        ck.eq(tok, "stored", len(pack["stored"]) / 3)
        ck.eq(tok, "concealed", pack["concealed"] / 4)
        ck.eq(tok, "quarters", [a in pack["quarters"] for a in range(4)])
        ck.eq(tok, "hand_boost", zm["rule"] == "tournament" and not pl["tokens"][0] and pack["hand_boost"] == "free")
        ck.eq(tok, "hand_boost_pending", pack["hand_boost"] == "pending")
        ck.eq(tok, "gray_tiles", [0] * 4 if not mw_p else [(mw_p.get("gray_tiles", 0) >> i) & 1 for i in range(4)])
        ck.eq(tok, "hand_plus1", bool(mw_p and mw_p.get("hand_plus1", False)))
        ck.eq(tok, "no_placement_bonuses", bool(mw_p and mw_p.get("no_placement_bonuses", False)))
        ck.eq(tok, "donations_made", 0 if not mw_p else mw_p.get("donations_made", 0) / 5)
        ck.eq(tok, "camouflage_left", 0 if not mw_p else mw_p.get("camouflage_left", 0) / 3)
        ck.eq(tok, "landscape_xtoken_used", bool(mw_p and mw_p.get("landscape_xtoken_used", False)))
        unseen_pool = pool_composition_v2([c for c in regular_cards() if c not in known] if p == me else [], bool(mw_g), bool(core.get("promos")))
        for name, v in unseen_pool.items():
            ck.eq(tok, "unseen_" + name, v)
        ck.eq(tok, "unseen_final", [c not in known for c in final_scoring_cards()] if p == me else [0] * len(final_scoring_cards()))
        ck.eq(tok, "break_excess_cards", max(0, len(own[p]["hand"]) - hand_lim) / 5)
        ck.eq(tok, "gap_to_crossover", min(max(-vp, 0), 100) / 100)
        ck.eq(tok, "post_cross_vp", min(max(vp, -30), 45) / 30)
        ck.eq(tok, "can_close_now", vp + round(tok["best_turn_vp"] * 15) >= 0)
        def rem_main_turns_of_ref(q: int) -> int:
            if core["end_by"] not in (0, 1):
                return 99
            has_turn = (not stack and core["current"] == q) or any(
                fr["player"] == q and fr["kind"] == "turn" for fr in stack
            )
            extra = sum(1 for fr in stack if fr["player"] == q and fr["kind"] == "extra_action")
            if core["current"] == q:
                extra += sum(1 for t in turn_chain(core) for a in t["after"] if a[0] == "extra_action")
            base = (1 if has_turn else 0) if core["current"] == q else (
                1 if (core["final_turns"] or 0) > 0 and core["end_by"] != q else 0
            )
            return base + extra

        eg_cap = max(0, rem_main_turns_of_ref(p) if core["end_by"] in (0, 1) else 2)
        hand_eg_cps = []
        for ct in by_type["card"]:
            if ct.card() is None or table[ct.card()]["type"] != "sponsor" or ct["effect"][3] != 1.0:
                continue
            if p == me:
                if ct["my_hand"] != 1.0 or ct["in_budget_plan"] != 1.0:
                    continue
            else:
                if ct["opp_hand"] != 1.0 or ct["unmet"] > 0.0 or ct["has_place"] != 1.0:
                    continue
                if core["end_by"] in (0, 1) and round(float(ct["strength_short"]) * 5) > pl["xtokens"]:
                    continue
            hand_eg_cps.append(
                sponsor_endgame(pl, table[ct.card()], core["map"], in_zoo=False, opp_appeal=pls[1 - p]["appeal"])[0]
            )
        hand_eg_cps.sort(reverse=True)
        hand_cp = sum(hand_eg_cps[:eg_cap])
        ck.eq(tok, "hand_endgame_cp", hand_cp / 6)
        ck.eq(tok, "reef_dwellers", sum(table[idx[cid]]["reef"] != "kReefNone" for cid in pl["zoo_cards"]) / 6)
        pairs = min(n_pz, n_uni)
        ck.eq(tok, "next_linked", side_effect_vector(zm["linked_slots"][pairs] if pairs < 3 else None))
        ck.eq(tok, "linked_pairs", pairs / 3)
        ck.eq(tok, "linked_claimed", [k < pairs for k in range(3)])
        ck.eq(tok, "linked_available", [k >= pairs and zm["linked_slots"][k] is not None for k in range(3)])
        ck.eq(tok, "hand_boost_map", zm["rule"] == "tournament")
        ck.eq(tok, "hand_boost_free", zm["rule"] == "tournament" and pack["hand_boost"] == "free")
        ck.eq(tok, "hand_boost_used", zm["rule"] == "tournament" and pack["hand_boost"] == "used")
        ta = zm.get("token_abilities", {})
        ck.eq(tok, "snapping_available", any(kw == "SNAPPING_1" and pl["tokens"][int(ti)] for ti, (kw, _) in ta.items()))
        ck.eq(tok, "snapping_active", any(kw == "SNAPPING_1" and not pl["tokens"][int(ti)] for ti, (kw, _) in ta.items()))
        pl_cov_cells = {tuple(c) for b in pl["buildings"] for c in b["cells"]}
        ck.eq(tok, "plain_cells_left",
              sum(1 for qr, cell in zm["cells"].items() if cell["terrain"] == "plain" and qr not in pl_cov_cells) / 40)
        ck.eq(tok, "conservation_region_3x", pl["conservation"] >= 2)
        ck.eq(tok, "next_cons_bonus_dist", tok["conservation_to_bonus"])
        final_cp_cross = 0
        if p == me:
            f_ys = [final_card_ladder_v2(core, me, table[c]["id"])[1] for c in own[me]["final"]]
            if f_ys:
                final_cp_cross = max(f_ys) if (not core["final_card_discarded"] and len(f_ys) > 1) else sum(f_ys)
        cross_c = min(41, pl["conservation"] + final_cp_cross)
        ck.eq(tok, "projected_gap_to_cross", min(max((target_appeal(cross_c) - pl["appeal"]) / 100.0, -1.0), 1.0))
        ck.eq(tok, "multipliers_on_cards", sum(v.count("multiplier") for v in pl["action_tokens"].values()) / 5)
        ck.eq(tok, "poison_on_cards",
              sum(v.count("venom") + v.count("constriction") for v in pl["action_tokens"].values()) / 5)
        ck.eq(tok, "hand_over_limit", max(0, len(own[p]["hand"]) - hand_lim) / 10)
        reefs_n = sum(table[idx[cid]]["reef"] != "kReefNone" for cid in pl["zoo_cards"])
        reef_val = sum(REEF_SCALAR_VALUES.get(table[idx[cid]]["reef"], 0.0) for cid in pl["zoo_cards"])
        ck.eq(tok, "reef_dwellers_count", reefs_n / 6)
        ck.eq(tok, "reef_cascade_value", reef_val / 10)
        mem = getattr(tracker, "mem", None)
        if mem is not None:
            act_d = mem["active_discards"][p]
            ck.eq(tok, "mem_dark_discards", min(mem["dark_discards"][p], 20) / 20)
            ck.eq(tok, "mem_active_discards", min(act_d, 20) / 20)
            ck.eq(tok, "mem_public_takes", min(mem["display_takes"][p], 16) / 16)
            ck.eq(tok, "mem_discard_animals_ratio", (mem["discard_type_0"][p] / act_d) if act_d > 0 else 0.0)
            ck.eq(tok, "mem_discard_avg_cost", (mem["discard_cost_sum"][p] / (30.0 * act_d)) if act_d > 0 else 0.0)
        else:
            for mn in ("mem_dark_discards", "mem_active_discards", "mem_public_takes",
                       "mem_discard_animals_ratio", "mem_discard_avg_cost"):
                ck.eq(tok, mn, 0.0)

    # ---- action cards ----
    for i, tok in enumerate(by_type["action_card"]):
        p, a = (me, opp)[i // 5], i % 5
        pl, name = pls[p], ACTIONS[a]
        assert tok.entity == lay.entities["action_card"][0] + a and tok.anchor == 0 and tok.pos is None
        slot = pl["slots"].index(name) + 1
        strength = slot_strength(pl, name, core["map"])
        on_card = pl["action_tokens"].get(name, [])
        eff = strength - 2 * ("constriction" in on_card)
        poisoned = any("venom" in v for v in pl["action_tokens"].values())
        borrowed = core["borrowed"] and core["borrowed"][0] == name
        ck.eq(tok, "mine", p == me)
        ck.eq(tok, "opponent", p == opp)
        ck.eq(tok, "action", onehot(5, a))
        ck.eq(tok, "slot", onehot(5, slot - 1))
        ck.eq(tok, "strength", strength / 5)
        ck.eq(tok, "effective_strength", eff / 5)  # Constriction: -2
        ck.eq(tok, "upgraded", name in pl["upgraded"])
        ck.eq(tok, "venom", "venom" in on_card)
        ck.eq(tok, "constriction", "constriction" in on_card)
        ck.eq(tok, "multiplier", on_card.count("multiplier") / 4)
        ck.eq(tok, "venom_cost", poisoned and "venom" not in on_card)
        ck.eq(tok, "in_use", bool(turn) and turn["action"] == name and p == (1 - core["current"] if borrowed else core["current"]))
        av = (pl.get("marine_worlds") or {}).get("action_variant", [0] * 5)[a]
        ck.eq(tok, "variant", onehot(5, av))
        ck.eq(tok, "triggers_break", (a == 2 and steps <= 2 and eff >= 1) or (a == 4 and eff >= steps))
        ck.eq(tok, "max_strength_with_x", min(10, eff + pl["xtokens"]) / 10)
        ck.eq(tok, "is_constricted_or_venomed", ("venom" in on_card) or ("constriction" in on_card))
        ck.eq(tok, "shift_cards_ahead", (slot - 1) / 4)
        ck.eq(tok, "break_money_if_sponsors", (eff / 10) if a == 4 else 0.0)

    # ---- cards and projects, by location ----
    rel_projects = []
    rel_proj_seen = set()
    for cid in core["base_projects"] + core["projects"]:
        ci = idx[cid]
        if ci not in rel_proj_seen and len(rel_projects) < 12 and table[ci]["type"] == "project":
            rel_proj_seen.add(ci)
            rel_projects.append((ci, 121 + len(rel_projects)))
    for ci in sorted(own[me]["hand"]):
        if ci not in rel_proj_seen and len(rel_projects) < 12 and table[ci]["type"] == "project":
            rel_proj_seen.add(ci)
            rel_projects.append((ci, 121 + len(rel_projects)))
    proj_rel_key = dict(rel_projects)
    my_finals = [(fc, 140 + i) for i, fc in enumerate(own[me]["final"][:6])]

    card_base = lay.entities["card"][0]
    cardish = by_type["card"] + by_type["project"]
    for t in cardish:
        assert sum(t[loc] for loc in TYPE_LOCATIONS[t.type]) == 1.0, "a card token has exactly one location"
        known = t.card() is not None
        assert known != (t.type == "card" and t["unknown"] == 1.0)
        if known:
            assert (t.type == "project") == (table[t.card()]["type"] == "project")
        assert t.pos is None
        if t.type == "project":
            exp_rk = proj_rel_key.get(t.card(), 0) if (t["in_play"] == 1.0 or t["my_hand"] == 1.0) else 0
            assert t.rel_key == exp_rk
        elif t["my_final"] != 1.0:
            assert t.rel_key == 0

    def at(loc):
        return [t for t in toks if t.type in ("card", "project") and loc in TYPE_LOCATIONS[t.type] and t[loc] == 1.0]

    def ids(tokens):
        return [t.card() for t in tokens]

    display = [(i, c) for i, c in enumerate(core["display"]) if c is not None]
    display_ranks = {i: r + 1 for r, (i, _) in enumerate(display)}
    folders = reputation_folders(mine["reputation"])
    recon_remove = kind == "ab_recon_remove" and mover == me
    enc_keys = ({1 + b["id"] for b in mine["buildings"] if is_housing_building(b) or recon_remove},
                {59 + b["id"] for b in theirs["buildings"] if is_housing_building(b)})
    active_discards = set(prefix) | (set(mover_discards) if state_dict["current_player"] == me else set())
    place_cache = {}
    ctx = dict(me=me, core=core, prefix=prefix, active_discards=active_discards, top=top, display_ranks=display_ranks,
               enc_keys=enc_keys, rel_projects=rel_projects, my_finals=my_finals, place_cache=place_cache)

    hand = at("my_hand")
    assert set(ids(hand)) == own[me]["hand"] and len(hand) == len(own[me]["hand"])
    for t in hand:
        assert t.anchor == lay.anchors["hand"][0] + t.card()
        check_card(ck, t, "my_hand", -1, f"hand:{t.card()}", f"hand_discard:{t.card()}", **ctx)

    opp_hand = at("opp_hand")
    shown = tracker.shown(opp)
    seen = [t for t in opp_hand if t.card() is not None]
    assert set(ids(seen)) == shown == {idx[c] for c in theirs["public_hand"]}
    assert len(opp_hand) == len(own[opp]["hand"]), "one token per card in the opponent's hand"
    for t in opp_hand:
        assert t.anchor == 0
        if t.card() is None:
            assert t.entity == 0 and t["opp_hand"] == 1.0 and t["unknown"] == 1.0
            assert np.count_nonzero(t.f) == 2, "an unseen card carries nothing but its location"
            ck.mark("card", "unknown", True)
            ck.mark("card", "opp_hand", True)
        else:
            check_card(ck, t, "opp_hand", -1, None, None, **ctx)

    maybe = at("opp_maybe_tucked")
    assert set(ids(maybe)) == tracker.maybe[opp] and len(maybe) == len(tracker.maybe[opp])
    for t in maybe:
        assert t.anchor == 0
        check_card(ck, t, "opp_maybe_tucked", -1, None, None, **ctx)

    tucked_known = at("opp_tucked")
    assert set(ids(tucked_known)) == tracker.known_tucked[opp] and len(tucked_known) == len(tracker.known_tucked[opp])
    for t in tucked_known:
        assert t.anchor == 0
        check_card(ck, t, "opp_tucked", -1, None, None, **ctx)

    shown_tokens = at("display")
    assert [(round(t["display_pos"] * 6) - 1, t.card()) for t in shown_tokens] == [(i, idx[c]) for i, c in display]
    for t in shown_tokens:
        i = round(t["display_pos"] * 6) - 1
        assert t.anchor == lay.anchors["display"][0] + i
        ck.eq(t, "in_range", i < folders)
        check_card(ck, t, "display", i, f"display:{i}", None, **ctx)

    for loc, p in (("my_zoo", me), ("opp_zoo", opp)):
        zoo = at(loc)
        assert ids(zoo) == [idx[c] for c in pls[p]["zoo_cards"]]
        for t in zoo:
            assert t.anchor == (lay.anchors["zoo"][0] + t.card() if p == me else 0)
            check_card(ck, t, loc, -1, f"zoo:{t.card()}" if p == me else None, None, **ctx)

    public = at("public_list")
    if kind in ("ab_hunter", "ab_scuba"):
        assert ids(public) == [idx[c] for c in data["cards"]]
    elif kind == "ab_project":
        assert sorted(ids(public)) == sorted(idx[c] for c in core["base_project_deck"])
    elif kind == "ab_search_pet":
        dvis = core.get("discard_vis")
        pets = sorted({
            idx[c] for i, c in enumerate(core["discard"])
            if c is not None
            and (dvis is None or i >= len(dvis) or dvis[i] == 3)
            and table[idx[c]]["type"] == "animal"
            and table[idx[c]]["tags"]["pet"] > 0
        })
        assert ids(public) == pets
    else:
        assert not public
    for j, t in enumerate(public):
        assert t.anchor == lay.anchors["public_list"][0] + j
        check_card(ck, t, "public_list", -1, f"list:{j}", None, **ctx)

    private = at("private_list")
    if kind in ("ab_pick", "ab_resist") and mover == me:
        k = sum(f["kind"] in ("ab_pick", "ab_resist") and f["player"] == me for f in stack[:-1])
        assert ids(private) == own[me]["private"][k]
    else:
        assert not private
    for j, t in enumerate(private):
        assert t.anchor == lay.anchors["private_list"][0] + j
        check_card(ck, t, "private_list", -1, f"private:{j}", None, **ctx)

    final = at("my_final")
    assert ids(final) == own[me]["final"]
    for i, t in enumerate(final):
        assert t.anchor == lay.anchors["final"][0] + i
        assert t.rel_key == (140 + i if i < 6 else 0)
        check_card(ck, t, "my_final", -1, None, None, **ctx)

    stored = at("my_stored")
    assert ids(stored) == own[me]["stored"]
    for slot, t in enumerate(stored):
        assert t.anchor == lay.anchors["stored"][0] + slot
        check_card(ck, t, "my_stored", -1, f"stored:{slot}", None, **ctx)

    in_play = at("in_play")
    assert ids(in_play) == [idx[c] for c in core["base_projects"] + core["projects"]]
    for slot, t in enumerate(in_play):
        assert t.type == "project" and t.anchor == lay.anchors["project"][0] + slot
        check_card(ck, t, "in_play", -1, f"project:{slot}", None, **ctx)
    assert len(cardish) == sum(len(at(loc)) for loc in LOCATIONS)
    assert all(table[idx[c]]["type"] != "project" for p in (me, opp) for c in pls[p]["zoo_cards"])
    assert all(table[c]["type"] == "endgame" for c in own[me]["final"])
    assert all(table[idx[c]]["type"] == "project" for c in core["base_projects"] + core["projects"])
    hidden = (own[opp]["hand"] - shown) | set(own[opp]["final"]) | set(own[opp]["tucked"]) | set(own[opp]["stored"])
    hidden |= {c for frame in own[opp]["private"] for c in frame}
    named = {t.card() for t in cardish} - {None}
    assert not (named & hidden) - tracker.maybe[opp] - tracker.known_tucked[opp], "a token names a card hidden from the perspective"

    # ---- the map: what it prints, my buildings, the opponent's ----
    m = zoo_map(core["map"])
    covered = {tuple(c): b for b in mine["buildings"] for c in b["cells"]}
    opp_covered = {tuple(c): b for b in theirs["buildings"] for c in b["cells"]}
    near, opp_near = neighbors(covered), neighbors(opp_covered)
    kiosk_cells = {qr for qr, b in covered.items() if b["kind"] == "kiosk"}
    special, rule = m["rule_cells"], m["rule"]
    near_special = {n for r in special for n in m["cells"][r]["nbr"]}
    build2 = (core["borrowed"][1] if (me == core["current"] and core["borrowed"] and core["borrowed"][0] == "build")
              else ("build" in mine["upgraded"]))
    my_build_var = (mine.get("marine_worlds") or {}).get("action_variant", [0] * 5)[ACTIONS.index("build")]
    allow_one_terrain = my_build_var == 4 and not bool(mw_g and mw_g.get("build4_terrain_used", False))
    for i, tok in enumerate(by_type["cell"]):
        qr = m["order"][i]
        cell = m["cells"][qr]
        assert tok.board_group == 1 and tok.pos == qr and tok.entity == 0 and tok.anchor == lay.anchors["cell"][0] + i
        assert tok.rel_key == 0 and tok.rel_links == ()
        ck.eq(tok, "terrain", onehot(3, ["plain", "water", "rock"].index(cell["terrain"])))
        ck.eq(tok, "build2_only", cell["build2"])
        ck.eq(tok, "border", cell["border"])
        assert cell["bonus"] in e["placement_bonus"]
        ck.eq(tok, "bonus", effect_vector(PLACEMENT_BONUS_EFFECT.get(cell["bonus"])))
        ck.eq(tok, "landmark", qr in special)
        ck.eq(tok, "fill_appeal", rule == "observationtower" and qr in near_special)  # +2 appeal, / 2
        ck.eq(tok, "extra_capacity", rule == "outdoorarea" and qr in near_special)  # +2 spaces, / 2
        ck.eq(tok, "break_money", (sum(r in special for r in cell["nbr"]) / 3) if rule == "parkrestaurant" else 0)
        ck.eq(tok, "unlocks_trade", rule == "harbor" and qr in special)
        ck.eq(tok, "unlocks_condition", rule == "researchinstitute" and qr in special)
        ck.eq(tok, "cover_draw_sponsor", rule == "hollywood" and qr in special)
        ck.eq(tok, "group", rule in ("icecream", "hollywood") and qr in special)
        ck.eq(tok, "group_kiosk_income", rule == "icecream" and qr in special)
        ck.eq(tok, "group_sponsor_discount", rule == "hollywood" and qr in special)
        ob = opp_covered.get(qr)
        ck.eq(tok, "opp_kind", onehot(len(e["building_kinds"]), e["building_kinds"].index(ob["kind"])) if ob else [0] * len(e["building_kinds"]))
        ck.eq(tok, "opp_adjacent", qr in opp_near)
        ck.eq(tok, "covered", qr in covered)
        ck.eq(tok, "adjacent", qr in near)
        free_terrain = cell["terrain"] == "plain" or "219" in mine["zoo_cards"] or allow_one_terrain
        ck.eq(tok, "buildable", qr not in covered and free_terrain and (not cell["build2"] or build2))
        b = covered.get(qr)
        low = min(building_cells(b)) if b else qr
        ck.eq(tok, "kind", onehot(len(e["building_kinds"]), e["building_kinds"].index(b["kind"])) if b else [0] * len(e["building_kinds"]))
        ck.eq(tok, "anchor", b is not None and low == qr)
        ck.eq(tok, "anchor_dq", (low[0] - qr[0]) / 4)
        ck.eq(tok, "anchor_dr", (low[1] - qr[1]) / 4)
        ck.eq(tok, "rock_neighbors", sum(n not in covered and m["cells"][n]["terrain"] == "rock" for n in cell["nbr"]) / 6)
        ck.eq(tok, "water_neighbors", sum(n not in covered and m["cells"][n]["terrain"] == "water" for n in cell["nbr"]) / 6)
        ck.eq(tok, "kiosk_income", kiosk_income_of(mine["buildings"], b["id"]) / 6 if b and b["kind"] == "kiosk" else 0)
        ck.eq(tok, "kiosks_adjacent", sum(n in kiosk_cells for n in cell["nbr"]) / 3)
        buildable_here = qr not in covered and free_terrain and (not cell["build2"] or build2)
        kiosk_ok = (buildable_here and (cell["border"] if not mine["buildings"] else (qr in near))
                    and all(_hex_dist(qr, kc) >= 3 for kc in kiosk_cells))
        ck.eq(tok, "kiosk_legal", kiosk_ok)
        pot_kiosk = sum(
            1 for n in cell["nbr"]
            if n in covered and (
                covered[n]["kind"] in ("pavilion", "unique", "petting_zoo", "reptile_house", "aviary",
                                       "small_aquarium", "large_aquarium")
                or (covered[n]["kind"] == "enclosure" and covered[n]["occupied"])
            )
        )
        ck.eq(tok, "potential_kiosk_income", pot_kiosk / 6)
        ck.eq(tok, "occupied_neighbors", sum(n in covered for n in cell["nbr"]) / 6)
        rock_nbrs = sum(n not in covered and m["cells"][n]["terrain"] == "rock" for n in cell["nbr"])
        water_s279_nbrs = sum(
            m["cells"][n]["terrain"] == "water"
            and (n not in covered or (covered[n]["kind"] == "unique" and covered[n].get("name") == "279"))
            for n in cell["nbr"]
        )
        ck.eq(tok, "uncovered_rock_adj", rock_nbrs > 0)
        ck.eq(tok, "uncovered_water_adj", water_s279_nbrs > 0)
        if qr not in covered:
            eng_cash = (("241" in mine["zoo_cards"]) and water_s279_nbrs > 0) + (
                ("242" in mine["zoo_cards"]) and rock_nbrs > 0)
            ck.eq(tok, "engineer_cash_bonus", eng_cash / 6)
        else:
            ck.eq(tok, "engineer_cash_bonus", 0.0)
        # The Geographical Zoo's continent areas, the Drawing Board's 4 areas (map pack rulebooks).
        areas = [k for k, area in enumerate(m["areas"]) if list(qr) in area]
        geo, board = rule == "geographical" and areas, rule == "drawingboard" and areas
        continent = e["continents"][areas[0]] if geo else None
        ck.eq(tok, "continent_area", onehot(5, areas[0]) if geo else [0] * 5)
        ck.eq(tok, "marker_left", continent in mine["map_pack"]["continent_markers"] if geo else 0)
        ck.eq(tok, "quarter", onehot(4, areas[0]) if board else [0] * 4)
        ck.eq(tok, "quarter_covered", areas[0] in mine["map_pack"]["quarters"] if board else 0)

    # ---- enclosures of both zoos ----
    enclosures = by_type["enclosure"]
    want = [(p, b) for p in (me, opp) for b in pls[p]["buildings"]
            if is_housing_building(b) or (p == me and recon_remove)]
    assert len(enclosures) == len(want)
    hand_matches_by_p = {
        p: matched_enclosures_for_hand(core, p, own[me]["hand"] if p == me else tracker.shown(opp))
        for p in (me, opp)
    }
    for tok, (p, b) in zip(enclosures, want):
        pl, cells = pls[p], building_cells(b)
        standard = b["kind"] == "enclosure"
        housing_b = is_housing_building(b)
        capacity = effective_capacity_ref(pl, b, core["map"]) if housing_b else 0
        assert tok.entity == 0
        assert tok.rel_key == (1 if p == me else 59) + b["id"]
        if p == me:
            has_free = (not b["occupied"]) if standard else (housing_b and capacity > b["used"])
            if has_free:
                exp_enc_links = tuple(
                    rk for fc, rk in my_finals if (table[fc]["id"] == 1 and capacity >= 4) or table[fc]["id"] == 2
                )[:4]
            else:
                exp_enc_links = ()
            assert tok.rel_links == exp_enc_links
            assert tok.anchor == lay.anchors["enclosure"][0] + b["id"]
            assert (tok.board_group == 1 and tok.pos == min(cells)) if cells else (tok.board_group == 0 and tok.pos is None)
        else:
            assert tok.rel_links == ()
            assert tok.anchor == 0
            assert (tok.board_group == 2 and tok.pos == min(cells)) if cells else (tok.board_group == 0 and tok.pos is None)
        ck.eq(tok, "mine", p == me)
        ck.eq(tok, "opponent", p == opp)
        ck.eq(tok, "kind", onehot(len(e["building_kinds"]), e["building_kinds"].index(b["kind"])))
        ck.eq(tok, "size", b["size"] / 5)
        ck.eq(tok, "capacity", capacity / 5)
        ck.eq(tok, "occupied", standard and b["occupied"])
        ck.eq(tok, "used", b["used"] / 5 if (housing_b and not standard) else 0)
        ck.eq(tok, "free", ((0 if b["occupied"] else capacity) / 5) if standard
              else (max(0, capacity - b["used"]) / 5 if housing_b else 0))
        pl_cov = {c for ob in pl["buildings"] for c in building_cells(ob)}
        ck.eq(tok, "rock", adjacent_terrain(cells, "rock", core["map"], pl_cov) / 6)
        ck.eq(tok, "water", adjacent_terrain(cells, "water", core["map"], pl_cov) / 6)
        near_b = neighbors(cells)
        ck.eq(tok, "kiosks_adjacent", sum(o["kind"] == "kiosk" and bool(near_b & set(building_cells(o)))
                                          for o in pl["buildings"]) / 3)
        ck.eq(tok, "animals", sum(h[0] == b["id"] for h in pl["housing"].values()) / 4)
        ck.eq(tok, "target", kind == "move_animals" and mover == p and data["building"] == b["id"])
        ck.eq(tok, "matches_hand_animal", b["id"] in hand_matches_by_p[p])

    # ---- the map's left-edge tokens ----
    rewards = by_type["reward"]
    assert len(rewards) == 7
    for i, tok in enumerate(rewards):
        effect, repeats = m["tokens"][i]
        assert tok.entity == 0 and tok.anchor == 0 and tok.pos is None and tok.rel_key == 0 and tok.rel_links == ()
        ck.eq(tok, "index", onehot(7, i))
        ck.eq(tok, "effect", effect_vector(effect))
        ck.eq(tok, "repeats", repeats)
        ck.eq(tok, "taken_me", not mine["tokens"][i])
        ck.eq(tok, "taken_opp", not theirs["tokens"][i])
        ck.eq(tok, "chosen", f"map_token:{i}" in prefix)
        ta = m.get("token_abilities", {}).get(str(i))
        kw = ta[0] if ta else None
        ck.eq(tok, "has_ability", kw is not None)
        ck.eq(tok, "snapping", kw == "SNAPPING_1")
        ck.eq(tok, "determination", kw == "DETERMINATION")
        ck.eq(tok, "pouch", (ta[1] / 3 if ta[1] > 0 else 1.0) if kw == "POUCH" else 0.0)
        ck.eq(tok, "triggers_hand_boost", i == 0 and m["rule"] == "tournament")

    # ---- header: anchors are unique, and every legal atom has its logit ----
    anchors = [t.anchor for t in toks if t.anchor]
    assert len(anchors) == len(set(anchors)), "an anchor id appears on two tokens"
    if state_dict["current_player"] == me:
        bind, index = binding(), atom_index()
        sources = set()
        for name in legal:
            source = bind.get(index[name])
            if source is not None:
                assert source[0] in anchors, f"legal atom {name} has no anchor token"
            sources.add(source if source is not None else name)
        assert len(sources) == len(legal), "two legal atoms share a logit"
        check_playable(ck, toks, legal, kind, data, prefix, mine, folders, side2, core["map"], core, me)


def is_upgraded_v2(core: dict, p: int, action: str) -> bool:
    if p == core["current"] and core["borrowed"] and core["borrowed"][0] == action:
        return bool(core["borrowed"][1])
    return action in core["players"][p]["upgraded"]


def zoo_icons_v2(pl: dict, mw: bool) -> collections.Counter:
    ic = zoo_icons(pl)
    if mw and "250" in pl["zoo_cards"]:
        ic["sea_animal"] += 1
        ic["water"] += 1
    ic["water"] += sum(b["kind"] in ("small_aquarium", "large_aquarium") for b in pl["buildings"])
    for u in pl["universities"]:
        if u.startswith("search_"):
            ic["science"] += 1
            ic[u[len("search_"):]] += 1
    return ic


def terrain_ok_ref(pl: dict, b: dict, c: dict, map_key: str) -> bool:
    if "219" in pl["zoo_cards"]:
        return True
    cells = building_cells(b)
    pl_cov = {cell for ob in pl["buildings"] for cell in building_cells(ob)}
    rock = adjacent_terrain(cells, "rock", map_key, pl_cov)
    water = adjacent_terrain(cells, "water", map_key, pl_cov)
    if b["kind"] == "unique" and b.get("name") == "279":
        water = max(water, 2)
    return rock >= c["enc_rock"] and water >= c["enc_water"]


def unmet_requirements_v2(core: dict, p: int, c: dict) -> int:
    pl = core["players"][p]
    ic = zoo_icons_v2(pl, bool(core.get("marine_worlds")))
    unmet = 0
    for req, n in c["req"].items():
        if not n:
            continue
        if req == "kReqAnimalsII":
            unmet += not is_upgraded_v2(core, p, "animals")
        elif req == "kReqSponsorsII":
            unmet += not is_upgraded_v2(core, p, "sponsors")
        elif req == "kReqPartnerZoo":
            if c["continents"]:
                unmet += not any(z in c["continents"] for z in pl["partner_zoos"])
            else:
                unmet += max(0, n - len(pl["partner_zoos"]))
        elif req == "kReqReputation":
            unmet += pl["reputation"] < c["min_reputation"]
        elif req == "kReqAppeal":
            unmet += pl["appeal"] > c["max_appeal"]
        elif req == "kReqUniversity":
            unmet += max(0, n - len(pl["universities"]))
        elif req == "kReqKiosk":
            unmet += max(0, n - sum(b["kind"] == "kiosk" for b in pl["buildings"]))
        else:
            unmet += max(0, n - ic[req])
    return unmet


def candidate_housing_buildings(pl: dict, c: dict, map_key: str) -> list[int]:
    table, idx = cards(), card_index()
    out = []

    def add(bid: int):
        if 0 <= bid < 58 and bid not in out:
            out.append(bid)

    if c["enc_standard"] >= 0:
        for b in pl["buildings"]:
            if (b["kind"] == "enclosure" and not b["occupied"]
                    and effective_capacity_ref(pl, b, map_key) >= c["enc_standard"]
                    and terrain_ok_ref(pl, b, c, map_key)):
                add(b["id"])
        flock = c["abilities"].get("FLOCK_ANIMAL", -1)
        if isinstance(flock, int) and flock >= 0:
            for b in pl["buildings"]:
                if b["kind"] != "enclosure" or not b["occupied"] or not terrain_ok_ref(pl, b, c, map_key):
                    continue
                if any(h[0] == b["id"] and table[idx[oc]]["tags"]["herbivore"] > 0
                       and table[idx[oc]]["enc_standard"] >= flock for oc, h in pl["housing"].items()):
                    add(b["id"])
    sp_map = {"kReptileHouse": "reptile_house", "kAviary": "aviary", "kPettingZoo": "petting_zoo"}
    for sp_kind, need in c["special"].items():
        if sp_kind == "kAquarium":
            aqs = [b for b in pl["buildings"]
                   if (b["kind"] in ("small_aquarium", "large_aquarium")
                       or (b["kind"] == "unique" and b.get("name") == "279"))
                   and terrain_ok_ref(pl, b, c, map_key) and b["size"] - b["used"] > 0]
            for b in aqs:
                if b["size"] - b["used"] >= need:
                    add(b["id"])
            if need >= 2 and len(aqs) >= 2:
                for x in range(len(aqs)):
                    for y in range(x + 1, len(aqs)):
                        if (aqs[x]["size"] - aqs[x]["used"]) + (aqs[y]["size"] - aqs[y]["used"]) >= need:
                            add(aqs[x]["id"])
                            add(aqs[y]["id"])
            if need >= 3 and len(aqs) >= 3:
                if sum(aqs[k]["size"] - aqs[k]["used"] for k in range(3)) >= need:
                    for k in range(3):
                        add(aqs[k]["id"])
        elif sp_kind in sp_map:
            for b in pl["buildings"]:
                if b["kind"] == sp_map[sp_kind] and b["size"] - b["used"] >= need and terrain_ok_ref(pl, b, c, map_key):
                    add(b["id"])
    return out


def matched_enclosures_for_hand(core: dict, p: int, hand_indices) -> set[int]:
    from arknova_reference import is_large, is_small
    table = cards()
    pl, mw_g = core["players"][p], core.get("marine_worlds")
    waza_tok = pl["card_tokens"].get("227") if "227" in pl["zoo_cards"] else 0
    waza = {"small": 1, "large": 2}.get(waza_tok, waza_tok or 0)
    matched = set()
    for ci in sorted(hand_indices):
        c = table[ci]
        if c["type"] != "animal":
            continue
        if (waza == 1 and is_large(c)) or (waza == 2 and is_small(c)):
            continue
        allowance = (1 if ("263" in pl["zoo_cards"] and is_large(c)) else 0) + map_rule_state(pl, core["map"])["ignore_conditions"]
        if mw_g:
            if (pl.get("marine_worlds") or {}).get("camouflage_left", 0) > 0:
                allowance += 1
            if (p == core["current"] and mw_g.get("ignore3_active", False)) or bool(
                    (pl.get("marine_worlds") or {}).get("gray_tiles", 0) & 2):
                allowance += 3
        if unmet_requirements_v2(core, p, c) > allowance:
            continue
        matched.update(candidate_housing_buildings(pl, c, core["map"]))
    return matched


def strength_short_v2(core: dict, holder_idx: int, c: dict, top: dict) -> float:
    from arknova_reference import action_strength
    pl = core["players"][holder_idx]
    mw_g = core.get("marine_worlds")
    if c["type"] == "animal":
        action, needed = "animals", (1 if "animals" in pl["upgraded"] else 2)
    elif c["type"] == "sponsor":
        disc = map_rule_state(pl, core["map"])["sponsor_discount"] + (mw_g.get("sponsors3_discount", 0) if mw_g else 0)
        lvl = max(0, c["level"] - disc)
        action, needed = "sponsors", max(1, lvl - ("sponsors" in pl["upgraded"]))
    elif c["type"] == "project":
        action, needed = "association", (4 if "203" in pl["zoo_cards"] else 5)
    else:
        return 0.0
    owner = holder_idx
    if (top["kind"] == "extra_action" and top["player"] == holder_idx
            and top["data"].get("owner") is not None and action in top["data"]["actions"]):
        owner = top["data"]["owner"]
    elif core["borrowed"] and core["borrowed"][0] == action and holder_idx == core["current"]:
        owner = 1 - holder_idx
    return min(max(needed - action_strength(core["players"][owner], action, core["map"]), 0), 5) / 5


def project_count_v2(pl: dict, icon: str, mw: bool) -> int:
    from arknova_reference import is_large, is_small
    table, idx, e = cards(), card_index(), enums()
    ic = zoo_icons_v2(pl, mw)
    if icon == "kPIconAllAnimals":
        return sum(ic[i] > 0 for i in e["icons"][:7]) + (1 if (mw and ic["sea_animal"] > 0) else 0)
    if icon == "kPIconAllContinents":
        return sum(ic[i] > 0 for i in e["continents"])
    if icon in ("kPIconAnimalSize2", "kPIconAnimalSize4"):
        zoo = [table[idx[cid]] for cid in pl["zoo_cards"]]
        return sum(is_small(c) if icon.endswith("2") else is_large(c) for c in zoo)
    return ic[icon[len("kPIcon_"):]]


def project_appeal_lost_ref(core: dict, p: int, c: dict, held) -> list[float]:
    if c["proj_category"] != "kProjRelease":
        return [0.0, 0.0, 0.0]
    pl = core["players"][p]
    already_mine = held is not None and any(held.get(str(k)) == p for k in (1, 2, 3))
    if not any(pl["tokens"]) or (already_mine and "224" not in pl["zoo_cards"]):
        return [0.0, 0.0, 0.0]
    table, idx = cards(), card_index()
    icon_name = c["proj_icon"][len("kPIcon_"):]
    out = [0.0, 0.0, 0.0]
    for k, slot in enumerate(c["slots"]):
        if held is not None and held.get(str(k + 1), "free") != "free":
            continue
        lo = max(slot["size_min"], 0)
        hi = slot["size_max"] if slot["size_max"] >= 0 else 99
        rel = [table[idx[cid]] for cid in pl["zoo_cards"]
               if table[idx[cid]]["type"] == "animal" and cid not in pl["map_pack"]["rescued"]
               and table[idx[cid]]["tags"][icon_name] > 0 and lo <= table[idx[cid]]["size"] <= hi]
        if rel:
            out[k] = min(min(pl["appeal"], a["appeal"]) for a in rel) / 10
    return out


def _hex_dist(a, b):
    dq, dr = a[0] - b[0], a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


_SHAPES_REF = {
    ("enclosure", 1): ((0, 0),),
    ("enclosure", 2): ((0, 0), (1, 0)),
    ("enclosure", 3): ((0, 0), (1, 0), (0, 1)),
    ("enclosure", 4): ((0, 0), (1, -1), (1, 0), (2, -1)),
    ("enclosure", 5): ((0, 0), (1, -1), (1, 0), (2, -1), (2, 0)),
    ("petting_zoo", 3): ((0, 0), (1, -1), (2, -1)),
    ("reptile_house", 5): ((0, 0), (-1, 0), (-1, 1), (1, -1), (1, 0)),
    ("aviary", 5): ((0, 0), (-1, 0), (1, -1), (-1, 1), (0, 1)),
    ("small_aquarium", 2): ((0, 0), (0, 1)),
    ("large_aquarium", 5): ((0, 0), (1, -2), (1, -1), (1, 0), (1, 1)),
}


def _shape_positions_ref(kind: str, size: int, map_key: str):
    zm = zoo_map(map_key)
    cells_d = zm["cells"]
    base = list(_SHAPES_REF[(kind, size)])
    orients, seen_o = [], set()
    cur = list(base)
    for _ in range(6):
        s = sorted(cur)
        q0, r0 = s[0]
        norm = tuple((q - q0, r - r0) for q, r in s)
        if norm not in seen_o:
            seen_o.add(norm)
            orients.append(norm)
        cur = [(-r, q + r) for q, r in cur]
    pos, seen_fs = [], set()
    for o in orients:
        for aq, ar in zm["order"]:
            fs = tuple((aq + dq, ar + dr) for dq, dr in o)
            if not all(qr in cells_d for qr in fs):
                continue
            fset = frozenset(fs)
            if fset in seen_fs:
                continue
            seen_fs.add(fset)
            near = neighbors(fset)
            pos.append(dict(
                cells=fset,
                plain=all(cells_d[qr]["terrain"] == "plain" for qr in fset),
                non_plain=sum(cells_d[qr]["terrain"] != "plain" for qr in fset),
                has_build2=any(cells_d[qr]["build2"] for qr in fset),
                on_border=sum(cells_d[qr]["border"] for qr in fset),
                rock=sum(cells_d[qr]["terrain"] == "rock" for qr in near),
                water=sum(cells_d[qr]["terrain"] == "water" for qr in near),
            ))
    return pos


def _has_legal_placement_ref(pl: dict, map_key: str, kind: str, size: int, need_rock: int, need_water: int,
                             build2: bool, allow_one_terrain: bool, place_cache: dict) -> bool:
    key = (pl["buildings"][0]["id"] if pl["buildings"] else -1, len(pl["buildings"]), id(pl),
           kind, size, need_rock, need_water, build2, allow_one_terrain)
    if key in place_cache:
        return place_cache[key]
    any_terrain = "219" in pl["zoo_cards"]
    nr = 0 if any_terrain else need_rock
    nw = 0 if any_terrain else need_water
    if kind in ("small_aquarium", "large_aquarium") and not any_terrain:
        nw = max(nw, 1)
    if kind in ("petting_zoo", "reptile_house", "aviary", "small_aquarium", "large_aquarium") and any(
            b["kind"] == kind for b in pl["buildings"]):
        place_cache[key] = False
        return False
    owned = {tuple(c) for b in pl["buildings"] for c in b["cells"]}
    zm = zoo_map(map_key)
    cov_terrain = {qr for qr in owned if zm["cells"][qr]["terrain"] != "plain"}
    occ_adj = neighbors(owned)
    first = len(pl["buildings"]) == 0
    ok = False
    for p in _shape_positions_ref(kind, size, map_key):
        if not p["plain"] and not any_terrain and not (allow_one_terrain and p["non_plain"] == 1):
            continue
        if p["has_build2"] and not build2:
            continue
        if nr > p["rock"] or nw > p["water"]:
            continue
        if p["cells"] & owned:
            continue
        if cov_terrain:
            if nr > 0 and adjacent_terrain(p["cells"], "rock", map_key, owned) < nr:
                continue
            if nw > 0 and adjacent_terrain(p["cells"], "water", map_key, owned) < nw:
                continue
        if first:
            if not p["on_border"]:
                continue
        elif not (p["cells"] & occ_adj):
            continue
        ok = True
        break
    place_cache[key] = ok
    return ok


def animal_placeable_mode_ref(core: dict, p_idx: int, c: dict, build2: bool, allow_one_terrain: bool,
                              place_cache: dict) -> bool:
    pl = core["players"][p_idx]
    mw = bool(core.get("marine_worlds"))
    map_key = core["map"]
    if c["enc_standard"] > 0:
        nw = 2 if (mw and c["id"] == 250) else c["enc_water"]
        if _has_legal_placement_ref(pl, map_key, "enclosure", c["enc_standard"], c["enc_rock"], nw,
                                    build2, allow_one_terrain, place_cache):
            return True
    for sp_kind, sz in c["special"].items():
        if sp_kind == "kPettingZoo":
            if _has_legal_placement_ref(pl, map_key, "petting_zoo", 3, 0, 0, build2, allow_one_terrain, place_cache):
                return True
        elif sp_kind == "kReptileHouse":
            if build2 and _has_legal_placement_ref(pl, map_key, "reptile_house", 5, 0, 0, True, allow_one_terrain, place_cache):
                return True
        elif sp_kind == "kAviary":
            if build2 and _has_legal_placement_ref(pl, map_key, "aviary", 5, 0, 0, True, allow_one_terrain, place_cache):
                return True
        elif sp_kind == "kAquarium":
            if mw and sz <= 2 and _has_legal_placement_ref(pl, map_key, "small_aquarium", 2, 0, 1,
                                                           build2, allow_one_terrain, place_cache):
                return True
            if mw and _has_legal_placement_ref(pl, map_key, "large_aquarium", 5, 0, 1,
                                               build2, allow_one_terrain, place_cache):
                return True
    return False


def project_open_for_me_ref(core: dict, me: int, c: dict, held) -> bool:
    if held is None:
        return True
    levels = [held.get(str(k), "free") for k in (1, 2, 3)]
    if "free" not in levels:
        return False
    already_mine = any(v == me for v in levels)
    if already_mine and not (c["proj_category"] == "kProjRelease" and "224" in core["players"][me]["zoo_cards"]):
        return False
    return True


def card_advances_project_ref(core: dict, me: int, c: dict, pc: dict, in_my_zoo: bool) -> bool:
    if c["type"] not in ("animal", "sponsor"):
        return False
    mw = bool(core.get("marine_worlds"))
    picon = pc["proj_icon"]
    held = core["project_tokens"].get(pc["id_str"])
    if pc["proj_category"] == "kProjRelease":
        if c["type"] != "animal" or not picon.startswith("kPIcon_"):
            return False
        if not c["tags"][picon[len("kPIcon_"):]]:
            return False
        for k, slot in enumerate(pc["slots"]):
            if held is not None and held.get(str(k + 1), "free") != "free":
                continue
            lo = max(slot["size_min"], 0)
            hi = slot["size_max"] if slot["size_max"] >= 0 else 99
            if lo <= c["size"] <= hi:
                return True
        return False
    if in_my_zoo:
        return False
    if pc["proj_category"] == "kProjBreed":
        return c["type"] == "animal" and picon.startswith("kPIcon_") and c["tags"][picon[len("kPIcon_"):]] > 0
    eff = effective_icons_of(c, mw)
    if picon.startswith("kPIcon_"):
        return eff[picon[len("kPIcon_"):]] > 0
    have = zoo_icons_v2(core["players"][me], mw)
    e = enums()
    if picon == "kPIconAllAnimals":
        cats = list(e["icons"][:7]) + (["sea_animal"] if mw else [])
        return any(eff[k] > 0 and have[k] == 0 for k in cats)
    if picon == "kPIconAllContinents":
        return any(eff[k] > 0 and have[k] == 0 for k in e["continents"])
    if picon == "kPIconAnimalSize2":
        return c["type"] == "animal" and c["size"] <= 2
    if picon == "kPIconAnimalSize4":
        return c["type"] == "animal" and c["size"] >= 4
    return False


def card_advances_final_ref(core: dict, me: int, c: dict, fc_id: int, in_my_zoo: bool) -> bool:
    if fc_id == 7 and c["reputation"] > 0:
        return True
    if fc_id == 12 and c["building"]:
        return True
    pl = core["players"][me]
    if not in_my_zoo:
        if len(pl["zoo_cards"]) >= 64:
            return False
        m0 = final_card_ladder_v2(core, me, fc_id)[0]
        saved = pl["zoo_cards"]
        pl["zoo_cards"] = saved + [c["id_str"]]
        m1 = final_card_ladder_v2(core, me, fc_id)[0]
        pl["zoo_cards"] = saved
        return m1 > m0
    if c["id_str"] not in pl["zoo_cards"]:
        return False
    m1 = final_card_ladder_v2(core, me, fc_id)[0]
    saved = pl["zoo_cards"]
    pos = saved.index(c["id_str"])
    pl["zoo_cards"] = saved[:pos] + saved[pos + 1:]
    m0 = final_card_ladder_v2(core, me, fc_id)[0]
    pl["zoo_cards"] = saved
    return m1 > m0


def check_card(ck, t, loc, display_i, take, discard, *, me, core, prefix, active_discards=None, top, display_ranks, enc_keys,
               rel_projects=(), my_finals=(), place_cache=None):
    """One card or project token against the card table and the state."""
    lay, e, table, idx = layout(), enums(), cards(), card_index()
    pls = core["players"]
    mine, theirs = pls[me], pls[1 - me]
    mw_g = core.get("marine_worlds")
    holder_idx = 1 - me if loc in ("opp_hand", "opp_maybe_tucked", "opp_tucked", "opp_zoo") else me
    holder = pls[holder_idx]
    c = table[t.card()]
    ck.context = f"{c['id_str']} {c['name']} at {loc}"
    for other in TYPE_LOCATIONS[t.type]:
        ck.eq(t, other, other == loc)
    ck.eq(t, "chosen", take in prefix)
    ck.eq(t, "chosen_discard", discard in (prefix if active_discards is None else active_discards))
    ck.eq(t, "display_pos", (display_i + 1) / 6 if display_i >= 0 else 0)
    if display_i < 0:
        ck.eq(t, "in_range", 0)
    if t.type == "card":
        ck.eq(t, "unknown", 0)
        in_zoo = loc in ("my_zoo", "opp_zoo")
        zoo_p = me if loc == "my_zoo" else 1 - me
        is_pend = in_zoo and (
            (top["kind"] == "sponsor_building" and top["data"]["card"] == c["id_str"])
            or (top["kind"] == "ab_symbiosis" and top["data"].get("self") == c["id_str"])
            or (top["kind"] == "ab_reef" and top["player"] == zoo_p and c["id_str"] in top["data"].get("cards", []))
        )
        ck.eq(t, "pending", is_pend)
        marker = core["display_marks"][display_i] if display_i >= 0 else None
        ck.eq(t, "marked_me", marker == me)
        ck.eq(t, "marked_opp", marker == 1 - me)
        owner = mine if loc == "my_zoo" else theirs if loc == "opp_zoo" else None
        ck.eq(t, "rescued", owner is not None and c["id_str"] in owner["map_pack"]["rescued"])
        ck.eq(t, "wave", bool(c.get("wave", False)))
        reef_names = ["kReefHelpful", "kReefMark", "kReefAppeal2", "kReefTrade", "kReefPosturing1",
                      "kReefMoney3", "kReefBoostSponsors", "kReefDraw1", "kReefInventive1",
                      "kReefClever", "kReefReputation1", "kReefDigging1", "kReefExtraShift",
                      "kReefConservation1", "kReefSharkAttack1"]
        ck.eq(t, "reef", [c.get("reef") == rn for rn in reef_names])
    folder = display_i + 1 if display_i >= 0 else 0
    if c["type"] == "project":
        ck.eq(t, "category", onehot(len(e["proj_categories"]), e["proj_categories"].index(c["proj_category"])))
        ck.eq(t, "icon", onehot(len(e["proj_icons"]), e["proj_icons"].index(c["proj_icon"])))
        slots = c["slots"]
        ck.eq(t, "level_required", [
            max((s["required"] - 1 if (mw_g and c["id"] == 131 and s["required"] > 1) else s["required"]), 0) / 8
            for s in slots
        ])
        ck.eq(t, "level_size_min", [max(s["size_min"], 0) / 5 for s in slots])
        ck.eq(t, "level_size_max", [max(s["size_max"], 0) / 5 for s in slots])
        ck.eq(t, "level_conservation", [s["rewards"].get("conservation", 0) / 5 for s in slots])
        ck.eq(t, "level_reputation", [s["rewards"].get("reputation", 0) / 5 for s in slots])
        bonus = c["play_bonus"]
        ck.eq(t, "play_bonus", [bonus.get("money", 0) / 10, bonus.get("appeal", 0) / 10,
                                bonus.get("conservation", 0) / 5, bonus.get("reputation", 0) / 5])
        ck.eq(t, "plan_bonus", [c["id"] == 134 + k for k in range(6)])
        held = core["project_tokens"].get(c["id_str"])
        assert (held is not None) == (loc == "in_play")
        levels = [None if held is None else held.get(str(k), "free") for k in (1, 2, 3)]
        ck.eq(t, "occupied_free", [v == "free" for v in levels])
        ck.eq(t, "occupied_me", [v == me and v != "free" and v != "blocked" for v in levels])
        ck.eq(t, "occupied_opp", [v == 1 - me and v != "free" and v != "blocked" for v in levels])
        ck.eq(t, "occupied_blocked", [v == "blocked" for v in levels])
        ck.eq(t, "count_me", project_count_v2(mine, c["proj_icon"], bool(mw_g)) / 8)
        ck.eq(t, "count_opp", project_count_v2(theirs, c["proj_icon"], bool(mw_g)) / 8)
        ck.eq(t, "affordable", mine["money"] >= folder)
        ck.eq(t, "strength_short", strength_short_v2(core, holder_idx, c, top))
        ck.eq(t, "appeal_lost", project_appeal_lost_ref(core, me, c, held))
        ck.eq(t, "opp_appeal_lost", project_appeal_lost_ref(core, 1 - me, c, held))
        cnt_me = project_count_v2(mine, c["proj_icon"], bool(mw_g))
        cnt_opp = project_count_v2(theirs, c["proj_icon"], bool(mw_g))
        reqs = [(s["required"] - 1 if (mw_g and c["id"] == 131 and s["required"] > 1) else s["required"]) for s in slots]
        ck.eq(t, "deficit_me", [max(0, r - cnt_me) / 5 if r >= 0 else 0.0 for r in reqs])
        ck.eq(t, "deficit_opp", [max(0, r - cnt_opp) / 5 if r >= 0 else 0.0 for r in reqs])
        opp_aff = display_i < 0 or theirs["money"] >= folder
        ck.eq(t, "opp_affordable", opp_aff)
        ck.eq(t, "opp_strength_short", strength_short_v2(core, 1 - me, c, top))
        from arknova_reference import action_strength
        ck.eq(t, "opp_assoc_strength", action_strength(theirs, "association", core["map"]) / 5)
        opp_active_w = theirs["workers"] - sum(theirs["workers_out"].values())
        ck.eq(t, "opp_active_workers", opp_active_w / 4)
        opp_proj_out = theirs["workers_out"].get("project", 0)
        opp_need_w = 1 if opp_proj_out == 0 else (2 if opp_proj_out < 3 else 99)
        opp_need_str = 4 if "203" in theirs["zoo_cards"] else 5
        opp_has_str = action_strength(theirs, "association", core["map"]) + theirs["xtokens"] >= opp_need_str
        ck.eq(t, "opp_project_ready", opp_active_w >= opp_need_w and opp_has_str and opp_aff and bool(t["can_opp"].any()))
        ck.eq(t, "worker_cost_two", mine["workers_out"].get("project", 0) > 0)
        top_open = next((k for k in range(3) if levels[k] is None or levels[k] == "free"), -1)
        ck.eq(t, "opp_can_snipe_top", 0 <= top_open < 3 and t["can_opp"][top_open] > 0.5)
        is_rel = c["proj_category"] == "kProjRelease"
        ck.eq(t, "is_release_project", is_rel)
        if is_rel:
            raw_losses = project_appeal_lost_ref(core, me, c, held)
            cands_k = [(round(raw_losses[k] * 10), k) for k in range(3) if t["can_me"][k] > 0.5]
            if cands_k:
                min_loss, best_k = min(cands_k, key=lambda x: (x[0], x[1]))
                ck.eq(t, "has_releasable_animal", 1.0)
                ck.eq(t, "release_min_appeal_loss", min(min_loss, 15) / 15)
                slot_b = slots[best_k]
                lo = max(slot_b["size_min"], 0)
                hi = slot_b["size_max"] if slot_b["size_max"] >= 0 else 99
                icon_name = c["proj_icon"][len("kPIcon_"):]
                rel_as = [table[idx[cid]] for cid in mine["zoo_cards"]
                          if table[idx[cid]]["type"] == "animal" and cid not in mine["map_pack"]["rescued"]
                          and table[idx[cid]]["tags"][icon_name] > 0 and lo <= table[idx[cid]]["size"] <= hi]
                best_a = min(rel_as, key=lambda a: min(mine["appeal"], a["appeal"])) if rel_as else None
                flips = False
                if best_a is not None and best_a["id_str"] in mine["housing"]:
                    hb = mine["housing"][best_a["id_str"]][0]
                    if 0 <= hb < len(mine["buildings"]) and mine["buildings"][hb]["kind"] == "enclosure":
                        leaver_flock = "FLOCK_ANIMAL" in best_a["abilities"]
                        kept = any(
                            oc != best_a["id_str"] and h[0] == hb
                            and (leaver_flock or "FLOCK_ANIMAL" not in table[idx[oc]]["abilities"])
                            for oc, h in mine["housing"].items()
                        )
                        flips = not kept
                ck.eq(t, "release_flips_enclosure", flips)
            else:
                ck.eq(t, "has_releasable_animal", 0.0)
                ck.eq(t, "release_min_appeal_loss", 0.0)
                ck.eq(t, "release_flips_enclosure", 0.0)
        else:
            ck.eq(t, "has_releasable_animal", 0.0)
            ck.eq(t, "release_min_appeal_loss", 0.0)
            ck.eq(t, "release_flips_enclosure", 0.0)
        p_managed = loc in ("in_play", "my_hand", "my_stored", "display")
        if not p_managed:
            ck.eq(t, "in_budget_plan", 0.0)
        else:
            ibp = float(t["in_budget_plan"])
            assert ibp in (0.0, 1.0), f"project.in_budget_plan={ibp} [{ck.context}]"
            if ibp == 1.0:
                assert t["can_me"].any(), f"allocated project lacks supportable level [{ck.context}]"
                if loc == "display":
                    assert "association" in mine["upgraded"] and t["affordable"] == 1.0
            ck.mark("project", "in_budget_plan", ibp != 0.0)
        if project_open_for_me_ref(core, me, c, held):
            has_rep_rew = any((held is None or held.get(str(k + 1), "free") == "free")
                              and s["rewards"].get("reputation", 0) > 0 for k, s in enumerate(slots))
            exp_proj_links = tuple(
                rk for fc, rk in my_finals if table[fc]["id"] == 5 or (table[fc]["id"] == 7 and has_rep_rew)
            )[:4]
        else:
            exp_proj_links = ()
        assert t.rel_links == exp_proj_links
        return
    animal, sponsor = c["type"] == "animal", c["type"] == "sponsor"
    s250_mw = bool(mw_g) and c["id"] == 250
    ck.eq(t, "type", [animal, sponsor, c["type"] == "endgame"])
    ck.eq(t, "cost", c["cost"] / 36)
    ck.eq(t, "size", c["size"] / 5)
    ck.eq(t, "appeal", c["appeal"] / 10)
    ck.eq(t, "conservation", c["conservation"] / 5)
    ck.eq(t, "reputation", c["reputation"] / 5)
    ck.eq(t, "level", c["level"] / 6)
    ck.eq(t, "human", bool(c.get("human", False)))
    ck.eq(t, "rock", c["enc_rock"] / 2)
    ck.eq(t, "water", (2 if s250_mw else c["enc_water"]) / 2)
    ck.eq(t, "no_standard", animal and c["enc_standard"] < 0)
    special = [0.0] * (2 * len(e["special"]))
    for k, name in enumerate(e["special"]):
        if name in c["special"]:
            special[2 * k], special[2 * k + 1] = 1.0, c["special"][name] / 5
    ck.eq(t, "special", special)
    eff_tags = effective_icons_of(c, bool(mw_g))
    ck.eq(t, "tags", [eff_tags[i] / 2 for i in e["icons"]])
    req = []
    for name in e["reqs"]:
        n = c["req"][name]
        req.append(0 if not n else c["min_reputation"] / 15 if name == "kReqReputation"
                   else c["max_appeal"] / 50 if name == "kReqAppeal" else n / 2)
    ck.eq(t, "req", req)
    ability = [0.0] * len(e["keywords"])
    for kw, value in c["abilities"].items():
        if isinstance(value, str):  # Iconic Animal of a continent: the card's own continent icon
            assert kw == "ICONIC_ANIMAL" and c["tags"][value] > 0
            value = -1
        ability[e["keywords"].index(kw)] = (value + 1) / 6 if value >= 0 else 1.0
    ck.eq(t, "ability", ability)
    b = c["building"]
    ck.eq(t, "building", [1, b["size"] / 5, b["rock"] / 2, (2 if s250_mw else b["water"]) / 2,
                          b["min_border"] / 2, b["needs_adjacency"]] if b else [0] * 6)
    scoring = [0.0] * 8
    if mw_g and c["type"] == "endgame" and c["id"] in MW_FINAL_THRESHOLDS:
        for i, threshold in enumerate(MW_FINAL_THRESHOLDS[c["id"]]):
            scoring[2 * i], scoring[2 * i + 1] = threshold / 24, (i + 1) / 4
    else:
        for i, (threshold, points) in c["scoring"].items():
            scoring[2 * i], scoring[2 * i + 1] = threshold / 24, points / 4
    ck.eq(t, "scoring", scoring)
    on_card = [pl["card_tokens"].get(c["id_str"]) for pl in pls]
    raw_n = next((v for v in on_card if v), 0)
    n = {"small": 1, "large": 2}.get(raw_n, raw_n)
    ck.eq(t, "tokens", 0 if c["id"] == 227 else n / 5)
    ck.eq(t, "waza_mode", [n == 1, n == 2] if c["id"] == 227 else [0, 0])
    held = loc in ("my_zoo", "opp_zoo", "my_final")
    ck.eq(t, "unmet", unmet_requirements_v2(core, holder_idx, c) / 3 if (not held and (animal or sponsor)) else 0)
    rank = display_ranks.get(display_i, 0) if display_i >= 0 else 0
    ck.eq(t, "post_refill_pos", rank / 6)
    ck.eq(t, "dies_on_break", 1 <= rank <= 2)
    if display_i >= 0 and (display_i <= 1 or 1 <= rank <= 2):
        waves_ahead = sum(
            1 for s in range(display_i + 1, 6)
            if core["display"][s] is not None and table[idx[core["display"][s]]].get("wave")
        )
        wfr = 1.0 if (9 - core["break_pos"]) <= 2 else min(1.0, waves_ahead / 2.0)
    else:
        wfr = 0.0
    ck.eq(t, "wave_flush_risk", wfr)
    players = [("", holder_idx, holder)] if not held and (animal or sponsor) else []
    if players and loc == "display":
        players.append(("opp_", 1 - me, theirs))
        ck.eq(t, "opp_in_range", display_i < reputation_folders(theirs["reputation"]))
    else:
        ck.eq(t, "opp_in_range", 0)
    for prefix_, pidx, pl in players:
        money = folder + (animal_cost(pl, c) if animal else 0)
        ck.eq(t, prefix_ + "money_now", money / 36)
        ck.eq(t, prefix_ + "affordable", pl["money"] >= money)
        ck.eq(t, prefix_ + "strength_short", strength_short_v2(core, pidx, c, top))
    for prefix_ in {"", "opp_"} - {p for p, _, _ in players}:
        for name in ("money_now", "affordable", "req_ok", "has_place", "strength_short"):
            ck.eq(t, prefix_ + name, 0)
    my_enc_keys, opp_enc_keys = enc_keys
    vac_sz = vac_rk = vac_wt = 0.0
    me_cand = loc in ("my_hand", "display", "public_list", "private_list", "my_stored")
    proj_links, proj_matches = [], 0
    final_links, final_hit = [], False
    if (me_cand or loc == "my_zoo") and (animal or sponsor):
        in_zoo_flag = loc == "my_zoo"
        for pci, rk in rel_projects:
            pc = table[pci]
            if project_open_for_me_ref(core, me, pc, core["project_tokens"].get(pc["id_str"])):
                if card_advances_project_ref(core, me, c, pc, in_zoo_flag):
                    proj_matches += 1
                    proj_links.append(rk)
        for fc, rk in my_finals:
            if card_advances_final_ref(core, me, c, table[fc]["id"], in_zoo_flag):
                final_hit = True
                final_links.append(rk)
    ck.eq(t, "project_synergy", min(1.0, proj_matches / 3.0) if (me_cand and proj_matches > 0) else 0.0)
    ck.eq(t, "final_card_synergy", final_hit)
    me_hs = loc in ("my_hand", "my_stored")
    if not me_hs:
        ck.eq(t, "in_budget_plan", 0.0)
    else:
        ibp = float(t["in_budget_plan"])
        assert ibp in (0.0, 1.0), f"card.in_budget_plan={ibp} [{ck.context}]"
        if ibp == 1.0:
            assert animal or sponsor, f"non-playable card allocated [{ck.context}]"
            if sponsor:
                assert t["unmet"] == 0.0 and t["has_place"] == 1.0
            else:
                assert (t["affordable"] == 1.0 and t["has_place"] == 1.0) or t["can_build_place"] == 1.0
        ck.mark("card", "in_budget_plan", ibp != 0.0)
    synergy_links = proj_links + final_links
    if loc in ("my_zoo", "opp_zoo") and animal:
        zp = me if loc == "my_zoo" else 1 - me
        zpl = pls[zp]
        allowed_keys = my_enc_keys if zp == me else opp_enc_keys
        if c["id_str"] in zpl["housing"]:
            home_id = zpl["housing"][c["id_str"]][0]
            enc_part = [lk for lk in t.rel_links if lk in allowed_keys]
            rest_part = [lk for lk in t.rel_links if lk not in allowed_keys]
            assert len(enc_part) >= 1 and ((1 if zp == me else 59) + home_id) in enc_part
            if zp == me:
                assert tuple(rest_part) == tuple(synergy_links[:max(0, 4 - len(enc_part))])
            else:
                assert not rest_part
            home_b = zpl["buildings"][home_id]
            if home_b["kind"] == "enclosure" and sum(h[0] == home_id for h in zpl["housing"].values()) == 1:
                fits = sized = None
                for bb in zpl["buildings"]:
                    cap_bb = effective_capacity_ref(zpl, bb, core["map"])
                    if bb["kind"] != "enclosure" or not bb["occupied"] or cap_bb < c["enc_standard"]:
                        continue
                    if sized is None or cap_bb < effective_capacity_ref(zpl, sized, core["map"]):
                        sized = bb
                    if terrain_ok_ref(zpl, bb, c, core["map"]) and (
                            fits is None or cap_bb < effective_capacity_ref(zpl, fits, core["map"])):
                        fits = bb
                vb = fits or sized or home_b
                vcells = building_cells(vb)
                vac_sz = effective_capacity_ref(zpl, vb, core["map"]) / 5
                zpl_cov = {cell for ob in zpl["buildings"] for cell in building_cells(ob)}
                vac_rk = float(adjacent_terrain(vcells, "rock", core["map"], zpl_cov) > 0)
                vac_wt = float(adjacent_terrain(vcells, "water", core["map"], zpl_cov) > 0)
        else:
            if zp == me:
                assert t.rel_links == tuple(synergy_links[:4])
            else:
                assert t.rel_links == ()
    elif me_cand and (animal or sponsor):
        cand_bs = [1 + bid for bid in candidate_housing_buildings(mine, c, core["map"])[:4]] if animal else []
        assert t.rel_links == tuple((cand_bs + synergy_links)[:4])
    elif loc == "my_zoo" and sponsor:
        assert t.rel_links == tuple(synergy_links[:4])
    else:
        assert t.rel_links == ()
    ck.eq(t, "vacates_size", vac_sz)
    ck.eq(t, "vacates_rock", vac_rk)
    ck.eq(t, "vacates_water", vac_wt)
    bnp_cost, can_bnp, hits = 0.0, False, False
    if not held and animal:
        money_raw = folder + animal_cost(holder, c)
        first_sp = next(iter(c["special"].values()), 0)
        enc_sz = max(1, c["enc_standard"] if c["enc_standard"] > 0 else first_sp)
        raw_bnp = (0 if t["has_place"] > 0.5 else 2 * enc_sz) + money_raw
        bnp_cost = min(raw_bnp, 80) / 40
        can_bnp = (t["req_ok"] > 0.5) and (holder["money"] >= raw_bnp)
        foe = pls[1 - holder_idx]
        foe_camo = (foe.get("marine_worlds") or {}).get("camouflage_left", 0)
        if foe["appeal"] >= 5 and "225" not in foe["zoo_cards"] and foe_camo == 0:
            for kw in c["abilities"]:
                if kw in ("VENOM", "PILFERING_1", "HYPNOSIS"):
                    hits |= foe["appeal"] > holder["appeal"]
                elif kw == "CONSTRICTION":
                    hits |= foe["appeal"] > holder["appeal"] or foe["conservation"] > holder["conservation"]
                elif kw == "PILFERING_2":
                    hits |= foe["appeal"] > holder["appeal"] or (
                        foe["conservation"] >= 1 and foe["conservation"] > holder["conservation"])
    ck.eq(t, "build_and_play_cost", bnp_cost)
    ck.eq(t, "can_build_and_play", can_bnp)
    opp_bnp_cost, opp_can_bnp = 0.0, False
    if not held and animal and loc == "display":
        opp_money_raw = folder + animal_cost(theirs, c)
        opp_has_pl = t["opp_has_place"] > 0.5
        opp_req = t["opp_req_ok"] > 0.5
        opp_raw_bnp = (0 if opp_has_pl else 2 * enc_sz) + opp_money_raw
        opp_bnp_cost = min(opp_raw_bnp, 80) / 40
        opp_can_bnp = opp_req and (theirs["money"] >= opp_raw_bnp)
    ck.eq(t, "opp_build_and_play_cost", opp_bnp_cost)
    ck.eq(t, "opp_can_build_and_play", opp_can_bnp)
    if not held and animal:
        if t["has_place"] > 0.5:
            can_bp, needs_b2 = True, False
        else:
            pc = place_cache if place_cache is not None else {}
            b4 = bool(mw_g) and (holder.get("marine_worlds") or {}).get("action_variant", [0] * 5)[
                ACTIONS.index("build")] == 4 and not mw_g.get("build4_terrain_used", False)
            b1_plain = animal_placeable_mode_ref(core, holder_idx, c, False, False, pc)
            b1_all = animal_placeable_mode_ref(core, holder_idx, c, False, True, pc) if b4 else b1_plain
            b2_all = animal_placeable_mode_ref(core, holder_idx, c, True, b4, pc)
            can_bp = b1_all or b2_all
            needs_b2 = (not b1_plain) and can_bp
    else:
        can_bp, needs_b2 = False, False
    ck.eq(t, "can_build_place", can_bp)
    ck.eq(t, "needs_build2_for_place", needs_b2)
    ck.eq(t, "hits_opp_now", hits)
    effect = t["effect"]
    assert set(np.unique(effect)) <= {0.0, 1.0}
    assert effect[4] == c["lasting_effect"]
    if c["type"] == "endgame":
        assert effect.tolist() == [0, 0, 0, 1, 0]
    if c["id"] in EFFECT_SPOT:
        assert tuple(effect[:4]) == EFFECT_SPOT[c["id"]], f"effect flags of {c['name']}"
    ck.mark("card", "effect", effect.any())
    if c["type"] == "endgame" and loc in ("my_final", "private_list"):
        metric, points, needed, delta = final_card_ladder_v2(core, holder_idx, c["id"])
        ck.eq(t, "final_progress", min(metric, 30) / 15)
        ck.eq(t, "final_to_next", min(needed, 12) / 6)
        ck.eq(t, "final_next_cp", delta / 2)
        ck.eq(t, "yield", [points / 4, 0])
    else:
        ck.eq(t, "final_progress", 0)
        ck.eq(t, "final_to_next", 0)
        ck.eq(t, "final_next_cp", 0)
        if c["type"] == "endgame":
            ck.eq(t, "yield", [0, 0])
        elif sponsor:
            if me_hs and t["in_budget_plan"] != 1.0:
                ck.eq(t, "yield", [0, 0])
            else:
                conservation, appeal = sponsor_endgame(holder, c, core["map"], in_zoo=held, opp_appeal=core["players"][1 - holder_idx]["appeal"])
                ck.eq(t, "yield", [conservation / 4, appeal / 10])
        else:
            ck.eq(t, "yield", [0, 0])
    if not sponsor:
        for name, width in (("immediate", 6), ("income", 4), ("trigger_icon", len(e["icons"])), ("trigger_any", 1),
                            ("trigger_gain", 8)):
            ck.eq(t, name, [0] * width if width > 1 else 0)
        return

    def part(v, top):
        return min(max(v, 0), top) / top

    imm = sponsor_immediate(holder, c, core["map"]) if not held else collections.Counter()
    ck.eq(t, "immediate", [part(imm["money"], 20), part(imm["appeal"], 10), part(imm["conservation"], 5),
                           part(imm["cards"], 2), part(imm["workers"], 2), part(imm["buildings"], 2)])
    inc = sponsor_income(holder, c, held)
    ck.eq(t, "income", [part(inc["money"], 10), part(inc["conservation"], 2), part(inc["xtokens"], 2),
                        part(inc["cards"], 2)])
    icon, any_zoo, gain, amount = SPONSOR_TRIGGERS.get(c["id"], (None, False, None, 0))
    ck.eq(t, "trigger_icon", [i == icon for i in e["icons"]])
    ck.eq(t, "trigger_any", any_zoo)
    ck.eq(t, "trigger_gain", [amount / scale if kind == gain else 0 for kind, scale in TRIGGER_GAINS.items()])


def check_playable(ck, toks, legal, kind, data, prefix, mine, folders, side2, key, core=None, me=0):
    """The "can I play it now" flags against the rules: in a decision where cards are played, a card
    is a legal first atom exactly when its conditions, its place and its price are all fine."""
    if prefix:
        return
    table = cards()
    legal = set(legal)

    def flags(t):
        return t["req_ok"] == 1.0 and t["has_place"] == 1.0 and t["affordable"] == 1.0

    def each(type_name):
        for t in toks:
            if t.type != "card" or t.card() is None or table[t.card()]["type"] != type_name:
                continue
            if t["my_hand"] == 1.0:
                yield t, f"hand:{t.card()}", True
            elif t["display"] == 1.0:
                i = round(t["display_pos"] * 6) - 1
                yield t, f"display:{i}", i < folders

    if kind == "act_animals" and data["phase"] == "play":
        mw_g = core.get("marine_worlds") if core else None
        unflipped_ign3 = bool(mw_g and not mw_g.get("ignore3_active", False) and
                              ((mine.get("marine_worlds") or {}).get("gray_tiles", 0) & 2))
        for t, atom, reachable in each("animal"):
            in_hand = atom.startswith("hand")
            if not unflipped_ign3:
                expect = flags(t) and (in_hand or (reachable and side2("animals")))
                assert (atom in legal) == expect, f"animal {atom}: legal {atom in legal}, flags say {expect}"
            for name in ("req_ok", "has_place"):
                ck.mark("card", name, t[name])
    elif kind in ("act_sponsors", "paid_sponsor"):
        for t, atom, reachable in each("sponsor"):
            level = sponsor_level(mine, table[t.card()], key)
            if kind == "paid_sponsor":  # from the hand only, for its level in money
                if not atom.startswith("hand"):
                    continue
                expect = t["req_ok"] == 1.0 and t["has_place"] == 1.0 and mine["money"] >= level
            else:
                in_hand = atom.startswith("hand")
                expect = flags(t) and level <= data["budget"] and (in_hand or (reachable and side2("sponsors")))
            assert (atom in legal) == expect, f"sponsor {atom}: legal {atom in legal}, flags say {expect}"
            for name in ("req_ok", "has_place"):
                ck.mark("card", name, t[name])
    elif kind == "act_build" and side2("build") == ("build" in mine["upgraded"]):
        # A building is a legal first atom exactly when it has a spot (player.placeable), fits the
        # budget and the money (2 per space) and was not built in this action yet.
        placeable = next(t for t in toks if t.type == "player")["placeable"]
        built = {building_type(k, size) for k, size in data["built"]}
        for i, (name, size, _) in enumerate(BUILD_ACTION):
            expect = (placeable[i] == 1.0 and not data["normal_done"] and size <= data["budget"]
                      and 2 * size <= mine["money"] and i not in built)
            assert (f"build:{name}" in legal) == expect, f"build:{name}: legal {f'build:{name}' in legal}"
            ck.mark("player", "placeable", placeable[i])
    elif kind == "act_association":
        # The project task is open exactly when some project can be chosen; then every project that
        # can be supported at some level is a legal first atom.
        projects = [t for t in toks if t.type == "project"]
        atoms = {}
        for t in projects:
            if t["in_play"] == 1.0:
                atoms[f"project:{t.anchor - layout().anchors['project'][0]}"] = (t, True)
            elif t["my_hand"] == 1.0:
                atoms[f"hand:{t.card()}"] = (t, True)
            elif t["display"] == 1.0:
                i = round(t["display_pos"] * 6) - 1
                atoms[f"display:{i}"] = (t, i < folders and data["side2"] and t["affordable"] == 1.0)
        if any(a in legal for a in atoms):
            mw_g = core.get("marine_worlds") if core else None
            unflipped_wild = bool(mw_g and not mw_g.get("wild_icon_active", False) and
                                  ((mine.get("marine_worlds") or {}).get("gray_tiles", 0) & 8))
            for atom, (t, reachable) in atoms.items():
                if not unflipped_wild:
                    expect = bool(t["can_me"].any()) and reachable
                    assert (atom in legal) == expect, f"project {atom}: legal {atom in legal}, can_me {t['can_me']}"
                ck.mark("project", "can_me", t["can_me"].any())


class Episode:
    """A heuristic episode (the selfplay sample path: features come from the per-seat states) replayed
    move by move in a ground-truth session with the same seed."""

    def __init__(self, seed, selector):
        self.seed, self.selector = seed, selector
        self.ep = engine.run_heuristic_episode(game_id=GAME, seed=seed, temperature=0.0, max_game_plies=3000,
                                               heuristic_selector=selector)
        self.gs = engine.GameSession(GAME, seed=seed)
        self.own = {p: own_slots(self.gs, p) for p in (0, 1)}  # both players' private slots (truth)
        self.tracker = HandTracker(self.own)
        # Lagoon deals each player a person sponsor face up at the setup.
        start = json.loads(self.gs.get_state_dict()["core_json"])
        for p in (0, 1):
            self.tracker.known[p] = {card_index()[c] for c in start["players"][p]["public_hand"]}
        self.actions = []
        self.mover_discards = set()
        self.rng_free = True  # until a move whose outcome draws on the step rng (see steps())

    def steps(self, stride=1):
        """Yields every stride-th decision before it is played (all of them are replayed)."""
        names, table, idx = atom_names(), cards(), card_index()
        for n, sample in enumerate(self.ep["samples"]):
            gs = self.gs
            me = sample["player"]
            assert gs.current_player == me, "the replay diverged from the episode"
            state = gs.get_state_dict()
            core = json.loads(state["core_json"])
            if n % stride == 0:
                legal_ids = gs.get_legal_actions()
                assert sorted(np.nonzero(np.asarray(sample["legal_mask"]))[0].tolist()) == sorted(legal_ids)
                yield n, sample, me, state, core, [names[a] for a in legal_ids]
            action = sample["action_id"]
            name = names[action]
            zoo_before = set(core["players"][me]["zoo_cards"])
            self.actions.append((me, action))
            gs.apply_action(action)
            self.own = {p: own_slots(gs, p) for p in (0, 1)}
            after_state = gs.get_state_dict()
            after = json.loads(after_state["core_json"])
            after_prefix = after_state["prefix"].split()
            if not gs.is_terminal and after_state["current_player"] == me and "hidden_hand_card" in after_prefix:
                if name.startswith("hand_discard:"):
                    self.mover_discards.add(name)
            else:
                self.mover_discards.clear()
            pack_revealed, pack_random, pack_shown = map_pack_draws(core, after)
            revealed = (core["stack"][-1]["kind"] == "waza_kind" or hollywood_reveals(core, after, me)
                        or hunter_reveals(core, after, me) or pack_revealed)
            played = set(after["players"][me]["zoo_cards"]) - zoo_before
            scavenging = pack_random or any("SCAVENGING" in table[idx[c]]["abilities"] for c in played) or any(
                f["kind"] == "drawn_effect" for f in core["stack"]
            )
            self.tracker.update(self.own, core, me, name, revealed, harbor=state["prefix"].split()[-1:] == ["harbor"],
                                shown=pack_shown, core_after=after, scavenging=scavenging)
            # The replay in encode_state_for_perspective uses another step rng: it stays in step
            # until a random outcome (Pilfering a card, Scavenging's shuffle, a deck reshuffle, a
            # reveal from the deck).
            if not gs.is_terminal:
                if name == "give_card" or not after["deck"] or len(after["deck"]) > len(core["deck"]) or any(
                        "SCAVENGING" in table[idx[c]]["abilities"] for c in played) or revealed or pack_random:
                    self.rng_free = False


def check_episode(ck: Checker, seed, selector, perspective_every=20, stride=1):
    """Checks every stride-th decision of one episode; returns the number of decisions of the
    episode. Every `perspective_every` checked decisions (while the truth replay is rng-free) also
    encodes the same state from the ground truth for both players: the mover's must equal the
    selfplay sample bit for bit (so the stale hidden slots of the per-seat state never matter), the
    other player's is checked in full as well, and the two views must mirror each other."""
    episode = Episode(seed, selector)
    pending = None  # (decision, the levels the token of the project chosen there promised)
    for count, (n, sample, me, state, core, legal) in enumerate(episode.steps(stride)):
        own = episode.own
        toks = decode(sample["features"])
        ck.context = f"seed {seed} {selector} decision {n} frame {core['stack'][-1]['kind']}"
        check_state(ck, toks, me, core, own, state, episode.tracker, legal, mover_discards=episode.mover_discards)
        prefix = state["prefix"].split()
        if pending is not None and pending[0] == n - 1:
            # A project was chosen as the first atom: the levels now on offer are those its token promised.
            offered = None  # stays unknown when the whole option was applied without asking
            if len(prefix) == 1:
                offered = {int(a.split(":")[1]) for a in legal if a.startswith("position:")}
            elif len(prefix) >= 2:
                offered = {int(prefix[1].split(":")[1])}  # a single level: chosen without asking
            if offered is not None:
                assert offered == pending[1], f"seed {seed} decision {n}: levels {offered}, token said {pending[1]}"
                ck.mark("project", "can_me", True)
        pending = None
        chosen = atom_names()[sample["action_id"]]
        if core["stack"][-1]["kind"] == "act_association" and not prefix:
            token = None
            for t in toks:
                if t.type != "project":
                    continue
                if (chosen == f"project:{t.anchor - layout().anchors['project'][0]}" and t["in_play"] == 1.0) or (
                        chosen == f"hand:{t.card()}" and t["my_hand"] == 1.0) or (
                        t["display"] == 1.0 and chosen == f"display:{round(t['display_pos'] * 6) - 1}"):
                    token = t
            if token is not None:
                pending = (n, {k + 1 for k in range(3) if token["can_me"][k] == 1.0})
        if episode.rng_free and count % perspective_every == 0:
            check_perspectives(ck, episode, sample, me, core, own, state, legal)
    return len(episode.ep["samples"])


def check_perspectives(ck, episode, sample, me, core, own, state, legal):
    views = {}
    for p in (0, 1):
        out = engine.encode_state_for_perspective(GAME, episode.seed, p, p, list(episode.actions))
        views[p] = np.asarray(out["features"], dtype=np.float32)
    mover = np.asarray(sample["features"], dtype=np.float32)
    assert views[me].shape == mover.shape and np.array_equal(views[me], mover), (
        "the selfplay sample differs from the encoding of the ground-truth state")
    other = decode(views[1 - me])
    ck.context += " (other player's view)"
    check_state(ck, other, 1 - me, core, own, state, episode.tracker, legal)
    mine = decode(mover)

    def group(toks, type_name):
        return [t for t in toks if t.type == type_name]

    def same(a, b, skip):
        for name in layout().features[a.type]:
            if name not in skip:
                assert np.array_equal(a[name], b[name]), f"{a.type}.{name} differs between the two views"

    # What a player holds back depends on who looks: its own Final Scoring cards and hand are known
    # to it, the opponent sees an expectation and the hand cards it has seen.
    from arknova_reference import POOL_FEATURES
    held_back = {"endgame_final", "projected_vp", "projected_gap_to_cross", "best_project", "best_project_release",
                 "best_animals", "best_turn_vp", "can_close_now", "hand_endgame_cp", "unseen_final"} | {
                     f"unseen_{k}" for k in POOL_FEATURES}
    for a, b in zip(group(mine, "player"), reversed(group(other, "player"))):
        same(a, b, {"me", "opponent"} | held_back)
    # An opponent hand card I saw says what it would do for the opponent: the same as that card in
    # the opponent's own view of its hand.
    held_there = {t.card(): t for t in other if t.type in ("card", "project") and t["my_hand"] == 1.0}
    for a in mine:
        if a.type not in ("card", "project") or a["opp_hand"] != 1.0 or a.card() is None:
            continue
        skip = {"my_hand", "opp_hand", "chosen", "chosen_discard", "project_synergy", "final_card_synergy",
                "in_budget_plan", "yield"}
        if a.type == "project":
            skip |= {"can_me", "can_opp", "count_me", "count_opp", "appeal_lost", "opp_appeal_lost",
                     "deficit_me", "deficit_opp", "opp_affordable", "opp_strength_short",
                     "opp_assoc_strength", "opp_active_workers", "opp_project_ready",
                     "worker_cost_two", "opp_can_snipe_top", "has_releasable_animal",
                     "release_min_appeal_loss", "release_flips_enclosure"}
        same(a, held_there[a.card()], skip)
        ck.mark(a.type, "opp_hand", True)
    acts_a, acts_b = group(mine, "action_card"), group(other, "action_card")
    for a, b in zip(acts_a, acts_b[5:] + acts_b[:5]):
        same(a, b, {"mine", "opponent"})
    enc_a, enc_b = group(mine, "enclosure"), group(other, "enclosure")
    for flag_a, flag_b in (("mine", "opponent"), ("opponent", "mine")):
        for a, b in zip([t for t in enc_a if t[flag_a]], [t for t in enc_b if t[flag_b]]):
            same(a, b, {"mine", "opponent", "matches_hand_animal"})
    proj_a = {t.card(): t for t in group(mine, "project") if t["in_play"] or t["display"]}
    proj_b = {t.card(): t for t in group(other, "project") if t["in_play"] or t["display"]}
    assert proj_a.keys() == proj_b.keys()
    for c, a in proj_a.items():
        b = proj_b[c]
        for x, y in (("can_me", "can_opp"), ("can_opp", "can_me"), ("count_me", "count_opp"),
                     ("occupied_me", "occupied_opp"), ("occupied_opp", "occupied_me"),
                     ("appeal_lost", "opp_appeal_lost"), ("opp_appeal_lost", "appeal_lost"),
                     ("deficit_me", "deficit_opp"), ("deficit_opp", "deficit_me"),
                     ("affordable", "opp_affordable"), ("opp_affordable", "affordable"),
                     ("strength_short", "opp_strength_short"), ("opp_strength_short", "strength_short")):
            assert np.array_equal(a[x], b[y]), f"project {c}: my {x} is not the other view's {y}"
        ck.mark("project", "can_opp", a["can_opp"].any())
    # A display card says what playing it would take each player: my opp_ columns are the other
    # view's own ones.
    shown_a = {t.card(): t for t in group(mine, "card") if t["display"]}
    shown_b = {t.card(): t for t in group(other, "card") if t["display"]}
    assert shown_a.keys() == shown_b.keys()
    for c, a in shown_a.items():
        b = shown_b[c]
        for name in ("in_range", "money_now", "affordable", "req_ok", "has_place", "strength_short",
                     "build_and_play_cost", "can_build_and_play"):
            assert np.array_equal(a["opp_" + name], b[name]), f"display card {c}: my opp_{name} is not the other's {name}"
            assert np.array_equal(a[name], b["opp_" + name]), f"display card {c}: my {name} is not the other's opp_{name}"
        for name in ("opp_req_ok", "opp_has_place"):
            ck.mark("card", name, a[name])
