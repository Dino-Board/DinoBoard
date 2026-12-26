"""Independent reference for the Harmonies rules facts and the token encoder.

Nothing here goes through the C++ tables: the stacking rules are written from
the rulebook (p.3, p.8), card patterns are read from animal_cards.json, the
board comes from the state's `board_columns`, and pattern fits, landscape
scores and every token feature are recomputed by brute force (e.g. "how much
closer does colour c on hex x bring this card" re-scores the whole modified
board instead of updating incrementally like the encoder).
"""
from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INF = math.inf
COLOURS = ["Blue", "Gray", "Brown", "Green", "Yellow", "Red"]  # colour id = index + 1
DIRS = [(0, -1), (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0)]   # N NE SE S SW NW

# Tower types as bottom-up colour stacks (harmonies_state.h numbering); the
# building (7) is Red on Brown, Gray or Red, kept with its base open.
STACKS = {0: [], 1: ["Blue"], 2: ["Gray"], 3: ["Brown"], 4: ["Green"], 5: ["Yellow"], 6: ["Red"],
          7: ["*", "Red"], 8: ["Brown", "Brown"], 9: ["Brown", "Green"], 10: ["Gray", "Gray"],
          11: ["Brown", "Brown", "Green"], 12: ["Gray", "Gray", "Gray"]}
HEIGHT = {t: len(s) for t, s in STACKS.items()}


def _stack_type(stack):
    if len(stack) == 2 and stack[1] == "Red" and stack[0] in ("Brown", "Gray", "Red"):
        return 7
    for t, s in STACKS.items():
        if s == stack:
            return t
    return None


def _legal_stack(stack):
    """Rulebook p.3: trees = Green on 0-2 Brown; buildings = Red on one Brown,
    Gray or Red; mountains = 1-3 Gray; anything else only alone."""
    if len(stack) == 1:
        return True
    if stack[-1] == "Green":
        return all(c == "Brown" for c in stack[:-1]) and len(stack) <= 3
    if stack[-1] == "Red":
        return len(stack) == 2 and stack[0] in ("Brown", "Gray", "Red")
    if stack[-1] == "Gray":
        return all(c == "Gray" for c in stack) and len(stack) <= 3
    if stack[-1] == "Brown":  # a trunk waiting for its leaves
        return stack == ["Brown", "Brown"]
    return False


@lru_cache(maxsize=None)
def transition(t: int, colour: int) -> int:
    """Tower type after stacking colour (1..6) on tower type t, -1 if illegal."""
    if t == 7:
        return -1
    stack = STACKS[t] + [COLOURS[colour - 1]]
    if not _legal_stack(stack):
        return -1
    nt = _stack_type(stack)
    return -1 if nt is None else nt


@lru_cache(maxsize=None)
def top_colour(t: int) -> int:
    return 0 if t == 0 else COLOURS.index(STACKS[t][-1]) + 1


@lru_cache(maxsize=None)
def distance(t: int, target: int) -> float:
    """Fewest tokens stacked on t to reach target."""
    frontier, seen, d = {t}, {t}, 0
    while frontier:
        if target in frontier:
            return d
        nxt = {transition(u, c) for u in frontier for c in range(1, 7)} - {-1} - seen
        seen |= nxt
        frontier, d = nxt, d + 1
    return INF


def _level_ok(req, actual):
    if req is None:
        return actual is None
    if actual is None:
        return False
    return actual in req if isinstance(req, list) else actual == req


def satisfies(t: int, levels) -> bool:
    stack = STACKS[t]
    bases = ["Brown", "Gray", "Red"] if t == 7 else [None]
    for base in bases:
        s = [base if c == "*" else c for c in stack] + [None] * (3 - len(stack))
        if all(_level_ok(r, a) for r, a in zip(levels, s)):
            return True
    return False


@lru_cache(maxsize=1)
def cards():
    data = json.loads((ROOT / "games/harmonies/animal_cards.json").read_text(encoding="utf-8"))["cards"]
    out = {}
    for c in data:
        pieces = [(tuple(p["offset"]), tuple(t for t in range(13) if satisfies(t, p["levels"])))
                  for p in c["pattern"]]
        out[c["id"]] = dict(pieces=pieces, anchor=c["anchor_index"], scores=c["scores"])
    return out


def piece_distance(t: int, targets) -> float:
    return min(distance(t, x) for x in targets)


def target_tower(targets) -> int:
    return min(targets, key=lambda x: (HEIGHT[x], x))


# ---- board geometry ----

class Geometry:
    def __init__(self, columns):
        self.axial = {}
        for q, col in enumerate(columns):
            for i, h in enumerate(col):
                self.axial[h] = (q, i - q // 2)
        self.n = len(self.axial)
        cell = {v: h for h, v in self.axial.items()}
        self.cell = cell
        self.nbrs = [[cell.get((self.axial[h][0] + dq, self.axial[h][1] + dr), -1) for dq, dr in DIRS]
                     for h in range(self.n)]

    def placements(self, cid):
        """(anchor hex, [hex per piece]) for every in-bounds rotation of the pattern."""
        card = cards()[cid]
        out = []
        for a in range(self.n):
            for k in range(6):
                def rot(v):
                    q, r = v
                    for _ in range(k):
                        q, r = -r, q + r
                    return q, r
                aq, ar = rot(card["pieces"][card["anchor"]][0])
                hexes = []
                for off, _ in card["pieces"]:
                    q, r = rot(off)
                    hexes.append(self.cell.get((self.axial[a][0] + q - aq, self.axial[a][1] + r - ar), -1))
                if -1 not in hexes:
                    out.append((a, hexes))
        return out


# ---- landscape scoring (rulebook p.8-9) ----

def groups(geo, tt, member):
    label = [-1] * geo.n
    sizes = []
    for h in range(geo.n):
        if label[h] >= 0 or not member(tt[h]):
            continue
        label[h] = len(sizes)
        todo, size = [h], 0
        while todo:
            u = todo.pop()
            size += 1
            for v in geo.nbrs[u]:
                if v >= 0 and label[v] < 0 and member(tt[v]):
                    label[v] = len(sizes)
                    todo.append(v)
        sizes.append(size)
    return label, sizes


MOUNTAIN = {2: 1, 10: 3, 12: 7}
TREE = {4: 1, 9: 3, 11: 7}


def cell_points(geo, tt, h):
    t = tt[h]
    if t in TREE:
        return TREE[t]
    if t in MOUNTAIN:
        return MOUNTAIN[t] if any(v >= 0 and tt[v] in MOUNTAIN for v in geo.nbrs[h]) else 0
    if t == 7:
        return 5 if len({top_colour(tt[v]) for v in geo.nbrs[h] if v >= 0} - {0}) >= 3 else 0
    return 0


def landscape(geo, tt, side):
    """(trees, mountains, fields, buildings, water)."""
    trees = sum(TREE.get(t, 0) for t in tt)
    mountains = sum(cell_points(geo, tt, h) for h in range(geo.n) if tt[h] in MOUNTAIN)
    buildings = sum(cell_points(geo, tt, h) for h in range(geo.n) if tt[h] == 7)
    fields = 5 * sum(1 for s in groups(geo, tt, lambda t: t == 5)[1] if s >= 2)
    if side == "B":
        water = 5 * max(1, len(groups(geo, tt, lambda t: t != 1)[1]))
    else:
        best = 0
        for src in range(geo.n):
            if tt[src] != 1:
                continue
            dist = {src: 0}
            todo = [src]
            while todo:
                u = todo.pop(0)
                for v in geo.nbrs[u]:
                    if v >= 0 and tt[v] == 1 and v not in dist:
                        dist[v] = dist[u] + 1
                        todo.append(v)
            best = max(best, max(dist.values()) + 1)
        water = [0, 0, 2, 5, 8, 11, 15][best] if best < 7 else 15 + 4 * (best - 6)
    return trees, mountains, fields, buildings, water


def river_facts(geo, tt):
    """Side A water: (river length, per blue hex the longest river ending at it, per hex `river_join`:
    for blue whether it ends a longest river, else how many blue groups touch it)."""
    reach = {}
    for src in range(geo.n):
        if tt[src] != 1:
            continue
        dist, todo = {src: 0}, [src]
        while todo:
            u = todo.pop(0)
            for v in geo.nbrs[u]:
                if v >= 0 and tt[v] == 1 and v not in dist:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        reach[src] = max(dist.values()) + 1
    river = max(reach.values(), default=0)
    label, _ = groups(geo, tt, lambda t: t == 1)
    join = {}
    for h in range(geo.n):
        if tt[h] == 1:
            join[h] = int(reach[h] == river)
        else:
            join[h] = len({label[v] for v in geo.nbrs[h] if v >= 0 and label[v] >= 0})
    return river, reach, join


# ---- pattern fits ----

def card_fit(geo, tt, ha, cid):
    """Fewest missing tokens over placements whose cube hex is free and whose
    unsatisfied pieces can still be stacked to the requirement (INF if none);
    plus per placement its missing count."""
    card = cards()[cid]
    res = []
    for a, hexes in geo.placements(cid):
        if ha[a]:
            res.append((a, hexes, INF))
            continue
        m = 0
        for (off, targets), h in zip(card["pieces"], hexes):
            d = piece_distance(tt[h], targets)
            m += INF if (d > 0 and ha[h]) else d
        res.append((a, hexes, m))
    best = min((m for _, _, m in res), default=INF)
    return best, res


def fit_summary(geo, tt, ha, cid):
    best, res = card_fit(geo, tt, ha, cid)
    card = cards()[cid]
    part, missing_here, ready_at = [0] * geo.n, [0] * geo.n, [0] * geo.n
    for a, hexes, m in res:
        if m == 0:
            ready_at[a] = 1
        if best < INF and m == best:
            for (off, targets), h in zip(card["pieces"], hexes):
                part[h] = 1
                if piece_distance(tt[h], targets) > 0:
                    missing_here[h] = 1
    return dict(missing=best, part=part, missing_here=missing_here, ready_at=ready_at, ready=sum(ready_at))


def clip_missing(m):
    return 1.0 if m == INF else min(m, 6) / 6


def ready_plan(geo, tt, ha, pl):
    """(points, cubes, cubes per hand slot): the most animal points the held cards can score now.
    Cube counts in lexicographic order, the first best kept; a count is feasible if every cube
    gets its own landing hex, tried by brute force."""
    spots, caps, placed, cids = [], [], [], []
    for cid, ci, cr in zip(pl["held_cards"], pl["cube_initial"], pl["cube_remaining"]):
        if cid <= 0:
            spots.append(set()), caps.append(0), placed.append(0), cids.append(0)
            continue
        s = {h for h, r in enumerate(fit_summary(geo, tt, ha, cid)["ready_at"]) if r}
        spots.append(s), caps.append(min(cr, len(s))), placed.append(ci - cr), cids.append(cid)

    def feasible(ks):
        def go(i, used):
            if i == len(ks):
                return True
            return any(go(i + 1, used | set(c)) for c in itertools.combinations(sorted(spots[i] - used), ks[i]))
        return go(0, set())

    def gain(i, k):
        if k == 0:
            return 0
        sc, p = cards()[cids[i]]["scores"], placed[i]
        return sc[p + k - 1] - (sc[p - 1] if p else 0)

    best = (0, 0, [0] * len(caps))
    for ks in itertools.product(*[range(c + 1) for c in caps]):
        cand = (sum(gain(i, k) for i, k in enumerate(ks)), sum(ks))
        if cand > best[:2] and feasible(ks):
            best = (*cand, list(ks))
    return best


# ---- expected tokens ----

def expected_tokens(d: dict, me: int) -> dict:
    side = d["board_side"]
    geo = Geometry(d["board_columns"])
    n = geo.n
    players = d["players"]
    nplayers = d["num_players"]
    seats = [(me + k) % nplayers for k in range(nplayers)]
    placing = d["current_player"] == me and not d["is_terminal"] and d["turn_started"]
    sel = d["selected_tokens"]
    tts = [p["tower_type"] for p in players]
    has = [p["has_animal"] for p in players]
    my_tt, my_ha = tts[me], has[me]

    def can_place(tt, ha, x, c):
        return not ha[x] and transition(tt[x], c) >= 0

    def deltas(tt, ha):
        base = sum(landscape(geo, tt, side))
        out = {}
        for x in range(n):
            for c in range(1, 7):
                if can_place(tt, ha, x, c):
                    t2 = list(tt)
                    t2[x] = transition(tt[x], c)
                    out[(x, c)] = sum(landscape(geo, t2, side)) - base
        return out

    dl = {p: deltas(tts[p], has[p]) for p in range(nplayers)}

    held = sorted([(cid, i) for i, cid in enumerate(players[me]["held_cards"]) if cid > 0])
    fits = [fit_summary(geo, my_tt, my_ha, cid) for cid, _ in held]
    after = []  # per card: {(x, c): missing after placing}
    for (cid, _), f in zip(held, fits):
        a = {}
        for x in range(n):
            for c in range(1, 7):
                if can_place(my_tt, my_ha, x, c):
                    t2 = list(my_tt)
                    t2[x] = transition(my_tt[x], c)
                    a[(x, c)] = card_fit(geo, t2, my_ha, cid)[0]
        after.append(a)
    adv = [any(f["missing"] < INF and a[(x, c)] < f["missing"] for f, a in zip(fits, after)
               for x in range(n) if (x, c) in a) for c in range(1, 7)]
    comp = [any(f["missing"] < INF and f["missing"] > 0 and a[(x, c)] == 0 for f, a in zip(fits, after)
                for x in range(n) if (x, c) in a) for c in range(1, 7)]
    opp_adv = [False] * 6
    opp_comp = [False] * 6
    for o in range(nplayers):
        if o == me:
            continue
        for cid in players[o]["held_cards"]:
            if cid <= 0:
                continue
            ofit = fit_summary(geo, tts[o], has[o], cid)
            if ofit["missing"] >= INF:
                continue
            for x in range(n):
                for c in range(1, 7):
                    if can_place(tts[o], has[o], x, c):
                        t2 = list(tts[o])
                        t2[x] = transition(tts[o][x], c)
                        m = card_fit(geo, t2, has[o], cid)[0]
                        if m < ofit["missing"]:
                            opp_adv[c - 1] = True
                        if m == 0 and ofit["missing"] > 0:
                            opp_comp[c - 1] = True

    exp = {}
    # global
    pouch = sum(d["pouch_counts"])
    g = dict(turn_started=d["turn_started"], took_card=d["took_card_this_turn"], end_triggered=d["end_triggered"],
             my_turn=d["current_player"] == me, pool=[v / 3 for v in sel], pool_total=sum(sel) / 3,
             pouch=[v / 23 for v in d["pouch_counts"]], pouch_total=pouch / 120, deck=d["animal_deck_count"] / 27,
             market_cards=sum(1 for c in d["animal_market"] if c > 0) / 5, refills_left=(pouch // 3) / 36,
             min_spaces=min(p["space_remaining"] for p in players) / n)
    exp["global"] = g

    def points_of(p):
        out = 0
        for cid, ci, cr in zip(p["held_cards"], p["cube_initial"], p["cube_remaining"]):
            if cid > 0:
                sc = cards()[cid]["scores"]
                placed = ci - cr
                out += sc[-1] - (sc[placed - 1] if placed else 0)
        return out

    plans = {p: ready_plan(geo, tts[p], has[p], players[p]) for p in range(nplayers)}
    exp["player"] = []
    for k, p in enumerate(seats):
        pl = players[p]
        others = [players[o]["score"] for o in range(nplayers) if o != p]
        potential = pl["score"] + plans[p][0]
        others_potential = [players[o]["score"] + plans[o][0] for o in range(nplayers) if o != p]
        bd = landscape(geo, tts[p], side)
        assert sum(bd) == pl["landscape_score"], "landscape score disagrees with the reference scorer"
        water_count = (dict(islands=len(groups(geo, tts[p], lambda t: t != 1)[1]) / 8) if side == "B"
                       else dict(river=river_facts(geo, tts[p])[0] / 8))
        color_need = [0.0] * 6
        for cid in pl["held_cards"]:
            if cid <= 0:
                continue
            for _, targets in cards()[cid]["pieces"]:
                tower = target_tower(targets)
                stack = ["Red", "Red"] if tower == 7 else STACKS[tower]
                for col in stack:
                    color_need[COLOURS.index(col)] += 0.125
        color_need = [min(v, 2.0) for v in color_need]
        best_cd = [max((dl[p][(x, c)] for x in range(n) if (x, c) in dl[p]), default=0) / 10
                   for c in range(1, 7)]
        exp["player"].append(dict(
            seat=[1.0 if i == k else 0.0 for i in range(4)], to_move=d["current_player"] == p,
            first_player=d["first_player"] == p, animal_score=pl["animal_score"] / 50,
            landscape_score=pl["landscape_score"] / 50, total_score=pl["score"] / 100,
            margin=(pl["score"] - max(others)) / 50, trees=bd[0] / 20, mountains=bd[1] / 20, fields=bd[2] / 20,
            buildings=bd[3] / 20, water=bd[4] / 20, **water_count, spaces=pl["space_remaining"] / n,
            cubes_placed=sum(has[p]) / n, cards_held=sum(1 for c in pl["held_cards"] if c > 0) / 4,
            card_points_open=points_of(pl) / 40, ready_points=plans[p][0] / 20, ready_cubes=plans[p][1] / 8,
            potential_total=potential / 100, potential_margin=(potential - max(others_potential)) / 50,
            color_need=color_need, best_color_delta=best_cd))

    exp["slot"] = {}
    for s, counts in enumerate(d["central_board_counts"]):
        cand = [dl[me][(x, c)] for c in range(1, 7) if counts[c - 1] for x in range(n) if (x, c) in dl[me]]
        opp_cand = [dl[o][(x, c)] for o in range(nplayers) if o != me
                    for c in range(1, 7) if counts[c - 1] for x in range(n) if (x, c) in dl[o]]
        exp["slot"][s] = dict(tokens=[v / 3 for v in counts], total=sum(counts) / 3,
                              best_landscape=(max(cand) if cand else 0) / 10,
                              advancing=sum(counts[c - 1] for c in range(1, 7) if adv[c - 1]) / 3,
                              completing=sum(counts[c - 1] for c in range(1, 7) if comp[c - 1]) / 3,
                              opp_best_landscape=(max(opp_cand) if opp_cand else 0) / 10,
                              opp_advancing=sum(counts[c - 1] for c in range(1, 7) if opp_adv[c - 1]) / 3,
                              opp_completing=sum(counts[c - 1] for c in range(1, 7) if opp_comp[c - 1]) / 3)

    def card_static(cid):
        card = cards()[cid]
        need = [0.0] * 6
        habitat = [0.0] * 6
        for i, (off, targets) in enumerate(card["pieces"]):
            tower = target_tower(targets)
            stack = ["Red", "Red"] if tower == 7 else STACKS[tower]
            for col in stack:
                need[COLOURS.index(col)] += 0.25
            if i == card["anchor"]:
                habitat[top_colour(tower) - 1] = 1.0
        sc = card["scores"]
        return dict(pattern_size=len(card["pieces"]) / 4, need=need, habitat=habitat, cubes_total=len(sc) / 5,
                    full_points=sc[-1] / 20)

    def progress(cid, placed, remaining):
        sc = cards()[cid]["scores"]
        return dict(cubes_left=remaining / 5, points_now=(sc[placed - 1] if placed else 0) / 20,
                    next_points=(sc[placed] - (sc[placed - 1] if placed else 0)) / 10 if placed < len(sc) else 0.0)

    def fit_feats(f):
        return dict(missing=clip_missing(f["missing"]), no_fit=float(f["missing"] == INF), ready=f["ready"] / n)

    exp["market"] = {}
    for cid in d["animal_market"]:
        if cid <= 0:
            continue
        opp_fits = [fit_summary(geo, tts[o], has[o], cid) for o in range(nplayers) if o != me]
        opp = min((f["missing"] for f in opp_fits), default=INF)
        opp_ready = max((f["ready"] for f in opp_fits), default=0)
        exp["market"][cid] = dict(market=1.0, **card_static(cid), **progress(cid, 0, len(cards()[cid]["scores"])),
                                  **fit_feats(fit_summary(geo, my_tt, my_ha, cid)),
                                  opp_missing=clip_missing(opp), opp_ready=opp_ready / n)
    exp["held"] = {}
    for k, p in enumerate(seats):
        pl = players[p]
        for slot, (cid, ci, cr) in enumerate(zip(pl["held_cards"], pl["cube_initial"], pl["cube_remaining"])):
            if cid <= 0:
                continue
            f = dict(**card_static(cid), **progress(cid, ci - cr, cr),
                     **fit_feats(fit_summary(geo, tts[p], has[p], cid)),
                     holder_seat=[1.0 if i == k else 0.0 for i in range(4)], placeable=plans[p][2][slot] / 5)
            f["my_hand" if k == 0 else "opp_hand"] = 1.0
            if k == 0:
                f["rank"] = [1.0 if i < len(held) and held[i][0] == cid else 0.0 for i in range(4)]
            exp["held"][(k, cid)] = f

    def landscape_cell(tt, ha, h):
        label, sizes = groups(geo, tt, lambda t: t != 1)
        flabel, fsizes = groups(geo, tt, lambda t: t == 5)
        nb = [v for v in geo.nbrs[h] if v >= 0]
        if side == "B":
            water = dict(island=(sizes[label[h]] / n) if label[h] >= 0 else 0.0,
                         island_split=(len({label[v] for v in nb if label[v] >= 0}) / 3) if tt[h] == 1 else 0.0)
        else:
            _, reach, join = river_facts(geo, tt)
            water = dict(river_reach=reach.get(h, 0) / 8, river_join=join[h] / 3)
        return dict(tower=[1.0 if t == tt[h] else 0.0 for t in range(13)], height=HEIGHT[tt[h]] / 3,
                    animal=float(ha[h]), points=cell_points(geo, tt, h) / 7,
                    field_group=(min(fsizes[flabel[h]], 5) / 5) if flabel[h] >= 0 else 0.0,
                    **water,
                    nb_colours=len({top_colour(tt[v]) for v in nb} - {0}) / 6,
                    nb_empty=sum(1 for v in nb if tt[v] == 0) / 6, edge=(6 - len(nb)) / 6)

    exp["cell"] = {}
    for h in range(n):
        f = landscape_cell(my_tt, my_ha, h)
        f["can_place"] = [float(can_place(my_tt, my_ha, h, c)) for c in range(1, 7)]
        f["legal"] = [float(can_place(my_tt, my_ha, h, c) and placing and sel[c - 1] > 0) for c in range(1, 7)]
        f["delta"] = [dl[me].get((h, c), 0) / 10 for c in range(1, 7)]
        part, miss, ready, advance = [0.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 24
        for k, (fit, a) in enumerate(zip(fits, after)):
            part[k], miss[k], ready[k] = fit["part"][h], fit["missing_here"][h], fit["ready_at"][h]
            if fit["missing"] == INF:
                continue
            for c in range(1, 7):
                if (h, c) in a:
                    m2 = a[(h, c)]
                    m2 = fit["missing"] + 3 if m2 == INF else m2
                    advance[k * 6 + c - 1] = max(-3, min(3, fit["missing"] - m2)) / 3
        f.update(card_part=part, card_missing=miss, card_ready=ready, card_advance=advance)
        exp["cell"][h] = f

    exp["opp_cell"] = []
    for k, p in enumerate(seats[1:], start=1):
        for h in range(n):
            f = landscape_cell(tts[p], has[p], h)
            f["owner_seat"] = [1.0 if i == k - 1 else 0.0 for i in range(3)]
            f["delta"] = [dl[p].get((h, c), 0) / 10 for c in range(1, 7)]
            nbv = [0.0] * 48
            for dd, v in enumerate(geo.nbrs[h]):
                nbv[dd * 8 + (0 if v < 0 else 1 + top_colour(tts[p][v]))] = 1.0
            f["neighbour"] = nbv
            exp["opp_cell"].append(f)

    exp["cube"] = {}
    if placing:
        for k, ((cid, slot), fit) in enumerate(zip(held, fits)):
            remaining = players[me]["cube_remaining"][slot]
            placed = players[me]["cube_initial"][slot] - remaining
            sc = cards()[cid]["scores"]
            for h in range(n):
                if not fit["ready_at"][h]:
                    continue
                ha2 = list(my_ha)
                ha2[h] = 1
                blocks = sum(1 for j, (cj, _) in enumerate(held)
                             if j != k and card_fit(geo, my_tt, ha2, cj)[0] > fits[j]["missing"])
                exp["cube"][(h, cid)] = dict(rank=[1.0 if i == k else 0.0 for i in range(4)],
                                             points=(sc[placed] - (sc[placed - 1] if placed else 0)) / 10,
                                             completes=float(remaining == 1), cubes_left=(remaining - 1) / 5,
                                             blocks=blocks / 4)
    return exp


# ---- decoding the encoder's tokens ----

def layout_features(layout: dict) -> dict:
    return {t["name"]: {n: (o, w) for n, o, w in t["features"]} for t in layout["types"]}


def vectorize(feats: dict, spec: dict, width: int) -> np.ndarray:
    v = np.zeros(width, dtype=np.float64)
    for name, val in feats.items():
        o, w = spec[name]
        v[o:o + w] = np.asarray(val, dtype=np.float64).reshape(-1)[:w] if w > 1 else float(val)
    return v


def differences(x: np.ndarray, exp: dict, layout: dict, geo: Geometry, tol: float = 1e-5) -> list:
    """Compare decoded tokens with the expectation; returns a list of problems."""
    n_hexes = geo.n
    header = layout["header"]
    feats = layout_features(layout)
    names = [t["name"] for t in layout["types"]]
    width = x.shape[1] - header
    anchors = {a[0]: a[1] for a in layout["anchors"]}
    problems = []

    def cmp(tag, got, kind, want):
        v = vectorize(want, feats[kind], width)
        bad = np.flatnonzero(np.abs(got[header:] - v) > tol)
        if bad.size:
            inv = {o + i: f"{n}[{i}]" for n, (o, w) in feats[kind].items() for i in range(w)}
            problems.append(f"{tag}: " + ", ".join(f"{inv.get(int(b), b)} got {got[header + b]:.5f} want {v[b]:.5f}"
                                                   for b in bad[:4]))

    kinds = x[:, 3].astype(int)
    by = {name: x[kinds == i] for i, name in enumerate(names)}
    if len(by["global"]) != 1:
        problems.append("one global token expected")
    else:
        cmp("global", by["global"][0], "global", exp["global"])
    if len(by["player"]) != len(exp["player"]):
        problems.append("player token count")
    for i, (t, want) in enumerate(zip(by["player"], exp["player"])):
        cmp(f"player {i}", t, "player", want)
    slots = {int(t[2]) - anchors["slot"]: t for t in by["slot"]}
    if sorted(slots) != sorted(exp["slot"]):
        problems.append(f"slots {sorted(slots)}")
    for s, want in exp["slot"].items():
        if s in slots:
            cmp(f"slot {s}", slots[s], "slot", want)
    market = {int(t[1]): t for t in by["card"] if t[2] > 0}
    held = {}
    for t in by["card"]:
        if t[2] == 0:
            o, w = feats["card"]["holder_seat"]
            held[(int(np.argmax(t[header + o:header + o + w])), int(t[1]))] = t
    if sorted(market) != sorted(exp["market"]) or sorted(held) != sorted(exp["held"]):
        problems.append(f"cards market {sorted(market)} held {sorted(held)}")
    for cid, want in exp["market"].items():
        if cid in market:
            if int(market[cid][2]) != anchors["market_card"] + cid - 1:
                problems.append(f"market card {cid} anchor")
            cmp(f"market card {cid}", market[cid], "card", want)
    for key, want in exp["held"].items():
        if key in held:
            cmp(f"held card {key}", held[key], "card", want)
    cells = {int(t[2]) - anchors["cell"]: t for t in by["cell"]}
    if sorted(cells) != list(range(n_hexes)):
        problems.append("cell anchors")
    for h, want in exp["cell"].items():
        t = cells.get(h)
        if t is None:
            continue
        if not (t[4] == 1 and t[1] == 0 and (t[5], t[6]) == geo.axial[h]):
            problems.append(f"cell {h} header")
        cmp(f"cell {h}", t, "cell", want)
    # Opponent cells carry no anchor: compare as multisets (rows sorted on a
    # coarse key, then compared with the tolerance).
    def canonical(rows):
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, width)
        return rows[np.lexsort(np.round(rows, 3).T[::-1])]
    want_opp = [vectorize(f, feats["opp_cell"], width) for f in exp["opp_cell"]]
    got_opp = by["opp_cell"][:, header:]
    if len(got_opp) != len(want_opp) or (
            want_opp and np.abs(canonical(got_opp) - canonical(want_opp)).max() > tol):
        problems.append("opponent cells differ")
    if len(by["opp_cell"]) and (by["opp_cell"][:, 1:3].any() or by["opp_cell"][:, 4:7].any()):
        problems.append("opponent cells must carry no entity, anchor or position")
    cubes = {}
    for t in by["cube"]:
        rel = int(t[2]) - anchors["cube"]
        cubes[(rel // 32, rel % 32 + 1)] = t
        if int(t[1]) != rel % 32 + 1 or t[4] != 1 or (t[5], t[6]) != geo.axial[rel // 32]:
            problems.append(f"cube token {rel} header")
    if sorted(cubes) != sorted(exp["cube"]):
        problems.append(f"cube tokens {sorted(cubes)} vs {sorted(exp['cube'])}")
    for key, want in exp["cube"].items():
        if key in cubes:
            cmp(f"cube {key}", cubes[key], "cube", want)
    return problems


# ---- Pulse (cards 33..42), D6 (rotation + reflection) & 1248-action Mix reference ----

D6_TRANSFORMS = (
    (1, 0, 0, 1),    # rot0
    (0, -1, 1, 1),   # rot60
    (-1, -1, 1, 0),  # rot120
    (-1, 0, 0, -1),  # rot180
    (0, 1, -1, -1),  # rot240
    (1, 1, -1, 0),   # rot300
    (0, 1, 1, 0),    # mirror+rot0: (q,r)->(r,q) then rot0
    (-1, 0, 1, 1),   # mirror+rot60
    (-1, -1, 0, 1),  # mirror+rot120
    (0, -1, -1, 0),  # mirror+rot180
    (1, 0, -1, -1),  # mirror+rot240
    (1, 1, 0, -1),   # mirror+rot300
)


@lru_cache(maxsize=1)
def all_cards() -> dict[int, dict]:
    raw = json.loads((ROOT / "games/harmonies/animal_cards.json").read_text(encoding="utf-8"))
    out = {}
    for is_pulse, group in ((False, raw["cards"]), (True, raw.get("pulse_cards", []))):
        for c in group:
            pieces = [
                (tuple(p["offset"]), tuple(t for t in range(13) if satisfies(t, p["levels"])))
                for p in c["pattern"]
            ]
            out[c["id"]] = dict(
                id=c["id"],
                animal=c["animal"],
                animal_zh=c.get("animal_zh", ""),
                habitat=c["habitat"],
                is_pulse=is_pulse,
                pieces=pieces,
                anchor=c["anchor_index"],
                scores=list(c["scores"]),
            )
    return out


def placements_with_group(geo: Geometry, cid: int, *, allow_mirror: bool = True) -> list[tuple[int, list[int]]]:
    """All in-bounds (anchor_hex, [hex_per_piece]) under D6 (12) or C6 (6) transforms."""
    card = all_cards()[cid]
    xforms = D6_TRANSFORMS if allow_mirror else D6_TRANSFORMS[:6]
    anc_off = card["pieces"][card["anchor"]][0]
    out = []
    for a in range(geo.n):
        ax_q, ax_r = geo.axial[a]
        for m00, m01, m10, m11 in xforms:
            aq = m00 * anc_off[0] + m01 * anc_off[1]
            ar = m10 * anc_off[0] + m11 * anc_off[1]
            hexes = []
            for off, _ in card["pieces"]:
                q = m00 * off[0] + m01 * off[1]
                r = m10 * off[0] + m11 * off[1]
                hexes.append(geo.cell.get((ax_q + q - aq, ax_r + r - ar), -1))
            if -1 not in hexes:
                out.append((a, hexes))
    return out


def canonical_placement_specs(geo: Geometry, cid: int, *, allow_mirror: bool = True) -> set[tuple]:
    """Deduplicated canonical placement signatures: (anchor_hex, sorted((hex, targets), ...))."""
    card = all_cards()[cid]
    specs = set()
    for a, hexes in placements_with_group(geo, cid, allow_mirror=allow_mirror):
        sig = tuple(sorted((h, targets) for (_, targets), h in zip(card["pieces"], hexes)))
        specs.add((a, sig))
    return specs


@lru_cache(maxsize=256)
def _cached_d6_by_anchor(columns_key: tuple[tuple[int, ...], ...], cid: int) -> dict[int, list[list[tuple[int, tuple[int, ...]]]]]:
    geo = Geometry([list(c) for c in columns_key])
    card = all_cards()[cid]
    by_anc: dict[int, list[list[tuple[int, tuple[int, ...]]]]] = {h: [] for h in range(geo.n)}
    for a, hexes in placements_with_group(geo, cid, allow_mirror=True):
        by_anc[a].append([(h, targets) for (_, targets), h in zip(card["pieces"], hexes)])
    return by_anc


def card_matches_at_d6(geo: Geometry, tt: list[int], ha: list[int], cid: int, anchor_hex: int,
                       columns_key: tuple[tuple[int, ...], ...] | None = None) -> bool:
    if anchor_hex < 0 or anchor_hex >= geo.n or ha[anchor_hex]:
        return False
    if columns_key is not None:
        return any(
            all(tt[h] in targets for h, targets in reqs)
            for reqs in _cached_d6_by_anchor(columns_key, cid)[anchor_hex]
        )
    card = all_cards()[cid]
    for a, hexes in placements_with_group(geo, cid, allow_mirror=True):
        if a != anchor_hex:
            continue
        if all(tt[h] in targets for (_, targets), h in zip(card["pieces"], hexes)):
            return True
    return False


def encode_action_ref(kind: str, *, side: str = "B", use_mix_actions: bool = True,
                      slot: int = 0, card_id: int = 1, hex_id: int = 0, colour: int = 1) -> int:
    if kind == "select_slot":
        return slot
    if kind == "take_card":
        if card_id <= 32:
            return 5 + (card_id - 1)
        assert use_mix_actions, "Pulse cards require use_mix_actions=True"
        return 988 + (card_id - 33)
    if kind == "place_token":
        return 37 + hex_id * 6 + (colour - 1)
    if kind == "place_cube":
        if use_mix_actions:
            if card_id <= 32:
                return 187 + hex_id * 32 + (card_id - 1)
            return 998 + hex_id * 10 + (card_id - 33)
        base = 187 if side == "B" else 175
        return base + hex_id * 32 + (card_id - 1)
    if kind == "end_turn":
        if use_mix_actions:
            return 987
        return 987 if side == "B" else 911
    raise ValueError(f"unknown action kind {kind!r}")


def legal_actions_ref(sd: dict, *, use_mix_actions: bool | None = None) -> list[int]:
    """Independent rulebook legal-action generator supporting {A,B} x {Base 32, Pulse 42}."""
    if sd["is_terminal"]:
        return []
    if use_mix_actions is None:
        use_mix_actions = "take_pulse_card" in sd.get("action_layout", {})
    side = sd["board_side"]
    cols_key = tuple(tuple(c) for c in sd["board_columns"])
    geo = Geometry(sd["board_columns"])
    cur = sd["current_player"]
    pl = sd["players"][cur]
    tt, ha = pl["tower_type"], pl["has_animal"]

    if not sd["turn_started"]:
        acts = [
            encode_action_ref("select_slot", side=side, use_mix_actions=use_mix_actions, slot=s)
            for s, row in enumerate(sd["central_board_counts"])
            if sum(row) > 0
        ]
        return sorted(acts)

    acts = []
    # 1. place_token for any available colour in selected_tokens
    sel = sd["selected_tokens"]
    for h in range(geo.n):
        if ha[h]:
            continue
        for c in range(1, 7):
            if sel[c - 1] > 0 and transition(tt[h], c) >= 0:
                acts.append(encode_action_ref(
                    "place_token", side=side, use_mix_actions=use_mix_actions, hex_id=h, colour=c
                ))

    # 2. take_card (at most once per turn, if an empty hand slot exists)
    if not sd["took_card_this_turn"] and any(cid == 0 for cid in pl["held_cards"]):
        seen_cids = set()
        for cid in sd["animal_market"]:
            if cid > 0 and cid not in seen_cids:
                seen_cids.add(cid)
                acts.append(encode_action_ref(
                    "take_card", side=side, use_mix_actions=use_mix_actions, card_id=cid
                ))

    # 3. place_cube for any held card whose D6 pattern is satisfied at an animal-free anchor
    for slot_idx, cid in enumerate(pl["held_cards"]):
        if cid <= 0 or pl["cube_remaining"][slot_idx] <= 0:
            continue
        for h in range(geo.n):
            if card_matches_at_d6(geo, tt, ha, cid, h, cols_key):
                acts.append(encode_action_ref(
                    "place_cube", side=side, use_mix_actions=use_mix_actions, hex_id=h, card_id=cid
                ))

    # 4. end_turn when selected_tokens is empty (or no legal place_token exists for remaining tokens)
    has_place_token = any(
        not ha[h] and sel[c - 1] > 0 and transition(tt[h], c) >= 0
        for h in range(geo.n) for c in range(1, 7)
    )
    if sum(sel) == 0 or not has_place_token:
        acts.append(encode_action_ref("end_turn", side=side, use_mix_actions=use_mix_actions))

    return sorted(acts)


def compute_winner_ref(sd: dict) -> tuple[list[int], int]:
    """Return (total_scores_per_seat, winner_or_minus1) per rulebook tie-breaker (animal cubes on board)."""
    geo = Geometry(sd["board_columns"])
    side = sd["board_side"]
    totals = []
    ranked = []
    for p, pl in enumerate(sd["players"]):
        lsc = sum(landscape(geo, pl["tower_type"], side))
        asc = pl["animal_score"]
        tot = asc + lsc
        totals.append(tot)
        ranked.append((tot, sum(pl["has_animal"]), p))
    best_key = max(r[:2] for r in ranked)
    top = [r[2] for r in ranked if r[:2] == best_key]
    return totals, (top[0] if len(top) == 1 else -1)


def decode_mix_action_ref(a: int) -> dict:
    if 0 <= a < 5:
        return {"kind": "select_slot", "slot": a}
    if 5 <= a < 37:
        return {"kind": "take_card", "card_id": a - 5 + 1}
    if 37 <= a < 187:
        rel = a - 37
        return {"kind": "place_token", "hex_id": rel // 6, "colour": rel % 6 + 1}
    if 187 <= a < 987:
        rel = a - 187
        return {"kind": "place_cube", "hex_id": rel // 32, "card_id": rel % 32 + 1}
    if a == 987:
        return {"kind": "end_turn"}
    if 988 <= a < 998:
        return {"kind": "take_card", "card_id": 33 + (a - 988)}
    if 998 <= a < 1248:
        rel = a - 998
        return {"kind": "place_cube", "hex_id": rel // 10, "card_id": 33 + (rel % 10)}
    raise ValueError(f"invalid mix action {a}")


class ReferenceMixShadow:
    """Independent Python state shadow for full-game differential testing against C++ HarmoniesMix."""

    def __init__(self, init_sd: dict):
        import copy
        self.sd = copy.deepcopy(init_sd)
        self.geo = Geometry(self.sd["board_columns"])
        self.side = self.sd["board_side"]
        self.pulse = bool(self.sd.get("pulse_enabled", False))
        self.max_cid = 42 if self.pulse else 32
        self._verify_invariants(init_sd)

    def _verify_invariants(self, cpp_sd: dict):
        assert cpp_sd["board_side"] == self.side
        assert bool(cpp_sd.get("pulse_enabled", False)) == self.pulse
        assert cpp_sd["current_player"] == self.sd["current_player"]
        assert cpp_sd["is_terminal"] == self.sd["is_terminal"]
        assert cpp_sd["winner"] == self.sd["winner"]
        assert cpp_sd["turn_started"] == self.sd["turn_started"]
        assert cpp_sd["took_card_this_turn"] == self.sd["took_card_this_turn"]
        assert cpp_sd["end_triggered"] == self.sd["end_triggered"]
        assert list(cpp_sd["selected_tokens"]) == list(self.sd["selected_tokens"])
        assert [list(r) for r in cpp_sd["central_board_counts"]] == [list(r) for r in self.sd["central_board_counts"]]
        assert list(cpp_sd["animal_market"]) == list(self.sd["animal_market"])
        assert list(cpp_sd["completed_cards"]) == list(self.sd["completed_cards"])
        for p, (cp, sp) in enumerate(zip(cpp_sd["players"], self.sd["players"])):
            assert list(cp["tower_type"]) == list(sp["tower_type"]), f"seat {p} tower_type"
            assert list(cp["has_animal"]) == list(sp["has_animal"]), f"seat {p} has_animal"
            assert list(cp["held_cards"]) == list(sp["held_cards"]), f"seat {p} held_cards"
            assert list(cp["cube_remaining"]) == list(sp["cube_remaining"]), f"seat {p} cube_remaining"
            assert list(cp["cube_initial"]) == list(sp["cube_initial"]), f"seat {p} cube_initial"
            assert cp["space_remaining"] == sp["space_remaining"] == sum(1 for t in sp["tower_type"] if t == 0)
            lsc = sum(landscape(self.geo, sp["tower_type"], self.side))
            assert cp["landscape_score"] == sp["landscape_score"] == lsc
            assert cp["animal_score"] == sp["animal_score"]
            assert cp["score"] == sp["animal_score"] + lsc

    def legal_actions(self) -> list[int]:
        return legal_actions_ref(self.sd, use_mix_actions=True)

    def step_and_verify(self, action: int, after_cpp_sd: dict):
        info = decode_mix_action_ref(action)
        kind = info["kind"]
        cur = self.sd["current_player"]
        pl = self.sd["players"][cur]

        if kind == "select_slot":
            sl = info["slot"]
            for c in range(6):
                self.sd["selected_tokens"][c] += self.sd["central_board_counts"][sl][c]
                self.sd["central_board_counts"][sl][c] = 0
            self.sd["turn_started"] = True
            self._verify_invariants(after_cpp_sd)
            return

        if kind == "place_token":
            h, col = info["hex_id"], info["colour"]
            old_t = pl["tower_type"][h]
            new_t = transition(old_t, col)
            assert new_t >= 0 and not pl["has_animal"][h]
            pl["tower_type"][h] = new_t
            self.sd["selected_tokens"][col - 1] -= 1
            if old_t == 0:
                pl["space_remaining"] -= 1
                if pl["space_remaining"] <= 2:
                    self.sd["end_triggered"] = True
            pl["landscape_score"] = sum(landscape(self.geo, pl["tower_type"], self.side))
            pl["score"] = pl["animal_score"] + pl["landscape_score"]
            self._verify_invariants(after_cpp_sd)
            return

        if kind == "take_card":
            cid = info["card_id"]
            assert 1 <= cid <= self.max_cid
            mslot = self.sd["animal_market"].index(cid)
            hslot = pl["held_cards"].index(0)
            ncubes = len(all_cards()[cid]["scores"])
            pl["held_cards"][hslot] = cid
            pl["cube_initial"][hslot] = ncubes
            pl["cube_remaining"][hslot] = ncubes
            self.sd["animal_market"][mslot] = 0
            self.sd["took_card_this_turn"] = True
            self._verify_invariants(after_cpp_sd)
            return

        if kind == "place_cube":
            h, cid = info["hex_id"], info["card_id"]
            assert card_matches_at_d6(self.geo, pl["tower_type"], pl["has_animal"], cid, h)
            hslot = pl["held_cards"].index(cid)
            pl["has_animal"][h] = 1
            pl["cube_remaining"][hslot] -= 1
            placed = pl["cube_initial"][hslot] - pl["cube_remaining"][hslot]
            sc = all_cards()[cid]["scores"]
            pl["animal_score"] += sc[placed - 1] - (sc[placed - 2] if placed >= 2 else 0)
            pl["score"] = pl["animal_score"] + pl["landscape_score"]
            if pl["cube_remaining"][hslot] == 0:
                pl["held_cards"][hslot] = 0
                pl["cube_initial"][hslot] = 0
                self.sd["completed_cards"][cid - 1] = 1
            if pl["space_remaining"] <= 2:
                self.sd["end_triggered"] = True
            self._verify_invariants(after_cpp_sd)
            return

        # Stochastic END_TURN: verify refill conservation, end trigger, turn rotation & winner
        assert kind == "end_turn"
        old_pouch = list(self.sd["pouch_counts"])
        old_deck = list(self.sd["animal_deck"])
        pouch_rem = sum(old_pouch)
        drawn_tokens = [0] * 6
        for sl in range(5):
            if sum(self.sd["central_board_counts"][sl]) > 0:
                assert list(after_cpp_sd["central_board_counts"][sl]) == list(self.sd["central_board_counts"][sl])
            else:
                if pouch_rem < 3:
                    self.sd["end_triggered"] = True
                got = list(after_cpp_sd["central_board_counts"][sl])
                assert sum(got) == min(3, pouch_rem)
                pouch_rem -= sum(got)
                for c in range(6):
                    drawn_tokens[c] += got[c]
                self.sd["central_board_counts"][sl] = got
        assert [old_pouch[c] - drawn_tokens[c] for c in range(6)] == list(after_cpp_sd["pouch_counts"])
        self.sd["pouch_counts"] = list(after_cpp_sd["pouch_counts"])

        deck_rem = sum(old_deck[:self.max_cid])
        for sl in range(5):
            if self.sd["animal_market"][sl] != 0:
                assert after_cpp_sd["animal_market"][sl] == self.sd["animal_market"][sl]
            elif deck_rem > 0:
                ncid = after_cpp_sd["animal_market"][sl]
                assert 1 <= ncid <= self.max_cid and old_deck[ncid - 1] == 1 and after_cpp_sd["animal_deck"][ncid - 1] == 0
                old_deck[ncid - 1] = 0
                deck_rem -= 1
                self.sd["animal_market"][sl] = ncid
            else:
                assert after_cpp_sd["animal_market"][sl] == 0
        assert list(after_cpp_sd["animal_deck"]) == old_deck
        self.sd["animal_deck"] = old_deck
        self.sd["animal_deck_count"] = after_cpp_sd["animal_deck_count"]
        assert self.sd["animal_deck_count"] == sum(old_deck)

        self.sd["turn_started"] = False
        self.sd["took_card_this_turn"] = False
        self.sd["selected_tokens"] = [0] * 6
        for p2 in self.sd["players"]:
            p2["landscape_score"] = sum(landscape(self.geo, p2["tower_type"], self.side))
            p2["score"] = p2["animal_score"] + p2["landscape_score"]
        nxt = (cur + 1) % self.sd["num_players"]
        self.sd["current_player"] = nxt
        if self.sd["end_triggered"] and nxt == self.sd["first_player"]:
            self.sd["is_terminal"] = True
            _, self.sd["winner"] = compute_winner_ref(self.sd)
        self._verify_invariants(after_cpp_sd)


