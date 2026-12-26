#!/usr/bin/env python3
"""Generate Terraforming Mars static database (tm_data.h, tm_data.cpp, card_map_manifest.json).

Reads:
  - oss_dump.json (from Terraforming Mars OSS TypeScript engine)
  - /tmp/tm_oss_ref/bga-mars/misc/cards_material.csv
  - /tmp/tm_oss_ref/bga-mars/misc/map_material.csv
  - /tmp/tm_oss_ref/bga-mars/material.inc.php
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TM_DIR = HERE.parent
OSS_DUMP = HERE / "oss_dump.json"
BGA_CARDS_CSV = Path("/tmp/tm_oss_ref/bga-mars/misc/cards_material.csv")
BGA_MAP_CSV = Path("/tmp/tm_oss_ref/bga-mars/misc/map_material.csv")
BGA_MAT_PHP = Path("/tmp/tm_oss_ref/bga-mars/material.inc.php")

OUT_H = TM_DIR / "tm_data.h"
OUT_CPP = TM_DIR / "tm_data.cpp"
OUT_MANIFEST = HERE / "card_map_manifest.json"

TAGS_ORDER = [
    ("building", "kTagBuilding"),
    ("space", "kTagSpace"),
    ("science", "kTagScience"),
    ("power", "kTagPower"),
    ("earth", "kTagEarth"),
    ("jovian", "kTagJovian"),
    ("plant", "kTagPlant"),
    ("microbe", "kTagMicrobe"),
    ("animal", "kTagAnimal"),
    ("city", "kTagCity"),
    ("event", "kTagEvent"),
    ("wild", "kTagWild"),
]
TAG_IDX = {name: i for i, (name, _) in enumerate(TAGS_ORDER)}

STD_RES_MAP = {
    "megacredits": ("kStdMC", 0),
    "steel": ("kStdSteel", 1),
    "titanium": ("kStdTitanium", 2),
    "plants": ("kStdPlant", 3),
    "energy": ("kStdEnergy", 4),
    "heat": ("kStdHeat", 5),
}

RES_TYPE_MAP = {
    None: "kResNone",
    "Microbe": "kResMicrobe",
    "Animal": "kResAnimal",
    "Science": "kResScience",
    "Fighter": "kResFighter",
    "Floater": "kResFloater",
}

CARD_TYPE_MAP = {
    "automated": "kAutomated",
    "active": "kActive",
    "event": "kEvent",
}

# Opponent production changes from custom bespokePlay cards not encoded in behavior.decreaseAnyProduction.
EXTRA_OPP_PROD = {
    2: ("titanium", -1),    # Asteroid Mining Consortium
    61: ("steel", -1),      # Great Escarpment Consortium
    125: ("megacredits", -2),  # Hackers
    160: ("energy", -1),    # Power Supply Consortium
    201: ("energy", -1),    # Energy Tapping
}

# Self production/resource deltas from bespokePlay cards not encoded in OSS static behavior.
EXTRA_SELF_PROD = {
    2: {"titanium": 1},     # Asteroid Mining Consortium
    61: {"steel": 1},       # Great Escarpment Consortium
    160: {"energy": 1},     # Power Supply Consortium
    201: {"energy": 1},     # Energy Tapping
}

EXTRA_SELF_RES = {
    122: {"plants": -1},    # Moss
    146: {"plants": -2},    # Nitrophilic Moss
    190: {"heat": -5},      # Local Heat Trapping
}

EXTRA_OCEAN_CARDS = {188}  # Flooding

# Axial 6 directions: NW(0,-1), NE(+1,-1), E(+1,0), SE(0,+1), SW(-1,+1), W(-1,0)
AXIAL_DIRS = [(0, -1), (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0)]


def c_str(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def norm_name(s: str) -> str:
    s = s.lower().strip().replace("’", "'")
    s = re.sub(r"[^a-z0-9]", "", s)
    aliases = {
        "ceosfavouriteproject": "ceosfavoriteproject",
        "beginnercorp": "beginnercorporation",
        "biolabs": "biolab",
        "excentricsponsor": "eccentricsponsor",
    }
    return aliases.get(s, s)


def parse_bga_cards():
    proj = {}
    pre_proj = {}
    preludes = {}
    corp = {}
    mode = None
    for line in BGA_CARDS_CSV.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#project cards"):
            mode = "proj"
            continue
        if s.startswith("#prelude deck"):
            mode = "prelude"
            continue
        if s.startswith("#set type=card main prelude_main"):
            mode = "pre_proj"
            continue
        if s.startswith("#set id=card_main_{num}@m2"):
            mode = "skip"
            continue
        if s.startswith("#corp cards"):
            mode = "corp"
            continue
        if s.startswith("#colonies"):
            mode = "other"
            continue
        if s.startswith("#") or s.startswith("num|"):
            continue
        parts = line.split("|")
        if len(parts) < 12:
            continue
        key = parts[0].strip()
        if mode == "proj" and key.isdigit():
            num = int(key)
            if 1 <= num <= 208:
                proj[num] = parts
        elif mode == "pre_proj" and key.startswith("P") and key[1:].isdigit():
            pre_proj[key] = parts
        elif mode == "prelude" and key.startswith("P") and key[1:].isdigit():
            preludes[key] = parts
        elif mode == "corp" and key.isdigit():
            num = int(key)
            if (1 <= num <= 13) or (19 <= num <= 23):
                corp[num] = parts
    assert len(proj) == 208, f"Expected 208 BGA project cards, got {len(proj)}"
    assert len(pre_proj) == 7, f"Expected 7 BGA prelude project cards, got {len(pre_proj)}"
    assert len(preludes) == 35, f"Expected 35 BGA preludes, got {len(preludes)}"
    assert len(corp) == 18, f"Expected 18 BGA corp cards, got {len(corp)}"
    return proj, pre_proj, preludes, corp


MAP_SPECS = [
    (0, "tharsis", "Tharsis", "@m0", "kMapTharsis"),
    (1, "elysium", "Elysium", "@m1", "kMapElysium"),
    (2, "hellas", "Hellas", "@m2", "kMapHellas"),
    (3, "vastitas_borealis", "Vastitas Borealis", "@m3", "kMapVastitas"),
]


def parse_bga_maps():
    maps = {"tharsis": [], "elysium": [], "hellas": [], "vastitas_borealis": []}
    cur = None
    reserved = 0
    inspace = 0
    for line in BGA_MAP_CSV.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#tharsis"):
            cur = "tharsis"
            continue
        if s.startswith("#Hellas"):
            cur = "hellas"
            continue
        if s.startswith("#Elysium"):
            cur = "elysium"
            continue
        if s.startswith("#Vastitas"):
            cur = "vastitas_borealis"
            continue
        if s.startswith("#Amazonis"):
            cur = None
            continue
        if cur is None:
            continue
        if s.startswith("#set reserved="):
            val = s.split("=", 1)[1]
            reserved = int(val) if val else 0
            continue
        if s.startswith("#set inspace="):
            val = s.split("=", 1)[1]
            inspace = int(val) if val else 0
            continue
        if s.startswith("#") or s.startswith("x|y|"):
            continue
        parts = s.split("|")
        maps[cur].append({
            "x": int(parts[0]),
            "y": int(parts[1]),
            "r": parts[2] if len(parts) > 2 else "",
            "name": parts[3] if len(parts) > 3 else "",
            "ocean": int(parts[4]) if len(parts) > 4 and parts[4].strip() else 0,
            "reserved": reserved,
            "inspace": inspace,
        })
    for k, v in maps.items():
        assert len(v) == 64, f"Expected 64 BGA {k} hexes, got {len(v)}"
    return maps


def parse_bga_bonus(r_str: str):
    # steel, titanium, plant, card, heat, ocean, temp, place_cost_mc
    res = [0, 0, 0, 0, 0, 0, 0, 0]
    if not r_str:
        return tuple(res)
    for tok in r_str.split(","):
        tok = tok.strip()
        if tok == "w+6nm":
            res[5] += 1
            res[7] += 6
            continue
        if tok == "t+4nm":
            res[6] += 1
            res[7] += 4
            continue
        n = 1
        while tok and tok[0].isdigit():
            n = int(tok[0])
            tok = tok[1:]
        if tok == "s":
            res[0] += n
        elif tok == "u":
            res[1] += n
        elif tok == "p":
            res[2] += n
        elif tok == "draw":
            res[3] += n
        elif tok == "h":
            res[4] += n
        else:
            raise ValueError(f"Unknown bonus token {tok!r}")
    return tuple(res)


def parse_oss_bonus(bonus_list):
    # OSS SpaceBonus: 0=TITANIUM, 1=STEEL, 2=PLANT, 3=DRAW_CARD, 4=HEAT, 5=OCEAN, 16=DELEGATE, 18=TEMPERATURE
    res = [0, 0, 0, 0, 0, 0, 0, 0]
    delegate_bonus = False
    for b in bonus_list:
        if b == 1:
            res[0] += 1
        elif b == 0:
            res[1] += 1
        elif b == 2:
            res[2] += 1
        elif b == 3:
            res[3] += 1
        elif b == 4:
            res[4] += 1
        elif b == 5:
            res[5] += 1
        elif b == 18:
            res[6] += 1
        elif b == 16:
            delegate_bonus = True
        else:
            raise ValueError(f"Unknown OSS bonus {b}")
    return tuple(res), delegate_bonus


def decode_req(bga_id: int, c):
    reqs = c["requirements"]
    if bga_id == 190:  # Local Heat Trapping requires 5 heat in reserve
        return ("kReqMinResource", 5, "kStdHeat", False)
    if not reqs:
        return ("kReqNone", 0, "0", False)
    if len(reqs) > 1:
        assert bga_id == 135, f"Unexpected multi-req card {bga_id}: {reqs}"
        return ("kReqSpecial", 1, "0", False)
    r = reqs[0]
    is_max = bool(r.get("max", False))
    all_p = bool(r.get("all", False))
    if "temperature" in r:
        return ("kReqMaxTemp" if is_max else "kReqMinTemp", int(r["temperature"]), "0", False)
    if "oxygen" in r:
        return ("kReqMaxOxy" if is_max else "kReqMinOxy", int(r["oxygen"]), "0", False)
    if "oceans" in r:
        return ("kReqMaxOcean" if is_max else "kReqMinOcean", int(r["oceans"]), "0", False)
    if "tag" in r:
        cnt = int(r.get("count", 1))
        tag_enum = TAG_IDX[r["tag"]]
        return ("kReqMinTag", cnt, f"kTag{r['tag'].capitalize()}", False)
    if "production" in r:
        cnt = int(r.get("count", 1))
        res_enum, _ = STD_RES_MAP[r["production"]]
        return ("kReqMinProd", cnt, res_enum, False)
    if "cities" in r:
        return ("kReqMinCities", int(r["cities"]), "0", all_p)
    if "greeneries" in r:
        return ("kReqMinGreeneries", int(r["greeneries"]), "0", all_p)
    raise ValueError(f"Unhandled req for {bga_id}: {reqs}")


def decode_vp(bga_id: int, c):
    v = c["victoryPoints"]
    if isinstance(v, int):
        return ("kVpStatic", v, 1, "0", False)
    if v == "special":
        assert bga_id == 5, f"Unexpected special VP card: {c}"
        return ("kVpSpecial", 3, 1, "0", False)
    if isinstance(v, dict):
        if "resourcesHere" in v:
            each = int(v.get("each", 1))
            per = int(v.get("per", 1))
            return ("kVpPerRes", each, per, "0", False)
        if "tag" in v:
            assert v["tag"] == "jovian", f"Unexpected tag VP: {v}"
            return ("kVpPerJovian", 1, 1, "kTagJovian", False)
        if "oceans" in v and "nextToThis" in v:
            return ("kVpPerOceanAdj", 1, 1, "0", False)
        if "cities" in v and "nextToThis" in v:
            return ("kVpAdjCity", 1, 1, "0", False)
        if "cities" in v and "per" in v:
            return ("kVpPerCity", 1, int(v["per"]), "0", bool(v.get("all", False)))
    raise ValueError(f"Unhandled VP for {c['cardNumber']}: {v}")


def build_card_entry(card_id: int, bga_id: int, bga_code: str, bp, oc):
    assert norm_name(bp[1]) == norm_name(oc["name"]), f"Name mismatch {bga_code}: {bp[1]} vs {oc['name']}"
    bga_type = {"1": "automated", "2": "active", "3": "event"}[bp[2]]
    assert bga_type == oc["type"], f"Type mismatch {bga_code}"
    assert int(bp[6]) == int(oc["cost"]), f"Cost mismatch {bga_code}"
    is_ce = (oc["module"] == "corpera")
    is_pre = (oc["module"] == "prelude")
    if is_pre:
        assert bp[10] == "Prelude", f"Prelude card mismatch {bga_code}"
    else:
        assert is_ce == (bp[10] == "Corporate"), f"CE mismatch {bga_code}"

    # Tags
    tag_counts = [0] * len(TAGS_ORDER)
    for t in oc["tags"]:
        tag_counts[TAG_IDX[t]] += 1
    if oc["type"] == "event":
        assert "Event" in bp[8].split(), f"Expected Event tag in BGA for {bga_id}"
        tag_counts[TAG_IDX["event"]] += 1
    else:
        assert "Event" not in bp[8].split(), f"Unexpected Event tag in BGA for {bga_id}"

    beh = oc["behavior"] or {}
    act = oc["action"] or {}

    # Production delta
    delta_prod = [0] * 6
    has_dyn_prod = False
    for k, v in (beh.get("production") or {}).items():
        _, idx = STD_RES_MAP[k]
        if isinstance(v, int):
            delta_prod[idx] += v
        else:
            has_dyn_prod = True
    for k, v in EXTRA_SELF_PROD.get(bga_id, {}).items():
        _, idx = STD_RES_MAP[k]
        delta_prod[idx] += v

    # Stock resource delta
    delta_res = [0] * 6
    has_dyn_res = False
    for k, v in (beh.get("stock") or {}).items():
        _, idx = STD_RES_MAP[k]
        if isinstance(v, int):
            delta_res[idx] += v
        else:
            has_dyn_res = True
    for k, v in EXTRA_SELF_RES.get(bga_id, {}).items():
        _, idx = STD_RES_MAP[k]
        delta_res[idx] += v

    delta_tr = int(beh.get("tr", 0))
    glob = beh.get("global") or {}
    delta_temp = int(glob.get("temperature", 0))
    delta_oxy = int(glob.get("oxygen", 0))
    ocean_val = beh.get("ocean")
    delta_ocean = 0
    if isinstance(ocean_val, dict):
        delta_ocean = int(ocean_val.get("count", 1))
    if bga_id in EXTRA_OCEAN_CARDS:
        delta_ocean = 1

    draw_val = beh.get("drawCard")
    if isinstance(draw_val, int):
        draw_cards, draw_keep = draw_val, draw_val
    elif isinstance(draw_val, dict):
        draw_cards = int(draw_val.get("count", 0))
        draw_keep = int(draw_val.get("keep", draw_cards))
    else:
        draw_cards, draw_keep = 0, 0

    # Opponent production / resource attacks
    opp_prod_type, opp_prod_amt = "kStdNone", 0
    if "decreaseAnyProduction" in beh:
        dap = beh["decreaseAnyProduction"]
        opp_prod_type = STD_RES_MAP[dap["type"]][0]
        opp_prod_amt = -int(dap["count"])
    elif bga_id in EXTRA_OPP_PROD:
        k, amt = EXTRA_OPP_PROD[bga_id]
        opp_prod_type = STD_RES_MAP[k][0]
        opp_prod_amt = amt

    opp_res_type, opp_res_amt = "kStdNone", 0
    if "removeAnyPlants" in beh:
        opp_res_type = "kStdPlant"
        opp_res_amt = -int(beh["removeAnyPlants"])

    has_action = bool(
        act or "action" in oc["methods"] or "canAct" in oc["methods"] or "bespokeCanAct" in oc["methods"]
    )

    # Discounts (persistent passive discounts; Indentured Workers #195 is one-shot)
    disc_all = disc_space = disc_earth = disc_power = disc_building = disc_science = 0
    cd = oc["cardDiscount"]
    if isinstance(cd, dict):
        amt = int(cd["amount"])
        tag = cd.get("tag")
        if tag is None:
            disc_all = amt
        elif tag == "space":
            disc_space = amt
        elif tag == "earth":
            disc_earth = amt
        elif tag == "power":
            disc_power = amt
        elif tag == "building":
            disc_building = amt
        elif tag == "science":
            disc_science = amt
        else:
            raise ValueError(f"Unhandled discount tag: {cd}")

    places_city = "city" in beh or (isinstance(beh.get("tile"), dict) and beh["tile"].get("type") == 3)
    places_greenery = "greenery" in beh
    places_special_tile = "tile" in beh or bga_id in (64, 67, 123)  # Mining Area, Mining Rights, Industrial Center
    if bga_id in (17, 120, 210):  # Noctis City, Urbanized Area, Lava Tube Settlement
        places_city = True

    has_special = bool(
        has_dyn_prod
        or has_dyn_res
        or has_action
        or oc["methods"]
        or oc["protectedResources"]
        or oc["globalParameterRequirementBonus"]
        or "or" in beh
        or "addResources" in beh
        or "addResourcesToAnyCard" in beh
        or "steelValue" in beh
        or "titaniumValue" in beh
        or "tile" in beh
        or isinstance(beh.get("ocean"), dict) and "on" in beh["ocean"]
        or isinstance(beh.get("greenery"), dict) and "on" in beh["greenery"]
        or isinstance(beh.get("city"), dict) and ("on" in beh["city"] or "space" in beh["city"])
    )

    return {
        "card_id": card_id,
        "bga_id": bga_id,
        "bga_code": bga_code,
        "oss_card_number": str(oc["cardNumber"]),
        "name": oc["name"],
        "bga_name": bp[1],
        "is_corporate_era": is_ce,
        "is_prelude_card": is_pre,
        "type": CARD_TYPE_MAP[oc["type"]],
        "type_str": oc["type"],
        "cost": int(oc["cost"]),
        "tag_counts": tag_counts,
        "req": decode_req(bga_id, oc),
        "holds_res": RES_TYPE_MAP[oc["resourceType"]],
        "holds_res_str": oc["resourceType"] or "None",
        "vp": decode_vp(bga_id, oc),
        "delta_prod": delta_prod,
        "delta_res": delta_res,
        "delta_tr": delta_tr,
        "delta_temp": delta_temp,
        "delta_oxy": delta_oxy,
        "delta_ocean": delta_ocean,
        "draw_cards": draw_cards,
        "draw_keep": draw_keep,
        "opp_prod_type": opp_prod_type,
        "opp_prod_amt": opp_prod_amt,
        "opp_res_type": opp_res_type,
        "opp_res_amt": opp_res_amt,
        "has_action": has_action,
        "discount_all": disc_all,
        "discount_space": disc_space,
        "discount_earth": disc_earth,
        "discount_power": disc_power,
        "discount_building": disc_building,
        "discount_science": disc_science,
        "places_city": places_city,
        "places_greenery": places_greenery,
        "places_special_tile": places_special_tile,
        "has_special_effect": has_special,
    }


PRELUDE_MC_DELTA = {"P02": -3, "P06": -6, "P13": -5, "P15": -5}


def build_prelude_entry(prelude_id: int, bga_code: str, bp, oc):
    assert norm_name(bp[1]) == norm_name(oc["name"]), f"Prelude mismatch {bga_code}: {bp[1]} vs {oc['name']}"
    tag_counts = [0] * len(TAGS_ORDER)
    for t in oc["tags"]:
        tag_counts[TAG_IDX[t]] += 1
    beh = oc["behavior"] or {}
    delta_prod = [0] * 6
    for k, v in (beh.get("production") or {}).items():
        delta_prod[STD_RES_MAP[k][1]] += int(v)
    delta_res = [0] * 6
    for k, v in (beh.get("stock") or {}).items():
        delta_res[STD_RES_MAP[k][1]] += int(v)
    if bga_code in PRELUDE_MC_DELTA:
        delta_res[0] += PRELUDE_MC_DELTA[bga_code]
    delta_tr = int(beh.get("tr", 0))
    glob = beh.get("global") or {}
    delta_temp = int(glob.get("temperature", 0))
    delta_oxy = int(glob.get("oxygen", 0))
    ocean_val = beh.get("ocean")
    delta_ocean = int(ocean_val.get("count", 1)) if isinstance(ocean_val, dict) else 0
    if bga_code == "P02":
        delta_ocean = 1
    draw_val = beh.get("drawCard")
    if isinstance(draw_val, int):
        draw_cards = draw_val
    elif isinstance(draw_val, dict):
        draw_cards = int(draw_val.get("count", 0))
    else:
        draw_cards = 0
    has_special = bool(
        oc["methods"]
        or "city" in beh
        or "greenery" in beh
        or isinstance(draw_val, dict)
    )
    return {
        "prelude_id": prelude_id,
        "bga_code": bga_code,
        "name": oc["name"],
        "bga_name": bp[1],
        "tag_counts": tag_counts,
        "delta_prod": delta_prod,
        "delta_res": delta_res,
        "delta_tr": delta_tr,
        "delta_temp": delta_temp,
        "delta_oxy": delta_oxy,
        "delta_ocean": delta_ocean,
        "draw_cards": draw_cards,
        "has_special": has_special,
    }


def build_corp_entry(corp_id: int, bga_id: int, bc, oc):
    assert norm_name(bc[1]) == norm_name(oc["name"]), f"Corp mismatch {bga_id}: {bc[1]} vs {oc['name']}"
    is_ce = (oc["module"] == "corpera")
    is_pre = (oc["module"] == "prelude")
    if is_pre:
        assert bc[10] == "Prelude", f"Corp Prelude mismatch {bga_id}"
    else:
        assert is_ce == (bc[10] == "Corporate"), f"Corp CE mismatch {bga_id}"
    start_mc = int(oc["startingMegaCredits"])
    if bga_id == 1:
        assert bc[3] == "42m" and start_mc == 42
    elif bga_id == 23:
        assert -int(bc[6]) == 45 and bc[3] == "3m" and start_mc == 48
    else:
        assert -int(bc[6]) == start_mc, f"Corp MC mismatch {bga_id}: {-int(bc[6])} vs {start_mc}"

    tag_counts = [0] * len(TAGS_ORDER)
    for t in oc["tags"]:
        tag_counts[TAG_IDX[t]] += 1

    beh = oc["behavior"] or {}
    start_prod = [0] * 6
    for k, v in (beh.get("production") or {}).items():
        start_prod[STD_RES_MAP[k][1]] += int(v)
    start_res = [0] * 6
    for k, v in (beh.get("stock") or {}).items():
        start_res[STD_RES_MAP[k][1]] += int(v)

    has_first = bool(oc["firstAction"] or "initialAction" in oc["methods"])
    has_active = bool(oc["action"] or "action" in oc["methods"] or "canAct" in oc["methods"])

    disc_earth = disc_power = disc_building = disc_science = 0
    cd = oc["cardDiscount"]
    if isinstance(cd, dict):
        amt = int(cd["amount"])
        tag = cd.get("tag")
        if tag == "earth":
            disc_earth = amt
        elif tag == "power":
            disc_power = amt
        elif tag == "building":
            disc_building = amt
        elif tag == "science":
            disc_science = amt
        else:
            raise ValueError(f"Unhandled corp discount tag: {cd}")

    return {
        "corp_id": corp_id,
        "bga_id": bga_id,
        "name": oc["name"],
        "bga_name": bc[1],
        "is_corporate_era": is_ce,
        "is_prelude_corp": is_pre,
        "starting_mc": start_mc,
        "starting_prod": start_prod,
        "starting_res": start_res,
        "tag_counts": tag_counts,
        "has_first_action": has_first,
        "has_active_action": has_active,
        "discount_earth": disc_earth,
        "discount_power": disc_power,
        "discount_building": disc_building,
        "discount_science": disc_science,
        "starting_draw": int(beh.get("drawCard", 0)),
        "titanium_value_bonus": int(beh.get("titaniumValue", 0)),
        "greenery_plant_discount": int(beh.get("greeneryDiscount", 0)),
    }


MAP_MILESTONES = [
    [
        ("kMsTerraformer", "Terraformer", 35),
        ("kMsMayor", "Mayor", 3),
        ("kMsGardener", "Gardener", 3),
        ("kMsBuilder", "Builder", 8),
        ("kMsPlanner", "Planner", 16),
    ],
    [
        ("kMsGeneralist", "Generalist", 1),
        ("kMsSpecialist", "Specialist", 10),
        ("kMsEcologist", "Ecologist", 4),
        ("kMsTycoon", "Tycoon", 15),
        ("kMsLegend", "Legend", 5),
    ],
    [
        ("kMsDiversifier", "Diversifier", 8),
        ("kMsTactician", "Tactician", 5),
        ("kMsPolarExplorer", "Polar Explorer", 3),
        ("kMsEnergizer", "Energizer", 6),
        ("kMsRimSettler", "Rim Settler", 3),
    ],
    [
        ("kMsAgronomist", "Agronomist", 4),
        ("kMsEngineer", "Engineer", 10),
        ("kMsSpacefarer", "Spacefarer", 4),
        ("kMsGeologist", "Geologist", 3),
        ("kMsFarmer", "Farmer", 5),
    ],
]

MAP_AWARDS = [
    [
        ("kAwLandlord", "Landlord"),
        ("kAwBanker", "Banker"),
        ("kAwScientist", "Scientist"),
        ("kAwThermalist", "Thermalist"),
        ("kAwMiner", "Miner"),
    ],
    [
        ("kAwCelebrity", "Celebrity"),
        ("kAwIndustrialist", "Industrialist"),
        ("kAwDesertSettler", "Desert Settler"),
        ("kAwEstateDealer", "Estate Dealer"),
        ("kAwBenefactor", "Benefactor"),
    ],
    [
        ("kAwCultivator", "Cultivator"),
        ("kAwMagnate", "Magnate"),
        ("kAwSpaceBaron", "Space Baron"),
        ("kAwEccentric", "Eccentric"),
        ("kAwContractor", "Contractor"),
    ],
    [
        ("kAwTraveller", "Traveller"),
        ("kAwLandscaper", "Landscaper"),
        ("kAwHighlander", "Highlander"),
        ("kAwPromoter", "Promoter"),
        ("kAwBlacksmith", "Blacksmith"),
    ],
]


def build_map(map_suffix: str, oss_board, bga_hexes, mat_php: str):
    bga_planet = sorted([h for h in bga_hexes if not h["inspace"]], key=lambda h: (h["y"], h["x"]))
    bga_space = sorted([h for h in bga_hexes if h["inspace"]], key=lambda h: (h["y"], h["x"]))
    oss_planet = [s for s in oss_board["spaces"] if s["spaceType"] != "colony"]
    assert len(bga_planet) == 61 and len(oss_planet) == 61 and len(bga_space) == 3

    qr_to_idx = {}
    for i, os in enumerate(oss_planet):
        q = os["x"] - 4 - max(0, os["y"] - 4)
        r = os["y"] - 4
        qr_to_idx[(q, r)] = i

    hexes = []
    for i, (bh, os) in enumerate(zip(bga_planet, oss_planet)):
        assert os["y"] == bh["y"] - 1 and int(os["id"]) == i + 3
        bb = parse_bga_bonus(bh["r"])
        ob, oss_del = parse_oss_bonus(os["bonus"])
        # Known BGA vs OSS swap on Vastitas Borealis bottom-right row: BGA (6,9)=Ti,(7,9)=St vs OSS St,Ti.
        if not (map_suffix == "@m3" and (bh["x"], bh["y"]) in ((6, 9), (7, 9))):
            assert bb[:7] == ob[:7], f"Bonus mismatch {map_suffix} ({bh['x']},{bh['y']}): bga={bb} oss={ob}"
        oss_bonus_diff = None
        if bb[:7] != ob[:7] or oss_del:
            keys = ("steel", "titanium", "plant", "card", "heat", "ocean", "temp")
            oss_bonus_diff = {
                "bga": {k: v for k, v in zip(keys, bb[:7]) if v},
                "oss": {k: v for k, v in zip(keys, ob[:7]) if v},
            }
            if oss_del:
                oss_bonus_diff["oss"]["delegate"] = 1
        oss_mc = int((os.get("spaceCosts") or {}).get("megacredits", 0))
        assert bb[7] == oss_mc, f"Cost mismatch {map_suffix} ({bh['x']},{bh['y']}): {bb[7]} vs {oss_mc}"
        bga_key = f"hex_{bh['x']}_{bh['y']}{map_suffix}"
        assert f"'{bga_key}'" in mat_php, f"Missing {bga_key} in material.inc.php"
        q = os["x"] - 4 - max(0, os["y"] - 4)
        r = os["y"] - 4
        nbrs = [qr_to_idx.get((q + dq, r + dr), -1) for dq, dr in AXIAL_DIRS]
        hexes.append({
            "hex_id": i,
            "bga_hex": bga_key,
            "oss_space_id": os["id"],
            "name": bh["name"],
            "is_space": False,
            "is_ocean_reserved": os["spaceType"] == "ocean",
            "is_noctis": os["id"] == oss_board["noctisCitySpaceId"],
            "is_volcanic": bool(os["volcanic"]),
            "q": q,
            "r": r,
            "neighbors": nbrs,
            "bonus_steel": bb[0],
            "bonus_titanium": bb[1],
            "bonus_plant": bb[2],
            "bonus_card": bb[3],
            "bonus_heat": bb[4],
            "bonus_ocean": bb[5],
            "bonus_temp": bb[6],
            "place_cost_mc": bb[7],
            "oss_delegate_bonus": oss_del,
            "oss_bonus_diff": oss_bonus_diff,
        })

    space_oss_map = {
        "Stanford Torus": "",
        "Phobos Space Haven": "c02",
        "Ganymede Colony": "c01",
    }
    for j, bh in enumerate(bga_space):
        idx = 61 + j
        bga_key = f"hex_{bh['x']}_{bh['y']}{map_suffix}"
        assert f"'{bga_key}'" in mat_php, f"Missing {bga_key} in material.inc.php"
        assert bh["name"] in space_oss_map, f"Unexpected space hex: {bh}"
        hexes.append({
            "hex_id": idx,
            "bga_hex": bga_key,
            "oss_space_id": space_oss_map[bh["name"]],
            "name": bh["name"],
            "is_space": True,
            "is_ocean_reserved": False,
            "is_noctis": False,
            "is_volcanic": False,
            "q": 127,
            "r": 127,
            "neighbors": [-1, -1, -1, -1, -1, -1],
            "bonus_steel": 0,
            "bonus_titanium": 0,
            "bonus_plant": 0,
            "bonus_card": 0,
            "bonus_heat": 0,
            "bonus_ocean": 0,
            "bonus_temp": 0,
            "place_cost_mc": 0,
            "oss_delegate_bonus": False,
            "oss_bonus_diff": None,
        })
    assert len(hexes) == 64
    return hexes


def render_header() -> str:
    return """#pragma once

// Static Terraforming Mars database (Base + Corporate Era + Prelude:
// 215 project cards, 35 prelude cards, 18 corporations, 4 standard 64-hex maps).
// Auto-generated by tools/gen_tm_data.py. Do not edit manually.

#include <array>
#include <cstdint>
#include <string_view>

namespace board_ai::terraformingmars {

inline constexpr int kNumProjectCards = 215;
inline constexpr int kNumPreludes = 35;
inline constexpr int kNumCorps = 18;
inline constexpr int kNumCorporations = kNumCorps;
inline constexpr int kNumMaps = 4;
inline constexpr int kNumMapHexes = 64;
inline constexpr int kNumTharsisHexes = kNumMapHexes;
inline constexpr int kNumPlanetHexes = 61;
inline constexpr int kNumMapMilestones = 5;
inline constexpr int kNumMapAwards = 5;

enum TMMapId : std::uint8_t {
  kMapTharsis = 0,
  kMapElysium = 1,
  kMapHellas = 2,
  kMapVastitas = 3,
};

enum TMTag : std::uint8_t {
  kTagBuilding = 0,
  kTagSpace = 1,
  kTagScience = 2,
  kTagPower = 3,
  kTagEarth = 4,
  kTagJovian = 5,
  kTagPlant = 6,
  kTagMicrobe = 7,
  kTagAnimal = 8,
  kTagCity = 9,
  kTagEvent = 10,  // Printed on Event cards; not counted as persistent tableau tags.
  kTagWild = 11,
  kNumTags = 12,
};

enum TMStdRes : std::uint8_t {
  kStdMC = 0,
  kStdSteel = 1,
  kStdTitanium = 2,
  kStdPlant = 3,
  kStdEnergy = 4,
  kStdHeat = 5,
  kNumStdRes = 6,
  kStdNone = 255,
};

enum class TMCardType : std::uint8_t {
  kAutomated = 0,
  kActive = 1,
  kEvent = 2,
};

enum class TMResType : std::uint8_t {
  kResNone = 0,
  kResMicrobe = 1,
  kResAnimal = 2,
  kResScience = 3,
  kResFighter = 4,
  kResFloater = 5,
};

enum class TMReqType : std::uint8_t {
  kReqNone = 0,
  kReqMinTemp,
  kReqMaxTemp,
  kReqMinOxy,
  kReqMaxOxy,
  kReqMinOcean,
  kReqMaxOcean,
  kReqMinTag,
  kReqMinProd,
  kReqMinResource,
  kReqMinCities,
  kReqMinGreeneries,
  kReqSpecial,  // #135 Advanced Ecosystems (requires >=1 Plant, >=1 Animal, >=1 Microbe tag)
};

enum class TMVpType : std::uint8_t {
  kVpStatic = 0,
  kVpPerRes,
  kVpPerTag,
  kVpPerCity,
  kVpPerCityOnMars,
  kVpPerOceanAdj,
  kVpPerJovian,
  kVpPerColony,
  kVpAdjCity,
  kVpSpecial,  // #005 Search For Life (3 VP if >=1 Science resource on card)
};

struct TMCardReq {
  TMReqType type = TMReqType::kReqNone;
  std::int16_t value = 0;       // Temp in C (-30..+8), Oxy in % (0..14), Oceans (0..9), or count
  std::uint8_t sub_type = 0;    // TMTag for kReqMinTag; TMStdRes for kReqMinProd / kReqMinResource
  bool all_players = false;
};

struct TMCardVp {
  TMVpType type = TMVpType::kVpStatic;
  std::int8_t value = 0;        // Static VP (incl. negative), or numerator (2 for Physics Complex, 3 for Search For Life)
  std::uint8_t per = 1;         // Divisor (1..4) for PerRes / PerCity
  std::uint8_t tag = 0;         // TMTag for kVpPerTag / kVpPerJovian
  bool all_players = false;     // true for #198 Immigration Shuttles
};

struct TMCardDef {
  std::uint16_t card_id;        // 0..214
  std::uint16_t bga_id;         // 1..208, 209..215 for P36..P42
  const char* name;
  bool is_corporate_era;
  bool is_prelude_card;
  TMCardType type;
  std::uint8_t cost;
  std::array<std::uint8_t, kNumTags> tag_counts;
  TMCardReq req;
  TMResType holds_res;
  TMCardVp vp;
  std::array<std::int8_t, kNumStdRes> delta_prod;
  std::array<std::int8_t, kNumStdRes> delta_res;
  std::int8_t delta_tr;
  std::int8_t delta_temp;       // Temperature steps (+1 = +2C)
  std::int8_t delta_oxy;        // Oxygen steps (+1 = +1%)
  std::int8_t delta_ocean;
  std::uint8_t draw_cards;      // Cards drawn directly (or revealed for Business Contacts / Invention Contest)
  std::uint8_t draw_keep;       // Cards kept (equals draw_cards for normal draw)
  std::uint8_t opp_delta_prod_type;  // TMStdRes or kStdNone
  std::int8_t opp_delta_prod_amt;    // Negative delta applied to chosen opponent
  std::uint8_t opp_delta_res_type;   // TMStdRes or kStdNone
  std::int8_t opp_delta_res_amt;     // Negative delta applied to chosen opponent
  bool has_action;
  std::uint8_t discount_all;
  std::uint8_t discount_space;
  std::uint8_t discount_earth;
  std::uint8_t discount_power;
  std::uint8_t discount_building;
  std::uint8_t discount_science;
  bool places_city;
  bool places_greenery;
  bool places_special_tile;
  bool has_special_effect;      // True if tm_rules needs card_id-specific trigger/choice/action logic
};

struct TMPreludeDef {
  std::uint8_t prelude_id;      // 0..34
  const char* bga_code;         // "P01".."P35"
  const char* name;
  std::array<std::uint8_t, kNumTags> tag_counts;
  std::array<std::int8_t, kNumStdRes> delta_prod;
  std::array<std::int8_t, kNumStdRes> delta_res;
  std::int8_t delta_tr;
  std::int8_t delta_temp;
  std::int8_t delta_oxy;
  std::int8_t delta_ocean;
  std::uint8_t draw_cards;
  bool has_special;
};

struct TMCorpDef {
  std::uint8_t corp_id;         // 0..17
  std::uint8_t bga_id;          // 1..13, 19..23
  const char* name;
  bool is_corporate_era;
  bool is_prelude_corp;
  std::uint8_t starting_mc;
  std::array<std::int8_t, kNumStdRes> starting_prod;
  std::array<std::int8_t, kNumStdRes> starting_res;
  std::array<std::uint8_t, kNumTags> tag_counts;
  bool has_first_action;
  bool has_active_action;
  std::uint8_t discount_earth;
  std::uint8_t discount_power;
  std::uint8_t discount_building;
  std::uint8_t discount_science;
  std::uint8_t starting_draw;          // 10 for Beginner Corporation
  std::uint8_t titanium_value_bonus;   // +1 for PhoboLog
  std::uint8_t greenery_plant_discount; // 1 for Ecoline (7 plants per greenery instead of 8)
};

struct TMHexDef {
  std::uint8_t hex_id;          // 0..60 planet hexes, 61..63 off-planet space hexes
  const char* bga_hex;          // e.g. "hex_5_1@m0"
  const char* oss_space_id;     // "03".."63", "c01", "c02", or "" (Stanford Torus)
  bool is_space;
  bool is_ocean_reserved;
  bool is_noctis;
  bool is_volcanic;
  std::int8_t q;                // Axial q (-4..+4) on planet; 127 for space hexes
  std::int8_t r;                // Axial r (-4..+4) on planet; 127 for space hexes
  std::array<std::int8_t, 6> neighbors;  // NW, NE, E, SE, SW, W; -1 if none
  std::uint8_t bonus_steel;
  std::uint8_t bonus_titanium;
  std::uint8_t bonus_plant;
  std::uint8_t bonus_card;
  std::int8_t bonus_heat;
  std::int8_t bonus_ocean;
  std::int8_t bonus_temp;
  std::int8_t place_cost_mc;
  bool oss_delegate_bonus;
};

enum class TMMilestoneKind : std::uint8_t {
  kMsTerraformer = 0,
  kMsMayor,
  kMsGardener,
  kMsBuilder,
  kMsPlanner,
  kMsGeneralist,
  kMsSpecialist,
  kMsEcologist,
  kMsTycoon,
  kMsLegend,
  kMsDiversifier,
  kMsTactician,
  kMsPolarExplorer,
  kMsEnergizer,
  kMsRimSettler,
  kMsAgronomist,
  kMsEngineer,
  kMsSpacefarer,
  kMsGeologist,
  kMsFarmer,
};

enum class TMAwardKind : std::uint8_t {
  kAwLandlord = 0,
  kAwBanker,
  kAwScientist,
  kAwThermalist,
  kAwMiner,
  kAwCelebrity,
  kAwIndustrialist,
  kAwDesertSettler,
  kAwEstateDealer,
  kAwBenefactor,
  kAwCultivator,
  kAwMagnate,
  kAwSpaceBaron,
  kAwEccentric,
  kAwContractor,
  kAwTraveller,
  kAwLandscaper,
  kAwHighlander,
  kAwPromoter,
  kAwBlacksmith,
};

struct TMMilestoneDef {
  TMMilestoneKind kind;
  const char* name;
  std::uint8_t threshold;
};

struct TMAwardDef {
  TMAwardKind kind;
  const char* name;
};

extern const TMCardDef kCards[kNumProjectCards];
extern const TMPreludeDef kPreludes[kNumPreludes];
extern const TMCorpDef kCorps[kNumCorps];
extern const TMHexDef kMaps[kNumMaps][kNumMapHexes];
inline constexpr const auto& kTharsisMap = kMaps[0];
extern const TMMilestoneDef kMapMilestones[kNumMaps][kNumMapMilestones];
extern const TMAwardDef kMapAwards[kNumMaps][kNumMapAwards];

// Lookup helpers (name lookups accept exact OSS names, case/punctuation variants, and BGA aliases).
const TMCardDef* FindCardByName(std::string_view name);
int FindCardIdByName(std::string_view name);
const TMCardDef* FindCardByBgaId(int bga_id);
int FindCardIdByBgaId(int bga_id);

const TMPreludeDef* FindPreludeByName(std::string_view name);
const TMPreludeDef* FindPreludeByCode(std::string_view bga_code);

const TMCorpDef* FindCorpByName(std::string_view name);
const TMCorpDef* FindCorpByBgaId(int bga_id);

const TMHexDef* FindHexByBgaHex(std::string_view bga_hex);
const TMHexDef* FindHexByOssSpaceId(std::string_view oss_space_id);
const TMHexDef* FindHexByOssSpaceId(int map_id, std::string_view oss_space_id);
int FindHexIdByBgaHex(std::string_view bga_hex);
int FindHexIdByOssSpaceId(std::string_view oss_space_id);
int FindHexIdByOssSpaceId(int map_id, std::string_view oss_space_id);

}  // namespace board_ai::terraformingmars
"""


def fmt_arr(vals) -> str:
    return "{" + ", ".join(str(x) for x in vals) + "}"


def fmt_bool(b: bool) -> str:
    return "true" if b else "false"


def render_cpp(cards, preludes, corps, maps_hexes) -> str:
    lines = [
        '#include "games/terraformingmars/tm_data.h"',
        "",
        "#include <algorithm>",
        "#include <cctype>",
        "#include <string>",
        "",
        "namespace board_ai::terraformingmars {",
        "",
        "const TMCardDef kCards[kNumProjectCards] = {",
    ]
    for c in cards:
        req_t, req_v, req_sub, req_all = c["req"]
        vp_t, vp_v, vp_per, vp_tag, vp_all = c["vp"]
        fields = [
            str(c["card_id"]),
            str(c["bga_id"]),
            c_str(c["name"]),
            fmt_bool(c["is_corporate_era"]),
            fmt_bool(c["is_prelude_card"]),
            f"TMCardType::{c['type']}",
            str(c["cost"]),
            fmt_arr(c["tag_counts"]),
            f"{{TMReqType::{req_t}, {req_v}, {req_sub}, {fmt_bool(req_all)}}}",
            f"TMResType::{c['holds_res']}",
            f"{{TMVpType::{vp_t}, {vp_v}, {vp_per}, {vp_tag}, {fmt_bool(vp_all)}}}",
            fmt_arr(c["delta_prod"]),
            fmt_arr(c["delta_res"]),
            str(c["delta_tr"]),
            str(c["delta_temp"]),
            str(c["delta_oxy"]),
            str(c["delta_ocean"]),
            str(c["draw_cards"]),
            str(c["draw_keep"]),
            str(c["opp_prod_type"]),
            str(c["opp_prod_amt"]),
            str(c["opp_res_type"]),
            str(c["opp_res_amt"]),
            fmt_bool(c["has_action"]),
            str(c["discount_all"]),
            str(c["discount_space"]),
            str(c["discount_earth"]),
            str(c["discount_power"]),
            str(c["discount_building"]),
            str(c["discount_science"]),
            fmt_bool(c["places_city"]),
            fmt_bool(c["places_greenery"]),
            fmt_bool(c["places_special_tile"]),
            fmt_bool(c["has_special_effect"]),
        ]
        lines.append("  {" + ", ".join(fields) + "},")
    lines.append("};")
    lines.append("")

    lines.append("const TMPreludeDef kPreludes[kNumPreludes] = {")
    for p in preludes:
        fields = [
            str(p["prelude_id"]),
            c_str(p["bga_code"]),
            c_str(p["name"]),
            fmt_arr(p["tag_counts"]),
            fmt_arr(p["delta_prod"]),
            fmt_arr(p["delta_res"]),
            str(p["delta_tr"]),
            str(p["delta_temp"]),
            str(p["delta_oxy"]),
            str(p["delta_ocean"]),
            str(p["draw_cards"]),
            fmt_bool(p["has_special"]),
        ]
        lines.append("  {" + ", ".join(fields) + "},")
    lines.append("};")
    lines.append("")

    lines.append("const TMCorpDef kCorps[kNumCorps] = {")
    for co in corps:
        fields = [
            str(co["corp_id"]),
            str(co["bga_id"]),
            c_str(co["name"]),
            fmt_bool(co["is_corporate_era"]),
            fmt_bool(co["is_prelude_corp"]),
            str(co["starting_mc"]),
            fmt_arr(co["starting_prod"]),
            fmt_arr(co["starting_res"]),
            fmt_arr(co["tag_counts"]),
            fmt_bool(co["has_first_action"]),
            fmt_bool(co["has_active_action"]),
            str(co["discount_earth"]),
            str(co["discount_power"]),
            str(co["discount_building"]),
            str(co["discount_science"]),
            str(co["starting_draw"]),
            str(co["titanium_value_bonus"]),
            str(co["greenery_plant_discount"]),
        ]
        lines.append("  {" + ", ".join(fields) + "},")
    lines.append("};")
    lines.append("")

    lines.append("const TMHexDef kMaps[kNumMaps][kNumMapHexes] = {")
    for hexes in maps_hexes:
        lines.append("  {")
        for h in hexes:
            fields = [
                str(h["hex_id"]),
                c_str(h["bga_hex"]),
                c_str(h["oss_space_id"]),
                fmt_bool(h["is_space"]),
                fmt_bool(h["is_ocean_reserved"]),
                fmt_bool(h["is_noctis"]),
                fmt_bool(h["is_volcanic"]),
                str(h["q"]),
                str(h["r"]),
                fmt_arr(h["neighbors"]),
                str(h["bonus_steel"]),
                str(h["bonus_titanium"]),
                str(h["bonus_plant"]),
                str(h["bonus_card"]),
                str(h["bonus_heat"]),
                str(h["bonus_ocean"]),
                str(h["bonus_temp"]),
                str(h["place_cost_mc"]),
                fmt_bool(h["oss_delegate_bonus"]),
            ]
            lines.append("    {" + ", ".join(fields) + "},")
        lines.append("  },")
    lines.append("};")
    lines.append("")

    lines.append("const TMMilestoneDef kMapMilestones[kNumMaps][kNumMapMilestones] = {")
    for mlist in MAP_MILESTONES:
        lines.append("  {")
        for kind, name, thresh in mlist:
            lines.append(f"    {{TMMilestoneKind::{kind}, {c_str(name)}, {thresh}}},")
        lines.append("  },")
    lines.append("};")
    lines.append("")

    lines.append("const TMAwardDef kMapAwards[kNumMaps][kNumMapAwards] = {")
    for alist in MAP_AWARDS:
        lines.append("  {")
        for kind, name in alist:
            lines.append(f"    {{TMAwardKind::{kind}, {c_str(name)}}},")
        lines.append("  },")
    lines.append("};")
    lines.append("")

    lines.append("""namespace {

std::string NormalizeLookupName(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (unsigned char ch : sv) {
    if (std::isalnum(ch)) {
      out.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  if (out == "ceosfavouriteproject") {
    return "ceosfavoriteproject";
  }
  if (out == "beginnercorp") {
    return "beginnercorporation";
  }
  if (out == "biolabs") {
    return "biolab";
  }
  if (out == "excentricsponsor") {
    return "eccentricsponsor";
  }
  return out;
}

}  // namespace

const TMCardDef* FindCardByName(std::string_view name) {
  for (const auto& c : kCards) {
    if (name == c.name) return &c;
  }
  const std::string target = NormalizeLookupName(name);
  if (target.empty()) return nullptr;
  for (const auto& c : kCards) {
    if (NormalizeLookupName(c.name) == target) return &c;
  }
  return nullptr;
}

int FindCardIdByName(std::string_view name) {
  const auto* c = FindCardByName(name);
  return c ? static_cast<int>(c->card_id) : -1;
}

const TMCardDef* FindCardByBgaId(int bga_id) {
  if (bga_id < 1 || bga_id > kNumProjectCards) return nullptr;
  return &kCards[bga_id - 1];
}

int FindCardIdByBgaId(int bga_id) {
  if (bga_id < 1 || bga_id > kNumProjectCards) return -1;
  return bga_id - 1;
}

const TMPreludeDef* FindPreludeByName(std::string_view name) {
  for (const auto& p : kPreludes) {
    if (name == p.name) return &p;
  }
  const std::string target = NormalizeLookupName(name);
  if (target.empty()) return nullptr;
  for (const auto& p : kPreludes) {
    if (NormalizeLookupName(p.name) == target) return &p;
  }
  return nullptr;
}

const TMPreludeDef* FindPreludeByCode(std::string_view bga_code) {
  for (const auto& p : kPreludes) {
    if (bga_code == p.bga_code) return &p;
  }
  return nullptr;
}

const TMCorpDef* FindCorpByName(std::string_view name) {
  for (const auto& c : kCorps) {
    if (name == c.name) return &c;
  }
  const std::string target = NormalizeLookupName(name);
  if (target.empty()) return nullptr;
  for (const auto& c : kCorps) {
    if (NormalizeLookupName(c.name) == target) return &c;
  }
  return nullptr;
}

const TMCorpDef* FindCorpByBgaId(int bga_id) {
  for (const auto& c : kCorps) {
    if (c.bga_id == bga_id) return &c;
  }
  return nullptr;
}

const TMHexDef* FindHexByBgaHex(std::string_view bga_hex) {
  for (int m = 0; m < kNumMaps; ++m) {
    for (const auto& h : kMaps[m]) {
      if (bga_hex == h.bga_hex) return &h;
    }
  }
  return nullptr;
}

const TMHexDef* FindHexByOssSpaceId(int map_id, std::string_view oss_space_id) {
  if (oss_space_id.empty() || map_id < 0 || map_id >= kNumMaps) return nullptr;
  for (const auto& h : kMaps[map_id]) {
    if (oss_space_id == h.oss_space_id) return &h;
  }
  return nullptr;
}

const TMHexDef* FindHexByOssSpaceId(std::string_view oss_space_id) {
  return FindHexByOssSpaceId(0, oss_space_id);
}

int FindHexIdByBgaHex(std::string_view bga_hex) {
  const auto* h = FindHexByBgaHex(bga_hex);
  return h ? static_cast<int>(h->hex_id) : -1;
}

int FindHexIdByOssSpaceId(int map_id, std::string_view oss_space_id) {
  const auto* h = FindHexByOssSpaceId(map_id, oss_space_id);
  return h ? static_cast<int>(h->hex_id) : -1;
}

int FindHexIdByOssSpaceId(std::string_view oss_space_id) {
  return FindHexIdByOssSpaceId(0, oss_space_id);
}

}  // namespace board_ai::terraformingmars
""")
    return "\n".join(lines)


def main():
    oss = json.loads(OSS_DUMP.read_text(encoding="utf-8"))
    bga_proj, bga_pre_proj, bga_preludes, bga_corp = parse_bga_cards()
    bga_maps = parse_bga_maps()
    mat_php = BGA_MAT_PHP.read_text(encoding="utf-8")

    oss_proj_by_code = {
        (str(int(c["cardNumber"])) if str(c["cardNumber"]).isdigit() else str(c["cardNumber"])): c
        for c in oss["projectCards"]
    }
    assert len(oss_proj_by_code) == 215
    oss_pre_by_code = {str(c["cardNumber"]): c for c in oss["preludeCards"]}
    assert len(oss_pre_by_code) == 35
    oss_corp_by_norm = {norm_name(c["name"]): c for c in oss["corpCards"]}
    assert len(oss_corp_by_norm) == 18

    cards = [
        build_card_entry(num - 1, num, str(num), bga_proj[num], oss_proj_by_code[str(num)])
        for num in range(1, 209)
    ]
    for i, p_num in enumerate(range(36, 43)):
        code = f"P{p_num}"
        cards.append(build_card_entry(208 + i, 209 + i, code, bga_pre_proj[code], oss_proj_by_code[code]))

    preludes = []
    for i in range(35):
        code = f"P{i + 1:02d}"
        preludes.append(build_prelude_entry(i, code, bga_preludes[code], oss_pre_by_code[code]))

    corp_bga_ids = list(range(1, 14)) + list(range(19, 24))
    corps = [
        build_corp_entry(i, bga_id, bga_corp[bga_id], oss_corp_by_norm[norm_name(bga_corp[bga_id][1])])
        for i, bga_id in enumerate(corp_bga_ids)
    ]

    maps_hexes = [
        build_map(suffix, oss["boards"][key], bga_maps[key], mat_php)
        for _, key, _, suffix, _ in MAP_SPECS
    ]

    OUT_H.write_text(render_header(), encoding="utf-8", newline="\n")
    OUT_CPP.write_text(render_cpp(cards, preludes, corps, maps_hexes), encoding="utf-8", newline="\n")

    def ser_hex(h):
        out = {
            "hex_id": h["hex_id"],
            "bga_hex": h["bga_hex"],
            "oss_space_id": h["oss_space_id"],
            "name": h["name"],
            "is_space": h["is_space"],
            "is_ocean_reserved": h["is_ocean_reserved"],
            "is_noctis": h["is_noctis"],
            "is_volcanic": h["is_volcanic"],
            "q": h["q"],
            "r": h["r"],
            "neighbors": h["neighbors"],
            "bonus": {
                "steel": h["bonus_steel"],
                "titanium": h["bonus_titanium"],
                "plant": h["bonus_plant"],
                "card": h["bonus_card"],
                "heat": h["bonus_heat"],
                "ocean": h["bonus_ocean"],
                "temp": h["bonus_temp"],
            },
            "place_cost_mc": h["place_cost_mc"],
            "oss_delegate_bonus": h["oss_delegate_bonus"],
        }
        if h["oss_bonus_diff"] is not None:
            out["oss_bonus_diff"] = h["oss_bonus_diff"]
        return out

    manifest = {
        "project_cards": [
            {
                "card_id": c["card_id"],
                "bga_id": c["bga_id"],
                "bga_key": f"card_main_{c['bga_code']}",
                "oss_card_number": f"{int(c['oss_card_number']):03d}" if c["oss_card_number"].isdigit() else c["oss_card_number"],
                "name": c["name"],
                "bga_name": c["bga_name"],
                "is_corporate_era": c["is_corporate_era"],
                "is_prelude_card": c["is_prelude_card"],
                "type": c["type_str"],
                "cost": c["cost"],
                "holds_res": c["holds_res_str"],
                "has_action": c["has_action"],
                "has_special_effect": c["has_special_effect"],
            }
            for c in cards
        ],
        "prelude_cards": [
            {
                "prelude_id": p["prelude_id"],
                "bga_code": p["bga_code"],
                "bga_key": f"card_prelude_{p['bga_code']}",
                "name": p["name"],
                "bga_name": p["bga_name"],
                "delta_prod": p["delta_prod"],
                "delta_res": p["delta_res"],
                "delta_tr": p["delta_tr"],
                "delta_temp": p["delta_temp"],
                "delta_oxy": p["delta_oxy"],
                "delta_ocean": p["delta_ocean"],
                "draw_cards": p["draw_cards"],
                "has_special": p["has_special"],
            }
            for p in preludes
        ],
        "corporations": [
            {
                "corp_id": co["corp_id"],
                "bga_id": co["bga_id"],
                "bga_key": f"card_corp_{co['bga_id']}",
                "name": co["name"],
                "bga_name": co["bga_name"],
                "is_corporate_era": co["is_corporate_era"],
                "is_prelude_corp": co["is_prelude_corp"],
                "starting_mc": co["starting_mc"],
                "has_first_action": co["has_first_action"],
                "has_active_action": co["has_active_action"],
            }
            for co in corps
        ],
        "tharsis_hexes": [ser_hex(h) for h in maps_hexes[0]],
        "maps": [
            {
                "map_id": mid,
                "key": key,
                "name": disp_name,
                "enum_name": enum_name,
                "hexes": [ser_hex(h) for h in maps_hexes[mid]],
                "milestones": [{"kind": k, "name": n, "threshold": t} for k, n, t in MAP_MILESTONES[mid]],
                "awards": [{"kind": k, "name": n} for k, n in MAP_AWARDS[mid]],
            }
            for mid, key, disp_name, _, enum_name in MAP_SPECS
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"Generated {OUT_H.name}, {OUT_CPP.name}, {OUT_MANIFEST.name}")
    print(f"Cards: {len(cards)} (pre_main={sum(1 for c in cards if c['is_prelude_card'])}), Preludes: {len(preludes)}, Corps: {len(corps)} (pre_corp={sum(1 for c in corps if c['is_prelude_corp'])})")
    for mid, key, _, _, _ in MAP_SPECS:
        hx = maps_hexes[mid]
        print(f"Map[{mid}] {key}: hexes={len(hx)}, ocean={sum(1 for h in hx if h['is_ocean_reserved'])}, volcanic={sum(1 for h in hx if h['is_volcanic'])}")


if __name__ == "__main__":
    main()
