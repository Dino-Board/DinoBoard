"""Generate games/arknova/arknova_cards_data.inc from ark-nova-ai's data/cards.json.

Usage: python games/arknova/tools/gen_cards.py <path to ark-nova-ai>/data/cards.json

The base-game cards are emitted first in printed-id order, then the promos BGA deals with them
(BGA_PROMOS: 274, 281), then all Marine Worlds cards (012..017, 133..139, 265..273, 275..280,
529..560) so every base card keeps its exact CardIdx. Every field the C++ engine reads is checked
here, so an unknown value fails generation instead of silently becoming a default.
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "arknova_cards_data.inc"

TYPES = {"endgame": "kEndgame", "project": "kProject", "sponsor": "kSponsor", "animal": "kAnimal"}
ICONS = ["bird", "herbivore", "predator", "primate", "reptile", "bear", "pet",
         "africa", "americas", "asia", "australia", "europe", "science", "water", "rock", "sea_animal"]
TAG_ALIAS = {"seaAnimal": "sea_animal"}
CONTINENTS = ["africa", "americas", "asia", "australia", "europe"]
REQ_EXTRA = {"Partner Zoo": "kReqPartnerZoo", "animalsII": "kReqAnimalsII", "sponsorsII": "kReqSponsorsII",
             "appeal": "kReqAppeal", "reputation": "kReqReputation",
             "university": "kReqUniversity", "kiosk": "kReqKiosk"}
SPECIAL = {"Reptile House": "kReptileHouse", "Large Bird Aviary": "kAviary",
           "Petting Zoo": "kPettingZoo", "Aquarium": "kAquarium"}
PROJECT_CATEGORY = {"base": "kProjBase", "release": "kProjRelease", "breed": "kProjBreed",
                    "normal": "kProjNormal", "plan": "kProjPlan"}
PROJECT_ICON = {**{i: f"kPIcon_{i}" for i in ICONS}, "all-animals": "kPIconAllAnimals",
                "all-continents": "kPIconAllContinents", "animal-size-2": "kPIconAnimalSize2",
                "animal-size-4": "kPIconAnimalSize4"}
REWARD = {"conservation": "kRewardConservation", "reputation": "kRewardReputation"}
REWARD_REQ = {None: "kRReqNone", "release": "kRReqRelease", "all-animals": "kRReqAllAnimals",
              "water": "kRReqWater", "rock": "kRReqRock", "science": "kRReqScience",
              "animal-size-2": "kRReqAnimalSize2",
              **{i: f"kRReq_{i}" for i in ICONS if i not in ("water", "rock", "science")}}
PLAY_BONUS = {"reputation": "kEffReputation", "kiosk": "kEffKiosk", "clever": "kEffClever"}
KEYWORDS_BASE = sorted({"ACTION_ASSOCIATION", "ACTION_BUILDING", "ACTION_CARDS", "ACTION_SPONSORS", "ASSERTION",
                        "BOOST_ANIMAL", "BOOST_ASSOCIATION", "BOOST_BUILDING", "BOOST_CARD", "BOOST_SPONSORS",
                        "CLEVER", "CONSTRICTION", "DETERMINATION", "DIGGING", "DOMINANCE", "FLOCK_ANIMAL",
                        "FULL_THROATED", "HUNTER", "HYPNOSIS", "ICONIC_ANIMAL", "INVENTIVE", "INVENTIVE_BEAR",
                        "INVENTIVE_PRIMARY", "JUMPING", "MULTIPLIER_ASSOCIATION", "MULTIPLIER_BUILDING",
                        "MULTIPLIER_CARD", "MULTIPLIER_SPONSORS", "PACK", "PEACOCKING", "PERCEPTION_4",
                        "PETTING_ZOO_ANIMAL", "PILFERING_1", "PILFERING_2", "POSTURING", "POUCH", "RESISTANCE",
                        "SCAVENGING", "SNAPPING_1", "SNAPPING_2", "SPONSOR_MAGNET", "SPRINT", "SUN_BATHING", "VENOM"})
KEYWORDS_MW = ["ADAPT", "CAMOUFLAGE", "CUT_DOWN", "EXTRA_SHIFT", "GLIDE", "HELPFUL", "MARK", "MARKETING",
               "MONKEY_GANG", "SCUBA_DIVE", "SEA_ANIMAL_MAGNET", "SHARK_ATTACK", "SYMBIOSIS", "TRADE"]
KEYWORDS = KEYWORDS_BASE + KEYWORDS_MW

# Reef Dweller effects for Marine Worlds animals (529..544, excluding 532 Zooplankton).
MW_REEF = {
    "529": "kReefMark",
    "530": "kReefAppeal2",
    "531": "kReefTrade",
    "533": "kReefPosturing1",
    "534": "kReefMoney3",
    "535": "kReefHelpful",
    "536": "kReefBoostSponsors",
    "537": "kReefDraw1",
    "538": "kReefInventive1",
    "539": "kReefClever",
    "540": "kReefReputation1",
    "541": "kReefDigging1",
    "542": "kReefExtraShift",
    "543": "kReefConservation1",
    "544": "kReefSharkAttack1",
}

# Non-Reef animal abilities for Marine Worlds animals (verified against BGA cardsData.js + official glossary).
MW_ABILITIES_OVERRIDE = {
    "529": [],
    "530": [],
    "531": [],
    "533": [],
    "534": [{"keyword": "VENOM", "value": 1}],
    "535": [{"keyword": "SYMBIOSIS", "value": None}],
    "536": [],
    "537": [{"keyword": "CONSTRICTION", "value": None}],
    "538": [{"keyword": "VENOM", "value": 1}],
    "539": [],
    "540": [{"keyword": "VENOM", "value": 1}],
    "541": [],
    "542": [],
    "543": [{"keyword": "GLIDE", "value": 3}],
    "544": [],
}

MW_WAVE_IDS = frozenset([str(n) for n in range(529, 555)] + ["266", "270", "277", "279"])

# Exact shapes decoded from BGA arknova.css polygons (validated 20/20 on all base unique buildings).
MW_BUILDINGS = {
    "271": {"shape": [[-1, 1], [0, 0], [1, 0], [2, -2], [2, -1]], "size": 5, "rock": 0, "water": 0,
            "min_border": 0, "needs_adjacency": True},
    "278": {"shape": [[-1, 0], [0, 0], [1, -1], [1, 0], [2, -2]], "size": 5, "rock": 1, "water": 1,
            "min_border": 0, "needs_adjacency": True},
    "279": {"shape": [[0, 0], [0, 1]], "size": 2, "rock": 0, "water": 0,
            "min_border": 0, "needs_adjacency": True},
}

# Marine Worlds Conservation Projects (not present in ark-nova-ai data/cards.json; verified from BGA cardsData.js).
MW_PROJECTS = [
    {
        "id": "133", "type": "project", "name": "Sea Animals", "source": "marine_world", "base_game": False,
        "category": "base", "icon": "sea_animal",
        "slots": [
            {"position": 1, "required": 5, "rewards": [{"reward": "conservation", "amount": 5, "requirement": "sea_animal"}]},
            {"position": 2, "required": 4, "rewards": [{"reward": "conservation", "amount": 4, "requirement": "sea_animal"}]},
            {"position": 3, "required": 2, "rewards": [{"reward": "conservation", "amount": 2, "requirement": "sea_animal"}]},
        ],
        "play_bonus": [],
    },
    *[
        {
            "id": str(pid), "type": "project", "name": name, "source": "marine_world", "base_game": False,
            "category": "plan", "icon": icon,
            "slots": [
                {"position": 1, "required": 2, "rewards": [{"reward": "conservation", "amount": 2, "requirement": icon}]},
                {"position": 2, "required": 2, "rewards": [{"reward": "conservation", "amount": 2, "requirement": icon}]},
                {"position": 3, "required": 2, "rewards": [{"reward": "conservation", "amount": 2, "requirement": icon}]},
            ],
            "play_bonus": pbonus,
        }
        for pid, name, icon, pbonus in [
            (134, "Predator Management Plan", "predator", []),
            (135, "Bird Management Plan", "bird", []),
            (136, "Reptile Management Plan", "reptile", []),
            (137, "Herbivore Management Plan", "herbivore", []),
            (138, "Sea Animal Management Plan", "sea_animal", [("reputation", 1)]),
            (139, "Primate Management Plan", "primate", [("clever", 1)]),
        ]
    ],
]


def need(cond, msg):
    if not cond:
        raise SystemExit(f"gen_cards: {msg}")


def i8(v, what):
    need(isinstance(v, int) and not isinstance(v, bool) and -128 <= v <= 127, f"{what}: {v!r} is not an int8")
    return v


def normalize_mw_card(c):
    """Apply verified BGA & official Marine Worlds glossary overrides to a marine_world card."""
    c = json.loads(json.dumps(c))  # deep copy
    cid = str(c["id"])
    c["marine_world"] = True
    c["wave"] = cid in MW_WAVE_IDS
    if cid in MW_REEF:
        c["reef"] = MW_REEF[cid]
    if cid in MW_ABILITIES_OVERRIDE:
        c["abilities"] = MW_ABILITIES_OVERRIDE[cid]
    if cid in MW_BUILDINGS:
        c["building"] = MW_BUILDINGS[cid]
    # Normalize continent tags -> continents list (ark-nova-ai cards.json puts continents in tags for MW cards)
    conts = list(c.get("continents") or [])
    for t in c.get("tags") or []:
        if t in CONTINENTS and t not in conts:
            conts.append(t)
    c["continents"] = conts
    # Fix known cards.json discrepancies verified against BGA cardsData.js + official glossary:
    if cid == "265":  # Franchise Business: 0 immediate appeal
        c["appeal"] = 0
    elif cid == "267":  # Farm Cat: max 25 appeal condition
        c["max_appeal"] = 25
    elif cid == "275":  # Horse Whisperer: min reputation 6
        c["min_reputation"] = 6
    elif cid == "278":  # Amazon House: 4 appeal, 2 CP, 1 rep, min reputation 6
        c["appeal"] = 4
        c["conservation"] = 2
        c["reputation"] = 1
        c["min_reputation"] = 6
    elif cid == "550":  # Compass Jellyfish: reputation_3 -> requirement reputation, min_reputation=3
        c["requirements"] = ["reputation" if r == "reputation_3" else r for r in (c.get("requirements") or [])]
        c["min_reputation"] = 3
    return c


def emit_card(c, i):
    cid = str(c["id"])
    t = f"c[{i}]"
    out = [f"  // {cid} {c['name']}",
           f"  {t}.id = {int(cid)}; {t}.type = CardType::{TYPES[c['type']]}; {t}.name = {json.dumps(c['name'])};"]
    for key in ("cost", "size", "appeal", "conservation", "reputation", "level"):
        if key in c and c[key] is not None:
            out.append(f"  {t}.{key} = {i8(c[key], f'{cid}.{key}')};")
    if "human" in c:
        out.append(f"  {t}.human = {'true' if c['human'] else 'false'};")
    if c.get("marine_world"):
        out.append(f"  {t}.marine_world = true;")
    if c.get("wave"):
        out.append(f"  {t}.wave = true;")
    if c.get("reef"):
        out.append(f"  {t}.reef = ReefKind::{c['reef']};")
    enc = c.get("enclosure")
    if enc is not None:
        if enc.get("standard_size") is not None:
            out.append(f"  {t}.enc_standard = {i8(enc['standard_size'], cid)};")
        for terrain in ("rock", "water"):
            v = enc[terrain]
            need(isinstance(v, int), f"{cid}.enclosure.{terrain} = {v!r}")
            if v:
                out.append(f"  {t}.enc_{terrain} = {v};")
        for k, s in enumerate(enc.get("special") or []):
            need(k < 2, f"{cid}: more than 2 special enclosures")
            out.append(f"  {t}.special[{k}] = {{SpecialKind::{SPECIAL[s['type']]}, {i8(s['size'], cid)}}};")
        if enc.get("special"):
            out.append(f"  {t}.n_special = {len(enc['special'])};")
    for raw_tag in c.get("tags", []):
        tag = TAG_ALIAS.get(raw_tag, raw_tag)
        need(tag in ICONS, f"{cid}: unknown tag {raw_tag!r}")
        out.append(f"  ++{t}.tags[kIcon_{tag}];")
    for cont in c.get("continents", []):
        need(cont in CONTINENTS, f"{cid}: unknown continent {cont!r}")
        out.append(f"  {t}.continents |= 1u << kCont_{cont};")
        out.append(f"  ++{t}.continent_icons[kCont_{cont}];")
    for raw_r in c.get("requirements", []):
        r = TAG_ALIAS.get(raw_r, raw_r)
        if r in REQ_EXTRA:
            out.append(f"  ++{t}.req[{REQ_EXTRA[r]}];")
        else:
            need(r in ICONS, f"{cid}: unknown requirement {raw_r!r}")
            out.append(f"  ++{t}.req[kIcon_{r}];")
    if "min_reputation" in c:
        out.append(f"  {t}.min_reputation = {i8(c['min_reputation'], cid)};")
    if "max_appeal" in c:
        out.append(f"  {t}.max_appeal = {i8(c['max_appeal'], cid)};")
    for k, a in enumerate(c.get("abilities", [])):
        need(k < 2 and a["keyword"] in KEYWORDS, f"{cid}: ability {a!r}")
        v = a["value"]
        if a["keyword"] == "ICONIC_ANIMAL":
            need(isinstance(v, str) and v.lower() in CONTINENTS, f"{cid}: ICONIC value {v!r}")
            val = f"kCont_{v.lower()}"
        elif v is None:
            val = "-1"
        else:
            val = str(i8(v, cid))
        out.append(f"  {t}.abilities[{k}] = {{Keyword::k{a['keyword']}, {val}}};")
    if c.get("abilities"):
        out.append(f"  {t}.n_abilities = {len(c['abilities'])};")
    if any(e["timing"] in ("income", "passive", "endgame") for e in c.get("effects", [])):
        out.append(f"  {t}.lasting_effect = true;")
    b = c.get("building")
    if b is not None:
        need(set(b) == {"shape", "size", "rock", "water", "min_border", "needs_adjacency"}, f"{cid}: building {b!r}")
        need(len(b["shape"]) <= kMaxShape, f"{cid}: shape too large")
        cells = ", ".join(f"{{{q}, {r}}}" for q, r in b["shape"])
        out.append(f"  {t}.building = {{true, {len(b['shape'])}, {{{cells}}}, {b['size']}, {b['rock']}, "
                   f"{b['water']}, {b['min_border']}, {'true' if b['needs_adjacency'] else 'false'}}};")
    if c["type"] == "project":
        out.append(f"  {t}.proj_category = ProjCategory::{PROJECT_CATEGORY[c['category']]};")
        out.append(f"  {t}.proj_icon = ProjIcon::{PROJECT_ICON[c['icon']]};")
        need(len(c["slots"]) <= 3, f"{cid}: more than 3 slots")
        for k, s in enumerate(c["slots"]):
            need(s["position"] == k + 1, f"{cid}: slot positions out of order")
            req = -1 if s["required"] is None else i8(s["required"], cid)
            size = s.get("animal_size") or {}
            need(set(size) <= {"min", "max"}, f"{cid}: animal_size {size!r}")
            out.append(f"  {t}.slots[{k}].required = {req}; {t}.slots[{k}].size_min = {size.get('min', -1)}; "
                       f"{t}.slots[{k}].size_max = {size.get('max', -1)};")
            need(1 <= len(s["rewards"]) <= 2, f"{cid}: rewards {s['rewards']!r}")
            for j, rw in enumerate(s["rewards"]):
                out.append(f"  {t}.slots[{k}].rewards[{j}] = {{Reward::{REWARD[rw['reward']]}, "
                           f"{i8(rw['amount'], cid)}, RewardReq::{REWARD_REQ[rw['requirement']]}}};")
            out.append(f"  {t}.slots[{k}].n_rewards = {len(s['rewards'])};")
        out.append(f"  {t}.n_slots = {len(c['slots'])};")
        need(not c.get("place_bonuses"), f"{cid}: place_bonuses not supported")
        for k, (kind, amount) in enumerate(c.get("play_bonus") or []):
            need(k < 2, f"{cid}: play bonus")
            out.append(f"  {t}.play_bonus[{k}] = {{EffectKind::{PLAY_BONUS[kind]}, {i8(amount, cid)}}};")
        if c.get("play_bonus"):
            out.append(f"  {t}.n_play_bonus = {len(c['play_bonus'])};")
    if c["type"] == "endgame":
        steps = [s for s in c["scoring"] if "threshold" in s]
        need(len(steps) in (0, 4), f"{cid}: scoring {c['scoring']!r}")
        for k, s in enumerate(steps):
            out.append(f"  {t}.scoring[{k}] = {{{i8(s['threshold'], cid)}, {i8(s['conservation'], cid)}}};")
        out.append(f"  {t}.n_scoring = {len(steps)};")
    return out


kMaxShape = 6

# Promo sponsors Board Game Arena deals in its base game, after the base cards so that those keep
# their CardIdx (the network's card ids). BGA's 274 is Victory Column, the same card as ark-nova-ai's
# 274 (Marine Worlds' Mascot Statue); 281 is Arcade. Both place a one-space unique building (BGA).
BGA_PROMOS = {"274": {"name": "Victory Column"}, "281": {}}
PROMO_BUILDING = {"shape": [[0, 0]], "size": 1, "rock": 0, "water": 0, "min_border": 0, "needs_adjacency": True}


def main():
    need(len(sys.argv) == 2, "usage: gen_cards.py <ark-nova-ai>/data/cards.json")
    data = json.loads(Path(sys.argv[1]).read_text())
    cards = sorted((c for c in data["cards"] if c["base_game"]), key=lambda c: int(c["id"]))
    promos = sorted((dict(c, **BGA_PROMOS[c["id"]], building=PROMO_BUILDING)
                     for c in data["cards"] if c["id"] in BGA_PROMOS), key=lambda c: int(c["id"]))
    need(len(promos) == len(BGA_PROMOS), f"promo cards missing from the input: {sorted(BGA_PROMOS)}")
    cards += promos
    # Marine Worlds cards (excluding 274 which is already emitted in promos above).
    mw_raw = [c for c in data["cards"] if c.get("source") == "marine_world" and str(c["id"]) not in BGA_PROMOS]
    mw_cards = sorted([normalize_mw_card(c) for c in mw_raw] + [normalize_mw_card(p) for p in MW_PROJECTS],
                      key=lambda c: int(c["id"]))
    cards += mw_cards
    lines = ["// Generated by games/arknova/tools/gen_cards.py from ark-nova-ai data/cards.json. Do not edit.",
             f"// Source: {data['source']}" if isinstance(data.get("source"), str) else "// Source: see gen_cards.py",
             f"constexpr int kNumCards = {len(cards)};",
             "inline void fill_cards(CardDef* c) {"]
    for i, c in enumerate(cards):
        lines += emit_card(c, i)
    lines.append("}")
    lines.append("constexpr const char* kKeywordNames[] = {" + ", ".join(json.dumps(k) for k in KEYWORDS) + "};")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(cards)} cards: {len(cards)-len(mw_cards)} base+promo, {len(mw_cards)} Marine Worlds)")


if __name__ == "__main__":
    main()
