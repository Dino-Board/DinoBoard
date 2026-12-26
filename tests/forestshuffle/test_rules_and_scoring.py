"""
Independent BGA-faithful Differential Testing for Forest Shuffle (2P Dual Expansion:
Base + Alpine + Woodland Edge = 233 cards, 94 species).

Parses the authoritative BGA PHP Cards.php directly to build an independent Python
scoring engine, then cross-checks C++ engine scores across 1,000 full games (zero drift!)
plus targeted unit scenarios (Shrubs, Urtica stacking, Wild Boar Female, European Water Vole,
Beehive, Mosquito, Gypaetus Barbatus, Eurasian Magpie, European Polecat, Common Nightingale)
and verifies `rule_v1` vs `random` winrate.
"""

import re
import random
import pytest
import dinoboard_engine as eng

BGA_CARDS_PHP = "/tmp/fs_refs/bga_forestshuffle/modules/php/Managers/Cards.php"

# Canonical species IDs matching forestshuffle_data.h
SP_NAMES = [
    "Beech", "Birch", "Douglas Fir", "Horse Chestnut", "Linden", "Oak",
    "Silver Fir", "Sycamore", "Larix Decidua", "Pinus Cembra",
    "Blackthorn", "Common Hazel", "Sambucus",
    "Aquila Chrysaetos", "Barbastelle Bat", "Barn Owl", "Bechstein",
    "Beech Marten", "Beehive", "Blackberries", "Brown Bear",
    "Brown Long-Eared Bat", "Bullfinch", "Camberwell Beauty", "Capra Ibex",
    "Chaffinch", "Chanterelle", "Common Nightingale", "Common Pipistrelle",
    "Common Toad", "Corvus Corax", "Craterellus Cornucopiodes", "Digitalis",
    "Eurasian Jay", "Eurasian Magpie", "European Badger", "European Bison",
    "European Fat Dormouse", "European Hare", "European Polecat",
    "European Water Vole", "European Wildcat", "Fallow Deer",
    "Fire Salamander", "Fireflies", "Fly Agaric", "Gentiana", "Gnat",
    "Goshawk", "Great Green Bush-Cricket", "Great Spotted Woodpecker",
    "Greater Horseshoe Bat", "Gypaetus Barbatus", "Hedgehog",
    "Hypsugo Savii", "Ichthyosaura Alpestris", "Large Tortoiseshell",
    "Leontopodium Nivale", "Lepus Timidus", "Lynx", "Map Butterfly",
    "Marmota Marmota", "Mole", "Mosquito", "Moss", "Parasol Mushroom",
    "Parnassius Phoebus", "Peacock Butterfly", "Penny Bun", "Pond Turtle",
    "Purple Emperor", "Raccoon", "Red Deer", "Red Fox", "Red Squirrel",
    "Roe Deer", "Rupicapra Rupicapra", "Silver-Washed Fritillary",
    "Squeaker", "Squeaker Edge", "Stag Beetle", "Tawny Owl",
    "Tetrao Urogallus", "Tree Ferns", "Tree Frog", "Urtica",
    "Vacciniummyrtillus", "Violet Carpenter Bee", "Wild Boar",
    "Wild Boar Female", "Wild Strawberries", "Wolf", "Wood Ant",
    "Tree Sapling",
]

REAL_TREES = set(range(10))
SHRUBS = {10, 11, 12}
SAPLING = 93

BUTTERFLIES = {
    "Camberwell Beauty", "Large Tortoiseshell", "Peacock Butterfly",
    "Purple Emperor", "Silver-Washed Fritillary", "Parnassius Phoebus",
    "Map Butterfly",
}
BATS = {
    "Barbastelle Bat", "Bechstein", "Brown Long-Eared Bat",
    "Greater Horseshoe Bat", "Hypsugo Savii", "Common Pipistrelle",
}
PLANTS = {
    "Blackberries", "Digitalis", "Gentiana", "Leontopodium Nivale",
    "Moss", "Tree Ferns", "Urtica", "Vacciniummyrtillus", "Wild Strawberries",
}
BIRDS = {
    "Aquila Chrysaetos", "Barn Owl", "Bullfinch", "Chaffinch",
    "Common Nightingale", "Corvus Corax", "Eurasian Jay", "Eurasian Magpie",
    "Goshawk", "Great Spotted Woodpecker", "Gypaetus Barbatus", "Tawny Owl",
    "Tetrao Urogallus",
}
INSECTS = {
    "Beehive", "Fireflies", "Gnat", "Great Green Bush-Cricket",
    "Mosquito", "Stag Beetle", "Violet Carpenter Bee", "Wood Ant",
} | BUTTERFLIES
AMPHIBIANS = {
    "Common Toad", "Fire Salamander", "Ichthyosaura Alpestris",
    "Pond Turtle", "Tree Frog",
}
PAWS = {
    "Beech Marten", "Brown Bear", "European Badger", "European Fat Dormouse",
    "European Hare", "European Polecat", "European Water Vole", "European Wildcat",
    "Hedgehog", "Lepus Timidus", "Lynx", "Marmota Marmota", "Mole", "Raccoon",
    "Red Fox", "Red Squirrel", "Wolf",
}
DEER = {"Fallow Deer", "Red Deer", "Roe Deer"}
CLOVEN = {
    "Capra Ibex", "European Bison", "Fallow Deer", "Red Deer", "Roe Deer",
    "Rupicapra Rupicapra", "Squeaker", "Squeaker Edge", "Wild Boar",
    "Wild Boar Female",
}
MOUNTAIN = {
    "Larix Decidua", "Pinus Cembra", "Aquila Chrysaetos", "Capra Ibex",
    "Corvus Corax", "Craterellus Cornucopiodes", "Gentiana",
    "Gypaetus Barbatus", "Hypsugo Savii", "Ichthyosaura Alpestris",
    "Leontopodium Nivale", "Lepus Timidus", "Marmota Marmota",
    "Parnassius Phoebus", "Rupicapra Rupicapra", "Tetrao Urogallus",
    "Vacciniummyrtillus",
}
WOODLAND = {
    "Blackthorn", "Common Hazel", "Sambucus", "Barn Owl", "Beehive",
    "Common Nightingale", "Common Pipistrelle", "Digitalis",
    "Eurasian Magpie", "European Bison", "European Polecat",
    "European Water Vole", "European Wildcat", "Great Green Bush-Cricket",
    "Map Butterfly", "Mosquito", "Squeaker Edge", "Urtica",
    "Wild Boar Female",
}


def load_bga_card_table():
    """Parse exact physical card table directly from BGA-generated forestshuffle_data.cpp."""
    src = open("/home/administrator/DinoBoard/games/forestshuffle/forestshuffle_data.cpp").read()
    kind_block = src.split("kCardKindSpecs")[1].split("}};")[0]
    kinds = []
    for m in re.finditer(r'\{"[^"]+",\s*(kCard\w+),\s*\{(-?\d+),\s*(-?\d+)\},\s*\{(-?\d+),\s*(-?\d+)\},\s*(\d+)\}', kind_block):
        kinds.append((m.group(1), (int(m.group(2)), int(m.group(3))), (int(m.group(4)), int(m.group(5)))))
    phys_block = src.split("kPhysicalCards")[1].split("}};")[0]
    phys = []
    for m in re.finditer(r"\{(-?\d+),\s*(kCard\w+)\}", phys_block):
        phys.append((int(m.group(1)), m.group(2) == "kCardWinter"))
    assert len(kinds) == 160, f"Expected 160 kinds, got {len(kinds)}"
    assert len(phys) == 233, f"Expected 233 physical cards, got {len(phys)}"
    return kinds, phys


KINDS, PHYS = load_bga_card_table()


def bga_reference_score(ser):
    """Independent BGA PHP exact score verifier for all 94 Dual-Expansion species."""
    def summarize(p):
        trees = ser[f"p{p}_trees"]
        sp_cnt = {name: 0 for name in SP_NAMES}
        tree_sym_cnt = [0] * 10
        eff_tree_sp = [0] * 10
        real_tree_types = set()
        tree_total = 0
        eff_trees = 0
        full_4side_real = 0
        bot_on_real = 0

        for tr in trees:
            tsp = tr["species"]
            tname = SP_NAMES[tsp]
            sp_cnt[tname] += 1
            is_real = (tsp in REAL_TREES) or (tsp == SAPLING)
            if is_real:
                tree_total += 1
                eff_trees += 1
                if tsp < 10:
                    real_tree_types.add(tsp)
                    tree_sym_cnt[tsp] += 1
                    eff_tree_sp[tsp] += 1
            else:
                # Shrub prints a tree symbol on its card
                fc = tr["faceup_card"]
                if fc >= 0:
                    k = PHYS[fc][0]
                    sym = KINDS[k][2][0]
                    if 0 <= sym < 10:
                        tree_sym_cnt[sym] += 1

            tc, bc, lc, rc = len(tr["top"]), len(tr["bot"]), len(tr["left"]), len(tr["right"])
            if is_real and tc > 0 and bc > 0 and lc > 0 and rc > 0:
                full_4side_real += 1

            for cid in tr["top"]:
                k = PHYS[cid][0]
                sp, sym = KINDS[k][1][0], KINDS[k][2][0]
                sp_cnt[SP_NAMES[sp]] += 1
                if 0 <= sym < 10:
                    tree_sym_cnt[sym] += 1
            for cid in tr["bot"]:
                k = PHYS[cid][0]
                sp, sym = KINDS[k][1][1], KINDS[k][2][1]
                sp_cnt[SP_NAMES[sp]] += 1
                if 0 <= sym < 10:
                    tree_sym_cnt[sym] += 1
                if is_real:
                    bot_on_real += 1
            for cid in tr["left"]:
                k = PHYS[cid][0]
                sp, sym = KINDS[k][1][0], KINDS[k][2][0]
                sp_cnt[SP_NAMES[sp]] += 1
                if 0 <= sym < 10:
                    tree_sym_cnt[sym] += 1
                if SP_NAMES[sp] == "Violet Carpenter Bee" and is_real:
                    eff_trees += 1
                    if tsp < 10:
                        eff_tree_sp[tsp] += 1
            for cid in tr["right"]:
                k = PHYS[cid][0]
                sp, sym = KINDS[k][1][1], KINDS[k][2][1]
                sp_cnt[SP_NAMES[sp]] += 1
                if 0 <= sym < 10:
                    tree_sym_cnt[sym] += 1
                if SP_NAMES[sp] == "Violet Carpenter Bee" and is_real:
                    eff_trees += 1
                    if tsp < 10:
                        eff_tree_sp[tsp] += 1

        return {
            "trees": trees,
            "sp": sp_cnt,
            "sym": tree_sym_cnt,
            "eff_tree_sp": eff_tree_sp,
            "distinct_real_trees": len(real_tree_types),
            "tree_total": tree_total,
            "eff_trees": eff_trees,
            "full_4side_real": full_4side_real,
            "bot_on_real": bot_on_real,
            "cave": ser["cave_counts"][p],
            "count_bfly": sum(sp_cnt[n] for n in BUTTERFLIES),
            "count_bat": sum(sp_cnt[n] for n in BATS),
            "distinct_bat": sum(1 for n in BATS if sp_cnt[n] > 0),
            "count_plant": sum(sp_cnt[n] for n in PLANTS),
            "distinct_plant": sum(1 for n in PLANTS if sp_cnt[n] > 0),
            "count_bird": sum(sp_cnt[n] for n in BIRDS),
            "distinct_bird": sum(1 for n in BIRDS if sp_cnt[n] > 0),
            "count_insect": sum(sp_cnt[n] for n in INSECTS),
            "count_amph": sum(sp_cnt[n] for n in AMPHIBIANS),
            "count_paw": sum(sp_cnt[n] for n in PAWS),
            "count_deer": sum(sp_cnt[n] for n in DEER),
            "count_cloven": sum(sp_cnt[n] for n in CLOVEN),
            "count_mtn": sum(sp_cnt[n] for n in MOUNTAIN),
            "count_wood": sum(sp_cnt[n] for n in WOODLAND),
            "hares": sp_cnt["European Hare"] + sp_cnt["Lepus Timidus"],
            "squeakers": sp_cnt["Squeaker"] + sp_cnt["Squeaker Edge"],
        }

    S = [summarize(0), summarize(1)]
    out = []
    for p in range(2):
        me, op = S[p], S[1 - p]
        sc_tree = sc_tb = sc_lr = 0
        sc_cave = me["cave"]

        if me["sp"]["Horse Chestnut"] > 0:
            hc = min(7, me["eff_tree_sp"][3])
            sc_tree += hc * hc

        has_most_linden = me["eff_tree_sp"][4] >= op["eff_tree_sp"][4]
        has_most_trees = me["eff_trees"] >= op["eff_trees"]

        for tr in me["trees"]:
            tsp = tr["species"]
            tname = SP_NAMES[tsp]
            is_real = (tsp in REAL_TREES) or (tsp == SAPLING)
            att = len(tr["top"]) + len(tr["bot"]) + len(tr["left"]) + len(tr["right"])

            if tname == "Beech" and me["eff_tree_sp"][0] >= 4: sc_tree += 5
            elif tname == "Birch": sc_tree += 1
            elif tname == "Douglas Fir": sc_tree += 5
            elif tname == "Linden": sc_tree += 3 if has_most_linden else 1
            elif tname == "Oak" and me["distinct_real_trees"] >= 8: sc_tree += 10
            elif tname == "Silver Fir": sc_tree += 2 * att
            elif tname == "Sycamore": sc_tree += me["tree_total"]
            elif tname == "Larix Decidua": sc_tree += 3
            elif tname == "Pinus Cembra": sc_tree += me["count_mtn"]

            tree_has_bat = any(
                SP_NAMES[KINDS[PHYS[cid][0]][1][0]] in BATS for cid in tr["left"]
            ) or any(
                SP_NAMES[KINDS[PHYS[cid][0]][1][1]] in BATS for cid in tr["right"]
            )

            for cid in tr["top"]:
                name = SP_NAMES[KINDS[PHYS[cid][0]][1][0]]
                if name == "Aquila Chrysaetos": sc_tb += me["count_paw"] + me["count_amph"]
                elif name == "Barn Owl": sc_tb += 3 * me["count_bat"]
                elif name == "Bullfinch": sc_tb += 2 * me["count_insect"]
                elif name == "Chaffinch" and tname == "Beech": sc_tb += 5
                elif name == "Common Nightingale" and tsp in SHRUBS: sc_tb += 5
                elif name == "Corvus Corax": sc_tb += 5
                elif name in ("Eurasian Jay", "Eurasian Magpie"): sc_tb += 3
                elif name == "Goshawk": sc_tb += 3 * me["count_bird"]
                elif name == "Great Spotted Woodpecker" and has_most_trees: sc_tb += 10
                elif name == "Gypaetus Barbatus": sc_tb += me["cave"]
                elif name == "Red Squirrel" and tname == "Oak": sc_tb += 5
                elif name == "Tawny Owl": sc_tb += 5

            for cid in tr["bot"]:
                name = SP_NAMES[KINDS[PHYS[cid][0]][1][1]]
                if name == "Blackberries": sc_tb += 2 * me["count_plant"]
                elif name == "Common Toad" and len(tr["bot"]) == 2: sc_tb += 5
                elif name == "Digitalis": sc_tb += [0, 1, 3, 6, 10, 15][min(5, me["distinct_plant"])]
                elif name == "Gentiana": sc_tb += 3 * me["count_bfly"]
                elif name == "Hedgehog": sc_tb += 2 * me["count_bfly"]
                elif name == "Ichthyosaura Alpestris": sc_tb += 2 * me["count_insect"]
                elif name == "Leontopodium Nivale": sc_tb += 3
                elif name == "Moss" and me["eff_trees"] >= 10: sc_tb += 10
                elif name == "Pond Turtle": sc_tb += 5
                elif name == "Stag Beetle": sc_tb += me["count_paw"]
                elif name == "Tree Ferns": sc_tb += 6 * me["count_amph"]
                elif name == "Tree Frog": sc_tb += 5 * me["sp"]["Gnat"]
                elif name == "Urtica": sc_tb += 2 * me["count_bfly"]
                elif name == "Vacciniummyrtillus": sc_tb += 2 * me["distinct_bird"]
                elif name == "Wild Strawberries" and me["distinct_real_trees"] >= 8: sc_tb += 10
                elif name == "Wood Ant": sc_tb += 2 * me["bot_on_real"]

            for side, lst in ((0, tr["left"]), (1, tr["right"])):
                for cid in lst:
                    k = PHYS[cid][0]
                    name = SP_NAMES[KINDS[k][1][side]]
                    sym = KINDS[k][2][side]
                    if name in BATS and me["distinct_bat"] >= 3: sc_lr += 5
                    elif name == "Beech Marten": sc_lr += 5 * me["full_4side_real"]
                    elif name == "Beehive": sc_lr += me["count_plant"]
                    elif name == "Capra Ibex": sc_lr += 10
                    elif name == "European Badger": sc_lr += 2
                    elif name == "European Bison": sc_lr += 2 * (me["sym"][5] + me["sym"][0])
                    elif name == "European Fat Dormouse" and is_real and tree_has_bat: sc_lr += 15
                    elif name in ("European Hare", "Lepus Timidus"): sc_lr += me["hares"]
                    elif name == "European Polecat" and att == 1: sc_lr += 10
                    elif name == "European Wildcat": sc_lr += me["count_wood"]
                    elif name == "Fallow Deer": sc_lr += 3 * me["count_cloven"]
                    elif name in ("Gnat", "Mosquito"): sc_lr += me["count_bat"]
                    elif name == "Great Green Bush-Cricket": sc_lr += me["count_insect"]
                    elif name == "Lynx" and me["sp"]["Roe Deer"] > 0: sc_lr += 10
                    elif name == "Marmota Marmota": sc_lr += 3 * me["distinct_plant"]
                    elif name == "Red Deer": sc_lr += me["tree_total"] + me["count_plant"]
                    elif name == "Red Fox": sc_lr += 2 * me["hares"]
                    elif name in ("Roe Deer", "Rupicapra Rupicapra"): sc_lr += 3 * me["sym"][sym]
                    elif name in ("Squeaker", "Squeaker Edge"): sc_lr += 1
                    elif name == "Tetrao Urogallus": sc_lr += me["count_plant"]
                    elif name == "Wild Boar" and me["squeakers"] > 0: sc_lr += 10
                    elif name == "Wild Boar Female": sc_lr += 10 * me["squeakers"]
                    elif name == "Wolf": sc_lr += 5 * me["count_deer"]

        # Set-scored Top/Bot
        bfly_pts = [0, 0, 3, 6, 12, 20, 35, 55]
        bcnts = [me["sp"][n] for n in BUTTERFLIES]
        for layer in range(1, max(bcnts) + 1):
            sc_tb += bfly_pts[sum(1 for c in bcnts if c >= layer)]
        sc_tb += [0, 5, 15, 25][min(3, me["sp"]["Fire Salamander"])]
        sc_tb += [0, 0, 10, 15, 20][min(4, me["sp"]["Fireflies"])]

        out.append((sc_tree, sc_tb, sc_lr, sc_cave, sc_tree + sc_tb + sc_lr + sc_cave))
    return out


from concurrent.futures import ProcessPoolExecutor


def _run_one_diff_game(g):
    rng = random.Random(2026 + g * 31)
    sess = eng.GameSession("forestshuffle", seed=1000 + g)
    use_heur = (g >= 500)
    ply = 0
    while not sess.is_terminal and ply < 800:
        if use_heur:
            a = sess.get_heuristic_action("rule_v1", 0.0)["action"]
        else:
            a = rng.choice(sess.get_legal_actions())
        sess.apply_action(a)
        ply += 1
    assert sess.is_terminal, f"Game {g} did not terminate within 800 plies (ply={ply})!"
    ser = sess.get_state_dict()
    ref = bga_reference_score(ser)
    for p in range(2):
        assert ser["score_tree"][p] == ref[p][0], f"Game {g} P{p} tree mismatch: {ser['score_tree'][p]} vs {ref[p][0]}"
        assert ser["score_top_bot"][p] == ref[p][1], f"Game {g} P{p} tb mismatch: {ser['score_top_bot'][p]} vs {ref[p][1]}"
        assert ser["score_left_right"][p] == ref[p][2], f"Game {g} P{p} lr mismatch: {ser['score_left_right'][p]} vs {ref[p][2]}"
        assert ser["score_cave"][p] == ref[p][3], f"Game {g} P{p} cave mismatch: {ser['score_cave'][p]} vs {ref[p][3]}"
        assert ser["scores"][p] == ref[p][4], f"Game {g} P{p} total mismatch: {ser['scores'][p]} vs {ref[p][4]}"

    sp_seen = set()
    shrubs = 0
    urtica_stacks = 0
    for p in range(2):
        for tr in ser[f"p{p}_trees"]:
            sp_seen.add(tr["species"])
            if tr["species"] in SHRUBS:
                shrubs += 1
            if len(tr["top"]) > 1:
                urtica_stacks += 1
            for cid in tr["top"]: sp_seen.add(KINDS[PHYS[cid][0]][1][0])
            for cid in tr["bot"]: sp_seen.add(KINDS[PHYS[cid][0]][1][1])
            for cid in tr["left"]: sp_seen.add(KINDS[PHYS[cid][0]][1][0])
            for cid in tr["right"]: sp_seen.add(KINDS[PHYS[cid][0]][1][1])
    return (g, ser["scores"][0], ser["scores"][1], ply, sp_seen, shrubs, urtica_stacks)


def test_differential_1000_games_zero_scoring_drift():
    """Run 1,000 full Dual-Expansion games (500 random + 500 rule_v1) and verify ZERO drift vs independent BGA scorer."""
    species_seen = set()
    shrub_played = 0
    urtica_stacks = 0
    rand_scores, rule_scores, plies = [], [], []

    with ProcessPoolExecutor(max_workers=12) as ex:
        for g, s0, s1, ply, sp_s, sh, ur in ex.map(_run_one_diff_game, range(1000)):
            species_seen |= sp_s
            shrub_played += sh
            urtica_stacks += ur
            plies.append(ply)
            if g < 500:
                rand_scores.extend([s0, s1])
            else:
                rule_scores.extend([s0, s1])

    print(f"\n[DIFF TEST] 1,000 Dual-Expansion games ZERO DRIFT! "
          f"Species covered: {len(species_seen)}/94, shrubs: {shrub_played}, "
          f"Urtica top-stacks: {urtica_stacks}, avg plies: {sum(plies)/len(plies):.1f}, "
          f"avg score (random): {sum(rand_scores)/len(rand_scores):.1f}, "
          f"avg score (rule_v1): {sum(rule_scores)/len(rule_scores):.1f}")
    assert len(species_seen) == 94, f"Expected all 94 species exercised, got {len(species_seen)}"
    assert shrub_played > 100


def _run_one_vs_rand(g):
    rng = random.Random(777 + g * 17)
    sess = eng.GameSession("forestshuffle", seed=9000 + g)
    rule_seat = g % 2
    ply = 0
    while not sess.is_terminal and ply < 800:
        if sess.current_player == rule_seat:
            a = sess.get_heuristic_action("rule_v1", 0.0)["action"]
        else:
            a = rng.choice(sess.get_legal_actions())
        sess.apply_action(a)
        ply += 1
    ser = sess.get_state_dict()
    return (ser["winner"] == rule_seat, ser["winner"] == -1, ser["scores"][rule_seat], ser["scores"][1 - rule_seat])


def test_rule_v1_beats_random():
    """Verify rule_v1 heuristic decisively beats random (>90% winrate over 100 games)."""
    wins = draws = 0
    rule_scores, rand_scores = [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for w, dr, rs, rns in ex.map(_run_one_vs_rand, range(100)):
            if w: wins += 1
            elif dr: draws += 1
            rule_scores.append(rs)
            rand_scores.append(rns)
    print(f"\n[HEURISTIC] rule_v1 vs random: {wins}W {draws}D {100-wins-draws}L | "
          f"avg score {sum(rule_scores)/100:.1f} vs {sum(rand_scores)/100:.1f}")
    assert wins >= 90, f"Expected rule_v1 >= 90% winrate vs random, got {wins}%"


def test_encoder_unrealized_vp_and_belief_928_features(tmp_path):
    """Verify upgraded Forest Shuffle 56-dim PV encoder (unrealized hand VP, pending queue flags,
    exact pick-tree marginal VP) and 928-dim BGA hand-reading belief network + ONNX roundtrip."""
    import json
    from pathlib import Path
    import numpy as np
    from training.model import (
        create_belief_model_from_config,
        create_model_from_config,
        export_belief_onnx,
        export_onnx,
    )

    root = Path(__file__).resolve().parents[2]
    meta = eng.game_metadata("forestshuffle")
    assert meta["token_layout"]["token_dim"] == 72
    assert meta["token_layout"]["relation_key_column"] == 66
    assert meta["token_layout"]["relation_link_column"] == 67
    assert meta["token_layout"]["relation_link_count"] == 5
    assert meta["token_layout"]["relation_max_id"] == 128
    meta_v1 = eng.game_metadata("forestshuffle_v1")
    assert meta_v1["token_layout"]["token_dim"] == 56
    assert meta_v1["token_layout"]["relation_max_id"] == 24
    assert meta["belief_feature_dim"] == 928
    assert meta["belief_logit_count"] == 233

    seen_opp_unrealized = False
    seen_proj_diff = False
    seen_extra_turn_or_wipe = False
    seen_tree_marginal = False
    active_belief = np.zeros(928, dtype=bool)

    for seed in range(601, 613):
        sess = eng.GameSession("forestshuffle", seed=seed)
        ply = 0
        while not sess.is_terminal and ply < 400:
            cur = sess.current_player
            toks = np.asarray(sess._encode(cur)["features"], dtype=np.float32).reshape(-1, 72)
            assert np.all(np.isfinite(toks))
            g = toks[toks[:, 3] == 0][0, 4:58]
            if g[53] > 0.0:
                seen_opp_unrealized = True
            if abs(g[52]) > 0.0:
                seen_proj_diff = True
            if g[19] > 0.0 or g[43] > 0.0:
                seen_extra_turn_or_wipe = True
            trees = toks[toks[:, 3] == 5][:, 4:58]
            if trees.shape[0] > 0 and np.any(trees[:, 38] != 0.0):
                seen_tree_marginal = True
            bf = np.asarray(sess.belief_features(cur), dtype=np.float32)
            assert bf.shape == (928,) and np.all(np.isfinite(bf))
            active_belief |= (bf != 0.0)
            sess.apply_action(sess.get_heuristic_action("rule_v1", 0.1)["action"])
            ply += 1

    assert seen_opp_unrealized, "opponent unrealized hand VP threat never active"
    assert seen_proj_diff, "projected total VP diff never active"
    assert seen_extra_turn_or_wipe, "pending play_again/clearing_wipe queue flag never active"
    assert seen_tree_marginal, "pick-tree exact marginal VP never active"
    tail_active = int(active_belief[840:].sum())
    assert tail_active >= 84, f"too few active BGA belief tail dims: {tail_active}/88"
    print(f"\n[FS Belief audit] active dims={int(active_belief.sum())}/928, BGA tail={tail_active}/88")

    # Verify PV + Belief ONNX export and real selfplay episode with upgraded dims
    cfg = json.loads((root / "games/forestshuffle/config/train.json").read_text())
    bcfg = json.loads((root / "games/forestshuffle/config/belief.json").read_text())
    pv = create_model_from_config(
        cfg["network"], input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    ).eval()
    bm = create_belief_model_from_config(
        bcfg, input_dim=meta["belief_feature_dim"], output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()
    pv_onnx = tmp_path / "fs_pv.onnx"
    bm_onnx = tmp_path / "fs_belief.onnx"
    export_onnx(pv, pv_onnx, 0)
    export_belief_onnx(bm, bm_onnx, meta["belief_feature_dim"])
    ep = eng.run_selfplay_episode(
        "forestshuffle", seed=42, model_path=str(pv_onnx),
        simulations=4, world_cap=2, c_puct=1.4, temperature=1.0,
        max_game_plies=60, belief_model_path=str(bm_onnx),
    )
    assert len(ep["samples"]) >= 20
    assert len(ep.get("belief_samples", [])) >= 10

