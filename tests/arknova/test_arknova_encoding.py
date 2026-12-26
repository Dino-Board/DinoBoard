"""Ark Nova token encoder: every token decoded and compared with independent sources, the layout the
network is built from, hidden information, and the documentation of the layout."""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import dinoboard_engine as engine
from conftest import get_test_model

sys.path.insert(0, str(Path(__file__).parent))
import arknova_checks as checks  # noqa: E402
from arknova_reference import (GAME, ROOT, BGA_PROMOS, atom_index, atom_names, card_index, cards, decode, known_to,  # noqa: E402
                               layout, own_slots, sponsor_endgame, target_appeal)

# Features that need a rare situation (Hypnosis, Snapping 2, Dominance, the Engineer, an extra
# action offered as a decision, a donation followed by another decision, a conservation project
# stored in the Caves, ...). The games below do
# not reach them with a non-zero value; they are compared whenever they occur, and the larger runs
# of the same checker (see docs/games/arknova_api.md, Verification) cover them; Dominance has
# test_dominance_offers_only_the_primates_project.
RARE = {("decision", "turn_borrowed"), ("decision", "extra_from_opponent"), ("decision", "can_replenish"),
        ("decision", "replenish_between"), ("decision", "only_one"), ("decision", "turn_xtoken"),
        ("decision", "engineer_used"), ("decision", "chosen_map_token"), ("decision", "optional"),
        ("decision", "extra_actions"), ("decision", "donated"), ("decision", "mid_multi_snap"),
        ("decision", "pilfer_money"), ("decision", "hypnosis_reach"), ("global", "final_turns"),
        ("project", "public_list"), ("project", "opp_maybe_tucked"), ("project", "opp_tucked"),
        ("enclosure", "target"), ("project", "my_stored"),
        # Marine Worlds expansion-only features (verified active in test_arknova_mw.py)
        ("global", "marine_worlds"), ("global", "generic_uni_available"), ("global", "new_unis_available"),
        ("global", "rep_bonus_tile"), ("global", "partner_zoo_supply"), ("global", "base_uni_supply"),
        ("global", "mw_turn_flags"), ("global", "after_mw_bonus"), ("decision", "draft_phase"),
        ("decision", "mw_stage"), ("decision", "mw_variant"), ("decision", "mw_extra_cost"),
        ("decision", "build_extra_used"), ("player", "gray_tiles"), ("player", "hand_plus1"),
        ("player", "no_placement_bonuses"), ("player", "donations_made"), ("player", "camouflage_left"),
        ("player", "landscape_xtoken_used"), ("player", "reef_dwellers"), ("decision", "my_draft_pool"),
        ("decision", "my_draft_kept"), ("card", "wave"), ("card", "reef"), ("project", "plan_bonus"),
        ("decision", "free_build_extra_appeal"), ("decision", "from_gray"),
        ("decision", "shark_appeal"), ("decision", "shark_appeal_odd"),
        ("reward", "determination"),
        # Marine Worlds expansion-only features (verified active in test_arknova_mw.py)
        ("player", "reef_dwellers_count"), ("player", "reef_cascade_value"), ("card", "wave_flush_risk")}


def test_every_token_decodes_to_the_state():
    """Every feature of every token, in random and greedy games, against the UI serialization of the
    same state, the truth's private slots, the card table and map parsed from the sources, and (for
    the "can I do this now" flags) the legal actions. Also: the selfplay sample equals the encoding of
    the ground-truth state bit for bit, and the other player's view of the same state passes the
    same checks and mirrors this one."""
    ck = checks.Checker()
    # The seed picks the map, so that every map rule feature is reached: random 19 and 9 are on map 9,
    # 12 and 205 on T1 (205 discards for strength), 0 on 10, 36 on 14, 8 on 4, 58 on 5, 39 on 6, 6 on
    # 11, 22 on 12; greedy 21 on 13, 47 on 2 (and chooses a reward). Random 48 reaches Venom and a
    # project in a private list, greedy 49 and 50 end-of-game appeal, random 39 Constriction.
    for seed in (19, 12, 9, 31, 0, 36, 48, 8, 58, 39, 6, 22, 218, 10, 80, 188):
        checks.check_episode(ck, seed, "random", stride=5, perspective_every=6)
    for seed in (0, 21, 25, 49, 50, 69, 47):
        checks.check_episode(ck, seed, "greedy", stride=3, perspective_every=8)
    assert ck.decisions > 600
    assert not ck.unchecked(), f"features never compared: {ck.unchecked()}"
    missing = set(ck.never_nonzero()) - RARE
    assert not missing, f"features never compared with a non-zero value: {sorted(missing)}"


def test_dominance_offers_only_the_primates_project():
    """decision.only_one. A Dominance animal played while base project 108 (primates) is still in the
    base project pile lets its owner take only that project (abilities: kDOMINANCE). Greedy game 0
    reaches it: there the flag is set, the legal atoms are that project's list atom and skip, and the
    whole encoding passes the full check; in every other decision of the game the flag is 0."""
    table, idx = cards(), card_index()
    dominance = next(c["id_str"] for c in table if "DOMINANCE" in c["abilities"])
    ck = checks.Checker()
    episode = checks.Episode(32, "greedy")
    found = 0
    for n, sample, me, state, core, legal in episode.steps():
        toks = decode(sample["features"])
        top = core["stack"][-1]
        if top["kind"] != "ab_project" or "only" not in top["data"]:
            assert toks[1]["only_one"] == 0, f"decision {n}"
            continue
        assert toks[1]["only_one"] == 1.0
        assert top["data"]["only"] == ["108"] and dominance in core["players"][me]["zoo_cards"]
        pile = core["base_project_deck"]
        assert len(pile) > 1, "the pile holds other projects that Dominance must not offer"
        (pick,) = set(legal) - {"skip"}
        assert "skip" in legal and pick.startswith("list:")
        anchor = checks.binding()[atom_index()[pick]][0]
        assert next(t for t in toks if t.anchor == anchor).card() == idx["108"], "the list atom is not project 108"
        public = [t for t in toks if t.type == "project" and t["public_list"] == 1.0]
        assert sorted(t.card() for t in public) == sorted(idx[c] for c in pile)
        checks.check_state(ck, toks, me, core, episode.own, state, episode.tracker, legal)
        found += 1
    assert found >= 1


def test_discard_and_unseen_pools_account_for_every_card():
    """global.discard_* / unseen_*. Over a greedy game: when cards are discarded the discard columns
    change, and the regular cards counted by the discard and unseen type columns plus those in the
    zones visible to the perspective make up every regular card of the game exactly once. The
    unseen cards are exactly as many as the deck plus the opponent's hidden regular cards, and
    every one of those is unseen."""
    table, idx = cards(), card_index()
    types = ("animal", "sponsor", "project")
    in_game = [not c["marine_world"] for c in table]
    totals = np.array([sum(c["type"] == t for c, used in zip(table, in_game) if used) for t in types])
    pool_totals = totals
    regular = {i for i, c in enumerate(table) if c["type"] != "endgame" and in_game[i]}
    episode = checks.Episode(6, "greedy")
    previous, grew = None, 0
    for n, sample, me, state, core, legal in episode.steps():
        own, opp, tracker = episode.own, 1 - me, episode.tracker
        toks = decode(sample["features"])
        g, me_tok, opp_tok = toks[0], toks[2], toks[3]
        assert not opp_tok["unseen_type"].any() and not opp_tok["unseen_final"].any()
        discard = sorted(own[me]["discard"])
        if previous is not None and len(discard) > len(previous[0]):
            assert not np.array_equal(g["discard_type"], previous[1]) or not np.array_equal(
                g["discard_icons"], previous[2]), f"decision {n}: cards discarded, discard columns unchanged"
            grew += 1
        previous = (discard, g["discard_type"], g["discard_icons"])
        # Every regular card, once: the discard cards I see, the zones I see, and the unseen pool.
        visible = [idx[c] for c in [c for c in core["display"] if c is not None] + core["base_projects"] +
                   core["base_project_deck"] + core["projects"] + core["players"][0]["zoo_cards"] +
                   core["players"][1]["zoo_cards"]]
        visible += [idx[c] for f in core["stack"] if f["kind"] in ("ab_hunter", "ab_scuba") for c in f["data"]["cards"]]
        visible += list(own[me]["hand"]) + own[me]["tucked"] + own[me]["stored"] + [c for fr in own[me]["private"] for c in fr]
        visible += sorted(tracker.shown(opp) | tracker.maybe[opp] | tracker.known_tucked[opp])
        visible = [c for c in visible if c in regular]
        unseen = sorted(regular - set(discard) - set(visible))
        counts = collections.Counter(discard + visible + unseen)
        assert set(counts) == regular and set(counts.values()) == {1}, f"decision {n}: a card in two places"
        by_type = lambda cs: np.array([sum(table[c]["type"] == t for c in cs) for t in types])  # noqa: E731
        from_encoder = np.rint((g["discard_type"] + me_tok["unseen_type"]) * pool_totals).astype(int)
        assert (from_encoder + by_type(visible) == totals).all(), f"decision {n}"
        assert (np.rint(me_tok["unseen_type"] * pool_totals) == by_type(unseen)).all()
        # The truth: the deck and the opponent's hidden regular cards (including dark discards) are the unseen pool.
        opp_dark_discard = own[opp]["discard"] - own[me]["discard"]
        hidden = ((own[opp]["hand"] - tracker.shown(opp)) | set(own[opp]["tucked"]) | set(own[opp]["stored"]) |
                  opp_dark_discard | {c for fr in own[opp]["private"] for c in fr}) - tracker.maybe[opp] - tracker.known_tucked[opp]
        hidden &= regular
        assert hidden <= set(unseen) and len(unseen) == len(core["deck"]) + len(hidden), f"decision {n}"
    assert grew >= 5


def test_pools_do_not_read_hidden_cards():
    """The global token (pools included) and the whole encoding are the same for two worlds that
    differ only in the opponent's hidden hand, tucked, final and private slots: the replayed truth,
    and a copy where each of those slots holds another card I have not seen."""
    for seed, p in ((2, 0), (9, 1)):
        truth = engine.GameSession(GAME, seed=seed)
        rng, noise = random.Random(seed), random.Random(seed + 7)
        actions, decisions, compared = [], 0, 0
        while not truth.is_terminal and compared < 12:
            decisions += truth.current_player == p
            if truth.current_player == p and decisions % 6 == 0:
                world = engine.GameSession(GAME, seed=seed)
                for a in actions:
                    world.apply_action(a)
                me_tok = decode(truth._encode(p)["features"])[2]
                core = json.loads(truth.get_state_dict()["core_json"])
                own = {q: own_slots(truth, q) for q in (0, 1)}
                shown = {card_index()[c] for c in core["players"][1 - p]["public_hand"]}
                known = known_to(p, core, own, shown)
                pool = [c for c in range(len(cards())) if c not in known]
                hand = own[1 - p]["hand"] - shown
                for c in hand:
                    world._force_write_field("hand", [1 - p, c], 0)
                for c in noise.sample(sorted(set(pool) - hand), len(hand)):
                    world._force_write_field("hand", [1 - p, c], 1)
                for field, n in (("final_cards", 6), ("tucked", 24), ("final_known", 17), ("stored", 3)):
                    for i in range(n):
                        world._force_write_field(field, [1 - p, i], noise.choice(pool))
                for k in range(4):
                    for j in range(6):
                        world._force_write_field("private_cards", [1 - p, k, j], noise.choice(pool))
                assert own_slots(world, 1 - p) != own[1 - p] or not hand
                assert np.array_equal(truth._encode(p)["features"], world._encode(p)["features"]), (
                    f"seed {seed} after {len(actions)} moves")
                assert me_tok["unseen_type"].any()
                compared += 1
            a = rng.choice(truth.get_legal_actions())
            truth.apply_action(a)
            actions.append(a)
        assert compared >= 6


def test_layout_is_what_the_network_is_built_from():
    meta = engine.game_metadata(GAME)
    tl, lay = meta["token_layout"], layout()
    assert tl["variable_tokens"] and tl["token_positions"] and meta["feature_dim"] == 0
    assert tl["token_dim"] == lay.token_dim == 256 and lay.header == 7
    assert tl["num_token_types"] == len(lay.type_names) == 9
    assert tl["num_pointer_heads"] == lay.raw["num_heads"] == 6
    widest = max(o + w for feats in lay.features.values() for o, w in feats.values())
    assert lay.rel_key == lay.header + widest == 251 and lay.rel_link == 252 and lay.rel_count == 4
    assert lay.rel_max_id == 160
    assert lay.token_dim == ((lay.header + widest + 5 + 7) // 8) * 8 and lay.token_dim % 8 == 0
    for name, feats in lay.features.items():  # contiguous, in order, no overlap
        at = 0
        for feature, (offset, width) in feats.items():
            assert offset == at and width > 0, f"{name}.{feature}"
            at += width
    assert tl["num_anchor_ids"] == sum(n for _, n in lay.anchors.values())
    assert tl["num_entity_ids"] == 1 + sum(n for _, n in lay.entities.values()) == 310
    assert set(tl["action_token"]) == {-1} and set(tl["action_head"]) == {-1}
    assert len(tl["anchor_action"]) == tl["num_anchor_ids"] * tl["num_pointer_heads"]
    # Each pointer atom class sits on one anchor range and one head.
    names, heads = atom_names(), tl["num_pointer_heads"]
    where = {}
    for i, a in enumerate(tl["anchor_action"]):
        if a >= 0:
            where.setdefault(names[a].split(":")[0], set()).add((lay.anchor_name(i // heads + 1)[0], i % heads))
    cell = {("cell", h) for h in range(6)}
    assert where == {
        "hand": {("hand", 0)}, "hand_discard": {("hand", 1)}, "zoo": {("zoo", 0)}, "zoo_give": {("zoo", 1)},
        "display": {("display", 0)}, "display_discard": {("display", 1)}, "snap": {("display", 2)},
        "display_mark": {("display", 3)},
        "project": {("project", 0)}, "list": {("public_list", 0)}, "private": {("private_list", 0)},
        "final_discard": {("final", 1)}, "stored": {("stored", 0)}, "enclosure": {("enclosure", 0)}, "cell": cell}
    assert meta["action_space"] == json.loads((ROOT / "games/arknova/config/game.json").read_text())[
        "variants"]["arknova"]["action_space"]


# ---- positions built on the midgame state exported from ark-nova-ai: player 0 has one empty
# 4-space standard enclosure (building 0), a unique building (1) and a petting zoo (2) ------------

def _midgame():
    states = json.loads((Path(__file__).parent / "data" / "ark_nova_ai_states.json").read_text())
    return states["midgame"]["state"]


def _deal(state, p, ids):
    """Player p's hand becomes `ids`, taken from the deck; its old hand goes to the deck."""
    pl = state["players"][p]
    assert all(i in state["deck"] for i in ids)
    state["deck"] = [i for i in state["deck"] if i not in ids] + pl["hand"]
    pl["hand"], pl["public_hand"] = list(ids), []


def _player_token(state, p=0):
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(state))
    toks = decode(gs._encode(p)["features"])
    return next(t for t in toks if t.type == "player" and t["me"] == 1.0), toks, json.loads(
        gs.get_state_dict()["core_json"])


def _plain_animals(state, n, max_size):
    """n animals in the deck that live in a standard enclosure of at most max_size spaces and have
    no condition, no terrain need and an appeal."""
    found = [c for c in cards() if c["type"] == "animal" and c["id_str"] in state["deck"] and
             1 <= c["enc_standard"] <= max_size and not c["enc_rock"] and not c["enc_water"] and
             not any(c["req"].values()) and c["min_reputation"] < 0 and c["max_appeal"] < 0 and c["appeal"] > 0]
    found.sort(key=lambda c: -c["appeal"])
    assert len(found) >= n
    return found[:n]


def test_best_animals_houses_each_animal_apart():
    """player.best_animals: two animals that each fit the only empty standard enclosure cannot both be
    played into it; with a second empty enclosure they can."""
    state = _midgame()
    pl = state["players"][0]
    pl["slots"] = ["association", "build", "cards", "sponsors", "animals"]  # Animals 5: two animals
    pl["money"] = 80
    a, b = _plain_animals(state, 2, 3)
    _deal(state, 0, [a["id_str"], b["id_str"]])
    tok, toks, _ = _player_token(state)
    for t in toks:
        if t.type == "card" and t["my_hand"] == 1.0:
            assert t["has_place"] == 1.0 and t["affordable"] == 1.0 and t["req_ok"] == 1.0
    assert round(tok["best_animals"] * 15) == max(a["appeal"], b["appeal"])
    unique = pl["buildings"][1]
    unique.update(kind="enclosure", name=None)  # a second empty enclosure, 3 spaces
    pl["zoo_cards"].remove("249")
    state["discard"].append("249")
    tok, _, _ = _player_token(state)
    assert round(tok["best_animals"] * 15) == a["appeal"] + b["appeal"]


def test_best_project_counts_the_released_animal():
    """player.best_project / best_project_release / best_turn_vp: supporting a release project takes
    the released animal's appeal, and the victory points net of it are what best_turn_vp adds."""
    state = _midgame()
    pl = state["players"][0]
    pl["slots"] = ["animals", "build", "cards", "sponsors", "association"]  # Association 5
    pl["workers_out"], pl["appeal"] = {}, 20
    table = cards()
    for project in (c for c in table if c["proj_category"] == "kProjRelease" and c["id_str"] in state["deck"]):
        icon = project["proj_icon"][len("kPIcon_"):]
        animal = next((c for c in table if c["type"] == "animal" and c["tags"][icon] and c["appeal"] > 0 and
                       1 <= c["enc_standard"] <= 4 and not c["enc_rock"] and not c["enc_water"] and
                       c["id_str"] in state["deck"]), None)
        if animal is not None:
            break
    else:
        pytest.fail("no release project in the deck with an animal for it")
    # The levels split the animals by size: the released animal's size picks its level.
    cp = next(s["rewards"]["conservation"] for s in project["slots"]
              if max(s["size_min"], 0) <= animal["size"] <= (s["size_max"] if s["size_max"] >= 0 else 99))
    _deal(state, 0, [project["id_str"]])
    state["deck"].remove(animal["id_str"])
    pl["zoo_cards"].append(animal["id_str"])
    pl["housing"] = {animal["id_str"]: [0, 0]}
    pl["buildings"][0]["occupied"] = True
    tok, _, _ = _player_token(state)
    assert round(tok["best_project"] * 5) == cp
    assert round(tok["best_project_release"] * 10) == animal["appeal"]
    gain = (20 - animal["appeal"] - target_appeal(pl["conservation"] + cp)) - (20 - target_appeal(pl["conservation"]))
    assert round(tok["best_turn_vp"] * 15) == max(gain, 0)


def test_hand_sponsor_yields_its_end_of_game_effect():
    """card.yield of a sponsor in my hand: what its end-of-game effect would score were it played now
    (here 260, conservation for every 6 empty spaces of the zoo)."""
    state = _midgame()
    _deal(state, 0, ["260"])
    _, toks, core = _player_token(state)
    t = next(t for t in toks if t.type == "card" and t["my_hand"] == 1.0)
    conservation, appeal = sponsor_endgame(core["players"][0], cards()[card_index()["260"]], core["map"], in_zoo=False)
    assert conservation > 0
    assert np.allclose(t["yield"], [conservation / 4, appeal / 10])


def _random_belief_model(tmp_path):
    import torch

    from training.model import create_belief_model_from_config, export_belief_onnx

    meta = engine.game_metadata(GAME)
    cfg = json.loads((ROOT / "games/arknova/config/belief.json").read_text())
    torch.manual_seed(5)
    net = create_belief_model_from_config(cfg, input_dim=meta["belief_feature_dim"],
                                          output_dim=meta["belief_logit_count"],
                                          sequence_layout=meta["belief_sequence_layout"]).eval()
    # A new net's last layer is zero (the uniform deal); a random one makes its hands depend on the features.
    torch.nn.init.normal_(net.head[-1].weight, std=0.3)
    path = tmp_path / "belief.onnx"
    export_belief_onnx(net, path, meta["belief_feature_dim"])
    return str(path)


@pytest.mark.parametrize("with_belief", [False, True])
def test_search_does_not_depend_on_hidden_slots(with_belief, tmp_path):
    """Three sessions with the same seed (so the search and its world sampling use the same random
    numbers) whose states differ only in the slots hidden from the searching player: the truth's own
    view (placeholders), an observation-fed session still holding the initial deal's true values
    (like selfplay's per-seat states), and one whose hidden slots are overwritten with garbage
    before every search. The root visit counts and the searched values must be identical. With a
    belief net its hands are dealt into every sampled world, so its features and the pool it draws
    from must not read hidden slots either."""
    model = get_test_model(GAME)
    belief = _random_belief_model(tmp_path) if with_belief else ""
    table = cards()
    for seed, p in ((2, 0), (4, 1)):
        truth = engine.GameSession(GAME, seed=seed, model_path=model, belief_model_path=belief)
        stale = engine.GameSession(GAME, seed=seed, model_path=model, belief_model_path=belief)
        garbage = engine.GameSession(GAME, seed=seed, model_path=model, belief_model_path=belief)
        first = truth.extract_initial_observation(p)
        stale.apply_initial_observation(p, first)
        garbage.apply_initial_observation(p, first)
        rng, noise = random.Random(seed), random.Random(seed + 100)
        searched = decisions = 0
        while not truth.is_terminal and searched < 25:
            legal = truth.get_legal_actions()
            if truth.current_player == p:
                decisions += 1
                assert sorted(stale.get_legal_actions()) == sorted(legal)
                if decisions % 9 == 0 and len(legal) > 1:
                    shown = {card_index()[c] for c in
                             json.loads(garbage.get_state_dict()["core_json"])["players"][1 - p]["public_hand"]}
                    for c in range(len(table)):
                        if c not in shown:
                            garbage._force_write_field("hand", [1 - p, c], noise.randint(0, 1))
                    for field, n in (("final_cards", 6), ("tucked", 24), ("final_known", 11), ("stored", 3)):
                        for i in range(n):
                            garbage._force_write_field(field, [1 - p, i], noise.randint(-1, len(table) - 1))
                    for k in range(4):
                        for j in range(6):
                            garbage._force_write_field("private_cards", [1 - p, k, j], noise.randint(-1, len(table) - 1))
                    kw = dict(simulations=24, temperature=0.0, opponent_selection="prior", world_cap=8)
                    stats = [g.get_ai_action(**kw)["stats"] for g in (truth, stale, garbage)]
                    # Visit counts, and the network's values averaged over the searched nodes as exact
                    # floats: an encoding that read a hidden slot would move them.
                    found = [(s["root_actions"], s["root_action_visits"], s["root_values"], s["action_values"])
                             for s in stats]
                    assert found[0] == found[1] == found[2], f"seed {seed} decision {decisions}"
                    searched += 1
            trace = truth.apply_action_with_trace(rng.choice(legal), p)
            for g in (stale, garbage):
                g.apply_observation(trace["action"], events=trace["events"], public_snapshot=trace["public_snapshot"])
        assert searched >= 15


def test_relation_bias_animal_enclosure_graph():
    """RelationBias cols 242..246 across multi-seed base and Marine Worlds rollouts: housed animals
    and candidate animals link only to existing same-owner enclosure keys, opp enclosures sit on
    board_group == 2, and MW encoding paths stay in bounds."""
    housed_edges = candidate_edges = cross_player_edges = opp_enc_seen = mw_steps = 0
    for game_id, seeds in ((GAME, (6, 21, 47)), ("arknova_mw", (1, 7))):
        for seed in seeds:
            ep = engine.run_heuristic_episode(game_id=game_id, seed=seed, temperature=0.0,
                                              max_game_plies=600, heuristic_selector="greedy")
            for sample in ep["samples"][::3]:
                toks = decode(sample["features"])
                if game_id == "arknova_mw":
                    mw_steps += 1
                    assert toks[0]["marine_worlds"] == 1.0 or toks[1]["draft_phase"].any()
                my_keys = {t.rel_key for t in toks if t.type == "enclosure" and t["mine"] == 1.0}
                opp_keys = {t.rel_key for t in toks if t.type == "enclosure" and t["opponent"] == 1.0}
                proj_keys = {t.rel_key for t in toks if t.type == "project" and t.rel_key > 0}
                final_keys = {t.rel_key for t in toks if t.type == "card" and t["my_final"] == 1.0 and t.rel_key > 0}
                my_allowed = my_keys | proj_keys | final_keys
                assert all(1 <= k <= 58 for k in my_keys) and all(59 <= k <= 116 for k in opp_keys)
                assert all(121 <= k <= 132 for k in proj_keys) and all(140 <= k <= 145 for k in final_keys)
                for t in toks:
                    assert 0 <= t.rel_key <= 160 and all(1 <= lk <= 160 for lk in t.rel_links)
                    if t.type == "enclosure" and t["opponent"] == 1.0:
                        assert t.board_group in (0, 2)
                        opp_enc_seen += t.board_group == 2
                    if t.type == "card" and t.rel_links:
                        if t["my_zoo"] == 1.0:
                            housed_edges += len(set(t.rel_links) & my_keys)
                            cross_player_edges += len(set(t.rel_links) - my_allowed)
                        elif t["opp_zoo"] == 1.0:
                            housed_edges += len(t.rel_links)
                            cross_player_edges += len(set(t.rel_links) - opp_keys)
                        else:
                            candidate_edges += len(set(t.rel_links) & my_keys)
                            cross_player_edges += len(set(t.rel_links) - my_allowed)
                    elif t.type in ("project", "enclosure") and t.rel_links:
                        cross_player_edges += len(set(t.rel_links) - final_keys)
    assert housed_edges > 0 and candidate_edges > 0 and cross_player_edges == 0
    assert opp_enc_seen > 0 and mw_steps > 20


DOC = ROOT / "docs" / "games" / "arknova_api.md"


def _doc_tables(text):
    """`### name ...` heading -> the rows of the first table under it, as lists of cells."""
    tables = {}
    for section in re.split(r"^### ", text, flags=re.M)[1:]:
        title = section.split("\n", 1)[0]
        lines = section.splitlines()
        start = next((i for i, line in enumerate(lines) if line.startswith("|")), None)
        if start is None:
            continue
        end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines[start:end]]
        tables[title.split()[0].strip("`")] = rows[2:]  # without the header and the |---| row
    return tables


def test_docs_list_every_feature_and_atom():
    """docs/games/arknova_api.md documents the layout the engine reports: per token type every
    feature with its offset and width, the anchor and entity ranges, and every atom range."""
    lay, tables = layout(), _doc_tables(DOC.read_text())
    for name, feats in lay.features.items():
        documented = [(row[2].strip("`"), int(row[0].split("-")[0]), int(row[1])) for row in tables[name]]
        assert documented == [(f, o, w) for f, (o, w) in feats.items()], f"token type {name}"
        for row in tables[name]:  # "a-b" ranges are written out for wide features
            first, _, last = row[0].partition("-")
            assert int(last or first) == int(first) + int(row[1]) - 1
    assert [(r[0].strip("`"), int(r[1]), int(r[2])) for r in tables["anchors"]] == [
        (n, base, count) for n, (base, count) in lay.anchors.items()]
    assert [(r[0].strip("`"), int(r[1]), int(r[2])) for r in tables["entities"]] == [
        (n, base, count) for n, (base, count) in lay.entities.items()]
    names = atom_names()
    at = 0
    for row in tables["atoms"]:
        first, count, pattern = int(row[0]), int(row[1]), row[2].strip("`")
        assert first == at, f"atom table: {pattern} should start at {at}"
        for a in range(first, first + count):
            assert re.fullmatch(pattern, names[a]), f"atom {a} is {names[a]}, documented as {pattern}"
        at += count
    assert at == len(names) == engine.game_metadata(GAME)["action_space"]
