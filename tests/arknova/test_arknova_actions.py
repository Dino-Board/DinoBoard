"""Ark Nova factored actions: one meaning per atom, order-free setup discards, long public lists, and
where the network reads each logit from."""
from __future__ import annotations

import collections
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as engine
from conftest import get_test_model

sys.path.insert(0, str(Path(__file__).parent))
from arknova_checks import binding  # noqa: E402
from arknova_reference import GAME, BGA_PROMOS, atom_index, atom_names, card_index, cards, decode, own_slots  # noqa: E402

TAKE, GIVE, PICK = "take", "give", "pick"  # gain / play / keep it; give it up; a choice of neither kind
# Every atom class (the part of the atom's name before ':') that can be legal in each decision
# frame, and what choosing it means there. An atom class is one family of logits.
MEANING = {
    "setup_keep": {"hand_discard": GIVE},
    # hand_discard: Tournament 1's discard for +1 strength; stored: take back a card the Caves store
    "turn": {"act": PICK, "xtoken": PICK, "hand_discard": GIVE, "stored": TAKE},
    "extra_action": {"act": PICK, "xtoken": PICK, "skip": PICK,  # xtoken: Determination's any action
                     "hand_discard": GIVE},
    "multiplier_repeat": {"act": PICK, "repeat": PICK, "skip": PICK},  # act: the strength of the repeat
    "ab_archaeologist": {"cell": PICK},  # the uncovered bonus space taken
    "act_cards": {"deck": TAKE, "display": TAKE, "snap": TAKE},
    "take_card": {"deck": TAKE, "display": TAKE},
    "discard_hand": {"hand_discard": GIVE},
    "act_build": {"build": PICK, "engineer": PICK, "cell": PICK, "done": PICK},
    "free_build": {"place": PICK, "cell": PICK, "skip": PICK},
    "sponsor_building": {"cell": PICK, "place": PICK},  # place: a choice only next to the harbour
    "act_animals": {"hand": TAKE, "display": TAKE, "enclosure": PICK, "done": PICK},
    "act_sponsors": {"hand": TAKE, "display": TAKE, "break": PICK, "done": PICK},
    "paid_sponsor": {"hand": TAKE, "skip": PICK},
    "act_association": {"reputation": PICK, "partner_zoo": TAKE, "university": TAKE, "project": PICK, "hand": TAKE,
                        "display": TAKE, "position": PICK, "map_token": PICK, "zoo_give": GIVE, "donate": PICK,
                        "done": PICK},
    "gain_partner_zoo": {"partner_zoo": TAKE, "skip": PICK},  # skip: none can be taken
    "gain_university": {"university": TAKE, "skip": PICK},
    "upgrade": {"upgrade": PICK},
    "upgrade_or_worker": {"upgrade": PICK, "worker": PICK},
    "conservation_tile": {"money": TAKE, "tile": TAKE},
    "clever": {"clever": PICK, "skip": PICK},
    "place_multiplier": {"multiplier": PICK},
    "discard_final": {"final_discard": GIVE},
    "ab_sun": {"hand_discard": GIVE, "done": PICK},
    "ab_pouch": {"hand_discard": GIVE, "done": PICK},
    # hand, display: the Rescue Station's Digging puts the animal under the map (into the zoo)
    "ab_dig": {"hand_discard": GIVE, "display_discard": GIVE, "done": PICK, "hand": TAKE, "display": TAKE},
    "ab_snap": {"display": TAKE, "replenish": PICK, "skip": PICK},
    "ab_pick": {"private": TAKE},
    "ab_resist": {"private": TAKE},
    "ab_hunter": {"list": TAKE},  # skip, with no animal revealed, is the only option: never a choice
    "ab_project": {"list": TAKE, "skip": PICK},
    "ab_boost": {"boost": PICK, "skip": PICK},
    "ab_pilfer": {"give_card": GIVE, "give_money": GIVE},
    "move_animals": {"zoo": PICK, "done": PICK},
    "okapi_stable": {"yes": PICK, "no": PICK},
    "waza_kind": {"kind": PICK},
    # The Zoo Map Packs' and Tournament 1's decisions.
    "ab_mark": {"display_mark": PICK},
    "ab_shark": {"display_discard": GIVE, "done": PICK},
    "ab_cut_down": {"enclosure": PICK, "skip": PICK},
    "ab_extra_shift": {"task": PICK, "skip": PICK},
    "ab_store": {"hand_discard": GIVE, "skip": PICK},
    "continent_marker": {"continent": PICK, "geo_bonus": PICK, "skip": PICK},
    "person_sponsor": {"hand": TAKE, "skip": PICK},
}
# The harbour (Map 4) is offered on top of any decision of the player whose turn it is: "harbor",
# then the hand card to discard for 3 money.
HARBOR = {"harbor": PICK, "hand_discard": GIVE}


def _core(gs):
    return json.loads(gs.get_state_dict()["core_json"])


def test_no_atom_means_both_taking_and_giving():
    """F1. The declared meanings never put "take" and "give" on one atom class, and the table is the
    complete list of what the rules offer: over 75 random games (on random maps) exactly these
    (frame, atom class) pairs are legal."""
    by_class = collections.defaultdict(set)
    for classes in list(MEANING.values()) + [HARBOR]:
        for cls, meaning in classes.items():
            by_class[cls].add(meaning)
    mixed = {cls: m for cls, m in by_class.items() if {TAKE, GIVE} <= m}
    assert not mixed, f"atom classes used for both taking and giving: {mixed}"

    names = atom_names()
    seen, harbor = set(), set()
    # 106: a unique building placed with the "place" atom; 477/1774: a partner zoo gain that may be skipped;
    # 92: Archaeologist's free placement bonus; 96: a replenish between snaps; 210: Cut Down; 975: a
    # partner zoo gain that may be skipped; 823: Tournament 1's discard before an extra action
    for seed in [*range(75), 77, 81, 92, 96, 106, 123, 210, 477, 823, 975, 1774]:
        gs = engine.GameSession(GAME, seed=seed)
        rng = random.Random(seed)
        while not gs.is_terminal:
            state = gs.get_state_dict()
            frame = json.loads(state["core_json"])["stack"][-1]["kind"]
            after_harbor = state["prefix"].split() == ["harbor"]
            legal = gs.get_legal_actions()
            for a in legal:
                cls = names[a].split(":")[0]
                if cls == "harbor" or after_harbor:
                    assert cls in HARBOR, f"atom {names[a]} after the harbour"
                    harbor.add(cls)
                    continue
                assert cls in MEANING[frame], f"atom {names[a]} is legal in frame {frame}: declare its meaning"
                seen.add((frame, cls))
            gs.apply_action(rng.choice(legal))
    declared = {(frame, cls) for frame, classes in MEANING.items() for cls in classes}
    assert seen == declared, f"declared but never legal in these games: {sorted(declared - seen)}"
    assert harbor == set(HARBOR), f"the harbour was never offered in these games: {sorted(harbor)}"


def test_card_atoms_do_what_their_class_says():
    """F1, behaviour: after a "take" atom of a card the card is in my hand, my zoo or in play; after
    a "give" atom it is in the discard pile or tucked; `money` gains money and `give_money` loses it."""
    names, idx, index = atom_names(), card_index(), atom_index()
    done, pilfered = collections.Counter(), collections.Counter()
    for seed in [*range(12), 21, 22, 26, 43, 57, 62, 65, 76, 85]:  # 21: a Hunter reveal; 22-85: Pilfering
        gs = engine.GameSession(GAME, seed=seed)
        rng = random.Random(seed)
        pending = []  # (atom class, frame, mover, card index or None, facts before)
        while not gs.is_terminal:
            core = _core(gs)
            me, frame = gs.current_player, core["stack"][-1]
            action = rng.choice(gs.get_legal_actions())
            if frame["kind"] == "ab_pilfer":  # rare: take both answers in turn
                answer = "give_money" if pilfered["give_money"] <= pilfered["give_card"] else "give_card"
                pilfered[answer] += 1
                action = index[answer]
                assert action in gs.get_legal_actions()
            cls, _, arg = names[action].partition(":")
            own = {p: own_slots(gs, p) for p in (0, 1)}
            card = None
            if cls in ("hand", "hand_discard", "zoo_give"):
                card = int(arg)
            elif cls in ("display", "display_discard", "snap"):
                card = idx[core["display"][int(arg)]]
            elif cls == "final_discard":
                card = own[me]["final"][int(arg)]
            elif cls == "private":
                k = sum(f["kind"] in ("ab_pick", "ab_resist") and f["player"] == me for f in core["stack"][:-1])
                card = own[me]["private"][k][int(arg)]
            elif cls == "list" and frame["kind"] == "ab_hunter":
                card = idx[frame["data"]["cards"][int(arg)]]
            # A marked display card that is discarded goes to the hand of the player who marked it.
            marker = core["display_marks"][int(arg)] if cls == "display_discard" else None
            pending.append((cls, frame["kind"], me, card, core, own, marker))
            gs.apply_action(action)
            if gs.get_state_dict()["prefix"]:
                continue  # the option is not complete yet
            after = _core(gs)
            own_after = {p: own_slots(gs, p) for p in (0, 1)}
            reshuffled = len(after["deck"]) > len(core["deck"])
            harbor = pending[0][0] == "harbor"  # the card goes to the discard pile whatever the decision
            for cls, kind, p, card, before, own_before, marker in pending:
                mine, cid = after["players"][p], cards()[card]["id_str"] if card is not None else None
                in_play = card is not None and (cid in mine["zoo_cards"] or cid in after["projects"])
                if cls in ("hand", "display", "snap", "private", "list") and card is not None:
                    kept = card in own_after[p]["hand"] or card in own_after[p]["final"] or in_play
                    assert kept, f"{cls} in {kind}: card {cid} was not gained (seed {seed})"
                    assert cid not in after["discard"] and card not in own_after[p]["tucked"]
                elif cls in ("hand_discard", "display_discard"):
                    assert (card not in own_after[p]["hand"] or marker == p) and not in_play
                    if kind == "ab_pouch" and not harbor:
                        assert card in own_after[p]["tucked"]
                    elif kind == "ab_store" and not harbor:
                        assert card in own_after[p]["stored"], f"ab_store: card {cid} is not stored"
                    elif marker is not None:
                        assert card in own_after[marker]["hand"], f"{cls} in {kind}: marked card {cid} not with its marker"
                    elif not reshuffled:
                        assert cid in after["discard"], f"{cls} in {kind}: card {cid} is not on the discard pile"
                elif cls == "final_discard":
                    assert card not in own_after[p]["final"]
                    assert len(after["final_deck"]) == len(before["final_deck"]) + 1
                elif cls == "zoo_give":
                    tokens = before["players"][p]["card_tokens"].get(cid)
                    if cid in mine["zoo_cards"]:  # a breeding card: one of its tokens is spent
                        assert mine["card_tokens"][cid] == tokens - 1
                    else:  # a released animal
                        assert cid in after["discard"] or reshuffled
                elif cls in ("money", "give_money") and after["turn"]:
                    # Still inside the turn, so nothing but the choice itself moved money.
                    gain = mine["money"] - before["players"][p]["money"]
                    if cls == "money":
                        assert gain == 5
                    else:
                        paid = min(5, before["players"][p]["money"])
                        assert gain == -paid
                        assert after["players"][1 - p]["money"] - before["players"][1 - p]["money"] == paid
                elif cls == "give_card":
                    lost = own_before[p]["hand"] - own_after[p]["hand"]
                    assert len(lost) == 1 and lost <= own_after[1 - p]["hand"]
                else:
                    continue
                done[cls] += 1
            pending = []
    for cls in ("hand", "hand_discard", "display", "display_discard", "snap", "private", "list", "final_discard",
                "money", "give_money", "give_card"):
        assert done[cls], f"no {cls} atom was exercised"


def test_setup_discards_can_be_named_in_any_order():
    """F6. The 4 setup discards are a set: every hand card is a legal discard at once, any order of
    the same 4 gives the same states on the way and the same hand at the end, and every 4 of the 8
    cards can be discarded."""
    names, index = atom_names(), atom_index()
    seed = 7
    gs = engine.GameSession(GAME, seed=seed)
    p = gs.current_player
    hand = sorted(own_slots(gs, p)["hand"])
    assert len(hand) == 8 and _core(gs)["stack"][-1]["kind"] == "setup_keep"

    def legal(g):
        return {names[a] for a in g.get_legal_actions()}

    assert legal(gs) == {f"hand_discard:{c}" for c in hand}

    discards = [hand[6], hand[1], hand[4], hand[3]]
    partial = collections.defaultdict(set)  # the discards so far -> the states reached with them
    finals = set()
    for order in itertools.permutations(discards):
        g = engine.GameSession(GAME, seed=seed)
        for k, c in enumerate(order):
            assert legal(g) == {f"hand_discard:{x}" for x in hand if x not in order[:k]}
            g.apply_action(index[f"hand_discard:{c}"])
            if k < 3:
                state = g.get_state_dict()
                partial[frozenset(order[:k + 1])].add((g.state_hash_for_perspective(p), state["prefix"]))
        assert own_slots(g, p)["hand"] == set(hand) - set(discards)
        assert {cards()[c]["id_str"] for c in discards} <= set(_core(g)["discard"])
        finals.add((g.state_hash_for_perspective(0), g.state_hash_for_perspective(1), g.get_state_dict()["core_json"]))
    assert len(finals) == 1, "the order of the setup discards changed the result"
    assert all(len(states) == 1 for states in partial.values()), "the same discards in another order are another state"

    kept = set()
    for combo in itertools.combinations(hand, 4):
        g = engine.GameSession(GAME, seed=seed)
        for c in reversed(combo):
            g.apply_action(index[f"hand_discard:{c}"])
        kept.add(frozenset(own_slots(g, p)["hand"]))
        assert own_slots(g, p)["hand"] == set(hand) - set(combo)
    assert len(kept) == 70


def _pack_deck_index(pack):
    """Index of the deck size in the packed public vector (the layout of ArknovaState::pack_public)."""
    i = 4                       # after the version, the map, the harbour flag and the promos flag
    for _ in range(2):
        i += 7 + 5 + 4          # track values, action card slots, workers per task
        i += 1 + pack[i]        # partner zoos
        i += 1 + pack[i]        # universities
        i += 7 + 1              # map tokens, hand size
        i += 1 + pack[i]        # hand cards shown to the opponent
        i += 1 + pack[i]        # maybe tucked
        i += 1 + pack[i]        # zoo cards
        i += 1                  # number of final cards
        i += 1 + 8 * pack[i]    # buildings
        i += 1 + 3 * pack[i]    # housing
        for _ in range(5):
            i += 1 + pack[i]    # tokens on each action card
        i += 1 + 2 * pack[i]    # card tokens
        i += 3
        i += 1                  # continent markers
        i += 1 + pack[i]        # rescued animals
        i += 4                  # stored cards, concealed slots, covered areas, hand boost
    return i + 1                # after the player to move


FRAME_INTS = 2 + 32  # kind, player, kFrameData values


def _hunter_position(max_seed=40):
    """A random game played until a Hunter reveal is the pending decision."""
    for seed in range(max_seed):
        gs = engine.GameSession(GAME, seed=seed)
        rng = random.Random(seed)
        while not gs.is_terminal:
            if _core(gs)["stack"][-1]["kind"] == "ab_hunter":
                return gs
            gs.apply_action(rng.choice(gs.get_legal_actions()))
    raise AssertionError("no Hunter reveal in these games")


def test_public_list_longer_than_twelve_cards():
    """F8. A Hunter reveal of 16 cards (Spotted Hyena Compound with many predators): every animal of
    the list can be taken and the search runs. The position is a real Hunter decision whose list is
    extended, for the mover's view, by cards that are in the deck."""
    names, index, table, idx = atom_names(), atom_index(), cards(), card_index()
    truth = _hunter_position()
    p = truth.current_player
    core = _core(truth)
    frame = core["stack"][-1]
    revealed = [idx[c] for c in frame["data"]["cards"]]
    # Cards nobody holds and no public zone shows: they are in the deck.
    located = set(revealed) | {idx[c] for c in core["display"] + core["discard"] + core["base_projects"] +
                               core["base_project_deck"] + core["projects"] if c is not None}
    for q in (0, 1):
        own = own_slots(truth, q)
        located |= own["hand"] | set(own["final"]) | set(own["tucked"]) | {c for f in own["private"] for c in f}
        located |= {idx[c] for c in core["players"][q]["zoo_cards"]}
    in_deck = [c for c in range(len(table)) if c not in located and table[c]["type"] != "endgame"
               and table[c]["id"] not in BGA_PROMOS]
    assert len(in_deck) == len(core["deck"])
    animals = [c for c in in_deck if table[c]["type"] == "animal"]
    others = [c for c in in_deck if table[c]["type"] != "animal"]
    extra = (others[:4] + animals)[:16 - len(revealed)]
    cards_now = revealed + extra
    assert len(cards_now) == 16 and table[cards_now[15]]["type"] == "animal"

    obs = truth.extract_initial_observation(p)
    pack = obs["public_snapshot"]["public"][1]
    assert pack[0] == 0xA48, "the packed public state changed: update _pack_deck_index"
    deck_at = _pack_deck_index(pack)
    assert pack[deck_at] == len(core["deck"])
    n_prefix = len(truth.get_state_dict()["prefix"].split())
    top = len(pack) - 1 - n_prefix - FRAME_INTS
    assert pack[top - FRAME_INTS * (len(core["stack"]) - 1) - 1] == len(core["stack"]) and pack[top + 1] == p
    assert pack[top + 2] == len(revealed) and pack[top + 3:top + 3 + len(revealed)] == revealed
    pack[top + 2] = len(cards_now)
    pack[top + 3:top + 3 + len(cards_now)] = cards_now
    pack[deck_at] -= len(extra)

    view = engine.GameSession(GAME, seed=4242, model_path=get_test_model(GAME))
    view.apply_initial_observation(p, obs)
    legal = {names[a] for a in view.get_legal_actions()}
    assert legal == {f"list:{j}" for j, c in enumerate(cards_now) if table[c]["type"] == "animal"}
    assert "list:15" in legal
    choice = view.get_ai_action(simulations=24, temperature=0.0)
    assert choice["action_info"]["name"] in legal
    view.apply_action(index["list:15"])
    after = _core(view)
    assert table[cards_now[15]]["id_str"] in after["players"][p]["public_hand"]
    assert {table[c]["id_str"] for c in cards_now[:15]} <= set(after["discard"])


def test_network_reads_each_logit_from_its_token():
    """The network built the way the training CLI builds it (train.json's network block, the
    engine's token layout) reads every legal pointer atom from the pointer head of the one token
    carrying its anchor, every other atom from the global head, and no two legal atoms from the same
    place."""
    from training.cli import find_train_config
    from training.model import create_model_from_config
    from training.pipeline import pad_token_rows

    meta = engine.game_metadata(GAME)
    train_cfg, _ = find_train_config(GAME)
    torch.manual_seed(3)
    net = create_model_from_config(train_cfg["network"], input_dim=meta["feature_dim"],
                                   policy_dim=meta["action_space"], num_players=meta["num_players"],
                                   token_layout=meta["token_layout"]).eval()
    seen = {}
    net.pointer_head.register_forward_hook(lambda m, i, out: seen.__setitem__("pointer", out))
    net.global_policy.register_forward_hook(lambda m, i, out: seen.__setitem__("global", out))
    bind, names = binding(), atom_names()
    ep = engine.run_heuristic_episode(game_id=GAME, seed=9, temperature=0.0, max_game_plies=3000,
                                      heuristic_selector="random")
    pointer_atoms = global_atoms = 0
    for s in ep["samples"][::7]:
        row = np.asarray(s["features"], dtype=np.float32)
        tokens = decode(row)
        x = torch.from_numpy(pad_token_rows([row], meta["token_layout"]["token_dim"]))
        with torch.no_grad():
            policy, _ = net(x)
        position = {t.anchor: i for i, t in enumerate(tokens) if t.anchor}
        sources = set()
        for a in np.nonzero(np.asarray(s["legal_mask"]))[0].tolist():
            if a in bind:
                anchor, head = bind[a]
                source = ("token", position[anchor], head)
                want = seen["pointer"][0, 1 + position[anchor], head]  # row 0 is the CLS token
                pointer_atoms += 1
            else:
                source = ("global", a)
                want = seen["global"][0, a]
                global_atoms += 1
            assert policy[0, a] == want, f"logit of {names[a]} does not come from {source}"
            sources.add(source)
        assert len(sources) == int(np.count_nonzero(s["legal_mask"]))
    assert pointer_atoms > 100 and global_atoms > 100


def _belief_model(tmp_path, seed=11):
    from training.model import create_belief_model_from_config, export_belief_onnx

    meta = engine.game_metadata(GAME)
    cfg = json.loads((Path(__file__).parents[2] / "games/arknova/config/belief.json").read_text())
    torch.manual_seed(seed)
    net = create_belief_model_from_config(cfg, input_dim=meta["belief_feature_dim"],
                                          output_dim=meta["belief_logit_count"],
                                          sequence_layout=meta["belief_sequence_layout"]).eval()
    # A new net's last layer is zero (the uniform deal); a random one makes its hands depend on the features.
    torch.nn.init.normal_(net.head[-1].weight, std=0.3)
    path = tmp_path / f"belief_{seed}.onnx"
    export_belief_onnx(net, path, meta["belief_feature_dim"])
    return str(path)


def test_search_samples_worlds_from_its_own_posterior(tmp_path):
    """The other half of F10: at the root they were drawn for, the belief net's hands are used. Two
    belief nets with different weights make the same search sample different worlds, so some visit
    counts differ; without a belief net they are reproducible."""
    model = get_test_model(GAME)
    sessions = [engine.GameSession(GAME, seed=5, model_path=model, belief_model_path=_belief_model(tmp_path, s))
                for s in (11, 12)]
    plain = [engine.GameSession(GAME, seed=5, model_path=model) for _ in range(2)]
    rng = random.Random(5)
    differ = searches = 0
    for ply in range(120):
        legal = sessions[0].get_legal_actions()
        if ply % 6 == 0 and len(legal) > 1:
            visits = [g.get_ai_action(simulations=48, temperature=0.0)["stats"]["root_action_visits"]
                      for g in sessions + plain]
            assert visits[2] == visits[3]
            differ += visits[0] != visits[1]
            searches += 1
        action = rng.choice(legal)
        for g in sessions + plain:
            g.apply_action(action)
    assert searches >= 10 and differ > 0, "the belief net's hands never changed a search"


def test_belief_posterior_is_not_reused_for_a_later_position(tmp_path):
    """F10. A search caches the belief net's hands on the seat's tracker. A later heuristic
    decision of that seat must sample its world as if no search had happened: two sessions playing
    the same moves, one of which searched once on the way, choose the same heuristic moves."""
    model, belief = get_test_model(GAME), _belief_model(tmp_path)
    seed = 22  # with the posterior reused, 7 of this game's beam_2x3 decisions change (first at ply 214)
    searched = engine.GameSession(GAME, seed=seed, model_path=model, belief_model_path=belief)
    plain = engine.GameSession(GAME, seed=seed, model_path=model, belief_model_path=belief)
    rng = random.Random(seed)
    compared = 0
    for ply in range(350):
        legal = searched.get_legal_actions()
        if ply >= 20 and ply % 10 in (0, 1):  # both seats search now and then; the result is not played
            searched.get_ai_action(simulations=4, temperature=0.0)
        elif ply > 21 and len(legal) > 1:
            a = searched.get_heuristic_action("beam_2x3")["action"]
            b = plain.get_heuristic_action("beam_2x3")["action"]
            assert a == b, f"ply {ply}: the heuristic sampled a different world after an earlier search"
            compared += 1
        action = rng.choice(legal)
        searched.apply_action(action)
        plain.apply_action(action)
    assert compared > 200


def test_waza_small_program_hand_only_bonus_and_any_folder_snap():
    """Card 228 (WAZA Small Animals Program):
    - The bonus extra small animal can only be played from hand, even with Animals II.
    - The display snap (take_small) can take a small animal from any display folder regardless of
      reputation range."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    p0 = st["players"][0]
    p0["upgraded"] = ["animals"]
    p0["reputation"] = 1
    p0["money"] = 60
    p0["zoo_cards"] = ["228"]
    p0["slots"] = ["build", "cards", "sponsors", "association", "animals"]
    p0["hand"] = ["519", "520"]
    p0["buildings"] = [
        {"id": 0, "kind": "petting_zoo", "size": 3, "cells": [[6, 0], [7, 0], [8, -1]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
    ]
    st["display"] = ["521", "406", "406", "406", "406", "523"]
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    st["current"] = 0
    g.load_external_state(json.dumps(st))

    def _apply_key(key: str):
        for opt_key, atoms in g.external_options():
            if opt_key == key:
                for a in atoms:
                    if a in g.get_legal_actions():
                        g.apply_action(a)
                return
        raise AssertionError(f"missing option {key}")

    _apply_key('["act","animals",0]')
    first_opts = {k for k, _ in g.external_options()}
    assert '["play_display",0,0]' in first_opts, first_opts
    _apply_key('["play","519",0]')
    _apply_key('["play","520",0]')
    opts = {k for k, _ in g.external_options()}
    assert not any(json.loads(k)[0] == "play_display" for k in opts), opts
    assert '["take_small",0]' in opts
    assert '["take_small",5]' in opts

    # Hand small animal is still offered in kAnimalsBonus, while display small animal is not.
    p0["hand"] = ["519", "520", "525"]
    g.load_external_state(json.dumps(st))
    _apply_key('["act","animals",0]')
    _apply_key('["play","519",0]')
    _apply_key('["play","520",0]')
    bonus_opts = {k for k, _ in g.external_options()}
    assert '["play","525",0]' in bonus_opts
    assert '["done"]' in bonus_opts
    assert not any(json.loads(k)[0] == "play_display" for k in bonus_opts), bonus_opts


def _apply_option_key(g, key: str):
    for opt_key, atoms in g.external_options():
        if opt_key == key:
            for a in atoms:
                if a in g.get_legal_actions():
                    g.apply_action(a)
            return
    raise AssertionError(f"missing option {key} in {[k for k, _ in g.external_options()]}")


def test_multi_icon_unmet_requirements_with_condition_ignore():
    """Each printed condition icon counts separately for Map 6 / Card 263 ignore-1-condition."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    p0 = st["players"][0]
    p0["money"] = 60
    p0["slots"] = ["build", "cards", "sponsors", "association", "animals"]
    p0["buildings"] = [
        {"id": 0, "kind": "enclosure", "size": 5, "cells": [[6, 0], [7, 0], [8, 0], [6, 1], [7, 1]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
    ]
    # 402 Lion: large animal (size 5) requiring 3 predator icons; 263 ignores 1 condition.
    # 403 (Leopard) and 404 (Caracal) each provide 1 predator icon.
    p0["hand"] = ["402"]
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    st["current"] = 0

    # 0 predators + Card 263 -> 3 unmet > 1 allowance -> Lion NOT playable.
    p0["zoo_cards"] = ["263"]
    g.load_external_state(json.dumps(st))
    assert '["act","animals",0]' not in {k for k, _ in g.external_options()}

    # 1 predator + Card 263 -> 2 unmet > 1 allowance -> Lion still NOT playable.
    p0["zoo_cards"] = ["263", "403"]
    g.load_external_state(json.dumps(st))
    assert '["act","animals",0]' not in {k for k, _ in g.external_options()}

    # 2 predators + Card 263 -> 1 unmet <= 1 allowance -> Lion IS playable.
    p0["zoo_cards"] = ["263", "403", "404"]
    g.load_external_state(json.dumps(st))
    assert '["act","animals",0]' in {k for k, _ in g.external_options()}


def test_extra_action_uses_own_multiplier_not_hypnotized():
    """Official FAQ: Multiplier works on your own extra action, never on a hypnotized opponent's card."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    st["current"] = 0
    st["players"][0]["slots"] = ["animals", "cards", "build", "association", "sponsors"]
    st["players"][0]["action_tokens"] = {"cards": ["multiplier"]}
    st["players"][1]["slots"] = ["animals", "cards", "build", "association", "sponsors"]
    st["players"][1]["action_tokens"] = {"cards": ["multiplier"]}

    # Own extra action (owner=0) triggers multiplier_repeat (forced ["deck"] auto-advances into it).
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 1}},
        {"kind": "extra_action", "player": 0, "data": {"actions": ["cards"], "optional": True, "owner": 0}},
    ]
    st["turn"] = {"action": "animals", "xtoken": False, "strength": 1, "base_strength": 1, "after": [], "outer": None}
    g.load_external_state(json.dumps(st))
    _apply_option_key(g, '["act","cards",0]')
    after = json.loads(g.get_state_dict()["core_json"])
    assert after["stack"][-1]["kind"] == "multiplier_repeat"

    # Hypnotized opponent card (owner=1) does NOT trigger multiplier_repeat.
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 1}},
        {"kind": "extra_action", "player": 0, "data": {"actions": ["cards"], "optional": True, "owner": 1}},
    ]
    g.load_external_state(json.dumps(st))
    _apply_option_key(g, '["act","cards",0]')
    after = json.loads(g.get_state_dict()["core_json"])
    assert after["stack"][-1]["kind"] == "turn"
    assert after["current"] == 1


def test_hypnosis_uses_opponent_upgrade_for_card_reqs_and_third_partner_zoo():
    """Glossary Hypnosis Examples 2 & 3: card II requirements and 3rd partner zoo use the hypnotized card's side."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    p0, p1 = st["players"][0], st["players"][1]
    p0["money"] = 60
    p0["zoo_cards"] = ["401", "403"]  # 2 predator icons
    p0["hand"] = ["411"]  # Grizzly Bear: requires 2 predators + Animals II, size 4
    p0["buildings"] = [
        {"id": 0, "kind": "enclosure", "size": 5, "cells": [[6, 0], [7, 0], [8, 0], [6, 1], [7, 1]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
    ]
    p1["slots"] = ["build", "cards", "sponsors", "association", "animals"]
    st["current"] = 0
    st["turn"] = {"action": "animals", "xtoken": False, "strength": 1, "base_strength": 1, "after": [], "outer": None}
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 1}},
        {"kind": "extra_action", "player": 0, "data": {"actions": ["animals"], "optional": True, "owner": 1}},
    ]

    # P0 has Animals I, P1 has Animals II -> P0 CAN play Grizzly Bear via P1's Animals II.
    p0["upgraded"] = []
    p1["upgraded"] = ["animals"]
    g.load_external_state(json.dumps(st))
    assert '["act","animals",0]' in {k for k, _ in g.external_options()}

    # P0 has Animals II, P1 has Animals I -> P0 CANNOT play Grizzly Bear via P1's Animals I.
    p0["upgraded"] = ["animals"]
    p1["upgraded"] = []
    g.load_external_state(json.dumps(st))
    assert '["act","animals",0]' not in {k for k, _ in g.external_options()}

    # Example 3: P0 has Association II + 2 partner zoos, P1 has Association I -> cannot take 3rd partner zoo.
    p0["upgraded"] = ["association"]
    p0["partner_zoos"] = ["africa", "europe"]
    p0["workers"] = 2
    p0["workers_out"] = {}
    p1["upgraded"] = []
    p1["slots"] = ["build", "cards", "sponsors", "animals", "association"]
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 1}},
        {"kind": "extra_action", "player": 0, "data": {"actions": ["association"], "optional": True, "owner": 1}},
    ]
    g.load_external_state(json.dumps(st))
    _apply_option_key(g, '["act","association",0]')
    assoc_opts = {k for k, _ in g.external_options()}
    assert not any(json.loads(k)[0] == "partner_zoo" for k in assoc_opts), assoc_opts


def test_extra_action_venom_deducts_fee_for_feasibility():
    """extra_options reserves the 2-money Venom fee before checking action feasibility."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    p0 = st["players"][0]
    p0["slots"] = ["build", "cards", "sponsors", "association", "animals"]
    p0["action_tokens"] = {"cards": ["venom"]}
    st["current"] = 0
    st["turn"] = {"action": "animals", "xtoken": False, "strength": 1, "base_strength": 1, "after": [], "outer": None}
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 1}},
        {"kind": "extra_action", "player": 0, "data": {"actions": ["build"], "optional": True, "owner": 0}},
    ]

    # With 2 money, paying 2 Venom leaves 0 -> size-1 build (costs 2) is NOT feasible.
    p0["money"] = 2
    g.load_external_state(json.dumps(st))
    assert {k for k, _ in g.external_options()} == {'["skip"]'}

    # With 4 money, paying 2 Venom leaves 2 -> size-1 build IS feasible.
    p0["money"] = 4
    g.load_external_state(json.dumps(st))
    assert '["act","build",0]' in {k for k, _ in g.external_options()}


def test_auto_pop_person_sponsor_sponsors_ii_association_ii_and_empty_hand():
    """Dead optional frames auto-pop in settle() instead of lingering with only done/skip."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    p0 = st["players"][0]
    st["current"] = 0

    # 1. Sponsors II: playing a sponsor that spends all remaining budget auto-pops act_sponsors.
    p0["upgraded"] = ["sponsors"]
    p0["reputation"] = 6
    p0["money"] = 20
    p0["slots"] = ["animals", "build", "cards", "association", "sponsors"]  # strength 5 -> budget 6
    p0["hand"] = ["226"]  # Foreign Institute: level 6, no building
    st["display"] = ["401", "401", "401", "401", "401", "401"]
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    g.load_external_state(json.dumps(st))
    _apply_option_key(g, '["act","sponsors",0]')
    _apply_option_key(g, '["play","226"]')
    after = json.loads(g.get_state_dict()["core_json"])
    assert after["stack"][-1]["kind"] == "turn" and after["current"] == 1

    # 2. Association II: after sub-frame (upgrade from rep 5), auto-pops when no workers/money remain.
    st2 = json.loads(engine.GameSession(GAME, seed=7).get_state_dict()["core_json"])
    q0 = st2["players"][0]
    q0["upgraded"] = ["association"]
    q0["reputation"] = 4
    q0["money"] = 0
    q0["workers"] = 1
    q0["workers_out"] = {}
    q0["slots"] = ["animals", "association", "build", "cards", "sponsors"]
    st2["current"] = 0
    st2["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    g.load_external_state(json.dumps(st2))
    _apply_option_key(g, '["act","association",0]')  # auto-applies sole ["reputation"], crossing rep 5 -> upgrade
    mid = json.loads(g.get_state_dict()["core_json"])
    assert mid["stack"][-1]["kind"] == "upgrade"
    _apply_option_key(g, '["upgrade","animals"]')
    end = json.loads(g.get_state_dict()["core_json"])
    assert end["stack"][-1]["kind"] == "turn" and end["current"] == 1

    # 3. Stacked ab_sun + ab_pouch with 1 hand card: selling it empties hand and auto-pops ab_pouch.
    st3 = json.loads(engine.GameSession(GAME, seed=7).get_state_dict()["core_json"])
    st3["current"] = 0
    st3["players"][0]["hand"] = ["401"]
    st3["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 0}},
        {"kind": "ab_pouch", "player": 0, "data": {"left": 1}},
        {"kind": "ab_sun", "player": 0, "data": {"left": 1}},
    ]
    st3["turn"] = {"action": "animals", "xtoken": False, "strength": 2, "base_strength": 2, "after": [], "outer": None}
    g.load_external_state(json.dumps(st3))
    _apply_option_key(g, '["sell","401"]')
    end3 = json.loads(g.get_state_dict()["core_json"])
    assert end3["stack"][-1]["kind"] == "turn" and end3["current"] == 1

    # 4. person_sponsor auto-pops when hand has no playable human sponsor.
    st4 = json.loads(engine.GameSession(GAME, seed=7).get_state_dict()["core_json"])
    st4["current"] = 0
    st4["players"][0]["hand"] = ["401"]
    st4["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 0}},
        {"kind": "person_sponsor", "player": 0, "data": {}},
        {"kind": "ab_sun", "player": 0, "data": {"left": 1}},
    ]
    st4["turn"] = {"action": "animals", "xtoken": False, "strength": 2, "base_strength": 2, "after": [], "outer": None}
    g.load_external_state(json.dumps(st4))
    _apply_option_key(g, '["done"]')
    end4 = json.loads(g.get_state_dict()["core_json"])
    assert end4["stack"][-1]["kind"] == "turn" and end4["current"] == 1


def test_build_ii_waits_for_subframe_money_before_closing():
    """Build II keeps act_build open while a sub-frame resolves (e.g. Archaeologist/conservation tile +5 money)."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    p0 = st["players"][0]
    p0["upgraded"] = ["build"]
    p0["money"] = 2
    p0["conservation"] = 4
    p0["slots"] = ["animals", "cards", "build", "association", "sponsors"]  # Build strength 3
    p0["zoo_cards"] = ["221"]  # Archaeologist: border placement bonus triggers ab_archaeologist
    st["current"] = 0
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    g.load_external_state(json.dumps(st))
    _apply_option_key(g, '["act","build",0]')
    # Find a kiosk placement that triggers ab_archaeologist (border placement bonus).
    triggered = False
    for opt_key, _ in g.external_options():
        parsed = json.loads(opt_key)
        if parsed[0] == "build" and parsed[1] == "kiosk":
            g.load_external_state(json.dumps(st))
            _apply_option_key(g, '["act","build",0]')
            _apply_option_key(g, opt_key)
            mid = json.loads(g.get_state_dict()["core_json"])
            if mid["stack"][-1]["kind"] == "ab_archaeologist":
                # act_build must still be on the stack underneath ab_archaeologist even though money == 0.
                assert any(fr["kind"] == "act_build" for fr in mid["stack"]), mid["stack"]
                # Picking a +5 money bonus lets Build II continue with its remaining budget of 2.
                for bkey, _ in g.external_options():
                    if json.loads(bkey)[0] == "bonus":
                        g2 = engine.GameSession(GAME, seed=7)
                        g2.load_external_state(json.dumps(mid))
                        _apply_option_key(g2, bkey)
                        after = json.loads(g2.get_state_dict()["core_json"])
                        if after["players"][0]["money"] >= 5:
                            assert after["stack"][-1]["kind"] == "act_build", after["stack"]
                            triggered = True
                            break
                if triggered:
                    break
    assert triggered


def test_rescue_station_triggers_waza_special_assignment_appeal():
    """Map 10 Rescue Station: rescued small/large animal triggers Card 227 WAZA Special Assignment appeal."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    st["map"] = "plan10"
    p0 = st["players"][0]
    p0["appeal"] = 10
    p0["zoo_cards"] = ["227"]
    p0["card_tokens"] = {"227": 1}  # small animals (+2 appeal)
    p0["hand"] = ["465"]  # Golden Lion Tamarin (small, non-petting-zoo animal)
    st["current"] = 0
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 0}},
        {"kind": "ab_dig", "player": 0, "data": {"left": 1, "rescue": True}},
    ]
    st["turn"] = {"action": "build", "xtoken": False, "strength": 1, "base_strength": 1, "after": [], "outer": None}
    g.load_external_state(json.dumps(st))
    _apply_option_key(g, '["discard_hand","465",true]')
    after = json.loads(g.get_state_dict()["core_json"])
    assert after["players"][0]["appeal"] == 12


def test_tournament_hand_boost_applies_only_to_one_multiplier_execution():
    """Tournament 1's once-per-turn +1 hand boost strengthens only one execution of a Multiplier action."""
    g = engine.GameSession(GAME, seed=7)
    st = json.loads(g.get_state_dict()["core_json"])
    st["map"] = "plant1"
    p0 = st["players"][0]
    p0["tokens"] = [False, True, True, True, True, True, True]  # unlock Tournament 1 hand boost
    p0["map_pack"] = {"continent_markers": [], "rescued": [], "stored": [], "concealed": 0, "quarters": [], "hand_boost": "free"}
    p0["slots"] = ["animals", "cards", "build", "association", "sponsors"]  # cards in slot 2
    p0["action_tokens"] = {"cards": ["multiplier"]}
    p0["hand"] = ["401", "402"]
    st["current"] = 0
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    g.load_external_state(json.dumps(st))

    # Boost before 1st execution -> 1st execution has strength 3 (Cards I draws 2, no discard),
    # while repeat base_strength stays 2 (not 3).
    _apply_option_key(g, '["hand_boost","401"]')
    _apply_option_key(g, '["act","cards",0]')  # auto-applies forced ["deck"] -> multiplier_repeat
    rep = json.loads(g.get_state_dict()["core_json"])
    assert rep["turn"]["strength"] == 3
    assert rep["turn"]["base_strength"] == 2
    assert rep["stack"][-1]["kind"] == "multiplier_repeat"
    assert not any(json.loads(k)[0] == "hand_boost" for k, _ in g.external_options())

    # Conversely, skip boost on 1st execution -> can boost the 2nd execution during multiplier_repeat.
    st["players"][0]["xtokens"] = 1  # keep repeat_cards(0)/repeat_cards(1) non-forced after arming boost
    g.load_external_state(json.dumps(st))
    deck_before = len(json.loads(g.get_state_dict()["core_json"])["deck"])
    _apply_option_key(g, '["act","cards",0]')  # strength 2: draws 1 card -> multiplier_repeat
    rep2 = json.loads(g.get_state_dict()["core_json"])
    assert rep2["stack"][-1]["kind"] == "multiplier_repeat"
    assert len(rep2["deck"]) == deck_before - 1
    assert any(json.loads(k)[0] == "hand_boost" for k, _ in g.external_options())
    _apply_option_key(g, '["hand_boost","401"]')
    _apply_option_key(g, '["repeat","cards",0]')  # strength 2 + 1 = 3: draws 2 cards
    after2 = json.loads(g.get_state_dict()["core_json"])
    assert len(after2["deck"]) == deck_before - 3
    assert after2["players"][0]["map_pack"]["hand_boost"] == "used"

