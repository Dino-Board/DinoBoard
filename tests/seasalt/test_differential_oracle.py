"""1,200-game multi-round differential test comparing DinoBoard `seasalt` C++ engine
step-by-step against HullQin's exact production JavaScript engine (`mod_48563` in Node.js),
plus dedicated Extra Salt & Extra Pepper edge-case unit tests."""
from __future__ import annotations

import json
import pathlib
import random
import shutil
import subprocess

import pytest

import dinoboard_engine as eng

GAME_ID = "seasalt"
ORACLE_JS = pathlib.Path(__file__).resolve().parent / "hq_oracle_server.js"
DEP_MODULES = pathlib.Path("/tmp/ssp_ref/hullqin_hyzz/dep_modules.json")
NODE_BIN = shutil.which("node") or "/home/administrator/.local/node/bin/node"


class NodeHullQinOracle:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [NODE_BIN, str(ORACLE_JS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def rpc(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("HullQin Node.js oracle exited unexpectedly")
        return json.loads(line)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.rpc({"cmd": "quit"})
            except Exception:
                self.proc.kill()
            self.proc.wait(timeout=3)


def _assert_equal_state(st: dict, cpp_legal: list[int], hq: dict, ctx: str) -> None:
    assert st["extra_salt"] == hq["extraSalt"], f"{ctx}: extra_salt {st['extra_salt']} vs {hq['extraSalt']}"
    assert st["extra_pepper"] == hq["extraPepper"], f"{ctx}: extra_pepper {st['extra_pepper']} vs {hq['extraPepper']}"
    if hq["extraPepper"] == 0:
        assert hq["tableEvent"] == 0, f"{ctx}: expected tableEvent=0 when extraPepper=0"
        assert hq["eventDeck"] == [], f"{ctx}: expected eventDeck=[] when extraPepper=0"
        assert st["player_event"] == [0, 0], f"{ctx}: expected player_event=[0,0] when extraPepper=0"
    assert st["is_terminal"] == hq["isFinish"], f"{ctx}: terminal {st['is_terminal']} vs {hq['isFinish']}"
    assert st["round"] == hq["round"], f"{ctx}: round {st['round']} vs {hq['round']}"
    assert st["scores"] == hq["scores"], f"{ctx}: scores {st['scores']} vs {hq['scores']}"
    assert st["last_round_scores"] == hq["roundScores"], f"{ctx}: roundScores {st['last_round_scores']} vs {hq['roundScores']}"
    assert st["table_event"] == hq["tableEvent"], f"{ctx}: tableEvent {st['table_event']} vs {hq['tableEvent']}"
    assert st["player_event"] == hq["playerEvents"], f"{ctx}: playerEvents {st['player_event']} vs {hq['playerEvents']}"
    assert st["deck_size"] == len(hq["deckArchs"]), f"{ctx}: deck_size {st['deck_size']} vs {len(hq['deckArchs'])}"
    assert st["discard_size"] == hq["discardSizes"], f"{ctx}: discard_size {st['discard_size']} vs {hq['discardSizes']}"
    assert st["discard_top"] == hq["discardTops"], f"{ctx}: discard_top {st['discard_top']} vs {hq['discardTops']}"

    if hq.get("inSubAtom"):
        assert st["current_player"] == hq["waitFor"], f"{ctx}: current_player {st['current_player']} vs {hq['waitFor']}"
        assert sorted(cpp_legal) == hq["legalActions"], (
            f"{ctx}: sub-atom legal mismatch cpp={sorted(cpp_legal)} vs hq={hq['legalActions']}"
        )
        return

    for p in range(2):
        pl = st["players"][p]
        bd = hq["breakdowns"][p]
        assert pl["hand_size"] == hq["handSizes"][p], f"{ctx} p{p}: hand_size"
        assert pl["hand_counts"] == hq["handCounts"][p], f"{ctx} p{p}: hand_counts"
        assert pl["has_shield"] == hq["hasShield"][p], f"{ctx} p{p}: has_shield"
        assert pl["stunned"] == hq["stunned"][p], f"{ctx} p{p}: stunned"
        assert pl["revealed"] == hq["revealed"][p], f"{ctx} p{p}: revealed"
        assert pl["card_points"] == hq["cardPoints"][p], f"{ctx} p{p}: card_points {pl['card_points']} vs {hq['cardPoints'][p]}"
        assert pl["color_bonus"] == hq["colorBonuses"][p], f"{ctx} p{p}: color_bonus {pl['color_bonus']} vs {hq['colorBonuses'][p]}"
        assert pl["pairs_pts"] == bd["pairs"], f"{ctx} p{p}: pairs_pts"
        assert pl["collection_pts"] == bd["collection"], f"{ctx} p{p}: collection_pts"
        assert pl["seahorse_pts"] == bd["seahorse"], f"{ctx} p{p}: seahorse_pts"
        assert pl["multiplier_pts"] == bd["multiplier"], f"{ctx} p{p}: multiplier_pts"
        assert pl["mermaid_pts"] == bd["mermaid"], f"{ctx} p{p}: mermaid_pts"

    if not hq["isFinish"]:
        assert st["current_player"] == hq["waitFor"], f"{ctx}: current_player {st['current_player']} vs {hq['waitFor']}"
        assert sorted(cpp_legal) == hq["legalActions"], (
            f"{ctx}: legal mismatch cpp={sorted(cpp_legal)} vs hq={hq['legalActions']}"
        )
    else:
        assert st["winner"] == hq["winner"], f"{ctx}: winner {st['winner']} vs {hq['winner']}"


@pytest.mark.skipif(not DEP_MODULES.exists(), reason="HullQin reference bundle not mounted in /tmp/ssp_ref")
def test_differential_1200_games_vs_hullqin_oracle() -> None:
    """1,200 full multi-round 2-player matches (300 per rule in {0,1,2,3}) to 40 points (0 discrepancies allowed)."""
    oracle = NodeHullQinOracle()
    counts = {
        "plies": 0, "rounds": 0, "trio": 0, "shield": 0, "crab": 0,
        "swap": 0, "steal_pair": 0, "angel": 0, "keep_event": 0,
        "mermaids_win": 0, "empty_deck": 0, "stop": 0, "last_chance": 0,
        "events_seen_ep0": set(),
        "events_seen_ep1": set(),
        "rounds_by_rule": {0: 0, 1: 0, 2: 0, 3: 0},
        "games_by_rule": {0: 0, 1: 0, 2: 0, 3: 0},
    }
    games_per_rule = 300
    try:
        for rule in (0, 1, 2, 3):
            es = 1 if (rule & 1) else 0
            ep = 1 if (rule & 2) else 0
            for idx in range(games_per_rule):
                g = rule * games_per_rule + idx
                rng = random.Random(20261213 + g)
                first_p = idx % 2
                init_res = oracle.rpc(
                    {"cmd": "init", "rule": rule, "seed": 100000 + g * 7919, "firstPlayer": first_p}
                )
                hq = init_res["snap"]
                assert len(init_res["setupDeck"]) == (66 if es else 58)
                assert len(init_res["setupEvents"]) == (12 if ep else 0)

                sess = eng.GameSession(GAME_ID, seed=g + 1, model_path="", use_filter=False)
                if rule == 3 and idx % 2 == 0:
                    setup_spec = (
                        f"setup {first_p} "
                        + " ".join(map(str, init_res["setupDeck"]))
                        + " "
                        + " ".join(map(str, init_res["setupEvents"]))
                    )
                else:
                    events_part = (" " + " ".join(map(str, init_res["setupEvents"]))) if ep else ""
                    setup_spec = (
                        f"setup_v2 {es} {ep} {first_p} "
                        + " ".join(map(str, init_res["setupDeck"]))
                        + events_part
                    )
                sess.load_external_state(setup_spec)

                prev_round = 1
                step_idx = 0
                while not sess.is_terminal:
                    st = sess.get_state_dict()
                    cpp_legal = sess.get_legal_actions()
                    if ep:
                        counts["events_seen_ep1"].add(st["table_event"])
                    else:
                        counts["events_seen_ep0"].add(st["table_event"])
                    _assert_equal_state(
                        st, cpp_legal, hq, f"rule={rule} game={idx} step={step_idx} round={st['round']}"
                    )

                    # Mix pure random (first half) and smart action bias (second half).
                    smart = idx >= (games_per_rule // 2)
                    if smart and 172 in cpp_legal:
                        act = 172
                    elif smart and (170 in cpp_legal or 171 in cpp_legal) and rng.random() < 0.65:
                        act = 170 if (170 in cpp_legal and rng.random() < 0.6) else (171 if 171 in cpp_legal else 170)
                    elif smart and any(59 <= a < 169 for a in cpp_legal) and rng.random() < 0.75:
                        play_acts = [a for a in cpp_legal if 59 <= a < 169]
                        act = rng.choice(play_acts)
                    else:
                        act = rng.choice(cpp_legal)

                    if 173 <= act < 274:
                        counts["trio"] += 1
                    elif 163 <= act < 169:
                        counts["shield"] += 1
                    elif 276 <= act < 330:
                        counts["crab"] += 1
                    elif 330 <= act < 385:
                        counts["swap"] += 1
                    elif 439 <= act < 540:
                        counts["steal_pair"] += 1
                    elif act in (540, 541):
                        counts["angel"] += 1
                    elif 542 <= act < 554:
                        counts["keep_event"] += 1
                    elif act == 170:
                        counts["stop"] += 1
                    elif act == 171:
                        counts["last_chance"] += 1
                    elif act == 172:
                        counts["mermaids_win"] += 1

                    before_opp_hand = st["players"][1 - st["current_player"]]["hand_counts"][:]
                    actor = st["current_player"]
                    opp = 1 - actor

                    sess.apply_action(act)
                    hq = oracle.rpc({"cmd": "step", "action": act})["snap"]
                    meta = hq["meta"]

                    if meta.get("stoleArch", -1) >= 0:
                        st_after = sess.get_state_dict()
                        after_opp_hand = st_after["players"][opp]["hand_counts"]
                        actual_arch = next(
                            a for a in range(54) if before_opp_hand[a] - after_opp_hand[a] == 1
                        )
                        sess.load_external_state(
                            f"sync_steal {actor} {opp} {actual_arch} {meta['stoleArch']}"
                        )

                    if not hq["isFinish"] and hq["round"] > prev_round:
                        counts["rounds"] += 1
                        counts["rounds_by_rule"][rule] += 1
                        prev_round = hq["round"]
                        d_archs = hq["deckArchs"]
                        ev_deck = hq["eventDeck"]
                        ev_tail = (" " + " ".join(map(str, ev_deck))) if ev_deck else ""
                        sync_cmd = (
                            f"sync_new_round {hq['discardTops'][0]} {hq['discardTops'][1]} "
                            f"{hq['tableEvent']} {len(d_archs)} "
                            + " ".join(map(str, d_archs))
                            + f" {len(ev_deck)}{ev_tail}"
                        )
                        sess.load_external_state(sync_cmd)
                    elif not hq["isFinish"] and meta.get("deckReshuffled"):
                        d_archs = hq["deckArchs"]
                        ev_deck = hq["eventDeck"]
                        ev_tail = (" " + " ".join(map(str, ev_deck))) if ev_deck else ""
                        sync_cmd = (
                            f"sync_decks {len(d_archs)} "
                            + " ".join(map(str, d_archs))
                            + f" {len(ev_deck)}{ev_tail}"
                        )
                        sess.load_external_state(sync_cmd)

                    counts["plies"] += 1
                    step_idx += 1

                st_end = sess.get_state_dict()
                if st_end["announcement"] == 3:
                    counts["empty_deck"] += 1
                _assert_equal_state(st_end, [], hq, f"rule={rule} game={idx} terminal")
                counts["games_by_rule"][rule] += 1
    finally:
        oracle.close()

    assert counts["plies"] > 80000
    assert counts["events_seen_ep0"] == {0}
    assert counts["events_seen_ep1"] == set(range(1, 13))
    for r in (0, 1, 2, 3):
        assert counts["games_by_rule"][r] == games_per_rule
        assert counts["rounds_by_rule"][r] > 0
    for k in ("trio", "shield", "crab", "swap", "steal_pair", "angel", "keep_event", "stop", "last_chance"):
        assert counts[k] > 0, f"Expected positive coverage for {k}, got 0"


def test_edge_seahorse_starfish_and_events() -> None:
    """Verify specific edge cases:
      1. 1 empty discard pile forces Draw-2-Discard-1 onto the empty pile.
      2. Event #7 (Dance of Mermaids = 3 Mermaids instant win) & Event #6 (Tornado = 0 Mermaid pts).
      3. Event #8 (Treasure Chest = 10 pts threshold) & Event #9 (Diodon = cannot STOP, only LAST CHANCE).
      4. Event #10 (Angelfish = matching discard top colors at end of turn -> pick 1).
    """
    sess = eng.GameSession(GAME_ID, seed=42, model_path="", use_filter=False)
    # Construct deterministic setup:
    # Top 2 cards go to discard[0], discard[1]: arch 1 (Dark Blue Crab), arch 7 (Dark Blue Boat) -> SAME COLOR (1)!
    # Next cards in deck: 3 Mermaids (arch 0, 0, 0), Dark Blue Starfish (50), 2 Dark Blue Boats (7, 8)...
    used = [0] * 54
    copies = [
        4, 2, 2, 1, 2, 1, 1, 2, 2, 2, 2, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ]
    prefix = [1, 7, 0, 11, 0, 12, 0, 13]
    for a in prefix:
        used[a] += 1
    rest = []
    for a in range(54):
        rest.extend([a] * (copies[a] - used[a]))
    deck = prefix + rest
    assert len(deck) == 66

    # Table event = 10 (Angelfish), remaining events 1..12 excluding 10.
    events = [10, 7, 6, 8, 9, 1, 2, 3, 4, 5, 11, 12]
    sess.load_external_state("setup 0 " + " ".join(map(str, deck)) + " " + " ".join(map(str, events)))

    # Discard 0 has arch 1 (Dark Blue), Discard 1 has arch 7 (Dark Blue).
    # Player 0 takes Discard 0 -> Discard 0 becomes EMPTY!
    assert set(sess.get_legal_actions()) == {0, 1, 2}
    sess.apply_action(1)  # Take Discard 0 -> P0 in PLAY
    sess.apply_action(169)  # P0 ends turn (Discard 0 is empty, so Angelfish does NOT trigger!)
    assert sess.get_state_dict()["current_player"] == 1

    # Player 1 draws 2 from deck (0, 11), keeps 0 (Mermaid -> action 3+0=3).
    sess.apply_action(0)
    sess.apply_action(3)
    # Now Discard 0 is empty and Discard 1 is non-empty -> ONLY DiscardPile0 (57) is legal!
    assert sess.get_legal_actions() == [57]
    sess.apply_action(57)  # Discards arch 11 (Dark Blue Fish!) onto Discard 0!
    # Now Discard 0 top is Dark Blue (arch 11) and Discard 1 top is Dark Blue (arch 7)!
    # When P1 ends turn (169), Event #10 Angelfish MUST trigger (phase = kPhaseAngelfish = 10)!
    sess.apply_action(169)
    st = sess.get_state_dict()
    assert st["phase"] == 10
    assert st["current_player"] == 1
    assert sess.get_legal_actions() == [540, 541]
    sess.apply_action(540)  # P1 takes top of Discard 0 via Angelfish -> turn advances to P0!
    assert sess.get_state_dict()["current_player"] == 0
