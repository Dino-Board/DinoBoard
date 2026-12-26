"""ISMCTS determinization samples must respect the observer's certain knowledge.

`belief_tracker.randomize_unseen(state, observer, rng)` is the engine's
root-determinization step: each MCTS world clones the AI's view and fills
the slots hidden from the observer.

The contract is: anything the observer definitely knows MUST be honored
exactly in every sampled world; slots it does not know are free to be
sampled. If a sample contradicts a known fact, the AI is searching trees
whose roots disagree with what it has legally observed — its policy and
value estimates become noise, and it can no longer exploit revealed
information (e.g. a Guard guess after a Priest reveal).

Where the knowledge lives is per game:
  * Love Letter — on the state's viz (rules reveal a hand slot to the seat
    that peeked; the tracker is stateless). The serializer exposes the viz
    row as `players[p]["hand_seen_by"]`. (This test used to look for a
    `known_hand` entry in tracker.serialize(), which no longer exists, and
    silently asserted nothing.)

Pattern for adding a hidden-info game:
1. Identify what the observer definitely knows (tracker.serialize() fields
   and/or viz-visible slots exposed by the state serializer).
2. Identify the matching fields in the sampled world's state dict.
3. Add a checker (snap, original_state, trial_state) -> number of known
   facts verified, asserting "known implies sample == truth".
4. Add the game to _CHECKERS.
"""
from __future__ import annotations

import dinoboard_engine
import pytest

OBSERVER = 0   # test_belief_tracker samples for seat 0


def _check_loveletter(snap: dict, original: dict, trial_state: dict) -> int:
    """Known to the observer: its own hand, the drawn card while it is the
    player to move, and every opponent hand whose slot it can see (Priest
    peek / Baron tie / King swap). Returns how many opponent hands were
    known (so the caller can prove the check is not vacuous)."""
    assert snap == {}, "LL tracker became stateful: extend this checker"
    players = original["players"]
    sampled = trial_state["players"]
    known_opponent_hands = 0
    for p, pl in enumerate(players):
        if not pl["alive"]:
            continue
        if OBSERVER not in pl["hand_seen_by"]:
            continue
        assert sampled[p]["hand"] == pl["hand"], (
            f"loveletter sample contradicts the observer's knowledge: seat "
            f"{OBSERVER} has seen that player {p} holds card {pl['hand']}, "
            f"but randomize_unseen sampled hand={sampled[p]['hand']}.")
        if p != OBSERVER:
            known_opponent_hands += 1
    if original["current_player"] == OBSERVER:
        assert trial_state["drawn_card"] == original["drawn_card"]
    # Public piles are never touched.
    for p, pl in enumerate(players):
        assert sampled[p]["discards"] == pl["discards"]
    assert trial_state["face_up_removed"] == original["face_up_removed"]
    return known_opponent_hands


def _check_tickettoride(snap: dict, original: dict, trial_state: dict) -> int:
    """Known to observer:
      - own hand_counts, own tickets, own offered_tickets
      - opponent's min_known_hand[opp][c] lower bound from public face-up draws
      - public board (route_owner, face_up_counts, discard_counts, trains_left, ticket_count)
    Returns number of opponent known-card constraints verified."""
    opp = 1 - OBSERVER
    orig_me = original["players"][OBSERVER]
    samp_me = trial_state["players"][OBSERVER]
    orig_opp = original["players"][opp]
    samp_opp = trial_state["players"][opp]

    assert samp_me["hand_counts"] == orig_me["hand_counts"]
    assert samp_me["tickets"] == orig_me["tickets"]
    assert samp_me["offered_tickets"] == orig_me["offered_tickets"]
    assert samp_me["buried_above"] == orig_me["buried_above"]
    for tid, above in enumerate(orig_me["buried_above"]):
        if above >= 0:
            assert tid not in samp_opp["tickets"], (
                f"tickettoride sample assigned observer's FIFO-buried ticket {tid} "
                f"(above={above}) to opponent!"
            )
            assert tid not in samp_opp["offered_tickets"], (
                f"tickettoride sample offered observer's FIFO-buried ticket {tid} "
                f"(above={above}) to opponent!"
            )
    assert trial_state["route_owner"] == original["route_owner"]
    assert trial_state["face_up_counts"] == original["face_up_counts"]
    assert trial_state["discard_counts"] == original["discard_counts"]
    assert samp_opp["hand_count"] == orig_opp["hand_count"]
    assert sum(samp_opp["hand_counts"]) == orig_opp["hand_count"]
    assert len(samp_opp["tickets"]) == orig_opp["ticket_count"]

    known_constraints = 0
    min_known = snap.get("min_known_hand")
    if min_known is not None:
        for c, lb in enumerate(min_known[opp]):
            assert samp_opp["hand_counts"][c] >= lb, (
                f"tickettoride sample violates min_known_hand[opp][{c}]={lb}: "
                f"sampled {samp_opp['hand_counts'][c]}"
            )
            if lb > 0:
                known_constraints += lb
    return known_constraints


def _check_seasalt(snap: dict, original: dict, trial_state: dict) -> int:
    """Known to observer (seat 0):
      - own hand_counts, drawn_counts, shield_arch
      - opponent's min_known_hand[opp][arch] lower bound from public discard-top takes
      - opponent's exact hand_counts if revealed (Last Chance or Swimmer+Swimmer peek)
      - public board (discard_top, discard_size, deck_size, scores, table_event, played duos/trios)
    """
    opp = 1 - OBSERVER
    orig_me = original["players"][OBSERVER]
    samp_me = trial_state["players"][OBSERVER]
    orig_opp = original["players"][opp]
    samp_opp = trial_state["players"][opp]

    assert samp_me["hand_counts"] == orig_me["hand_counts"]
    assert samp_me["drawn_counts"] == orig_me["drawn_counts"]
    assert samp_me["shield_arch"] == orig_me["shield_arch"]
    assert trial_state["discard_top"] == original["discard_top"]
    assert trial_state["discard_size"] == original["discard_size"]
    assert trial_state["deck_size"] == original["deck_size"]
    assert trial_state["table_event"] == original["table_event"]
    assert samp_opp["played_duo_counts"] == orig_opp["played_duo_counts"]
    assert samp_opp["played_trio_card_counts"] == orig_opp["played_trio_card_counts"]
    assert sum(samp_opp["hand_counts"]) == orig_opp["hand_size"]

    if orig_opp["revealed"]:
        assert samp_opp["hand_counts"] == orig_opp["hand_counts"]

    known_constraints = 0
    min_known = snap.get("min_known_hand")
    if min_known is not None:
        for a, lb in enumerate(min_known[opp]):
            assert samp_opp["hand_counts"][a] >= lb, (
                f"seasalt sample violates min_known_hand[opp][{a}]={lb}: "
                f"sampled {samp_opp['hand_counts'][a]}"
            )
            if lb > 0:
                known_constraints += lb
    return known_constraints


def _check_wingspan(snap: dict, original: dict, trial_state: dict) -> int:
    """Known to observer (seat 0):
      - own hand, bonuses, seen_discarded_bonuses, setup_dealt_birds/bonuses
      - opponent's known_hand_p1 subset from public tray/display draws
      - observer's seen_discarded_bonuses MUST stay in _test_bonus_discard (never dealt to opp)
      - exact 0-duplicate conservation of all bird and bonus cards in every sampled world.
    """
    opp = 1 - OBSERVER
    orig_me = original["players"][OBSERVER]
    samp_me = trial_state["players"][OBSERVER]
    orig_opp = original["players"][opp]
    samp_opp = trial_state["players"][opp]

    assert samp_me["hand"] == orig_me["hand"]
    assert samp_me["bonuses"] == orig_me["bonuses"]
    assert samp_me["seen_discarded_bonuses"] == orig_me["seen_discarded_bonuses"]
    assert samp_me["setup_dealt_birds"] == orig_me["setup_dealt_birds"]
    assert samp_me["setup_dealt_bonuses"] == orig_me["setup_dealt_bonuses"]
    assert trial_state["tray_birds"] == original["tray_birds"]
    assert trial_state["bird_known_discarded"] == original["bird_known_discarded"]
    assert len(samp_opp["hand"]) == orig_opp["hand_count"]
    assert len(samp_opp["bonuses"]) == orig_opp["bonus_count"]

    known_constraints = 0
    for bn in orig_me["seen_discarded_bonuses"]:
        assert bn not in samp_opp["bonuses"] and bn not in samp_opp["setup_dealt_bonuses"]
        assert bn in trial_state["_test_bonus_discard"]
        known_constraints += 1
    for bn in orig_me["setup_dealt_bonuses"]:
        assert bn not in samp_opp["setup_dealt_bonuses"]
        known_constraints += 1
    for b in snap.get("known_hand_p1", []):
        assert b in samp_opp["hand"]
        known_constraints += 1
    return known_constraints


def _check_terraformingmars(snap: dict, original: dict, trial_state: dict) -> int:
    """Known to observer (seat 0):
      - own hand, setup_corps/deal/kept/corp_choice, draft_pool/kept, draw_peek
      - public hand_count, deck_size, discard_size, played_cards
      - observer's known cards & setup_corps never appear in opponent's sampled hidden slots
      - any tracker known_hand[opp] card is preserved in sampled opponent hand.
    """
    opp = 1 - OBSERVER
    orig_me = original["players"][OBSERVER]
    samp_me = trial_state["players"][OBSERVER]
    orig_opp = original["players"][opp]
    samp_opp = trial_state["players"][opp]

    for key in ("hand", "setup_corps", "setup_deal", "setup_kept",
                "setup_corp_choice", "draft_pool", "draft_kept", "draw_peek"):
        assert samp_me[key] == orig_me[key]

    assert samp_opp["hand_count"] == orig_opp["hand_count"]
    assert len(samp_opp["hand"]) == orig_opp["hand_count"]
    assert trial_state["deck_size"] == original["deck_size"]
    assert trial_state["discard_size"] == original["discard_size"]

    obs_cards = (
        set(orig_me["hand"]) | set(orig_me["setup_deal"]) | set(orig_me["draft_pool"])
        | set(orig_me["draft_kept"]) | set(orig_me["draw_peek"])
        | set(orig_me["played_cards"]) | set(orig_opp["played_cards"])
    )
    opp_sampled = (
        set(samp_opp["hand"]) | set(samp_opp["setup_deal"]) | set(samp_opp["draft_pool"])
        | set(samp_opp["draft_kept"]) | set(samp_opp["draw_peek"])
    )
    assert obs_cards.isdisjoint(opp_sampled), (
        f"terraformingmars sample leaked observer/played cards {obs_cards & opp_sampled}"
    )
    assert set(orig_me["setup_corps"]).isdisjoint(set(samp_opp["setup_corps"])), (
        f"terraformingmars sample reused observer setup_corps {orig_me['setup_corps']}"
    )
    known_constraints = len(obs_cards) + len(orig_me["setup_corps"])
    for code in snap.get("known_hand", []):
        p, cid = divmod(code, 208)
        if p == opp:
            assert cid in samp_opp["hand"]
            known_constraints += 1
    return known_constraints


def _check_arnak(snap: dict, original: dict, trial_state: dict) -> int:
    """Known to observer (seat 0):
      - own hand, public board/market row, deck counts, temple_id, round, resources, research nodes
      - observer's own hand and market card_row never leak into opponent's sampled hand
      - basic starter exclusivity: P0 basics (0..3) never in P1 hand, P1 basics (4..7) never in P0 hand
      - any tracker hand_known_flat[opp * 102 + c] != 0 is preserved in sampled opponent hand.
    """
    opp = 1 - OBSERVER
    orig_me = original["players"][OBSERVER]
    samp_me = trial_state["players"][OBSERVER]
    orig_opp = original["players"][opp]
    samp_opp = trial_state["players"][opp]

    assert samp_me["hand"] == orig_me["hand"]
    assert samp_opp["hand_count"] == orig_opp["hand_count"]
    assert len(samp_opp["hand"]) == orig_opp["hand_count"]

    for key in (
        "temple_id", "round", "card_row", "temple_stack_counts",
        "item_deck_count", "artifact_deck_count", "fear_deck_count",
        "l1_site_deck_count", "l2_site_deck_count", "guardian_deck_count",
        "lost_temple_bonus_count", "snake_rescue_top", "snake_rescue_count",
    ):
        assert trial_state[key] == original[key], f"arnak sample modified public field {key}"

    for p in range(2):
        for pkey in (
            "passed", "free_archaeologists", "supply_idols", "idol_slots_used",
            "fear_tiles", "mag_node", "note_node", "lost_temple_rank",
            "hand_count", "deck_count", "play_area_count", "resources",
        ):
            assert trial_state["players"][p][pkey] == original["players"][p][pkey], (
                f"arnak sample modified public player[{p}].{pkey}"
            )

    obs_cards = set(orig_me["hand"]) | {c for c in original["card_row"] if c >= 0}
    opp_hand = set(samp_opp["hand"])
    assert obs_cards.isdisjoint(opp_hand), (
        f"arnak sample leaked observer/market cards into opp hand: {obs_cards & opp_hand}"
    )
    assert len(set(samp_me["hand"]) | opp_hand) == len(samp_me["hand"]) + len(samp_opp["hand"])
    assert all(not (4 <= c <= 7) for c in samp_me["hand"])
    assert all(not (0 <= c <= 3) for c in samp_opp["hand"])

    known_constraints = len(orig_me["hand"])
    hand_known = snap.get("hand_known_flat", [])
    if len(hand_known) == 204:
        for c in range(102):
            if hand_known[opp * 102 + c] != 0:
                assert c in opp_hand, (
                    f"arnak sample dropped tracker-known opp card {c}; sampled {sorted(opp_hand)}"
                )
                known_constraints += 1
    return known_constraints


_CHECKERS = {
    "loveletter": _check_loveletter,
    "loveletter_3p": _check_loveletter,
    "tickettoride": _check_tickettoride,
    "seasalt": _check_seasalt,
    "wingspan": _check_wingspan,
    "terraformingmars": _check_terraformingmars,
    "arnak": _check_arnak,
    "arnak_bird": _check_arnak,
    "arnak_snake": _check_arnak,
}

ISMCTS_SAMPLE_GAMES = list(_CHECKERS.keys())


@pytest.mark.parametrize("game_id", ISMCTS_SAMPLE_GAMES)
def test_ismcts_samples_respect_observer_knowledge(game_id: str):
    """Drive the game forward via random play, then call randomize_unseen
    multiple times and verify every sampled world honors what the observer
    definitely knows.

    `test_belief_tracker` exposes:
      - belief_snapshot: tracker.serialize() at the test position
      - original_state: the real state dict at that position
      - trial_states[t]: the full state dict after randomize_unseen on a
        clone, for trial t
    """
    positions = 0
    known_opponent_hands = 0
    for seed in range(120):
        for plies in (1, 2, 3, 4, 5, 6):
            r = dinoboard_engine.test_belief_tracker(
                game_id, seed=seed, plies=plies, randomize_trials=10)
            original = r["original_state"]
            if original["is_terminal"]:
                continue
            positions += 1
            assert len(r["trial_states"]) == 10
            checker = _CHECKERS[game_id]
            for t, ts in enumerate(r["trial_states"]):
                try:
                    known_opponent_hands += checker(r["belief_snapshot"], original, ts)
                except AssertionError as e:
                    raise AssertionError(
                        f"seed={seed} plies={plies} trial {t}: {e}") from e
    assert positions > 200
    # Non-vacuous: the sweep must contain positions where the observer
    # really knows an opponent's card.
    assert known_opponent_hands > 100, (
        f"[{game_id}] only {known_opponent_hands} known opponent hands in the sweep")
