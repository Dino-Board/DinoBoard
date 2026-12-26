from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BRASS_BOT_PY = Path('/tmp/brass_lancashire_ref/brass-bot/python')
THIS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if BRASS_BOT_PY.exists() and str(BRASS_BOT_PY) not in sys.path:
    sys.path.insert(0, str(BRASS_BOT_PY))

import dinoboard_engine as eng

VARIANT_FOR_PLAYERS = {
    2: ('brasslancashire', 'full-2p'),
    3: ('brasslancashire_3p', 'full-3p'),
    4: ('brasslancashire_4p', 'full-4p'),
}


def _sample_move(bb_moves: list[dict], rng: random.Random, mode: str) -> dict:
    if mode != 'diverse':
        return rng.choice(bb_moves)
    by_type: dict[str, list[dict]] = {}
    for m in bb_moves:
        key = 'double_build' if (m['type'] == 'build' and m.get('double')) else m['type']
        by_type.setdefault(key, []).append(m)
    kinds = list(by_type.keys())
    if len(kinds) > 1 and 'pass' in kinds and rng.random() < 0.9:
        kinds.remove('pass')
    chosen = rng.choice(kinds)
    pool = by_type[chosen]
    if chosen == 'network':
        doubles = [m for m in pool if len(m['links']) == 2]
        if doubles and rng.random() < 0.65:
            pool = doubles
    elif chosen == 'sell':
        multis = [m for m in pool if len(m['sales']) >= 2]
        if multis and rng.random() < 0.65:
            pool = multis
    elif chosen == 'develop':
        doubles = [m for m in pool if len(m['inds']) == 2]
        if doubles and rng.random() < 0.6:
            pool = doubles
    return rng.choice(pool)


def _ensure_brass_bot_on_path() -> None:
    p = str(BRASS_BOT_PY)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    mod = sys.modules.get('brass')
    if mod is not None and not str(getattr(mod, '__file__', '')).startswith(p):
        for k in list(sys.modules):
            if k == 'brass' or k.startswith('brass.'):
                del sys.modules[k]


def run_diff_games(n_players: int, num_games: int, seed0: int, mode: str = 'diverse') -> Counter:
    _ensure_brass_bot_on_path()
    from brass import engine as E
    from diff_helpers import (
        assert_legal_macro_actions_equal,
        make_rail_deck_payload,
        make_setup_payload,
        resolve_shortfall_like_brassbot,
    )
    from diff_helpers_exec import assert_states_equal, translate_and_apply

    game_id, variant_id = VARIANT_FOR_PLAYERS[n_players]
    action_counts: Counter = Counter()
    total_macros = 0
    t0 = time.time()

    for g in range(num_games):
        seed = seed0 + g
        rng = random.Random(seed * 7919 + n_players * 101 + 17)
        bb_state = E.new_game(seed=seed, variant_id=variant_id)

        sess = eng.GameSession(game_id, seed)
        sess.load_external_state(make_setup_payload(bb_state, n_players))
        st0 = sess.get_state_dict()
        slot_map = {(s['city'], s['local_idx']): s['slot'] for s in st0['slots']}

        if g == 0:
            bb_links = E.the_map(bb_state).links
            assert len(st0['links']) == len(bb_links)
            for lk_cpp, lk_bb in zip(st0['links'], bb_links):
                assert (lk_cpp['city_a'], lk_cpp['city_b'], lk_cpp['canal'], lk_cpp['rail']) == (
                    lk_bb.a, lk_bb.b, lk_bb.canal, lk_bb.rail
                )

        assert_states_equal(sess, bb_state, f'{n_players}p g={g} init')

        step_i = 0
        while not bb_state['gameOver']:
            bb_moves = E.legal_moves(bb_state, all_doubles=True)
            assert bb_moves, f'{n_players}p g={g} step={step_i}: empty legal_moves'
            ctx = f'{n_players}p g={g} seed={seed} step={step_i}'
            assert_legal_macro_actions_equal(sess, bb_moves, ctx)

            move = _sample_move(bb_moves, rng, mode)
            if move['type'] == 'build' and move.get('double'):
                action_counts['double_build'] += 1
            else:
                action_counts[move['type']] += 1
            if move['type'] == 'network' and len(move['links']) == 2:
                action_counts['double_rail'] += 1
            if move['type'] == 'sell' and len(move['sales']) >= 2:
                action_counts['multi_sell'] += 1

            era_before = bb_state['era']
            translate_and_apply(sess, bb_state, move, bb_moves, slot_map, ctx)
            E.apply_move(bb_state, move, trust=True)
            resolve_shortfall_like_brassbot(sess)

            if era_before == 'canal' and bb_state['era'] == 'rail':
                assert sess.get_state_dict()['era'] == 1, f'{ctx}: C++ did not transition to rail'
                sess.load_external_state(make_rail_deck_payload(bb_state, n_players))

            assert_states_equal(sess, bb_state, f'{ctx} act={move["type"]}')
            step_i += 1
            total_macros += 1

    dt = time.time() - t0
    print(f'PASS {n_players}p: {num_games} games ({total_macros} macro moves) in {dt:.2f}s | {dict(sorted(action_counts.items()))}')
    return action_counts


def test_diff_brassbot_2p_3p_4p():
    if not BRASS_BOT_PY.exists():
        pytest.skip(f'brass-bot reference not found at {BRASS_BOT_PY}')
    run_diff_games(2, 30, 20261225, 'diverse')
    run_diff_games(3, 20, 20262225, 'diverse')
    run_diff_games(4, 20, 20263225, 'diverse')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-2p', type=int, default=500)
    ap.add_argument('--games-3p', type=int, default=350)
    ap.add_argument('--games-4p', type=int, default=350)
    ap.add_argument('--seed', type=int, default=20261225)
    ap.add_argument('--mode', choices=['diverse', 'uniform'], default='diverse')
    args = ap.parse_args()
    if not BRASS_BOT_PY.exists():
        raise SystemExit(f'Missing brass-bot reference at {BRASS_BOT_PY}')
    if args.games_2p > 0:
        run_diff_games(2, args.games_2p, args.seed, args.mode)
    if args.games_3p > 0:
        run_diff_games(3, args.games_3p, args.seed + 100000, args.mode)
    if args.games_4p > 0:
        run_diff_games(4, args.games_4p, args.seed + 200000, args.mode)
    total = args.games_2p + args.games_3p + args.games_4p
    print(f'ALL PASS: {total}/{total} games matched 100% bit-exactly!')