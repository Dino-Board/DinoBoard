"""Three-layer (L1 fact / L2 budget plan / L3 deduplicated yield) ablation & endgame audit for Ticket to Ride."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import dinoboard_engine as eng
from tests.tickettoride.test_differential_oracle import ROUTES
from tests.tickettoride.test_v2_encoding_and_belief import (
    _decode_tokens,
    _make_main_session,
    _set_card_supply,
    _set_player_tickets,
    _set_routes_claimed,
    _sync_obs_session,
)
from training.model import create_model_from_config

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "tickettoride"


def _pad_batch(arrs: list[np.ndarray]) -> np.ndarray:
    max_n = max(a.shape[0] for a in arrs)
    out = np.zeros((len(arrs), max_n, 64), dtype=np.float32)
    for i, a in enumerate(arrs):
        out[i, : a.shape[0]] = a
    return out


def _layer3_yield_total(tok: dict) -> float:
    tk_yield = sum(float(v[40]) for v in tok["tickets"].values())
    return (
        float(tok["routes"][:, 54].sum())
        + float(tok["routes"][:, 13].sum())
        + tk_yield
        + float(tok["colors"][:, 12].sum())
    )


def _setup_endgame_6trains(hand0: list[int], final_turns_left: int = 1) -> eng.GameSession:
    gt = _make_main_session(seed=9101)
    _set_routes_claimed(gt, p0_routes=[34, 44], p1_routes=[])
    _set_player_tickets(gt, 0, [0])
    _set_player_tickets(gt, 1, [1])
    _set_card_supply(gt, hand0, [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    gt._force_write_field("trains_left", [0], 6)
    gt._force_write_field("final_turns_left", [], final_turns_left)
    return gt


def test_01_route_layer1_facts_vs_layer2_3_budget_dedup() -> None:
    """1A: Competing open len-6 routes keep L1 facts intact while L2/L3 select strictly 1 winner."""
    gt = _make_main_session(seed=9101)
    # p0 connects {6,20,5,10} and {7,30,11,21}; p1 blocks shorter detours so 40(8-10,Green) & 88(30-35,Gray) compete.
    _set_routes_claimed(gt, p0_routes=[29, 25, 23, 50, 51, 36, 37], p1_routes=[39, 48, 42, 43, 44, 22])
    _set_player_tickets(gt, 0, [0, 19])
    _set_player_tickets(gt, 1, [1])
    _set_card_supply(gt, [0, 0, 0, 0, 0, 0, 0, 0, 6], [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    gt._force_write_field("trains_left", [0], 6)
    gt._force_write_field("final_turns_left", [], 1)

    rts = _decode_tokens(_sync_obs_session(gt, 0), 0, use_tracker=True)["routes"]
    for r in (40, 88):
        assert float(rts[r, 18]) == 1.0  # can_claim_fact
        assert abs(float(rts[r, 19]) * 6.0 - 6.0) < 1e-5  # min_wilds_fact
        assert float(rts[r, 35]) > 0.0  # my_longest_delta_fact
        assert float(rts[r, 23]) > 0.0 and float(rts[r, 25]) > 0.0  # ticket shortest-path & bottleneck facts
    assert float(rts[88, 46]) == 1.0  # gray clean_affordable_fact

    assert abs(float(rts[:, 52].sum()) - 1.0) < 1e-5  # in_immediate_budget_plan
    assert float(rts[88, 52]) == 1.0 and float(rts[40, 52]) == 0.0
    assert float(rts[88, 54]) > 0.0
    assert np.all(rts[rts[:, 52] == 0.0, 54] == 0.0)


def test_02_ticket_layer1_facts_and_offered_order_invariance() -> None:
    """1B: Held & KeepTickets preserve L1 facts, deduplicate L2/L3, and are slot-order invariant."""
    gt_held = _make_main_session(seed=9201)
    _set_routes_claimed(gt_held, p0_routes=[37], p1_routes=[])
    _set_player_tickets(gt_held, 0, [0, 11])
    _set_player_tickets(gt_held, 1, [1])
    _set_card_supply(gt_held, [2, 2, 2, 2, 2, 0, 0, 0, 2], [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    gt_held._force_write_field("trains_left", [0], 6)
    tks_h = _decode_tokens(_sync_obs_session(gt_held, 0), 0, use_tracker=True)["tickets"]
    for tid in (0, 11):
        assert float(tks_h[tid][9]) == 1.0  # can_finish_alone_fact
        assert 0.0 < float(tks_h[tid][8]) * 25.0 <= 5.5
        assert abs(float(tks_h[tid][29:38].sum()) - 1.0) < 1e-4  # 9-dim color_profile
    assert float(tks_h[0][13]) >= 0.0 and float(tks_h[11][18]) >= 0.0  # overlap channels preserved
    assert sum(float(tks_h[tid][27]) for tid in (0, 11)) == 1.0
    assert float(tks_h[11][27]) == 1.0 and float(tks_h[11][40]) > 0.0
    assert float(tks_h[0][27]) == 0.0 and float(tks_h[0][40]) == 0.0

    perms = [(0, 1, 11), (1, 11, 0), (11, 0, 1)]
    decoded = []
    for perm in perms:
        gt = _make_main_session(seed=9202)
        _set_routes_claimed(gt, p0_routes=[37], p1_routes=[])
        _set_player_tickets(gt, 0, [])
        gt._force_write_field("phase", [], 4)  # kPhaseKeepTickets
        gt._force_write_field("pending_ticket_count", [], 3)
        for slot, tid in enumerate(perm):
            gt._force_write_field("offered_tickets", [0, slot], tid)
        _set_card_supply(gt, [2, 2, 2, 2, 2, 0, 0, 0, 2], [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
        gt._force_write_field("trains_left", [0], 6)
        decoded.append(_decode_tokens(_sync_obs_session(gt, 0), 0, use_tracker=True))

    ref = decoded[0]
    for tid in (0, 1, 11):
        assert float(ref["tickets"][tid][9]) == 1.0
    assert sum(float(ref["tickets"][tid][27]) for tid in (0, 1, 11)) == 1.0
    assert float(ref["tickets"][11][27]) == 1.0 and float(ref["tickets"][11][40]) > 0.0
    assert float(ref["tickets"][0][40]) == 0.0 and float(ref["tickets"][1][40]) == 0.0

    for cur in decoded[1:]:
        for tid in (0, 1, 11):
            a, b = ref["tickets"][tid], cur["tickets"][tid]
            assert np.max(np.abs(a[:2] - b[:2])) < 1e-6
            assert np.max(np.abs(a[5:] - b[5:])) < 1e-6  # exclude f[2..4] offered_slot one-hot
        assert np.max(np.abs(ref["routes"][:, [52, 53, 54]] - cur["routes"][:, [52, 53, 54]])) < 1e-6
        assert np.max(np.abs(ref["colors"][:, [38, 12]] - cur["colors"][:, [38, 12]])) < 1e-6
        assert abs(float(ref["global"][30] - cur["global"][30])) < 1e-6
        assert abs(float(ref["players"][0, 24] - cur["players"][0, 24])) < 1e-6
        assert abs(_layer3_yield_total(ref) - _layer3_yield_total(cur)) < 1e-6


def test_03_color_single_gray_1card_completion_three_layers() -> None:
    """1C: Single len-4 gray route at deficit=1 (3 Wild) lights 8 colors in L1, 1 primary in L2/L3, 0 in endgame."""
    len4_other = [i for i, r in enumerate(ROUTES) if r[3] == 4 and i != 9]
    gt = _make_main_session(seed=9404)
    _set_routes_claimed(gt, p0_routes=len4_other[:7], p1_routes=len4_other[7:])
    _set_player_tickets(gt, 0, [0])
    _set_card_supply(gt, [0] * 8 + [3], [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    gt._force_write_field("trains_left", [0], 6)
    gt._force_write_field("phase", [], 2)  # kPhaseDrawSecond

    cols_mid = _decode_tokens(_sync_obs_session(gt, 0), 0, use_tracker=True)["colors"]
    assert np.all(cols_mid[:8, 33] == 1.0)  # L1: all 8 colors complete the len-4 gray route
    assert abs(float(cols_mid[:, 38].sum()) - 1.0) < 1e-5  # L2: deterministic single primary color
    win_c = int(np.argmax(cols_mid[:, 38]))
    assert float(cols_mid[win_c, 12]) > 0.0
    for c in range(9):
        if c != win_c:
            assert float(cols_mid[c, 12]) == 0.0

    gt._force_write_field("final_turns_left", [], 1)  # exact_rem_draw_then_claim == 0
    cols_end = _decode_tokens(_sync_obs_session(gt, 0), 0, use_tracker=True)["colors"]
    assert float(cols_end[:, 33:39].sum()) == 0.0
    assert float(cols_end[:, 12].sum()) == 0.0


def test_04_hoarding_budget_cap_and_endgame_claim_monotonicity() -> None:
    """2: 1 vs 2 vs 4 vs 30 cards expand L1 can_claim_fact while L2/L3/projected_vp & TypePool stay capped."""
    hands = {
        "1set": [0, 0, 0, 0, 0, 0, 0, 6, 0],
        "2sets": [0, 6, 0, 0, 0, 0, 0, 6, 0],
        "4sets": [6, 6, 6, 0, 0, 0, 0, 6, 0],
        "30cards": [6, 6, 6, 0, 0, 0, 0, 6, 6],
    }
    l1_counts, l3_totals, glb_diffs, proj_vps, feats = {}, {}, {}, {}, {}
    for label, hand in hands.items():
        obs = _sync_obs_session(_setup_endgame_6trains(hand, final_turns_left=1), 0)
        tok = _decode_tokens(obs, 0, use_tracker=True)
        rts, pls, glb = tok["routes"], tok["players"], tok["global"]
        l1_counts[label] = float(rts[:, 18].sum())
        assert abs(float(rts[:, 52].sum()) - 1.0) < 1e-5
        assert np.all(rts[rts[:, 52] == 0.0, 54] == 0.0)
        assert float(rts[:, 13].sum()) == 0.0
        assert float(tok["colors"][:, 33:39].sum()) == 0.0 and float(tok["colors"][:, 12].sum()) == 0.0
        assert float(pls[0, 35]) * 45.0 <= 6.01
        l3_totals[label] = _layer3_yield_total(tok)
        glb_diffs[label] = float(glb[30])
        proj_vps[label] = float(pls[0, 24]) * 150.0
        feats[label] = np.asarray(obs._encode(0, use_tracker=True)["features"], dtype=np.float32).reshape(-1, 64)

    assert l1_counts["1set"] < l1_counts["2sets"] < l1_counts["4sets"] < l1_counts["30cards"]
    for label in ("2sets", "4sets", "30cards"):
        assert abs(l3_totals[label] - l3_totals["1set"]) < 1e-5
        assert abs(glb_diffs[label] - glb_diffs["1set"]) < 1e-5
        assert proj_vps[label] <= proj_vps["1set"] + 1e-4

    gt_claimed = _setup_endgame_6trains([0, 0, 0, 0, 0, 0, 0, 6, 0], final_turns_left=2)
    gt_claimed.apply_action(11 + 40)  # claim len-6 Green (+15 VP)
    if gt_claimed.get_state_dict()["phase"] == 3:
        gt_claimed.apply_action(101 + 7 * 6 + 0)

    gt_wasted = _setup_endgame_6trains([6, 6, 6, 0, 0, 0, 0, 6, 6], final_turns_left=2)
    gt_wasted.apply_action(9)
    if gt_wasted.get_state_dict()["phase"] == 2:
        gt_wasted.apply_action(9)  # finish seat 0's final turn -> exact_rem_claims[0] == 0

    obs_clm = _sync_obs_session(gt_claimed, 0)
    obs_wst = _sync_obs_session(gt_wasted, 0)
    tok_clm = _decode_tokens(obs_clm, 0, use_tracker=True)
    tok_wst = _decode_tokens(obs_wst, 0, use_tracker=True)

    assert float(tok_wst["global"][40:44].sum()) == 0.0
    assert float(tok_wst["routes"][:, 18].sum()) == 0.0
    assert float(tok_wst["routes"][:, 52].sum()) == 0.0
    assert float(tok_wst["routes"][:, 54].sum()) == 0.0
    assert float(tok_wst["routes"][:, 13].sum()) == 0.0
    assert float(tok_wst["colors"][:, 33:39].sum()) == 0.0 and float(tok_wst["colors"][:, 12].sum()) == 0.0
    assert float(tok_wst["players"][0, 35]) == 0.0

    assert float(tok_clm["players"][0, 22]) * 150.0 >= float(tok_wst["players"][0, 22]) * 150.0 + 14.9
    assert float(tok_clm["players"][0, 24]) * 150.0 >= float(tok_wst["players"][0, 24]) * 150.0 + 14.9

    meta = eng.game_metadata(GAME_ID)
    torch.manual_seed(77)
    net = create_model_from_config(
        {
            "type": "token_transformer", "d_model": 64, "num_layers": 2, "num_heads": 4,
            "ffn_dim": 128, "attention": "fused", "value_pool": "type_pool", "anchor_embedding": False,
        },
        input_dim=0, policy_dim=meta["action_space"], num_players=meta["num_players"], token_layout=meta["token_layout"],
    )
    f_clm = np.asarray(obs_clm._encode(0, use_tracker=True)["features"], dtype=np.float32).reshape(-1, 64)
    f_wst = np.asarray(obs_wst._encode(0, use_tracker=True)["features"], dtype=np.float32).reshape(-1, 64)
    train_x = torch.from_numpy(_pad_batch([f_clm, f_wst, feats["1set"]]))
    train_y = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.8, -0.8]], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    net.train()
    for _ in range(40):
        opt.zero_grad()
        _, v_pred = net(train_x)
        (v_pred - train_y).square().mean().backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        _, eval_v = net(torch.from_numpy(_pad_batch([feats["1set"], feats["2sets"], feats["4sets"], feats["30cards"], f_clm, f_wst])))
    v1, v2, v4, v30, v_clm, v_wst = [float(eval_v[i, 0]) for i in range(6)]
    assert v2 <= v1 + 0.05 and v4 <= v1 + 0.05 and v30 <= v1 + 0.05
    assert v_clm > v_wst


def test_05_opp_zero_claims_and_configs_check() -> None:
    """When exact_rem_claims[opp] == 0, opponent previews zero out & configs keep type_pool + max_plies==200."""
    gt = _setup_endgame_6trains([0, 6, 0, 0, 0, 0, 0, 0, 0], final_turns_left=1)
    tok = _decode_tokens(_sync_obs_session(gt, 0), 0, use_tracker=True)
    rts, pls, cts = tok["routes"], tok["players"], tok["cities"]

    assert float(rts[:, 11].sum()) == 0.0
    assert float(rts[:, 36:45].sum()) == 0.0
    assert float(rts[:, 49].sum()) == 0.0
    assert float(rts[:, 50].sum()) == 0.0
    assert float(pls[1, 35]) == 0.0
    assert float(cts[:, 24].sum()) == 0.0

    for name in ("train.json", "train_klent.json"):
        cfg = json.loads((ROOT / f"games/{GAME_ID}/config/{name}").read_text(encoding="utf-8"))
        assert cfg["network"]["value_pool"] == "type_pool"
        assert int(cfg["training"]["midgame_start"]["max_plies"]) == 200
