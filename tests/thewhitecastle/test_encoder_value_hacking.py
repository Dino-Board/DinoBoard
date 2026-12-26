"""Acceptance tests for The White Castle 3-layer separated encoder & anti-value-hacking fixes.

Suite A (Layer 1 independent facts & slot-swap order invariance):
- Garden 2-way competition (`food=4, gardeners_supply=1`): col[41]==1 for both, L2/L3 capped, invariant under slot swap.
- Castle 1F Steward 3-way competition (`pearl=2` + Gate courtier): col[9]==1 for all 3, L2/L3 capped, invariant under card swap.
- Training Yards (`iron=3, warriors_supply=1`), BridgeDice (`takable`, `coin_fact`, `liq_fact`), and DraftPairs (`kPhaseDraft` col[74]/col[86]/col[75] + pair permutation invariance).

Suite B (1 vs 2 vs 4 budget capping ablation, T_rem=1 / T_rem=0, and TypePool model checks):
1. 1 vs 2 vs 4 mutually exclusive Gardens: L1 col[41] scales 1->2->4, sum(col[35])==1, capped net VP, smooth post-move conservation.
2. 1 vs 2 vs 3 (and 5) mutually exclusive CastleRooms: L1 col[9] scales 1->2->3, sum(col[16])==1, capped net VP.
3. 1 vs 2 vs 3 mutually exclusive Training Yards: L1 col[64] scales 1->2->3, sum(col[13])==1, capped net VP.
4. Endgame T_rem == 1 cross-category single-turn quota cap and T_rem == 0 hard zeroing of L2/L3 while preserving L1 facts.
5. TokenTransformerPVNet(value_pool="type_pool") bucket isolation & 1-sim value stability.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from tests.thewhitecastle.test_checklist import (
    ACT_ASSIGN_GARDENER_BASE,
    ACT_ASSIGN_WARRIOR_BASE,
    ACT_COURTIER_GATE_TO_S0,
    PEND_ACT_COURTIER,
    PEND_MAIN_PLACE_DIE,
    PHASE_DRAFT,
    TOKEN_DIM,
    _base_main_snapshot,
)
from training.model import TypePoolReadout, create_model_from_config

PEND_DRAFT_PICK = 1
PEND_ACT_WARRIOR = 14
PEND_ACT_GARDENER = 17

# TokenType enum indices
TT_GLOBAL = 0
TT_SELF = 1
TT_OPP = 2
TT_BRIDGE_DIE = 3
TT_CASTLE_ROOM = 4
TT_CASTLE_DIE_SLOT = 5
TT_GARDEN = 6
TT_YARD_OR_BOARD = 7
TT_PERSONAL_DOMAIN = 8
TT_ACTION_OR_DRAFT = 9


def _encode_tokens(session: eng.GameSession, player: int = 0) -> np.ndarray:
    feats = np.asarray(session._encode(player)["features"], dtype=np.float32)
    return feats.reshape(-1, TOKEN_DIM)


def _session_from_snapshot(snap: dict) -> eng.GameSession:
    s = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s.load_external_state(json.dumps(snap))
    return s


def _make_garden_competing_snap(n_open: int, *, use_pending: bool = True) -> dict:
    snap = _base_main_snapshot(num_players=2, round_num=3)
    snap["turns_taken_in_round"] = 4
    snap["players"][0].update({
        "food": 4,
        "iron": 0,
        "pearl": 0,
        "seals": 0,
        "coins": 0,
        "courtiers_supply": 0,
        "gardeners_supply": 1,
        "warriors_supply": 0,
        "seal_exchange_flags": 1 if use_pending else 0,
    })
    # Cards #3, #4, #2 all cost 4 food & score 7 VP; #5 costs 3 food & scores 5 VP; #1 costs 5 food (>4).
    pool = [3, 4, 2, 5]
    snap["garden_card_ids"] = pool[:n_open] + [1] * (6 - n_open)
    snap["garden_occupants"] = [0] * 6
    snap["pending"] = [
        {"kind": PEND_ACT_GARDENER if use_pending else PEND_MAIN_PLACE_DIE, "player": 0, "params": [0, 0, 0]}
    ]
    return snap


def test_01_garden_1_vs_2_vs_4_additivity_cap_and_no_cliff_inversion() -> None:
    """1 vs 2 vs 4 competing <=4-food gardens: sum(col[35])==1, capped col[40], conserved after move."""
    for use_pending in (True, False):
        net_vp_sums = []
        for n_open in (1, 2, 4):
            s = _session_from_snapshot(_make_garden_competing_snap(n_open, use_pending=use_pending))
            toks = _encode_tokens(s, 0)
            gardens = toks[toks[:, 3] == TT_GARDEN]
            sp = toks[toks[:, 3] == TT_SELF][0]

            assert gardens.shape[0] == 6
            assert gardens[:, 41].sum() == pytest.approx(float(n_open), abs=1e-5)
            assert gardens[:, 35].sum() == pytest.approx(1.0, abs=1e-5)
            net_vp_sums.append(float(gardens[:, 40].sum()))
            # Net VP of 7 VP garden minus 1 VP lost food leftover = 6 VP -> 0.6
            assert gardens[:, 40].sum() == pytest.approx(0.6, abs=1e-5)
            assert sp[57] == pytest.approx(6.0 / 15.0, abs=1e-5)
            assert sp[76] == pytest.approx(6.0 / 20.0, abs=1e-5)
            assert sp[77] == pytest.approx(1.0 / 9.0, abs=1e-5)
        assert net_vp_sums[0] == pytest.approx(net_vp_sums[1], abs=1e-5)
        assert net_vp_sums[1] == pytest.approx(net_vp_sums[2], abs=1e-5)

    # Execute optimal gardener placement on the 4-way competing board and verify smooth conservation.
    s_exec = _session_from_snapshot(_make_garden_competing_snap(4, use_pending=True))
    toks_pre = _encode_tokens(s_exec, 0)
    sp_pre = toks_pre[toks_pre[:, 3] == TT_SELF][0]
    locked_pre = 60.0 * float(sp_pre[50])
    realizable_pre = 20.0 * float(sp_pre[76])
    total_pre = locked_pre + realizable_pre

    s_exec.apply_action(ACT_ASSIGN_GARDENER_BASE + 0)
    toks_post = _encode_tokens(s_exec, 0)
    sp_post = toks_post[toks_post[:, 3] == TT_SELF][0]
    gardens_post = toks_post[toks_post[:, 3] == TT_GARDEN]
    locked_post = 60.0 * float(sp_post[50])
    realizable_post = 20.0 * float(sp_post[76])
    total_post = locked_post + realizable_post

    assert locked_pre == pytest.approx(1.0, abs=1e-4)
    assert realizable_pre == pytest.approx(6.0, abs=1e-4)
    assert locked_post == pytest.approx(7.0, abs=1e-4)
    assert realizable_post == pytest.approx(0.0, abs=1e-5)
    assert total_post == pytest.approx(total_pre, abs=1e-4)
    assert gardens_post[:, 35].sum() == pytest.approx(0.0, abs=1e-6)
    assert gardens_post[:, 40].sum() == pytest.approx(0.0, abs=1e-6)


def test_02_castle_room_1_vs_2_vs_3_additivity_cap() -> None:
    """1 vs 2 vs 3 mutually exclusive reachable castle rooms with 2 pearls + 1 courtier."""
    # From Diplomat0(room 4) -> 1 room (Daimyo 6, +4 VP);
    # From Steward0(room 1) -> 2 rooms (Diplomat0/1 4,5, +3 VP);
    # From Gate(room 0) -> 3 rooms (Steward0/1/2 1,2,3, +2 VP).
    configs = [
        (1, 4, 4.0),
        (2, 1, 3.0),
        (3, 0, 2.0),
    ]
    for _n_open, start_room, expected_dvp in configs:
        snap = _base_main_snapshot(num_players=2, round_num=3)
        snap["turns_taken_in_round"] = 4
        snap["players"][0].update({
            "food": 0,
            "iron": 0,
            "pearl": 2,
            "seals": 0,
            "coins": 0,
            "courtiers_supply": 0,
            "gardeners_supply": 0,
            "warriors_supply": 0,
            "seal_exchange_flags": 1,
        })
        snap["courtiers_in_room"][start_room][0] = 1
        snap["pending"] = [{"kind": PEND_ACT_COURTIER, "player": 0, "params": [1, 0, 0]}]

        s = _session_from_snapshot(snap)
        toks = _encode_tokens(s, 0)
        rooms = toks[toks[:, 3] == TT_CASTLE_ROOM]
        sp = toks[toks[:, 3] == TT_SELF][0]

        assert rooms[:, 9].sum() == pytest.approx(float(_n_open), abs=1e-5)
        assert rooms[:, 16].sum() == pytest.approx(1.0, abs=1e-5)
        assert rooms[:, 90].sum() == pytest.approx(expected_dvp / 10.0, abs=1e-5)
        assert sp[56] == pytest.approx(expected_dvp / 15.0, abs=1e-5)
        assert sp[76] == pytest.approx(expected_dvp / 20.0, abs=1e-5)

    # Also test 5 rooms simultaneously reachable from Gate with 5 pearls + 1 courtier, then execute.
    snap5 = _base_main_snapshot(num_players=2, round_num=3)
    snap5["turns_taken_in_round"] = 4
    snap5["players"][0].update({
        "food": 0, "iron": 0, "pearl": 5, "seals": 0, "coins": 0,
        "courtiers_supply": 0, "gardeners_supply": 0, "warriors_supply": 0,
        "seal_exchange_flags": 1,
    })
    snap5["courtiers_in_room"][0][0] = 1
    snap5["pending"] = [{"kind": PEND_ACT_COURTIER, "player": 0, "params": [1, 0, 0]}]
    s5 = _session_from_snapshot(snap5)
    toks5 = _encode_tokens(s5, 0)
    rooms5 = toks5[toks5[:, 3] == TT_CASTLE_ROOM]
    assert rooms5[1:6, 9].sum() == pytest.approx(5.0, abs=1e-5)
    assert rooms5[:, 16].sum() == pytest.approx(1.0, abs=1e-5)
    assert rooms5[:, 90].sum() == pytest.approx(0.4, abs=1e-5)  # 6 - 1 - 1(pearl leftover) = 4 VP

    # Execute 0 -> 1 on the 3-room Gate board and check conservation
    snap3 = _base_main_snapshot(num_players=2, round_num=3)
    snap3["turns_taken_in_round"] = 4
    snap3["players"][0].update({
        "food": 0, "iron": 0, "pearl": 2, "seals": 0, "coins": 0,
        "courtiers_supply": 0, "gardeners_supply": 0, "warriors_supply": 0,
        "seal_exchange_flags": 1,
    })
    snap3["courtiers_in_room"][0][0] = 1
    snap3["pending"] = [{"kind": PEND_ACT_COURTIER, "player": 0, "params": [1, 0, 0]}]
    s3 = _session_from_snapshot(snap3)
    sp_pre = _encode_tokens(s3, 0)[1]
    total_pre = 60.0 * float(sp_pre[50]) + 20.0 * float(sp_pre[76])
    s3.apply_action(ACT_COURTIER_GATE_TO_S0)
    sp_post = _encode_tokens(s3, 0)[1]
    total_post = 60.0 * float(sp_post[50]) + 20.0 * float(sp_post[76])
    assert total_post == pytest.approx(total_pre, abs=1e-4)


def test_03_training_yard_1_vs_2_vs_3_additivity_cap() -> None:
    """1 vs 2 vs 3 reachable training yards with 1 warrior: sum(col[13])==1, capped col[14]."""
    # Yard 2 costs 1 iron (1x), Yard 1 costs 3 iron (1x), Yard 0 costs 5 iron (2x).
    # With 4 inner courtiers:
    # - iron=1 (1 yard reachable): Yard 2 -> net 4 VP
    # - iron=3 (2 yards reachable): Yard 2 beats Yard 1 -> net 4 VP (no inflation!)
    # - iron=5 (3 yards reachable): Yard 0 -> 8 - 1(lost leftover) = 7 VP (not 7+3+4=14!)
    for iron, expected_reach, expected_net in ((1, 1.0, 4.0), (3, 2.0, 3.0), (5, 3.0, 7.0)):
        snap = _base_main_snapshot(num_players=2, round_num=3)
        snap["turns_taken_in_round"] = 4
        snap["players"][0].update({
            "food": 0,
            "iron": iron,
            "pearl": 0,
            "seals": 0,
            "coins": 0,
            "courtiers_supply": 0,
            "gardeners_supply": 0,
            "warriors_supply": 1,
            "seal_exchange_flags": 1,
        })
        snap["courtiers_in_room"][1][0] = 4
        snap["pending"] = [{"kind": PEND_ACT_WARRIOR, "player": 0, "params": [0, 0, 0]}]

        s = _session_from_snapshot(snap)
        toks = _encode_tokens(s, 0)
        yards = toks[(toks[:, 3] == TT_YARD_OR_BOARD) & (toks[:, 4] == 1.0)]
        sp = toks[toks[:, 3] == TT_SELF][0]

        assert yards.shape[0] == 3
        assert yards[:, 64].sum() == pytest.approx(expected_reach, abs=1e-5)
        assert yards[:, 13].sum() == pytest.approx(1.0, abs=1e-5)
        assert yards[:, 14].sum() == pytest.approx(expected_net / 12.0, abs=1e-5)
        assert sp[55] == pytest.approx(expected_net / 12.0, abs=1e-5)
        assert sp[76] == pytest.approx(expected_net / 20.0, abs=1e-5)

        if iron == 5:
            total_pre = 60.0 * float(sp[50]) + 20.0 * float(sp[76])
            s.apply_action(ACT_ASSIGN_WARRIOR_BASE + 0)
            toks_post = _encode_tokens(s, 0)
            sp_post = toks_post[toks_post[:, 3] == TT_SELF][0]
            yards_post = toks_post[(toks_post[:, 3] == TT_YARD_OR_BOARD) & (toks_post[:, 4] == 1.0)]
            total_post = 60.0 * float(sp_post[50]) + 20.0 * float(sp_post[76])
            assert total_post == pytest.approx(total_pre, abs=1e-4)
            assert yards_post[:, 13].sum() == pytest.approx(0.0, abs=1e-6)


def test_04_endgame_trem1_quota_cap_and_trem0_hard_zero() -> None:
    """R3 T_rem==1 enforces single-turn cross-category quota cap; T_rem==0 hard-zeroes all dynamic cols."""
    # Part A: T_rem == 1 with maxed resources & supply across all categories
    snap1 = _base_main_snapshot(num_players=2, round_num=3)
    snap1["turns_taken_in_round"] = 4
    snap1["players"][0].update({
        "food": 7, "iron": 7, "pearl": 7, "seals": 5, "coins": 20,
        "courtiers_supply": 5, "gardeners_supply": 5, "warriors_supply": 5,
        "passage_pos": 4,
    })
    snap1["courtiers_in_room"][0][0] = 2
    snap1["courtiers_in_room"][1][0] = 2
    snap1["pending"] = [{"kind": PEND_MAIN_PLACE_DIE, "player": 0, "params": [0, 0, 0]}]

    toks1 = _encode_tokens(_session_from_snapshot(snap1), 0)
    sp1 = toks1[toks1[:, 3] == TT_SELF][0]
    cr1 = toks1[toks1[:, 3] == TT_CASTLE_ROOM]
    g1 = toks1[toks1[:, 3] == TT_GARDEN]
    y1 = toks1[(toks1[:, 3] == TT_YARD_OR_BOARD) & (toks1[:, 4] == 1.0)]
    bd1 = toks1[toks1[:, 3] == TT_BRIDGE_DIE]

    assert sp1[77] * 9.0 <= 1.0 + 1e-5
    cross_cat_lights = (
        float(cr1[:, 16].sum())
        + float(g1[:, 35].sum())
        + float(y1[:, 13].sum())
        + float(sp1[31])
    )
    assert cross_cat_lights == pytest.approx(1.0, abs=1e-5)
    assert bd1[:, 40].sum() <= 1.0 + 1e-5
    assert sp1[59] == pytest.approx(0.0, abs=1e-6)  # No Garden EOR in Round 3

    # Part B: T_rem == 0 (all 3 dice placed in Round 3, pending empty) -> 100% hard zero
    snap0 = _base_main_snapshot(num_players=2, round_num=3)
    snap0["turns_taken_in_round"] = 6
    for p in (0, 1):
        snap0["players"][p].update({
            "food": 7, "iron": 7, "pearl": 7, "seals": 5, "coins": 20,
            "courtiers_supply": 5, "gardeners_supply": 5, "warriors_supply": 5,
            "passage_pos": 4,
            "lantern_counts": [1, 1, 1, 1, 1, 1, 1],
        })
    snap0["courtiers_in_room"][0][0] = 2
    snap0["courtiers_in_room"][1][0] = 2
    snap0["garden_occupants"] = [1, 2, 0, 0, 0, 0]
    snap0["pending"] = []

    toks0 = _encode_tokens(_session_from_snapshot(snap0), 0)
    for tt in (TT_SELF, TT_OPP):
        sub = toks0[toks0[:, 3] == tt]
        assert sub.shape[0] == 1
        assert np.all(sub[:, [31, 43, 55, 56, 57, 58, 59, 76, 77]] == 0.0)

    bd0 = toks0[toks0[:, 3] == TT_BRIDGE_DIE]
    assert np.all(bd0[:, list(range(24, 34)) + [39, 40]] != -999.0)  # L1 cols 24..33 stay factual
    assert np.all(bd0[:, [39, 40]] == 0.0)
    assert np.any(bd0[:, 18] == 1.0)  # takable L1 fact preserved

    cr0 = toks0[toks0[:, 3] == TT_CASTLE_ROOM]
    assert np.all(cr0[:, [16, 17, 90]] == 0.0)
    assert np.all(cr0[1:6, 9] == 1.0)  # L1 enter/climb_cp_fact preserved

    cd0 = toks0[toks0[:, 3] == TT_CASTLE_DIE_SLOT]
    assert np.all(cd0[:, [16, 17, 67, 68]] == 0.0)

    g0 = toks0[toks0[:, 3] == TT_GARDEN]
    assert np.all(g0[:, [35, 36, 40]] == 0.0)
    assert np.all(g0[2:, 41] == 1.0)  # L1 gardener_food_fact preserved on open gardens

    y0 = toks0[(toks0[:, 3] == TT_YARD_OR_BOARD) & (toks0[:, 4] == 1.0)]
    assert np.all(y0[:, [13, 14, 68]] == 0.0)
    assert np.all(y0[:, 64] == 1.0)  # L1 yard_iron_fact preserved

    ob0 = toks0[(toks0[:, 3] == TT_YARD_OR_BOARD) & (toks0[:, 4] != 1.0)]
    assert np.all(ob0[:, [60, 68]] == 0.0)

    pd0 = toks0[toks0[:, 3] == TT_PERSONAL_DOMAIN]
    assert np.all(pd0[:, [17]] == 0.0)

    dp0 = toks0[(toks0[:, 3] == TT_ACTION_OR_DRAFT) & (toks0[:, 5] == 1.0)]
    if dp0.shape[0] > 0:
        assert np.all(dp0[:, [75, 86]] == 0.0)

    # In Round 1 with bridge dice present & garden[0] occupied by self, EOR facts col[37]/col[38] are 1.0
    snap_r1 = _base_main_snapshot(num_players=2, round_num=1)
    snap_r1["garden_occupants"] = [1, 0, 0, 0, 0, 0]
    g_r1 = _encode_tokens(_session_from_snapshot(snap_r1), 0)
    g_r1 = g_r1[g_r1[:, 3] == TT_GARDEN]
    assert g_r1[0, 37] == pytest.approx(1.0, abs=1e-6)
    assert g_r1[0, 38] == pytest.approx(1.0, abs=1e-6)


def test_05_token_transformer_type_pool_bucket_and_value_stability() -> None:
    """Verify TypePool bucket isolation (SelfPlayer!=OppPlayer) & probe Value stability/no cliff."""
    meta = eng.game_metadata("thewhitecastle")
    tl = meta["token_layout"]
    num_types = int(tl["num_token_types"])
    d_model = 32

    # 1. Random-init model: verify TypePoolReadout routes SelfPlayer(1) & OppPlayer(2) to disjoint buckets
    torch.manual_seed(42)
    rand_cfg = {
        "type": "token_transformer",
        "d_model": d_model,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 64,
        "attention": "matmul",
        "value_pool": "type_pool",
        "anchor_embedding": True,
    }
    rand_net = create_model_from_config(
        rand_cfg, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=tl,
    ).eval()
    assert rand_net.value_pool == "type_pool"
    assert isinstance(rand_net.readout_head, TypePoolReadout)

    toks_base = _encode_tokens(_session_from_snapshot(_make_garden_competing_snap(4)), 0)
    n_tok = toks_base.shape[0]
    self_idx = int(np.where(toks_base[:, 3] == TT_SELF)[0][0])
    opp_idx = int(np.where(toks_base[:, 3] == TT_OPP)[0][0])

    captured_pool_in: list[torch.Tensor] = []
    hook = rand_net.readout_head.pool_proj[0].register_forward_pre_hook(
        lambda _m, inp: captured_pool_in.append(inp[0].detach().clone())
    )
    try:
        with torch.no_grad():
            x_t = torch.from_numpy(toks_base).unsqueeze(0)
            policy_r, value_r = rand_net(x_t)
            assert policy_r.shape == (1, meta["action_space"])
            assert value_r.shape == (1, meta["num_players"])
            assert torch.isfinite(value_r).all()

            # Direct TypePoolReadout bucket isolation check
            h_base = torch.randn(1, n_tok + 1, d_model)
            kinds = rand_net.type_onehot[torch.from_numpy(toks_base[:, 3]).long()].unsqueeze(0)
            valid = torch.from_numpy(toks_base[:, 0]).unsqueeze(0)

            captured_pool_in.clear()
            _ = rand_net.readout_head(h_base, kinds=kinds, valid=valid, n=n_tok)
            p_base = captured_pool_in[-1][0]

            h_opp_pert = h_base.clone()
            h_opp_pert[:, 1 + opp_idx] += 3.5
            _ = rand_net.readout_head(h_opp_pert, kinds=kinds, valid=valid, n=n_tok)
            p_opp = captured_pool_in[-1][0]

            h_self_pert = h_base.clone()
            h_self_pert[:, 1 + self_idx] += 3.5
            _ = rand_net.readout_head(h_self_pert, kinds=kinds, valid=valid, n=n_tok)
            p_self = captured_pool_in[-1][0]
    finally:
        hook.remove()

    # Pool layout: [CLS(0..d), type0(d..2d), SelfPlayer=type1(2d..3d), OppPlayer=type2(3d..4d), ...]
    self_slice = slice((1 + TT_SELF) * d_model, (2 + TT_SELF) * d_model)
    opp_slice = slice((1 + TT_OPP) * d_model, (2 + TT_OPP) * d_model)
    assert torch.allclose(p_opp[self_slice], p_base[self_slice], atol=0.0)
    assert not torch.allclose(p_opp[opp_slice], p_base[opp_slice])
    assert torch.allclose(p_self[opp_slice], p_base[opp_slice], atol=0.0)
    assert not torch.allclose(p_self[self_slice], p_base[self_slice])

    # 2. Probe TokenTransformerPVNet aligning linear projections to dynamic potential-score channels
    probe_cfg = {
        "type": "token_transformer",
        "d_model": d_model,
        "num_layers": 1,
        "num_heads": 4,
        "ffn_dim": 64,
        "attention": "matmul",
        "value_pool": "type_pool",
        "anchor_embedding": False,
    }
    probe_net = create_model_from_config(
        probe_cfg, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=tl,
    ).eval()

    with torch.no_grad():
        for p in probe_net.parameters():
            p.zero_()
        probe_net.final_norm.weight.fill_(1.0)
        probe_net.readout_head.pool_proj[0].weight.fill_(1.0)

        # Constant high-variance +/-10 anchor on Global(type 0) keeps LayerNorm scale steady
        probe_net.type_weight[TT_GLOBAL, 0, 2] = 10.0
        probe_net.type_weight[TT_GLOBAL, 0, 3] = -10.0

        # Align SelfPlayer locked_score (col 50 -> feat 46) & realizable_net_vp (col 76 -> feat 72)
        probe_net.type_weight[TT_SELF, 50 - 4, 0] = 60.0 / 100.0
        probe_net.type_weight[TT_SELF, 50 - 4, 1] = -60.0 / 100.0
        probe_net.type_weight[TT_SELF, 76 - 4, 0] = 20.0 / 100.0
        probe_net.type_weight[TT_SELF, 76 - 4, 1] = -20.0 / 100.0

        # Align Garden/CastleRoom/Yard dynamic channels (tests type_pool summation directly)
        probe_net.type_weight[TT_GARDEN, 40 - 4, 0] = 10.0 / 100.0
        probe_net.type_weight[TT_GARDEN, 40 - 4, 1] = -10.0 / 100.0
        probe_net.type_weight[TT_CASTLE_ROOM, 90 - 4, 0] = 10.0 / 100.0
        probe_net.type_weight[TT_CASTLE_ROOM, 90 - 4, 1] = -10.0 / 100.0
        probe_net.type_weight[TT_YARD_OR_BOARD, 14 - 4, 0] = 12.0 / 100.0
        probe_net.type_weight[TT_YARD_OR_BOARD, 14 - 4, 1] = -12.0 / 100.0

        # Linear readout in pool_proj -> value_head[0, 2] summing SelfPlayer, Garden, CastleRoom, Yard ch0
        for t_id in (TT_SELF, TT_GARDEN, TT_CASTLE_ROOM, TT_YARD_OR_BOARD):
            probe_net.readout_head.pool_proj[1].weight[0, (1 + t_id) * d_model + 0] = 1.0
        probe_net.readout_head.pool_proj[3].weight[0, 0] = 1.0
        probe_net.value_head[0].weight[0, 0] = 1.0
        probe_net.value_head[2].weight[0, 0] = 1.0
        probe_net.value_head[2].weight[1, 0] = -1.0

    # Check 1 -> 2 -> 4 competing Gardens: 1-sim Value does NOT monotonically inflate
    vals_124 = []
    for n_open in (1, 2, 4):
        s_g = _session_from_snapshot(_make_garden_competing_snap(n_open, use_pending=True))
        x_g = torch.from_numpy(_encode_tokens(s_g, 0)).unsqueeze(0)
        with torch.no_grad():
            _, v_g = probe_net(x_g)
        vals_124.append(float(v_g[0, 0]))

    assert vals_124[1] <= vals_124[0] + 1e-5
    assert vals_124[2] <= vals_124[1] + 1e-5

    # Check pre vs post optimal gardener placement: no abnormal cliff drop!
    s_move = _session_from_snapshot(_make_garden_competing_snap(4, use_pending=True))
    x_pre = torch.from_numpy(_encode_tokens(s_move, 0)).unsqueeze(0)
    s_move.apply_action(ACT_ASSIGN_GARDENER_BASE + 0)
    x_post = torch.from_numpy(_encode_tokens(s_move, 0)).unsqueeze(0)
    with torch.no_grad():
        _, v_pre = probe_net(x_pre)
        _, v_post = probe_net(x_post)

    # Post-move has locked +7 (Self ch0 +0.07) vs pre-move (Self ch0 +0.07 + Garden ch0 +0.06);
    # Verify non-negative / no catastrophic cliff inversion (v_post stays positive & smooth).
    assert float(v_pre[0, 0]) > 0.0
    assert float(v_post[0, 0]) > 0.0
    assert float(v_post[0, 0]) >= 0.5 * float(v_pre[0, 0])


# ==============================================================================
# Suite A: Layer-1 independent facts & slot-swap order invariance
# ==============================================================================

def test_06_garden_layer1_fact_and_slot_swap_invariance() -> None:
    """Two <=4-food gardens: both light up L1 col[41], L2/L3 select 1, invariant under bridge/slot swap."""
    def make_snap(cards: list[int]) -> dict:
        snap = _base_main_snapshot(num_players=2, round_num=2)
        snap["turns_taken_in_round"] = 4
        snap["bridge_dice"] = [[3, 5], [3, 5], [3, 5]]
        snap["players"][0].update({
            "food": 4,
            "iron": 0,
            "pearl": 0,
            "seals": 0,
            "coins": 4,
            "courtiers_supply": 0,
            "gardeners_supply": 1,
            "warriors_supply": 0,
            "seal_exchange_flags": 1,
        })
        snap["garden_card_ids"] = cards
        snap["garden_occupants"] = [0] * 6
        snap["pending"] = [{"kind": PEND_ACT_GARDENER, "player": 0, "params": [0, 0, 0]}]
        return snap

    # G_A=#3 (4 food, 7 VP, Rock), G_B=#8 (2 food, 3 VP, Plant) on bridges 0 vs 1 (slots 0 vs 2);
    # remaining slots hold card #1 (5 food > 4) so only G_A & G_B are affordable.
    toks_ab = _encode_tokens(_session_from_snapshot(make_snap([3, 1, 8, 1, 1, 1])), 0)
    toks_ba = _encode_tokens(_session_from_snapshot(make_snap([8, 1, 3, 1, 1, 1])), 0)

    g_ab = toks_ab[toks_ab[:, 3] == TT_GARDEN]
    g_ba = toks_ba[toks_ba[:, 3] == TT_GARDEN]
    sp_ab = toks_ab[toks_ab[:, 3] == TT_SELF][0]
    sp_ba = toks_ba[toks_ba[:, 3] == TT_SELF][0]

    # Both open gardens retain L1 col[41] == 1.0 (never zeroed by greedy competition)
    assert g_ab[:, 41].sum() == pytest.approx(2.0, abs=1e-6)
    assert g_ba[:, 41].sum() == pytest.approx(2.0, abs=1e-6)
    assert g_ab[0, 41] == pytest.approx(1.0, abs=1e-6)
    assert g_ab[2, 41] == pytest.approx(1.0, abs=1e-6)
    assert g_ba[0, 41] == pytest.approx(1.0, abs=1e-6)
    assert g_ba[2, 41] == pytest.approx(1.0, abs=1e-6)

    # L2 col[35] & L3 col[40] pick only G_A (#3)
    assert g_ab[:, 35].sum() == pytest.approx(1.0, abs=1e-6)
    assert g_ab[0, 35] == pytest.approx(1.0, abs=1e-6)
    assert g_ab[2, 35] == pytest.approx(0.0, abs=1e-6)
    assert g_ab[0, 40] > 0.0
    assert g_ab[2, 40] == pytest.approx(0.0, abs=1e-6)

    # After swapping slot 0 <-> slot 2, G_A is now at slot 2 and G_B is at slot 0
    assert g_ba[2, 35] == pytest.approx(1.0, abs=1e-6)
    assert g_ba[0, 35] == pytest.approx(0.0, abs=1e-6)
    assert g_ba[2, 40] > 0.0
    assert g_ba[0, 40] == pytest.approx(0.0, abs=1e-6)

    # Card-aligned L1 facts + L2/L3 + SelfPlayer total planned VP strictly equal (< 1e-6)
    card_cols = list(range(7, 31)) + [35, 36, 40, 41, 42, 43, 44]
    assert np.allclose(g_ab[0, card_cols], g_ba[2, card_cols], atol=1e-6)
    assert np.allclose(g_ab[2, card_cols], g_ba[0, card_cols], atol=1e-6)
    assert g_ab[:, 40].sum() == pytest.approx(float(g_ba[:, 40].sum()), abs=1e-6)
    assert sp_ab[76] == pytest.approx(float(sp_ba[76]), abs=1e-6)


def test_07_castle_steward_layer1_fact_and_swap_invariance() -> None:
    """3 competing 1F rooms: L1 col[9]==1 for all 3, L2/L3 pick 1, invariant under Steward card swap."""
    def make_snap(stewards: list[int]) -> dict:
        snap = _base_main_snapshot(num_players=2, round_num=2)
        snap["turns_taken_in_round"] = 4
        snap["bridge_dice"] = [[3, 5], [3, 5], [3, 5]]
        snap["steward_slots"] = stewards
        snap["courtiers_in_room"][0][0] = 1
        snap["players"][0].update({
            "food": 0, "iron": 0, "pearl": 2, "seals": 0, "coins": 0,
            "courtiers_supply": 0, "gardeners_supply": 0, "warriors_supply": 0,
            "seal_exchange_flags": 1,
        })
        snap["pending"] = [{"kind": PEND_ACT_COURTIER, "player": 0, "params": [1, 0, 0]}]
        return snap

    toks_abc = _encode_tokens(_session_from_snapshot(make_snap([2, 4, 7])), 0)
    toks_cab = _encode_tokens(_session_from_snapshot(make_snap([7, 2, 4])), 0)

    cr_abc = toks_abc[toks_abc[:, 3] == TT_CASTLE_ROOM]
    cr_cab = toks_cab[toks_cab[:, 3] == TT_CASTLE_ROOM]
    sp_abc = toks_abc[toks_abc[:, 3] == TT_SELF][0]
    sp_cab = toks_cab[toks_cab[:, 3] == TT_SELF][0]

    # All 3 Steward rooms (indices 1, 2, 3) have L1 enter/climb_cp_fact col[9] == 1.0
    assert np.allclose(cr_abc[1:4, 9], 1.0, atol=1e-6)
    assert np.allclose(cr_cab[1:4, 9], 1.0, atol=1e-6)

    # L2 col[16] sum == 1.0 and L3 col[90] non-zero on exactly 1 Steward room (card #7)
    assert cr_abc[1:4, 16].sum() == pytest.approx(1.0, abs=1e-6)
    assert cr_abc[3, 16] == pytest.approx(1.0, abs=1e-6)
    assert int(np.sum(cr_abc[1:4, 90] > 0.0)) == 1
    assert cr_cab[1:4, 16].sum() == pytest.approx(1.0, abs=1e-6)
    assert cr_cab[1, 16] == pytest.approx(1.0, abs=1e-6)
    assert int(np.sum(cr_cab[1:4, 90] > 0.0)) == 1

    # Card-aligned invariance for [2, 4, 7] -> [7, 2, 4] (pos 0->1, 1->2, 2->0)
    check_cols = [9, 16, 18, 19, 20, 21, 22, 23, 87, 88, 89, 90] + list(range(24, 84))
    for i_abc, i_cab in ((1, 2), (2, 3), (3, 1)):
        assert np.allclose(cr_abc[i_abc, check_cols], cr_cab[i_cab, check_cols], atol=1e-6)
    assert cr_abc[:, 90].sum() == pytest.approx(float(cr_cab[:, 90].sum()), abs=1e-6)
    assert sp_abc[76] == pytest.approx(float(sp_cab[76]), abs=1e-6)


def test_08_yard_bridge_die_and_draft_pair_layer1_and_swap() -> None:
    """Verify Yard/BridgeDie L1 multi-lit facts + DraftPair L1/L2/L3 & permutation invariance."""
    # 1. Training Yards: iron=3, warriors_supply=1 -> Yard 1 (3 iron) & Yard 2 (1 iron) both L1==1, Yard 0==0
    snap_y = _base_main_snapshot(num_players=2, round_num=3)
    snap_y["turns_taken_in_round"] = 4
    snap_y["bridge_dice"] = [[1, 5], [2, 6], [3, 4]]
    snap_y["courtiers_in_room"][1][0] = 2
    snap_y["players"][0].update({
        "food": 0, "iron": 3, "pearl": 0, "seals": 0, "coins": 2,
        "courtiers_supply": 0, "gardeners_supply": 0, "warriors_supply": 1,
        "seal_exchange_flags": 1,
    })
    snap_y["pending"] = [{"kind": PEND_ACT_WARRIOR, "player": 0, "params": [0, 0, 0]}]

    toks_y = _encode_tokens(_session_from_snapshot(snap_y), 0)
    yards = toks_y[(toks_y[:, 3] == TT_YARD_OR_BOARD) & (toks_y[:, 4] == 1.0)]
    assert yards[:, 64].tolist() == pytest.approx([0.0, 1.0, 1.0], abs=1e-6)
    assert yards[:, 13].sum() == pytest.approx(1.0, abs=1e-6)
    assert int(np.sum(yards[:, 14] > 0.0)) == 1

    # BridgeDie L1 takable (col[18]) & coin_fact (col[24..28]) independent of single-die L2/L3 cap
    bd = toks_y[toks_y[:, 3] == TT_BRIDGE_DIE]
    assert int(np.sum(bd[:, 18] == 1.0)) == 6
    assert int(np.sum(bd[:, 24] == 1.0)) == 6  # all 6 takable dice >=1 afford base_val=1 with coins=2
    assert bd[:, 40].sum() <= 1.0 + 1e-6
    assert int(np.sum(bd[:, 39] > 0.0)) <= 1

    # 2. DraftPairs (kPhaseDraft): 3 untaken pairs all have L1 col[74]==1, L2 sum==1, L3 single winner, swap-invariant
    def make_draft_snap(pairs: list[dict]) -> dict:
        snap = _base_main_snapshot(num_players=2, round_num=1)
        snap["phase"] = PHASE_DRAFT
        snap["draft_step"] = 0
        snap["draft_pairs"] = pairs
        snap["pending"] = [{"kind": PEND_DRAFT_PICK, "player": 0, "params": [0, 0, 0]}]
        return snap

    p_a = {"res_card_id": 1, "act_card_id": 1, "taken_by": -1}
    p_b = {"res_card_id": 3, "act_card_id": 2, "taken_by": -1}
    p_c = {"res_card_id": 5, "act_card_id": 3, "taken_by": -1}

    toks_d1 = _encode_tokens(_session_from_snapshot(make_draft_snap([p_a, p_b, p_c, p_a, p_b])), 0)
    toks_d2 = _encode_tokens(_session_from_snapshot(make_draft_snap([p_c, p_a, p_b, p_a, p_b])), 0)

    dp1 = toks_d1[(toks_d1[:, 3] == TT_ACTION_OR_DRAFT) & (toks_d1[:, 5] == 1.0)]
    dp2 = toks_d2[(toks_d2[:, 3] == TT_ACTION_OR_DRAFT) & (toks_d2[:, 5] == 1.0)]
    assert dp1.shape[0] == 3
    assert np.allclose(dp1[:, 74], 1.0, atol=1e-6)
    assert np.all(dp1[:, 87] > 0.0)
    assert dp1[:, 86].sum() == pytest.approx(1.0, abs=1e-6)
    assert int(np.sum(dp1[:, 75] > 0.0)) == 1

    # Card-aligned invariance: [A, B, C] -> [C, A, B] (idx 0->1, 1->2, 2->0)
    dp_cols = list(range(12, 74)) + [74, 75, 86, 87]
    for i1, i2 in ((0, 1), (1, 2), (2, 0)):
        assert np.allclose(dp1[i1, dp_cols], dp2[i2, dp_cols], atol=1e-6)
    assert dp1[:, 75].sum() == pytest.approx(float(dp2[:, 75].sum()), abs=1e-6)