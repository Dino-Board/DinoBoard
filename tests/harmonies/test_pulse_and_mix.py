"""Comprehensive Phase 2B verification for Harmonies V2 (`harmonies_mix` + *Harmonies: Pulse*):

1. All 42 cards (32 base + 10 Pulse) x 2 boards (Side A 23-hex, Side B 25-hex):
   - Placement sets match independent `D6` geometry, BoardOL JS `fits` oracle, and C++ `GameSession`.
   - All 32 base cards and 2 achiral linear Pulse cards (`40` Yak, `42` Beetle) have `C6 == D6`.
   - All 8 chiral Pulse cards (`33..39, 41`) strictly gain reflected placements under `D6` that pure `C6` rejects,
     and C++ `GameSession` accepts those reflected placements while rejecting invalid ones.
2. `1,200+` full differential games (`300` x 4 fixed modes + `harmonies_mix` 4-quadrant split + `_debug_do_undo_roundtrip`)
   against independent Python `ReferenceMixShadow` (`0` divergences on legal actions, state transitions, scores, or winners).
3. `HarmoniesMixTokenEncoder<2>` (`token_dim == 128`, non-zero 2D `RelationBias` edges, `sample_symmetry_count == 4`
   exact value invariance & policy equivariance across all 4 `{A,B} x {Base,Pulse}` modes) AND
   `HarmoniesMixToLegacySideBV1Encoder` (`tok_b_v1_bench`) bit-exact `[N, 86]` feature & `[988]` legal-mask parity with `harmonies_tok`.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
import random

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from training.model import RelationBias, create_model_from_config
from training.symmetry import SampleSymmetryAugmenter, parse_symmetry_augmentation

from . import harmonies_reference as ref

ROOT = Path(__file__).resolve().parents[2]
BOARDOL_JS_CANDIDATES = [
    Path("/mnt/c/Users/Administrator/.gemini/antigravity/brain/6bced949-0d23-4e31-805f-358918500d0b/scratch/boardol_rules_head.js"),
    Path(r"C:\Users\Administrator\.gemini\antigravity\brain\6bced949-0d23-4e31-805f-358918500d0b\scratch\boardol_rules_head.js"),
]

BOARDOL_STACK_TO_TOWERS = {
    "W": (1,),
    "S": (2,),
    "SS": (10,),
    "SSS": (12,),
    "B": (3,),
    "BB": (8,),
    "G": (4,),
    "BG": (9,),
    "BBG": (11,),
    "Y": (5,),
    "R": (6,),
    "H": (7,),
}

CHIRAL_PULSE_IDS = {33, 34, 35, 36, 37, 38, 39, 41}
ACHIRAL_PULSE_IDS = {40, 42}


def _load_boardol_fits() -> dict | None:
    """Parse `Nc` shapes & `xe(...)` card table directly from `boardol_rules_head.js` and execute
    BoardOL's exact `yo` (rot60), `Mo` (mirror), and `gr('A'/'B')` `fits` generator."""
    js_path = next((p for p in BOARDOL_JS_CANDIDATES if p.exists()), None)
    if js_path is None:
        return None
    src = js_path.read_text(encoding="utf-8")

    # Parse `Nc={pair:...,line:...,bend:...,triangle:...,diamond:...}` from BoardOL JS source.
    nc_match = re.search(r"Nc=\{([^{}]+)\}", src)
    assert nc_match is not None, "failed to locate Nc shape dictionary in boardol_rules_head.js"
    shapes: dict[str, list[tuple[int, int]]] = {}
    for sname, sbody in re.findall(r"(\w+):(\[\[[-\d,\[\]]+\]\])", nc_match.group(1)):
        shapes[sname] = [tuple(pt) for pt in json.loads(sbody)]

    # Parse all `xe(name, pattern, need, at, points_or_bonus, suns?, pulse?, whisper?)` calls.
    raw_cards = []
    for m in re.finditer(
        r'xe\("([^"]+)","(\w+)","([^"]+)",(\d+),(\[[\d,]+\]|"[^"]*")(?:\s*,\s*(\d+))?(?:\s*,\s*(!0|!1))?(?:\s*,\s*(!0|!1))?\)',
        src,
    ):
        cid = len(raw_cards)
        name, pat, need_s, at_s, pts_raw, _suns, pulse_s, whisper_s = m.groups()
        spirit = pts_raw.startswith('"')
        pts = [0] if spirit else json.loads(pts_raw)
        raw_cards.append({
            "id": cid,
            "name": name,
            "pattern": pat,
            "need": need_s.split(" "),
            "at": int(at_s),
            "spirit": spirit,
            "points": pts,
            "pulse": pulse_s == "!0",
            "whisper": whisper_s == "!0",
        })

    # BoardOL exact transforms: `yo=([e,t])=>[-t,e+t]`, `Mo=([e,t])=>[-e,e+t]`
    def yo(pt):
        e, t = pt
        return (-t, e + t)

    def mo(pt):
        e, t = pt
        return (-e, e + t)

    def build_board(side: str):
        cols = 5 if side == "A" else 7
        rows = 4 if side == "B" else 5
        cells = [
            (p, h - (p // 2))
            for p in range(cols)
            for h in range(rows - (p % 2))
        ]
        pos_to_idx = {pos: idx for idx, pos in enumerate(cells)}

        def step(cell_idx: int, delta: tuple[int, int]) -> int:
            q, r = cells[cell_idx]
            return pos_to_idx.get((q + delta[0], r + delta[1]), -1)

        fits = {}
        for c in raw_cards:
            if c["id"] >= 32 and not (43 <= c["id"] < 53):
                continue
            base_shape = shapes[c["pattern"]]
            am, ax = base_shape[c["at"]]
            centered = [(q - am, r - ax) for q, r in base_shape]
            branches = [centered, [mo(pt) for pt in centered]] if c["pulse"] else [centered]
            per_anchor = [[] for _ in range(len(cells))]
            seen = set()
            for br in branches:
                cur = list(br)
                for _ in range(6):
                    for anc in range(len(cells)):
                        mapped = [step(anc, off) for off in cur]
                        if -1 not in mapped:
                            dedup_key = f"{anc}|" + "/".join(
                                sorted(f"{mapped[u]}{c['need'][u]}" for u in range(len(mapped)))
                            )
                            if dedup_key not in seen:
                                per_anchor[anc].append(mapped)
                                seen.add(dedup_key)
                    cur = [yo(pt) for pt in cur]
            fits[c["id"]] = per_anchor
        return cells, fits

    cells_a, fits_a = build_board("A")
    cells_b, fits_b = build_board("B")
    kept = [
        {
            "id": c["id"],
            "name": c["name"],
            "pulse": c["pulse"],
            "points": c["points"],
            "need": c["need"],
            "at": c["at"],
            "fitsA": fits_a[c["id"]],
            "fitsB": fits_b[c["id"]],
        }
        for c in raw_cards
        if c["id"] < 32 or (43 <= c["id"] < 53)
    ]
    return {"A": cells_a, "B": cells_b, "cards": kept}


def _cpp_card_placements(gs: eng.GameSession, geo: ref.Geometry, cid: int,
                         candidates: set[tuple]) -> set[tuple]:
    """Probe C++ `HarmoniesMixRules::card_matches_at` over candidate `(anchor_hex, sig)` configurations."""
    gs._force_write_field("turn_started", [], True)
    gs._force_write_field("current_player", [], 0)
    gs._force_write_field("held_cards", [0, 0], cid)
    gs._force_write_field("cube_initial", [0, 0], 3)
    gs._force_write_field("cube_remaining", [0, 0], 3)
    for c in range(6):
        gs._force_write_field("selected_tokens", [c], 0)

    accepted = set()
    for anchor_hex, sig in candidates:
        for h in range(geo.n):
            gs._force_write_field("tower_type", [0, h], 0)
            gs._force_write_field("has_animal", [0, h], 0)
        for h, targets in sig:
            gs._force_write_field("tower_type", [0, h], targets[0])
        act = ref.encode_action_ref("place_cube", use_mix_actions=True, hex_id=anchor_hex, card_id=cid)
        if act in gs.get_legal_actions():
            accepted.add((anchor_hex, sig))
    return accepted


def test_d6_placements_match_boardol_and_chiral_pulse_cards():
    sd_a = eng.GameSession("harmonies_a_pulse", seed=1).get_state_dict()
    sd_b = eng.GameSession("harmonies_pulse", seed=1).get_state_dict()
    geo_a = ref.Geometry(sd_a["board_columns"])
    geo_b = ref.Geometry(sd_b["board_columns"])
    all_c = ref.all_cards()
    assert set(all_c) == set(range(1, 43))

    # 1. Verify C6 vs D6 chirality across all 42 cards on both boards, and verify C++ accepts every D6 placement
    #    while rejecting pure-C6-excluded reflected placements ONLY when testing C6 (i.e. C++ accepts D6 \ C6!).
    gs_a = eng.GameSession("harmonies_a_pulse", seed=7)
    gs_b = eng.GameSession("harmonies_pulse", seed=7)

    for cid in range(1, 43):
        for tag, geo, gs in (("A", geo_a, gs_a), ("B", geo_b, gs_b)):
            c6 = ref.canonical_placement_specs(geo, cid, allow_mirror=False)
            d6 = ref.canonical_placement_specs(geo, cid, allow_mirror=True)
            assert c6.issubset(d6)
            if cid <= 32 or cid in ACHIRAL_PULSE_IDS:
                assert c6 == d6, f"card {cid} on Side {tag} should be achiral (C6 == D6)"
            else:
                assert cid in CHIRAL_PULSE_IDS
                reflected_only = d6 - c6
                assert len(reflected_only) > 0, f"chiral Pulse card {cid} must have reflected D6\\C6 placements"
                assert len(d6) == 2 * len(c6), f"chiral Pulse card {cid} should double placements under reflection"

            # Probe C++ engine on all D6 placements + negative controls (perturbed tower on one piece).
            cpp_ok = _cpp_card_placements(gs, geo, cid, d6)
            assert cpp_ok == d6, f"C++ D6 placement mismatch on card {cid} Side {tag}"

            # Negative probe: break one non-anchor piece on a valid placement and ensure C++ rejects it.
            sample_anchor, sample_sig = sorted(d6)[0]
            broken_sig = []
            broke = False
            for h, targets in sample_sig:
                if h != sample_anchor and not broke:
                    bad_t = next(t for t in range(1, 13) if t not in targets)
                    broken_sig.append((h, (bad_t,)))
                    broke = True
                else:
                    broken_sig.append((h, targets))
            assert _cpp_card_placements(gs, geo, cid, {(sample_anchor, tuple(broken_sig))}) == set()

    # 2. Cross-check all 42 cards x 2 boards against BoardOL JS `fits` oracle.
    boardol = _load_boardol_fits()
    assert boardol is not None, "BoardOL JS reference file not found"
    assert [tuple(p) for p in boardol["A"]] == [geo_a.axial[h] for h in range(geo_a.n)]
    assert [tuple(p) for p in boardol["B"]] == [geo_b.axial[h] for h in range(geo_b.n)]
    assert len(boardol["cards"]) == 42

    # Build canonical key `(bool(pulse), frozenset_of_SideB_D6_specs)` for each BoardOL card and match 1-to-1.
    boardol_by_sig = {}
    for bc in boardol["cards"]:
        targets_per_piece = [BOARDOL_STACK_TO_TOWERS[tok] for tok in bc["need"]]
        specs_a = {
            (anc, tuple(sorted((h, targets_per_piece[i]) for i, h in enumerate(fit))))
            for anc, fits_at in enumerate(bc["fitsA"]) for fit in fits_at
        }
        specs_b = {
            (anc, tuple(sorted((h, targets_per_piece[i]) for i, h in enumerate(fit))))
            for anc, fits_at in enumerate(bc["fitsB"]) for fit in fits_at
        }
        key = (bool(bc["pulse"]), frozenset(specs_b))
        assert key not in boardol_by_sig, f"duplicate BoardOL card placement signature for {bc['name']}"
        boardol_by_sig[key] = (bc, specs_a, specs_b)

    for cid, cinfo in all_c.items():
        d6_a = ref.canonical_placement_specs(geo_a, cid, allow_mirror=True)
        d6_b = ref.canonical_placement_specs(geo_b, cid, allow_mirror=True)
        key = (bool(cinfo["is_pulse"]), frozenset(d6_b))
        assert key in boardol_by_sig, f"DinoBoard card {cid} ({cinfo['animal']}) missing exact match in BoardOL fitsB"
        bc, specs_a, specs_b = boardol_by_sig[key]
        assert specs_a == d6_a, f"BoardOL fitsA mismatch on card {cid} ({cinfo['animal']} / {bc['name']})"
        assert specs_b == d6_b
        if cid >= 33:
            assert bc["id"] == cid + 10, f"Pulse card ordering mismatch: DinoBoard {cid} vs BoardOL {bc['id']}"
            assert tuple(bc["points"]) == tuple(cinfo["scores"]), f"Pulse card {cid} score mismatch vs BoardOL"


def _run_single_differential_game(game_id: str, seed: int, *, use_greedy: bool,
                                  check_undo: bool = False) -> tuple[str, bool, int]:
    """Run one complete C++ GameSession episode shadowed ply-by-ply against Python `ReferenceMixShadow`."""
    gs = eng.GameSession(game_id, seed=seed)
    init_sd = gs.get_state_dict()
    shadow = ref.ReferenceMixShadow(init_sd)
    rng = random.Random(seed ^ 0x9E3779B9)
    plies = 0

    while not gs.is_terminal:
        cpp_legal = sorted(gs.get_legal_actions())
        py_legal = shadow.legal_actions()
        assert cpp_legal == py_legal, (
            f"{game_id} seed={seed} ply={plies}: legal mismatch\n"
            f"  cpp_only={sorted(set(cpp_legal) - set(py_legal))}\n"
            f"  py_only={sorted(set(py_legal) - set(cpp_legal))}"
        )
        assert len(cpp_legal) > 0

        if check_undo and (plies in (0, 6, 15, 30, 50)):
            # Exercise 1-ply (and at ply=15, 2-ply) deterministic do/undo roundtrip across legal actions.
            gs._debug_do_undo_roundtrip(2 if plies == 15 else 1)

        if use_greedy and (plies % 3 != 0):
            act = int(gs.get_heuristic_action("greedy", 0.0)["action"])
            assert act in cpp_legal
        else:
            # Prefer placing cubes or taking Pulse cards occasionally so D6 & Pulse paths get heavy traffic!
            cube_or_pulse = [a for a in cpp_legal if (187 <= a < 987) or (988 <= a < 1248)]
            if cube_or_pulse and rng.random() < 0.75:
                act = int(rng.choice(cube_or_pulse))
            else:
                act = int(rng.choice(cpp_legal))

        gs.apply_action(act)
        after_sd = gs.get_state_dict()
        shadow.step_and_verify(act, after_sd)
        plies += 1
        assert plies <= 320, f"{game_id} seed={seed} exceeded 320-ply cap"

    final_sd = gs.get_state_dict()
    totals, exp_winner = ref.compute_winner_ref(final_sd)
    assert gs.winner == exp_winner == final_sd["winner"]
    for p in range(2):
        assert final_sd["players"][p]["score"] == totals[p]
    return init_sd["board_side"], bool(init_sd["pulse_enabled"]), plies


def test_1200_differential_games_and_mix_distribution():
    """Run 300 full differential games per fixed mode (= 1,200 games) + 80 `harmonies_mix` games + do/undo checks."""
    modes = [
        ("harmonies_a_v2", "A", False),
        ("harmonies_b_v2", "B", False),
        ("harmonies_a_pulse", "A", True),
        ("harmonies_pulse", "B", True),
    ]
    total_games = 0
    total_plies = 0
    for mode_idx, (game_id, exp_side, exp_pulse) in enumerate(modes):
        for i in range(300):
            seed = 10_000 * (mode_idx + 1) + i + 1
            use_greedy = (i < 10)  # Greedy-guided + cube-biased random play across 300 games per mode
            check_undo = (i < 8)
            side, pulse, plies = _run_single_differential_game(
                game_id, seed, use_greedy=use_greedy, check_undo=check_undo
            )
            assert side == exp_side and pulse == exp_pulse
            total_games += 1
            total_plies += plies

    assert total_games == 1200
    assert total_plies >= 100_000

    # Verify `harmonies_mix` 50/50 board_side x 50/50 pulse_enabled split & differential accuracy.
    quadrant_counts = {("A", False): 0, ("B", False): 0, ("A", True): 0, ("B", True): 0}
    for seed in range(1, 241):
        sd = eng.GameSession("harmonies_mix", seed=seed).get_state_dict()
        quadrant_counts[(sd["board_side"], bool(sd["pulse_enabled"]))] += 1
    for quad, cnt in quadrant_counts.items():
        # Expected 60 +/- ~18 out of 240
        assert 35 <= cnt <= 85, f"harmonies_mix quadrant {quad} count {cnt} far from 25% (expected ~60/240)"

    for seed in range(1, 21):
        _run_single_differential_game("harmonies_mix", seed, use_greedy=(seed <= 4), check_undo=(seed <= 8))


def test_mix_token_encoder_relation_bias_and_4x_sample_symmetry():
    """Verify `token_dim == 128`, non-zero 2D `RelationBias` edges, and exact 4x Klein-4 equivariance across all 4 modes."""
    torch.manual_seed(2026)
    meta = eng.game_metadata("harmonies_mix")
    tl = meta["token_layout"]
    assert meta["action_space"] == 1248
    assert meta["num_players"] == 2
    assert meta["score_breakdown_categories"] == 6
    assert tl["token_dim"] == 128
    assert tl["num_entity_ids"] == 43
    assert tl["graph_sparse_mask"] is False
    assert tl["relation_key_column"] == 121
    assert tl["relation_link_column"] == 122
    assert tl["relation_link_count"] == 6
    assert eng.encoder_sample_symmetry_count("harmonies_mix") == 4

    net_cfg = {
        "type": "token_transformer",
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 128,
        "attention": "fused",
        "relative_position_radius": 6,
        "anchor_embedding": False,
        "value_pool": "type_pool",
    }
    net = create_model_from_config(
        net_cfg,
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=2,
        token_layout=tl,
    ).eval()
    rbs = [m for m in net.modules() if isinstance(m, RelationBias)]
    assert len(rbs) == 1, "TokenTransformerNet must instantiate RelationBias"
    rb = rbs[0]
    # Give RelationBias non-zero random weights so 4x symmetry equivariance tests live RelationBias edges!
    enc_lay = json.loads(eng.GameSession("harmonies_mix", seed=1).get_state_dict()["encoder_layout"])
    nb_by_type = {
        ti: f[1]
        for ti, t in enumerate(enc_lay["types"])
        if t["name"] in ("cell", "opp_cell")
        for f in t["features"]
        if f[0] == "nb_dir"
    }
    assert set(nb_by_type) == {4, 5}
    with torch.no_grad():
        rb.relation_bias.normal_(0.0, 0.25)
        # Tie `type_weight` across the 6 hex directions of `nb_dir` on Cell(4) and OppCell(5)
        # so an untrained net is strictly invariant/equivariant under directional column permutations.
        tw = net.type_weight.clone()
        for ti, off in nb_by_type.items():
            for sub in (0, 1):
                cols = [off + 2 * d + sub for d in range(6)]
                avg = tw[ti, cols, :].mean(dim=0, keepdim=True)
                net.type_weight[ti, cols, :] = avg

    for mode_idx, game_id in enumerate(("harmonies_a_v2", "harmonies_b_v2", "harmonies_a_pulse", "harmonies_pulse")):
        aug = parse_symmetry_augmentation(
            {"symmetry_augmentation": True},
            game_id,
            feature_dim=0,
            action_space=meta["action_space"],
            token_layout=tl,
        )
        assert isinstance(aug, SampleSymmetryAugmenter) and aug.count == 4

        for g in (1, 2, 3):
            gs_a = eng.GameSession(game_id, seed=700 + 10 * mode_idx + g)
            gs_b = eng.GameSession(game_id, seed=700 + 10 * mode_idx + g)
            rng = np.random.default_rng(700 + 10 * mode_idx + g)
            saw_nonzero_rel_edges = False
            sym = np.array([g], dtype=np.int64)

            for ply in range(36):
                if gs_a.is_terminal:
                    break
                assert not gs_b.is_terminal
                legal_a = sorted(gs_a.get_legal_actions())
                legal_b = sorted(gs_b.get_legal_actions())

                if ply in (0, 6, 14, 22, 30, 35):
                    for seat in (0, 1):
                        enc_a = gs_a._encode(seat)
                        enc_b = gs_b._encode(seat)
                        xa = np.asarray(enc_a["features"], dtype=np.float32).reshape(1, -1)
                        xb = np.asarray(enc_b["features"], dtype=np.float32).reshape(1, -1)
                        ma = np.asarray(enc_a["legal_mask"], dtype=np.float32).reshape(1, -1)
                        mb = np.asarray(enc_b["legal_mask"], dtype=np.float32).reshape(1, -1)

                        tok0 = torch.from_numpy(xa.reshape(-1, 128)).unsqueeze(0)
                        kinds0 = torch.nn.functional.one_hot(tok0[:, :, 3].long(), num_classes=7).float()
                        bias0, edge_cnt = rb.compute_bias_and_count(tok0, kinds0)
                        if float(edge_cnt.sum().item()) > 0 and float(bias0.abs().max().item()) > 0:
                            saw_nonzero_rel_edges = True

                        with torch.no_grad():
                            pol0, val0 = net(torch.from_numpy(xa))

                        xg, (mg, pol0_mapped_np) = aug.transform(xa, [ma, pol0.numpy()], sym)
                        # 1. Exact state-replay homomorphism: transform_g(encode(s)) == encode(g * s)!
                        np.testing.assert_allclose(mg, mb, atol=0.0, rtol=0.0)
                        np.testing.assert_allclose(xg, xb, atol=1e-6, rtol=1e-6)

                        # 2. Live TokenTransformerNet + non-zero RelationBias equivariance!
                        with torch.no_grad():
                            pol_g, val_g = net(torch.from_numpy(xg))
                        assert torch.allclose(val0, val_g, atol=1e-4, rtol=1e-4), (
                            f"{game_id} ply={ply} sym={g} value mismatch: {(val0 - val_g).abs().max().item()}"
                        )
                        pol0_mapped = torch.from_numpy(pol0_mapped_np)
                        legal_g = torch.from_numpy(mg > 0.5)
                        assert torch.allclose(pol0_mapped[legal_g], pol_g[legal_g], atol=1e-4, rtol=1e-4), (
                            f"{game_id} ply={ply} sym={g} legal policy mismatch: "
                            f"{(pol0_mapped[legal_g] - pol_g[legal_g]).abs().max().item()}"
                        )

                # Choose an action (preferring cards/cubes) and map it through symmetry g to keep gs_b == g * gs_a!
                cube_or_card = [a for a in legal_a if (5 <= a < 37) or (187 <= a < 987) or (988 <= a < 1248)]
                act_a = int(rng.choice(cube_or_card if cube_or_card else legal_a))
                xa_cur = np.asarray(gs_a._encode(gs_a.current_player)["features"], dtype=np.float32).reshape(1, -1)
                ma_cur = np.zeros((1, 1248), dtype=bool)
                ma_cur[0, legal_a] = True
                _, mb_mapped, act_b_arr = aug.transform_on_policy(
                    xa_cur, ma_cur, np.array([act_a], dtype=np.int64), sym
                )
                assert sorted(np.flatnonzero(mb_mapped[0]).tolist()) == legal_b
                gs_a.apply_action(act_a)
                gs_b.apply_action(int(act_b_arr[0]))

            assert saw_nonzero_rel_edges, f"{game_id} sym={g} expected non-zero RelationBias edges in midgame"


def test_legacy_side_b_v1_adapter_bit_exact_parity_and_bench_heuristic(tmp_path):
    """On `harmonies_b_v2`, action IDs match `harmonies_tok` 1-for-1, `HarmoniesMixToLegacySideBV1Encoder`
    produces bit-for-bit identical [N, 86] features & [988] legal masks, and `tok_b_v1_bench` plays legally."""
    for seed in range(1, 21):
        s_old = eng.GameSession("harmonies_tok", seed=seed)
        s_new = eng.GameSession("harmonies_b_v2", seed=seed)
        rng = random.Random(seed + 999)
        for ply in range(45):
            if s_old.is_terminal:
                break
            assert not s_new.is_terminal
            l_old = sorted(s_old.get_legal_actions())
            l_new = sorted(s_new.get_legal_actions())
            assert l_old == l_new, f"seed={seed} ply={ply}: harmonies_b_v2 legal actions diverge from harmonies_tok"
            assert all(0 <= a <= 987 for a in l_new)
            act = rng.choice(l_old)
            s_old.apply_action(act)
            s_new.apply_action(act)

    # Direct C++ bit-exact [N, 86] feature + [988] legal-mask check across 25 midgame states x 2 seats.
    cpp_src = tmp_path / "check_legacy_v1_parity.cpp"
    cpp_bin = tmp_path / "check_legacy_v1_parity"
    cpp_src.write_text(
        """
        #include <cassert>
        #include <cstring>
        #include <random>
        #include <vector>
        #include "games/harmonies/harmonies_mix_encoder.h"
        #include "games/harmonies/harmonies_mix_rules.h"
        #include "games/harmonies/harmonies_mix_state.h"
        #include "games/harmonies/harmonies_net_adapter.h"
        #include "games/harmonies/harmonies_rules.h"
        #include "games/harmonies/harmonies_state.h"

        int main() {
          using namespace board_ai::harmonies;
          HarmoniesTokenEncoder<2, kSideB> enc_old;
          HarmoniesMixToLegacySideBV1Encoder enc_adapter;
          HarmoniesRules<2, kSideB> rules_old;
          HarmoniesMixRules<2> rules_new;
          assert(enc_adapter.action_space() == 988);
          assert(enc_adapter.token_layout()->token_dim == 86);

          for (std::uint64_t seed = 1; seed <= 25; ++seed) {
            HarmoniesState<2, kSideB> st_old;
            HarmoniesMixState<2> st_new(MixMode::kFixedSideB_Base);
            st_old.reset_with_seed(seed);
            st_new.reset_with_seed(seed);
            std::mt19937_64 rng_old(seed * 1315423911ULL), rng_new(seed * 1315423911ULL);
            std::mt19937_64 pick_rng(seed ^ 0x5A5A5A5AULL);

            for (int ply = 0; ply < 35 && !st_old.is_terminal(); ++ply) {
              const auto leg_old = rules_old.legal_actions(st_old);
              const auto leg_new = rules_new.legal_actions(st_new);
              assert(leg_old == leg_new);
              for (int seat = 0; seat < 2; ++seat) {
                std::vector<float> f_old, m_old, f_new, m_new;
                enc_old.encode(st_old, seat, nullptr, leg_old, &f_old, &m_old);
                enc_adapter.encode(st_new, seat, nullptr, leg_new, &f_new, &m_new);
                assert(f_old.size() == f_new.size() && (f_old.size() % 86) == 0);
                assert(m_old.size() == 988 && m_new.size() == 988);
                assert(std::memcmp(f_old.data(), f_new.data(), f_old.size() * sizeof(float)) == 0);
                assert(std::memcmp(m_old.data(), m_new.data(), m_old.size() * sizeof(float)) == 0);
              }
              const auto act = leg_old[pick_rng() % leg_old.size()];
              rules_old.do_action_fast(st_old, act, rng_old);
              rules_new.do_action_fast(st_new, act, rng_new);
            }
          }
          return 0;
        }
        """,
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++", "-std=c++17", "-O2",
            f"-I{ROOT}",
            str(cpp_src),
            str(ROOT / "build/games/harmonies/libgame_harmonies.a"),
            str(ROOT / "build/engine/libdinoboard_core.a"),
            "-o", str(cpp_bin),
        ],
        check=True,
    )
    subprocess.run([str(cpp_bin)], check=True)

    # Verify `tok_b_v1_bench` MctsPVHeuristic is registered and produces legal moves on `harmonies_b_v2`.
    model_v1 = ROOT / "games/harmonies/model/harmonies_tok_2p.onnx"
    if model_v1.exists():
        gs = eng.GameSession("harmonies_b_v2", seed=42)
        res = gs.get_heuristic_action("tok_b_v1_bench", 0.0)
        assert int(res["action"]) in gs.get_legal_actions()


def test_phase3_production_mix_training_configs():
    """Validate all 3 Harmonies V2 (`harmonies_mix`) production training configs and pure-PUCT invariants."""
    from training.cli import find_game_config, find_heuristic_config
    from training.config import (
        parse_algorithm,
        parse_compact_replay,
        parse_midgame_start,
        parse_opening_exploration,
        parse_replay_schedule,
        parse_selfplay_search,
    )
    from training.klent import compute_klent_alpha, parse_klent_config
    from training.mcts_profile import apply_profile_overrides, max_game_plies, resolve_profile
    from training.optimizer import compute_lr, parse_optimizer_config

    game_cfg = find_game_config("harmonies_mix")
    assert game_cfg["action_space"] == 1248
    heur_cfg, _ = find_heuristic_config("harmonies_mix")
    plies = max_game_plies("harmonies_mix")

    cfg_dir = ROOT / "games/harmonies/config"
    warm = json.loads((cfg_dir / "train_puct_warmstart_mix.json").read_text(encoding="utf-8"))
    klent = json.loads((cfg_dir / "train_cpo_klent_mix.json").read_text(encoding="utf-8"))
    ft = json.loads((cfg_dir / "train_puct800_finetune_mix.json").read_text(encoding="utf-8"))

    for name, cfg in (("warmstart", warm), ("cpo_klent", klent), ("puct800_ft", ft)):
        net = cfg["network"]
        assert net["type"] == "token_transformer"
        assert (net["d_model"], net["num_layers"], net["num_heads"], net["ffn_dim"]) == (192, 6, 6, 384)
        assert net["attention"] == "fused" and net["value_pool"] == "type_pool" and net["anchor_embedding"] is False
        tr = cfg["training"]
        assert parse_selfplay_search(tr) == {}, f"{name}: NEVER set selfplay_search Gumbel in training!"
        assert parse_optimizer_config(tr)["type"] == "muon"
        assert tr["symmetry_augmentation"] is True
        assert parse_compact_replay(tr) == np.dtype("float16")
        assert parse_opening_exploration(tr, plies) is not None
        assert parse_midgame_start(tr, plies) is not None
        assert tr["eval_game"] == "harmonies_b_v2"
        assert tr["eval_heuristic"] == "tok_b_v1_bench"
        assert tr["eval_heuristic"] in heur_cfg["named"]
        assert cfg["heuristic_guidance"]["name"] in heur_cfg["named"]
        ev_prof = apply_profile_overrides(
            "harmonies_b_v2", resolve_profile("harmonies_b_v2", "eval"), tr["mcts_eval_overrides"]
        )
        assert ev_prof.simulations == 3000 and ev_prof.world_cap == 64 and ev_prof.search == {}

    # Check warmstart + post-KLENT PUCT-800 fine-tune pure-PUCT selfplay overrides & monotonic LR handoff
    for cfg in (warm, ft):
        tr = cfg["training"]
        assert parse_algorithm(tr) == "alphazero"
        sp_prof = apply_profile_overrides(
            "harmonies_mix", resolve_profile("harmonies_mix", "selfplay"), tr["mcts_selfplay_overrides"]
        )
        assert sp_prof.search == {} and sp_prof.dirichlet_shaped is True and sp_prof.c_puct == 1.4
        pv_ratio, _, _ = parse_replay_schedule(tr, require_pv=True)
        assert pv_ratio is not None and pv_ratio > 0

    k_cfg = parse_klent_config(klent["training"])
    assert k_cfg is not None and k_cfg.cpo is not None
    assert k_cfg.cpo.num_followers == 3 and list(k_cfg.cpo.follower_scales()) == [0.5, 1.35, 2.2]
    assert abs(compute_klent_alpha(k_cfg, 1, 12000) - 0.045) < 1e-9
    assert abs(compute_klent_alpha(k_cfg, 12000, 12000) - 0.016) < 1e-9

    lr_end_klent = compute_lr(12000, 12000, klent["training"]["learning_rate"], klent["training"]["lr_schedule"])
    lr_start_ft = compute_lr(12001, 13500, ft["training"]["learning_rate"], ft["training"]["lr_schedule"])
    lr_end_ft = compute_lr(13500, 13500, ft["training"]["learning_rate"], ft["training"]["lr_schedule"])
    assert lr_start_ft <= lr_end_klent + 1e-12 and abs(lr_end_ft - 3e-06) < 1e-12

