"""Tests for Coupled Policy Optimization (CPO) integration in KLENT and PPO."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from training.cpo import (
    CpoFollowerHeads,
    KlentCpoFollowerSelfplayWrapper,
    PpoCpoFollowerSelfplayWrapper,
    compute_discrete_jsd,
    compute_ess_and_is_dev,
    parse_cpo_config,
    split_cpo_episodes,
)
from training.klent import KlentQHead, KlentTrainer, parse_klent_config
from training.model import PVNet, create_model_from_config, export_onnx
from training.ppo import PpoTrainer, parse_ppo_config


def _base_cpo_dict(**overrides) -> dict:
    d = {
        "num_followers": 3,
        "kl_to_leader": 0.5,
        "leader_episode_ratio": 0.3,
        "matchup_mode": "vs_leader",
        "follower_self_ratio": 0.0,
        "off_policy_weight": 1.0,
        "is_clip": 2.0,
        "follower_loss_weight": 1.0,
        "follower_on_leader_weight": 0.25,
        "follower_alpha_min_scale": 0.5,
        "follower_alpha_max_scale": 2.0,
        "diversity_coef": 0.02,
        "init_noise_std": 0.02,
    }
    d.update(overrides)
    return d


def _make_fake_episodes(
    *,
    num_followers: int,
    feature_dim: int,
    action_space: int,
    variable_tokens: bool = False,
    token_dim: int = 8,
    seed: int = 0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    eps = []

    def _make_sample(player: int):
        if variable_tokens:
            n_tok = int(rng.integers(3, 7))
            feat = rng.normal(size=(n_tok * token_dim,)).astype(np.float32)
        else:
            feat = rng.normal(size=(feature_dim,)).astype(np.float32)
        mask = np.zeros(action_space, dtype=np.bool_)
        legal = rng.choice(action_space, size=max(2, action_space // 2), replace=False)
        mask[legal] = True
        act = int(rng.choice(legal))
        return {
            "features": feat,
            "legal_mask": mask,
            "action_id": act,
            "player": player,
            "policy_sampled": True,
            "opening_exploration": False,
            "midgame_start": False,
            "behavior_logp": -1.0,
            "behavior_value": 0.0,
        }

    # Leader mirror episodes
    for _ in range(2):
        samples = [_make_sample(p % 2) for p in range(6)]
        z0 = float(rng.choice([-1.0, 1.0]))
        eps.append({
            "samples": samples,
            "terminal_z_values": [z0, -z0],
            "latest_seat": None,
            "cpo_agent_id": -1,
            "cpo_opp_is_leader": False,
        })

    # Follower vs_leader episodes
    for fi in range(num_followers):
        for seat in (0, 1):
            samples = [_make_sample(p % 2) for p in range(6)]
            z0 = float(rng.choice([-1.0, 1.0]))
            eps.append({
                "samples": samples,
                "terminal_z_values": [z0, -z0],
                "latest_seat": seat,
                "cpo_agent_id": fi,
                "cpo_opp_is_leader": True,
            })
    return eps


def test_parse_cpo_config_validation():
    assert parse_cpo_config(None, parent_path="training.klent") is None
    cfg = parse_cpo_config(_base_cpo_dict(), parent_path="training.klent")
    assert cfg is not None
    assert cfg.num_followers == 3
    assert cfg.follower_scales() == pytest.approx([0.5, 1.25, 2.0])

    # Missing key rejected
    bad = _base_cpo_dict()
    del bad["kl_to_leader"]
    with pytest.raises(ValueError, match="exactly"):
        parse_cpo_config(bad, parent_path="training.klent")

    # matchup_mode / follower_self_ratio consistency
    with pytest.raises(ValueError, match="follower_self_ratio"):
        parse_cpo_config(_base_cpo_dict(matchup_mode="vs_leader", follower_self_ratio=0.5), parent_path="training.klent")
    with pytest.raises(ValueError, match="follower_self_ratio"):
        parse_cpo_config(_base_cpo_dict(matchup_mode="mirror", follower_self_ratio=0.0), parent_path="training.klent")
    with pytest.raises(ValueError, match="follower_self_ratio"):
        parse_cpo_config(_base_cpo_dict(matchup_mode="mixed", follower_self_ratio=1.0), parent_path="training.klent")

    # split_cpo_episodes exact sum and minimums
    n_lead, f_counts = split_cpo_episodes(64, cfg)
    assert n_lead + sum(f_counts) == 64
    assert n_lead >= 1 and all(c >= 1 for c in f_counts)


def test_ess_and_jsd_math():
    ess_ones, dev_ones = compute_ess_and_is_dev(torch.ones(100))
    assert ess_ones == pytest.approx(1.0)
    assert dev_ones == pytest.approx(0.0)

    # Highly skewed IS weights collapse ESS
    skewed = torch.tensor([100.0] + [0.01] * 99)
    ess_skew, dev_skew = compute_ess_and_is_dev(skewed)
    assert 0.0 < ess_skew < 0.05
    assert dev_skew > 1.0

    # Identical follower logits -> JSD == 0; distinct logits -> JSD > 0
    mask = torch.ones(4, 6, dtype=torch.bool)
    same = torch.zeros(4, 3, 6)
    assert compute_discrete_jsd(same, mask).max().item() == pytest.approx(0.0, abs=1e-6)
    diff = torch.zeros(4, 3, 6)
    diff[:, 0, 0] = 5.0
    diff[:, 1, 1] = 5.0
    diff[:, 2, 2] = 5.0
    assert compute_discrete_jsd(diff, mask).mean().item() > 0.5


def test_klent_cpo_update_mlp_and_onnx_export(tmp_path: Path):
    torch.manual_seed(42)
    feature_dim, action_space, num_players = 16, 8, 2
    net = PVNet(feature_dim, action_space, [32, 32], num_players=num_players)
    q_head = KlentQHead(net, action_space, zero_init=True)

    train_cfg = {
        "algorithm": "klent",
        "klent": {
            "alpha": 0.05,
            "beta": 1.0,
            "epochs": 2,
            "minibatch_size": 16,
            "q_loss_weight": 1.0,
            "value_loss_weight": 0.5,
            "zero_init_q": True,
            "cpo": _base_cpo_dict(num_followers=3),
        },
    }
    klent_cfg = parse_klent_config(train_cfg)
    assert klent_cfg is not None and klent_cfg.cpo is not None
    cpo_heads = CpoFollowerHeads(
        net,
        num_followers=klent_cfg.cpo.num_followers,
        action_space=action_space,
        num_players=num_players,
        with_q_heads=True,
        zero_init_q=True,
        init_noise_std=klent_cfg.cpo.init_noise_std,
    )
    opt = torch.optim.Adam(
        list(net.parameters()) + list(q_head.parameters()) + list(cpo_heads.parameters()),
        lr=1e-3,
    )
    trainer = KlentTrainer(
        klent_cfg,
        num_players=num_players,
        action_space=action_space,
        device=torch.device("cpu"),
        features_to_tensor=lambda rows: torch.from_numpy(np.asarray(rows, dtype=np.float32)),
        score_head=None,
        score_loss_weight=0.0,
        score_targets=None,
    )
    episodes = _make_fake_episodes(
        num_followers=3, feature_dim=feature_dim, action_space=action_space, seed=7
    )
    metrics = trainer.update(net, q_head, opt, episodes, step=1, grad_clip_norm=1.0, cpo_heads=cpo_heads)
    assert 0.0 < metrics["cpo_ess"] <= 1.0
    assert metrics["cpo_is_dev"] >= 0.0
    assert metrics["cpo_kl_fl"] >= 0.0
    assert metrics["cpo_jsd"] >= 0.0
    assert 0.0 <= metrics["cpo_f_winrate"] <= 1.0
    assert np.isfinite(metrics["policy_loss"]) and np.isfinite(metrics["cpo_f_loss"])

    # ONNX export parity for Follower 0 wrapper
    wrapper = KlentCpoFollowerSelfplayWrapper(
        net, cpo_heads, 0,
        alpha_i=klent_cfg.alpha * klent_cfg.cpo.follower_scales()[0],
        beta=klent_cfg.beta,
        kl_to_leader=klent_cfg.cpo.kl_to_leader,
    )
    wrapper.eval()
    onnx_path = tmp_path / "klent_cpo_f0.onnx"
    export_onnx(wrapper, onnx_path, feature_dim)
    assert onnx_path.exists() and onnx_path.stat().st_size > 0


def test_ppo_cpo_update_mlp_and_onnx_export(tmp_path: Path):
    torch.manual_seed(43)
    feature_dim, action_space, num_players = 16, 8, 2
    net = PVNet(feature_dim, action_space, [32, 32], num_players=num_players)

    train_cfg = {
        "algorithm": "ppo",
        "ppo": {
            "clip": 0.2,
            "epochs": 2,
            "minibatch_size": 16,
            "value_loss_weight": 0.5,
            "entropy_coef": 0.01,
            "magnet": {"policy": "uniform", "coef_initial": 0.02, "coef_final": 0.002},
            "policy_temperature": 1.0,
            "target_kl": 0.05,
            "cpo": _base_cpo_dict(num_followers=3, kl_to_leader=0.2),
        },
    }
    ppo_cfg = parse_ppo_config(train_cfg)
    assert ppo_cfg is not None and ppo_cfg.cpo is not None
    cpo_heads = CpoFollowerHeads(
        net,
        num_followers=ppo_cfg.cpo.num_followers,
        action_space=action_space,
        num_players=num_players,
        with_q_heads=False,
        init_noise_std=ppo_cfg.cpo.init_noise_std,
    )
    opt = torch.optim.Adam(list(net.parameters()) + list(cpo_heads.parameters()), lr=1e-3)
    trainer = PpoTrainer(
        ppo_cfg,
        num_players=num_players,
        action_space=action_space,
        device=torch.device("cpu"),
        features_to_tensor=lambda rows: torch.from_numpy(np.asarray(rows, dtype=np.float32)),
        score_head=None,
        score_loss_weight=0.0,
        score_targets=None,
    )
    episodes = _make_fake_episodes(
        num_followers=3, feature_dim=feature_dim, action_space=action_space, seed=9
    )
    metrics = trainer.update(
        net, opt, episodes, step=1, total_steps=100, grad_clip_norm=1.0, cpo_heads=cpo_heads
    )
    assert 0.0 < metrics["cpo_ess"] <= 1.0
    assert metrics["cpo_is_dev"] >= 0.0
    assert metrics["cpo_kl_fl"] >= 0.0
    assert metrics["cpo_jsd"] >= 0.0
    assert np.isfinite(metrics["policy_loss"]) and np.isfinite(metrics["cpo_f_loss"])

    wrapper = PpoCpoFollowerSelfplayWrapper(net, cpo_heads, 0)
    wrapper.eval()
    onnx_path = tmp_path / "ppo_cpo_f0.onnx"
    export_onnx(wrapper, onnx_path, feature_dim)
    assert onnx_path.exists() and onnx_path.stat().st_size > 0


def test_cpo_token_transformer_and_burgundy_configs(tmp_path: Path):
    import dinoboard_engine

    torch.manual_seed(44)
    root = Path(__file__).resolve().parents[2]
    klent_json = json.loads((root / "games/burgundy/config/train_klent_cpo.json").read_text(encoding="utf-8"))
    ppo_json = json.loads((root / "games/burgundy/config/train_ppo_cpo.json").read_text(encoding="utf-8"))
    k_cfg = parse_klent_config(klent_json["training"])
    p_cfg = parse_ppo_config(ppo_json["training"])
    assert k_cfg is not None and k_cfg.cpo is not None and k_cfg.cpo.num_followers == 4
    assert p_cfg is not None and p_cfg.cpo is not None and p_cfg.cpo.num_followers == 4

    # Build real Castles of Burgundy TokenTransformerPVNet (small depth for fast CPU test)
    meta = dinoboard_engine.game_metadata("burgundy")
    net_cfg = dict(klent_json["network"], d_model=32, num_layers=1, num_heads=4, ffn_dim=64)
    net = create_model_from_config(
        net_cfg,
        input_dim=meta["feature_dim"],
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta.get("token_layout"),
    )
    action_space = int(meta["action_space"])
    num_players = int(meta["num_players"])
    token_dim = int(meta["token_layout"]["token_dim"])
    q_head = KlentQHead(net, action_space, zero_init=True)
    cpo_klent = CpoFollowerHeads(
        net, num_followers=2, action_space=action_space, num_players=num_players,
        with_q_heads=True, init_noise_std=0.02,
    )

    # Variable-token Burgundy input: 20 tokens * token_dim
    x = torch.zeros(2, 20 * token_dim)
    # Set valid token kinds (col 0) within range
    for b in range(2):
        for t in range(10):
            x[b, t * token_dim] = 1.0
    l_logits, l_val, g, l_q, f_logits, f_q, cache = cpo_klent.forward_all_klent(net, q_head, x)
    assert l_logits.shape == (2, action_space)
    assert l_val.shape == (2, num_players)
    assert f_logits.shape == (2, 2, action_space)
    assert f_q.shape == (2, 2, action_space)
    f_det = cpo_klent.forward_follower_logits_detached_trunk(net, cache)
    assert f_det.shape == (2, 2, action_space)

    # Verify ONNX export on real Burgundy variable-token TokenTransformerPVNet!
    wrapper_k = KlentCpoFollowerSelfplayWrapper(net, cpo_klent, 0, alpha_i=0.05, beta=1.0, kl_to_leader=0.5)
    wrapper_k.eval()
    export_onnx(wrapper_k, tmp_path / "burgundy_klent_cpo_f0.onnx", meta["feature_dim"])
    assert (tmp_path / "burgundy_klent_cpo_f0.onnx").exists()

    cpo_ppo = CpoFollowerHeads(
        net, num_followers=2, action_space=action_space, num_players=num_players,
        with_q_heads=False, init_noise_std=0.02,
    )
    l_logits2, l_val2, _, f_logits2, f_vals2, _ = cpo_ppo.forward_all_ppo(net, x)
    assert l_logits2.shape == (2, action_space)
    assert f_logits2.shape == (2, 2, action_space)
    assert f_vals2.shape == (2, 2, num_players)
    wrapper_p = PpoCpoFollowerSelfplayWrapper(net, cpo_ppo, 0)
    wrapper_p.eval()
    export_onnx(wrapper_p, tmp_path / "burgundy_ppo_cpo_f0.onnx", meta["feature_dim"])
    assert (tmp_path / "burgundy_ppo_cpo_f0.onnx").exists()


def test_klent_cpo_leader_policy_loss_ignores_single_action_is_ratio():
    """Leader policy distillation CE sums over all legal actions at s_t and must
    use state-level constant weight `off_policy_weight` rather than single-action rho_t."""
    torch.manual_seed(7)
    feature_dim, action_space, num_players = 12, 6, 2
    net = PVNet(feature_dim, action_space, [24], num_players=num_players)
    q_head = KlentQHead(net, action_space, zero_init=False)
    cpo_heads = CpoFollowerHeads(
        net, num_followers=1, action_space=action_space, num_players=num_players,
        with_q_heads=True, zero_init_q=False, init_noise_std=0.5,
    )
    cfg = parse_klent_config({
        "algorithm": "klent",
        "klent": {
            "alpha": 0.1,
            "beta": 1.0,
            "epochs": 1,
            "minibatch_size": 16,
            "q_loss_weight": 1.0,
            "value_loss_weight": 0.5,
            "zero_init_q": False,
            "cpo": _base_cpo_dict(num_followers=1, off_policy_weight=0.5, is_clip=4.0, diversity_coef=0.0),
        },
    })
    assert cfg is not None

    # Build two identical episode sets that differ ONLY in the Follower's sampled action_id
    # (which changes rho_t = pi'_L(a_t|s_t) / pi'_F(a_t|s_t), while keeping states & masks identical).
    eps_a = _make_fake_episodes(num_followers=1, feature_dim=feature_dim, action_space=action_space, seed=123)
    eps_b = []
    for ep in eps_a:
        ep2 = dict(ep)
        samples2 = []
        for s in ep["samples"]:
            s2 = dict(s)
            if ep["cpo_agent_id"] >= 0:
                legal = np.flatnonzero(s["legal_mask"])
                # Pick a different legal action for follower rows to perturb rho_t
                s2["action_id"] = int(legal[(np.where(legal == s["action_id"])[0][0] + 1) % len(legal)])
            samples2.append(s2)
        ep2["samples"] = samples2
        eps_b.append(ep2)

    state_net = {k: v.clone() for k, v in net.state_dict().items()}
    state_q = {k: v.clone() for k, v in q_head.state_dict().items()}
    state_cpo = {k: v.clone() for k, v in cpo_heads.state_dict().items()}

    def _run_one(episodes):
        net.load_state_dict(state_net)
        q_head.load_state_dict(state_q)
        cpo_heads.load_state_dict(state_cpo)
        torch.manual_seed(0)
        # lr=0 so minibatch ordering does not change params across batches (single minibatch anyway)
        opt = torch.optim.Adam(
            list(net.parameters()) + list(q_head.parameters()) + list(cpo_heads.parameters()),
            lr=0.0,
        )
        trainer = KlentTrainer(
            cfg, num_players=num_players, action_space=action_space,
            device=torch.device("cpu"),
            features_to_tensor=lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32),
            score_head=None, score_loss_weight=0.0, score_targets=None,
        )
        return trainer.update(net, q_head, opt, episodes, step=1, grad_clip_norm=0.0, cpo_heads=cpo_heads)

    m_a = _run_one(eps_a)
    m_b = _run_one(eps_b)
    # Single-action IS ratio genuinely changed between eps_a and eps_b...
    assert m_a["cpo_is_dev"] != pytest.approx(m_b["cpo_is_dev"], abs=1e-4)
    # ...yet Leader's full-action policy distillation loss is strictly identical!
    assert m_a["policy_loss"] == pytest.approx(m_b["policy_loss"], rel=1e-6, abs=1e-6)


def test_symmetry_augmenter_transform_on_policy_flat_and_variable():
    from training.symmetry import SymmetryAugmenter

    # Flat features: swap feature pairs and reverse action ids
    syms_flat = [
        {"feature_map": [0, 1, 2, 3], "action_map": [0, 1, 2, 3, 4, 5]},
        {"feature_map": [3, 2, 1, 0], "action_map": [5, 4, 3, 2, 1, 0]},
    ]
    aug_flat = SymmetryAugmenter(syms_flat, feature_dim=4, action_space=6, token_layout=None)
    feats = np.array([[10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    mask = np.array([
        [True, False, True, False, False, False],
        [False, True, False, False, True, False],
    ], dtype=bool)
    actions = np.array([2, 1], dtype=np.int64)
    sym = np.array([0, 1], dtype=np.int64)
    new_f, new_m, new_a = aug_flat.transform_on_policy(feats, mask, actions, sym)
    np.testing.assert_array_equal(new_f[0], feats[0])
    np.testing.assert_array_equal(new_f[1], [4.0, 3.0, 2.0, 1.0])
    assert new_a[0] == 2 and new_a[1] == 4
    assert bool(new_m[0, new_a[0]]) and bool(new_m[1, new_a[1]])

    # Variable-length token rows (float16 preserved, anchor + coords + action mapped)
    td = 8
    layout = {"variable_tokens": True, "token_dim": td, "num_token_types": 2, "num_anchor_ids": 3}
    syms_var = [
        {
            "action_map": [0, 1, 2, 3],
            "anchor_map": [0, 1, 2, 3],
            "position_affine": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "column_map": [],
        },
        {
            "action_map": [3, 2, 1, 0],
            "anchor_map": [0, 3, 2, 1],
            "position_affine": [0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            "column_map": [],
        },
    ]
    aug_var = SymmetryAugmenter(syms_var, feature_dim=0, action_space=4, token_layout=layout)
    row0 = np.array([1, 0, 1, 0, 1, 2, 3, 0.5, 1, 0, 2, 1, 0, 0, 0, 0.25], dtype=np.float16)
    row1 = np.array([1, 0, 3, 0, 1, 1, 2, 0.75], dtype=np.float16)
    v_mask = np.array([[True, False, False, False], [False, True, False, False]], dtype=bool)
    v_act = np.array([0, 1], dtype=np.int64)
    v_sym = np.array([1, 1], dtype=np.int64)
    new_rows, new_vm, new_va = aug_var.transform_on_policy([row0, row1], v_mask, v_act, v_sym)
    assert new_rows[0].dtype == np.float16 and new_rows[1].dtype == np.float16
    assert new_rows[0].shape == row0.shape and new_rows[1].shape == row1.shape
    # Row 0 token 0: anchor 1 -> 3, (2, 3) -> (-3, 2); token 1: has_pos=0 untouched, anchor 2 -> 2
    assert float(new_rows[0][2]) == 3.0 and float(new_rows[0][5]) == -3.0 and float(new_rows[0][6]) == 2.0
    assert float(new_rows[0][td + 2]) == 2.0
    # Row 1 token 0: anchor 3 -> 1, (1, 2) -> (-2, 1)
    assert float(new_rows[1][2]) == 1.0 and float(new_rows[1][5]) == -2.0 and float(new_rows[1][6]) == 1.0
    np.testing.assert_array_equal(new_va, [3, 2])
    assert bool(new_vm[0, new_va[0]]) and bool(new_vm[1, new_va[1]])


def test_klent_and_cpo_with_symmetry_augmentation():
    from training.symmetry import SymmetryAugmenter

    torch.manual_seed(11)
    feature_dim, action_space, num_players = 12, 6, 2
    syms = [
        {"feature_map": list(range(feature_dim)), "action_map": list(range(action_space))},
        {"feature_map": list(reversed(range(feature_dim))), "action_map": list(reversed(range(action_space)))},
    ]
    aug = SymmetryAugmenter(syms, feature_dim=feature_dim, action_space=action_space, token_layout=None)

    # 1. Plain KLENT with symmetry augmentation
    net = PVNet(feature_dim, action_space, [24], num_players=num_players)
    q_head = KlentQHead(net, action_space, zero_init=True)
    opt = torch.optim.Adam(list(net.parameters()) + list(q_head.parameters()), lr=1e-3)
    cfg_plain = parse_klent_config({
        "algorithm": "klent",
        "klent": {
            "alpha": 0.05, "beta": 0.5, "epochs": 2, "minibatch_size": 16,
            "q_loss_weight": 1.0, "value_loss_weight": 0.5, "zero_init_q": True,
        },
    })
    assert cfg_plain is not None
    eps_plain = _make_fake_episodes(num_followers=0, feature_dim=feature_dim, action_space=action_space, seed=21)
    trainer_plain = KlentTrainer(
        cfg_plain, num_players=num_players, action_space=action_space,
        device=torch.device("cpu"),
        features_to_tensor=lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32),
        score_head=None, score_loss_weight=0.0, score_targets=None,
        augmenter=aug, augment_rng=np.random.default_rng(99),
    )
    m_plain = trainer_plain.update(net, q_head, opt, eps_plain, step=1, grad_clip_norm=1.0)
    assert np.isfinite(m_plain["policy_loss"]) and np.isfinite(m_plain["value_loss"]) and np.isfinite(m_plain["q_loss"])

    # 2. CPO-KLENT with symmetry augmentation
    cpo_heads = CpoFollowerHeads(
        net, num_followers=2, action_space=action_space, num_players=num_players,
        with_q_heads=True, zero_init_q=True, init_noise_std=0.05,
    )
    opt_cpo = torch.optim.Adam(
        list(net.parameters()) + list(q_head.parameters()) + list(cpo_heads.parameters()), lr=1e-3
    )
    cfg_cpo = parse_klent_config({
        "algorithm": "klent",
        "klent": {
            "alpha": 0.05, "beta": 0.5, "epochs": 2, "minibatch_size": 16,
            "q_loss_weight": 1.0, "value_loss_weight": 0.5, "zero_init_q": True,
            "cpo": _base_cpo_dict(num_followers=2),
        },
    })
    assert cfg_cpo is not None
    eps_cpo = _make_fake_episodes(num_followers=2, feature_dim=feature_dim, action_space=action_space, seed=22)
    trainer_cpo = KlentTrainer(
        cfg_cpo, num_players=num_players, action_space=action_space,
        device=torch.device("cpu"),
        features_to_tensor=lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32),
        score_head=None, score_loss_weight=0.0, score_targets=None,
        augmenter=aug, augment_rng=np.random.default_rng(100),
    )
    m_cpo = trainer_cpo.update(net, q_head, opt_cpo, eps_cpo, step=1, grad_clip_norm=1.0, cpo_heads=cpo_heads)
    assert np.isfinite(m_cpo["policy_loss"]) and np.isfinite(m_cpo["cpo_f_loss"]) and m_cpo["cpo_ess"] > 0.0


def test_sample_symmetry_augmenter_on_policy_carcassonne():
    import dinoboard_engine as engine
    from training.symmetry import SampleSymmetryAugmenter, parse_symmetry_augmentation

    game = "carcassonne_tok"
    meta = engine.game_metadata(game)
    aug = parse_symmetry_augmentation(
        {"symmetry_augmentation": True}, game,
        feature_dim=0, action_space=meta["action_space"], token_layout=meta["token_layout"],
    )
    assert isinstance(aug, SampleSymmetryAugmenter)

    sess = engine.GameSession(game, seed=42)
    rows, masks, acts = [], [], []
    for _ in range(6):
        if sess.is_terminal:
            break
        p = sess.current_player
        enc = sess._encode(p)
        feats, lmask = enc["features"], enc["legal_mask"]
        legal = np.flatnonzero(lmask)
        a = int(legal[0])
        rows.append(np.asarray(feats, dtype=np.float32))
        masks.append(np.asarray(lmask, dtype=bool))
        acts.append(a)
        sess.apply_action(a)
    assert len(rows) >= 4
    mask_arr = np.stack(masks, axis=0)
    act_arr = np.asarray(acts, dtype=np.int64)
    sym = np.array([(i % aug.count) for i in range(len(rows))], dtype=np.int64)
    sym[-1] = 1  # guarantee at least one non-identity transform
    new_rows, new_mask, new_acts = aug.transform_on_policy(rows, mask_arr, act_arr, sym)
    assert len(new_rows) == len(rows)
    for i in range(len(rows)):
        assert new_rows[i].shape == rows[i].shape
        assert bool(new_mask[i, new_acts[i]]), f"mapped action {new_acts[i]} illegal for row {i} (sym={sym[i]})"



def test_p3a_cpo_config_wrappers_and_exact_jsd():
    import math
    from training.cpo import FusedKlentCpoSelfplayWrapper

    cfg = parse_cpo_config(
        _base_cpo_dict(
            num_followers=2, follower_alpha_scales=[0.4, 2.5],
            ess_target=0.7, kl_to_leader_lr=0.25, kl_to_leader_min=0.01, kl_to_leader_max=2.0,
        ),
        parent_path="training.klent",
    )
    assert cfg is not None and cfg.follower_scales() == [0.4, 2.5] and cfg.ess_target == 0.7
    net = PVNet(8, 4, [16], num_players=2)
    qh = KlentQHead(net, 4, zero_init=False)
    ch = CpoFollowerHeads(
        net, num_followers=2, action_space=4, num_players=2,
        with_q_heads=True, zero_init_q=False, init_noise_std=0.2,
    )
    fused = FusedKlentCpoSelfplayWrapper(net, qh, ch, 0.1, 1.0, 0.5, cfg.follower_scales())
    x = torch.randn(3, 8)
    out0, _ = fused(x)
    fused.set_hyperparams(0.1, 1.5)
    out1, _ = fused(x)
    assert not torch.allclose(out0[:, 1:], out1[:, 1:])

    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    same = torch.tensor([
        [[1.0, -0.5, 99.0, -50.0], [1.0, -0.5, -30.0, 77.0]],
        [[1.0, -0.5, 0.2, -50.0], [1.0, -0.5, 0.2, 77.0]],
    ])
    assert torch.allclose(compute_discrete_jsd(same, mask), torch.zeros(2), atol=1e-7)
    extreme = torch.tensor([[[40.0, -40.0, 12.0, -9.0], [-40.0, 40.0, -12.0, 9.0], [0.0, 0.0, 40.0, 0.0]]])
    jsd_ext = compute_discrete_jsd(extreme.expand(2, -1, -1), mask)
    assert torch.all(jsd_ext >= 0.0) and torch.all(jsd_ext <= math.log(3) + 1e-6)


def test_p3a_klent_adaptive_ess_and_vtrace_behavior_logp():
    torch.manual_seed(11)
    net = PVNet(10, 5, [16], num_players=2)
    qh = KlentQHead(net, 5, zero_init=False)
    ch = CpoFollowerHeads(
        net, num_followers=2, action_space=5, num_players=2,
        with_q_heads=True, zero_init_q=False, init_noise_std=0.4,
    )
    eps = _make_fake_episodes(num_followers=2, feature_dim=10, action_space=5, seed=42)

    def _make_trainer(ess_target: float, lr: float = 50.0):
        cfg = parse_klent_config({"algorithm": "klent", "klent": {
            "alpha": 0.1, "beta": 1.0, "epochs": 1, "minibatch_size": 16,
            "q_loss_weight": 1.0, "value_loss_weight": 0.5, "zero_init_q": False,
            "cpo": _base_cpo_dict(
                num_followers=2, kl_to_leader=0.2, ess_target=ess_target,
                kl_to_leader_lr=lr, kl_to_leader_min=0.18, kl_to_leader_max=0.22,
            ),
        }})
        return KlentTrainer(
            cfg, num_players=2, action_space=5, device=torch.device("cpu"),
            features_to_tensor=lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32),
            score_head=None, score_loss_weight=0.0, score_targets=None,
        )

    opt = torch.optim.Adam(list(net.parameters()) + list(qh.parameters()) + list(ch.parameters()), lr=0.0)
    tr_mid = _make_trainer(ess_target=0.999, lr=1.0)
    m_mid = tr_mid.update(net, qh, opt, eps, step=1, grad_clip_norm=0.0, cpo_heads=ch)
    assert 0.2 < tr_mid.current_kl_to_leader < 0.22

    tr_hi = _make_trainer(ess_target=0.999, lr=50.0)
    m_hi = tr_hi.update(net, qh, opt, eps, step=1, grad_clip_norm=0.0, cpo_heads=ch)
    assert tr_hi.current_kl_to_leader == pytest.approx(0.22) and m_hi["cpo_gamma"] == pytest.approx(0.22)

    tr_lo = _make_trainer(ess_target=0.001, lr=50.0)
    m_lo = tr_lo.update(net, qh, opt, eps, step=1, grad_clip_norm=0.0, cpo_heads=ch)
    assert tr_lo.current_kl_to_leader == pytest.approx(0.18) and m_lo["cpo_gamma"] == pytest.approx(0.18)

    eps_alt = [{**ep, "samples": [{**s, "behavior_logp": -15.0} for s in ep["samples"]]} for ep in eps]
    m_alt = _make_trainer(ess_target=0.5, lr=0.01).update(net, qh, opt, eps_alt, step=1, grad_clip_norm=0.0, cpo_heads=ch)
    assert m_alt["q_loss"] != pytest.approx(m_mid["q_loss"], abs=1e-6)
    assert m_alt["value_loss"] != pytest.approx(m_mid["value_loss"], abs=1e-6)


def test_p3c_retrace_contraction_no_blowup_and_default_kl_lr():
    import math
    import torch.nn.functional as F

    # Default kl_to_leader_lr is 0.02 and is_clip stays compatible in schema.
    cpo_default = parse_cpo_config(_base_cpo_dict(is_clip=2.0), parent_path="training.klent")
    assert cpo_default is not None
    assert cpo_default.kl_to_leader_lr == pytest.approx(0.02)
    assert cpo_default.is_clip == pytest.approx(2.0)

    torch.manual_seed(7)
    feature_dim = 8
    action_space = 4
    net = PVNet(feature_dim, action_space, [16], num_players=2)
    qh = KlentQHead(net, action_space, zero_init=True)
    # Bias q_head strongly negative (-0.8) so (v_next - v_pred) = 1.8 on z=+1.0:
    # without c_k <= 1 contraction (with rho_k=2.0, is_clip=2.0), backward recursion blows up ~ 2^10!
    with torch.no_grad():
        for p in qh.parameters():
            p.zero_()
        list(qh.parameters())[-1].fill_(-0.8)
    ch = CpoFollowerHeads(
        net, num_followers=1, action_space=action_space, num_players=2,
        with_q_heads=True, zero_init_q=True, init_noise_std=0.05,
    )

    cfg = parse_klent_config({
        "algorithm": "klent",
        "klent": {
            "alpha": 0.1,
            "beta": 1.0,
            "epochs": 1,
            "minibatch_size": 32,
            "q_loss_weight": 1.0,
            "value_loss_weight": 0.5,
            "zero_init_q": True,
            "cpo": _base_cpo_dict(num_followers=1, is_clip=2.0),
        },
    })
    assert cfg is not None

    # Construct a 10-step single-seat Follower trajectory where rho_k = 2.0 at every step.
    rng = np.random.default_rng(1234)
    denom_l = cfg.alpha + cfg.beta + 1e-12
    samples = []
    net.eval()
    qh.eval()
    ch.eval()
    for _ in range(10):
        feat = rng.normal(size=(feature_dim,)).astype(np.float32)
        mask = np.ones(action_space, dtype=np.bool_)
        act = 0
        with torch.no_grad():
            ft = torch.as_tensor(feat).unsqueeze(0)
            mt = torch.as_tensor(mask).unsqueeze(0)
            l_logits, _, _, l_q, _, _, _ = ch.forward_all_klent(net, qh, ft)
            imp_l = ((cfg.beta * l_logits.float() + l_q.float()) / denom_l).masked_fill(~mt, -1e9)
            log_p_l = float(F.log_softmax(imp_l, dim=-1)[0, act].item())
        samples.append({
            "features": feat,
            "legal_mask": mask,
            "action_id": act,
            "player": 0,
            "policy_sampled": True,
            "opening_exploration": False,
            "midgame_start": False,
            "behavior_logp": log_p_l - math.log(2.0),  # exact rho_k = exp(log_p_l - behavior_logp) = 2.0
            "behavior_value": -0.8,
        })

    episodes = [{
        "samples": samples,
        "terminal_z_values": [1.0, -1.0],
        "latest_seat": 0,
        "cpo_agent_id": 0,
        "cpo_opp_is_leader": True,
    }]

    trainer = KlentTrainer(
        cfg, num_players=2, action_space=action_space,
        device=torch.device("cpu"),
        features_to_tensor=lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32),
        score_head=None, score_loss_weight=0.0, score_targets=None,
    )
    captured_q: list[torch.Tensor] = []
    captured_v: list[torch.Tensor] = []
    orig_run_mb = trainer._run_train_microbatches_cpo

    def _spy_run_mb(dev, net_m, qh_m, sh_m, ch_m, batches, *args, **kwargs):
        for batch in batches:
            captured_q.append(batch[7].detach().clone())
            captured_v.append(batch[8][:, 0].detach().clone())
        return orig_run_mb(dev, net_m, qh_m, sh_m, ch_m, batches, *args, **kwargs)

    trainer._run_train_microbatches_cpo = _spy_run_mb  # type: ignore[method-assign]
    opt = torch.optim.Adam(list(net.parameters()) + list(qh.parameters()) + list(ch.parameters()), lr=0.0)
    metrics = trainer.update(net, qh, opt, episodes, step=1, grad_clip_norm=0.0, cpo_heads=ch)

    # Confirm rho_k == 2.0 at all 10 steps (mean |rho_k - 1| == 1.0).
    assert metrics["cpo_is_dev"] == pytest.approx(1.0, abs=1e-5)
    q_all = torch.cat(captured_q, dim=0)
    v_all = torch.cat(captured_v, dim=0)
    assert q_all.numel() == 10 and v_all.numel() == 10
    assert bool(torch.all((q_all >= -1.0) & (q_all <= 1.0)))
    assert bool(torch.all((v_all >= -1.0) & (v_all <= 1.0)))
    assert torch.allclose(q_all, torch.ones_like(q_all), atol=1e-6)
    assert torch.allclose(v_all, torch.ones_like(v_all), atol=1e-6)


def test_klent_alpha_schedule_math_and_e2e_pipeline(tmp_path: Path, caplog):
    import re
    import onnxruntime as ort
    from training.cli import find_game_config, find_heuristic_config, find_train_config
    from training.klent import KlentSelfplayWrapper, compute_klent_alpha
    from training.model import FastOnnxExporter, export_onnx
    from training.pipeline import run_training_loop

    base_klent = {
        "alpha": 0.045,
        "beta": 1.0,
        "epochs": 1,
        "minibatch_size": 32,
        "q_loss_weight": 1.0,
        "value_loss_weight": 0.5,
        "zero_init_q": True,
    }
    cfg_cos = parse_klent_config({
        "algorithm": "klent",
        "klent": {
            **base_klent,
            "alpha_schedule": {"type": "cosine", "alpha_min": 0.015, "hold_steps": 2, "end_step": 12},
        },
    })
    assert cfg_cos is not None and cfg_cos.alpha_schedule is not None
    assert compute_klent_alpha(cfg_cos, 1, 20) == pytest.approx(0.045)
    assert compute_klent_alpha(cfg_cos, 2, 20) == pytest.approx(0.045)
    assert compute_klent_alpha(cfg_cos, 7, 20) == pytest.approx(0.030)
    assert compute_klent_alpha(cfg_cos, 12, 20) == pytest.approx(0.015)
    assert compute_klent_alpha(cfg_cos, 20, 20) == pytest.approx(0.015)

    for bad_sched in (
        {"type": "cosine"},
        {"type": "cosine", "alpha_min": 0.06},
        {"type": "cosine", "alpha_min": -0.01},
        {"type": "cosine", "alpha_min": 0.015, "start_step": 2, "hold_steps": 2},
        {"type": "cosine", "alpha_min": 0.015, "start_step": 10, "end_step": 5},
    ):
        with pytest.raises(ValueError):
            parse_klent_config({"algorithm": "klent", "klent": {**base_klent, "alpha_schedule": bad_sched}})

    # Verify FastOnnxExporter updates KlentSelfplayWrapper alpha buffer in-place without stale graph constants.
    net = create_model_from_config({"type": "mlp", "hidden_layers": [16, 16]}, input_dim=9, policy_dim=9, num_players=2)
    qh = KlentQHead(net, 9, zero_init=False)
    wrap = KlentSelfplayWrapper(net, qh, alpha=0.045, beta=1.0)
    fast_ex = FastOnnxExporter(export_onnx, make_fp16=False)
    p_onnx = tmp_path / "klent_sp.onnx"
    fast_ex.export(wrap, p_onnx, 9)
    wrap.set_hyperparams(0.015)
    fast_ex.export(wrap, p_onnx, 9)
    x_np = np.ones((2, 9), dtype=np.float32)
    with torch.no_grad():
        ref_logits, _ = wrap(torch.from_numpy(x_np))
    sess = ort.InferenceSession(str(p_onnx), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"features": x_np})[0]
    np.testing.assert_allclose(ort_logits, ref_logits.numpy(), rtol=1e-5, atol=1e-5)

    # End-to-end CPO-KLENT pipeline run with alpha_schedule over 3 steps.
    caplog.set_level("INFO", logger="training.pipeline")
    train_cfg, _ = find_train_config("tictactoe")
    train_cfg["heuristic"] = {"named": {"random": {"type": "rule"}}, "selectors": {"eval_vs_heuristic": {"name": "random", "temperature": 0.0}, "web": {"name": "random", "temperature": 0.0}}}
    train_cfg["heuristic_guidance"] = {"name": "random", "hold_steps": 0, "steps": 0, "initial_ratio": 0.0, "temperature": 0.0}
    train_cfg["network"] = {"type": "mlp", "hidden_layers": [16, 16]}
    train_cfg["training"] = {
        "algorithm": "klent",
        "klent": {
            **base_klent,
            "alpha_schedule": {"type": "linear", "alpha_min": 0.015, "start_step": 1, "end_step": 3},
            "cpo": {
                "num_followers": 2,
                "kl_to_leader": 0.08,
                "ess_target": 0.88,
                "kl_to_leader_lr": 0.02,
                "kl_to_leader_min": 0.01,
                "kl_to_leader_max": 0.3,
                "leader_episode_ratio": 0.5,
                "matchup_mode": "vs_leader",
                "follower_self_ratio": 0.0,
                "off_policy_weight": 0.75,
                "is_clip": 1.0,
                "follower_loss_weight": 1.0,
                "follower_on_leader_weight": 0.25,
                "follower_alpha_min_scale": 0.5,
                "follower_alpha_max_scale": 2.0,
                "diversity_coef": 0.02,
                "init_noise_std": 0.02,
            },
        },
        "steps": 3,
        "episodes_per_step": 12,
        "batch_size": 32,
        "learning_rate": 0.001,
        "selfplay_concurrency": {
            "enabled": True,
            "leaf_batch_size": 1,
            "evaluator": {
                "batch_size": 16,
                "batch_timeout_us": 500,
                "max_queue_size": 64,
                "num_inference_threads": 1,
                "intra_op_num_threads": 1,
            },
        },
    }
    out_dir = tmp_path / "run_alpha_sched"
    run_training_loop(
        game_id="tictactoe",
        game_config=find_game_config("tictactoe"),
        train_config=train_cfg,
        output_dir=out_dir,
        steps=3,
        episodes_per_step=12,
        eval_every=0,
        eval_games=2,
        max_workers=2,
        batch_size=32,
        learning_rate=0.001,
        seed=19,
    )
    alphas_logged = [
        float(re.search(r"alpha=([\d.]+)", r.getMessage()).group(1))
        for r in caplog.records
        if r.getMessage().startswith("Step ")
    ]
    assert alphas_logged == pytest.approx([0.045, 0.030, 0.015], abs=1e-5)
