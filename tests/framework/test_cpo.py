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

