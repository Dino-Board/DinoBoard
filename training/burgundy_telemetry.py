"""Burgundy Building Selection Probability & Terminal Building Distribution Telemetry."""
from __future__ import annotations
import json, logging
from pathlib import Path
from typing import Any
import numpy as np, torch, torch.nn.functional as F
BUILDING_NAMES: tuple[str, ...] = ("market", "carpenter", "church", "warehouse", "boarding_house", "bank", "town_hall", "watchtower")
_PAIRS = ([(a, a) for a in range(12)] + [(12 + s, s) for s in range(12)] + [(38 + s, 16 + s) for s in range(3)] + [(41 + s, 16 + s) for s in range(3)]
          + [(81 + b, 12 + b) for b in range(4)] + [(85 + s, s) for s in range(12)] + [(97 + s, s) for s in range(12)] + [(109 + b, 12 + b) for b in range(4)])
_CAND_ACT, _CAND_OFF = np.array([p[0] for p in _PAIRS], dtype=np.int64), np.array([p[1] for p in _PAIRS], dtype=np.int64)

def should_log_burgundy_telemetry(step: int, total_steps: int, is_klent_step: bool, prev_was_klent_step: bool, checkpoint_every: int = 25) -> bool:
    ev = checkpoint_every if checkpoint_every > 0 else 25
    return step == 1 or step == total_steps or (is_klent_step and not prev_was_klent_step) or (step % ev == 0)

def _seat_role(ep: dict[str, Any], seat: int, is_on_policy: bool) -> str | None:
    ls = ep.get("latest_seat")
    if not is_on_policy or "cpo_agent_id" not in ep:
        return None if (ls is not None and seat != ls) else ("L" if is_on_policy else "warmstart")
    aid = int(ep["cpo_agent_id"])
    if aid == -1: return None if (ls is not None and seat != ls) else "L"
    return f"F{aid}" if (ls is None or seat == ls) else ("L" if ep.get("cpo_opp_is_leader", False) else None)

def extract_building_action_masks(feats_3d: np.ndarray, legal_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = feats_3d[:, 9:28, :]
    sub_tok = (t[:, :, 15:23] > 0.5) & (t[:, :, 9:10] > 0.5)
    sub_m = np.zeros((feats_3d.shape[0], legal_mask.shape[1], 8), dtype=bool)
    sub_m[:, _CAND_ACT, :] = (legal_mask[:, _CAND_ACT] > 0)[:, :, None] & sub_tok[:, _CAND_OFF, :]
    return sub_m.any(axis=-1), sub_m

def _eval_head_probs(feats_2d: np.ndarray, mask_np: np.ndarray, net: torch.nn.Module, dev: torch.device,
                     is_klent: bool, klent_cfg: Any, q_head: Any, cpo_cfg: Any, cpo_heads: Any, gamma: float,
                     klent_alpha: float | None = None) -> np.ndarray:
    kf = int(cpo_heads.num_followers) if cpo_heads is not None else 0
    mods = [m for m in (net, q_head, cpo_heads) if m is not None]
    was = [m.training for m in mods]
    for m in mods: m.eval()
    out: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for i in range(0, feats_2d.shape[0], 512):
                xb = torch.as_tensor(feats_2d[i:i + 512], dtype=torch.float32, device=dev)
                mb = torch.as_tensor(mask_np[i:i + 512] > 0, dtype=torch.bool, device=dev)
                if is_klent and klent_cfg is not None and q_head is not None:
                    a = float(klent_cfg.alpha if klent_alpha is None else klent_alpha)
                    b = float(klent_cfg.beta)
                    if kf > 0 and cpo_cfg is not None:
                        ll, _, _, lq, fl, fq, _ = cpo_heads.forward_all_klent(net, q_head, xb)
                        df = torch.tensor([a * s + b + gamma + 1e-12 for s in cpo_cfg.follower_scales()], dtype=torch.float32, device=dev).view(1, kf, 1)
                        al = torch.cat((((b * ll + lq) / (a + b + 1e-12)).unsqueeze(1), (b * fl.float() + gamma * ll.float().unsqueeze(1) + fq.float()) / df), dim=1)
                    else:
                        ll, _, _, lq = q_head.forward_all(net, xb)
                        al = ((b * ll.float() + lq.float()) / (a + b + 1e-12)).unsqueeze(1)
                elif kf > 0 and cpo_heads.with_q_heads and q_head is not None:
                    ll, _, _, _, fl, _, _ = cpo_heads.forward_all_klent(net, q_head, xb)
                    al = torch.cat((ll.float().unsqueeze(1), fl.float()), dim=1)
                elif kf > 0:
                    al = torch.cat((net(xb)[0].float().unsqueeze(1), torch.stack([cpo_heads.forward_single_follower_ppo(net, xb, fi)[0].float() for fi in range(kf)], dim=1)), dim=1)
                else:
                    al = net(xb)[0].float().unsqueeze(1)
                out.append((F.softmax(al.masked_fill(~mb.unsqueeze(1), -1e9), dim=-1) * mb.unsqueeze(1).float()).cpu().numpy())
    finally:
        for m, w in zip(mods, was): m.train(w)
    return np.concatenate(out, axis=0)

def log_burgundy_building_telemetry(
    *, step: int, episodes: list[dict[str, Any]], output_dir: Path, logger: logging.Logger, token_dim: int,
    net: torch.nn.Module, device: torch.device, is_ppo_step: bool, is_klent_step: bool,
    klent_cfg: Any = None, klent_alpha: float | None = None, klent_q_head: Any = None, cpo_cfg: Any = None, cpo_heads: Any = None, cpo_gamma: float = 0.0, max_samples: int = 4096,
) -> dict[str, Any]:
    on_pol, kf = bool(is_ppo_step or is_klent_step), (int(cpo_heads.num_followers) if cpo_heads is not None else 0)
    term_rows: dict[str, list[np.ndarray]] = {"all_seats": []}
    bldg_vals, by_role = [], {}
    for ep in episodes:
        cs = ep.get("custom_stats") or {}
        if "bldg_placed" in cs: bldg_vals.append(float(cs["bldg_placed"]))
        if "_s0_bld_0" in cs:
            for s in (0, 1):
                arr = np.array([float(cs.get(f"_s{s}_bld_{b}", 0.0)) for b in range(8)], dtype=np.float64)
                term_rows["all_seats"].append(arr)
                if (r := _seat_role(ep, s, on_pol)) is not None: term_rows.setdefault(r, []).append(arr)
        for smp in ep.get("samples", ()):
            if smp.get("full_search", True) and not smp.get("opening_exploration") and not smp.get("midgame_start") and "features" in smp:
                if (r := _seat_role(ep, int(smp["player"]), on_pol)) is not None: by_role.setdefault(r, []).append(smp)
    if kf > 0 and (ft := [a for k in range(kf) for a in term_rows.get(f"F{k}", ())]): term_rows["F_all"] = ft
    term_out = {rk: {"n_seats": len(rs), "mean_total": float(np.mean([x.sum() for x in rs])),
                     "per_type": {nm: float(np.mean([x[b] for x in rs])) for b, nm in enumerate(BUILDING_NAMES)}} for rk, rs in term_rows.items() if rs}
    rng, cap = np.random.default_rng(step * 1009 + 17), max(1, max_samples // max(1, len(by_role)))
    picked = [(rk, smps[int(i)]) for rk, smps in by_role.items() for i in (rng.choice(len(smps), size=cap, replace=False) if len(smps) > cap else range(len(smps)))]
    sel_out: dict[str, Any] = {}
    if picked:
        td, raw_f = (token_dim if token_dim > 0 else 80), [np.asarray(s["features"], dtype=np.float32) for _, s in picked]
        max_l = max(len(r) for r in raw_f)
        feats_2d = np.stack(raw_f) if all(len(r) == max_l for r in raw_f) else np.array([np.pad(r, (0, max_l - len(r))) for r in raw_f], dtype=np.float32)
        masks_np = np.stack([np.asarray(s["legal_mask"], dtype=np.uint8) for _, s in picked])
        acts_np, roles_np = np.array([int(s["action_id"]) for _, s in picked], dtype=np.int64), np.array([r for r, _ in picked])
        bldg_m, sub_m = extract_building_action_masks(feats_2d.reshape(len(picked), -1, td), masks_np)
        has_b, all_av = bldg_m.any(axis=-1), np.flatnonzero(bldg_m.any(axis=-1))
        probs = _eval_head_probs(feats_2d, masks_np, net, device, is_klent_step, klent_cfg, klent_q_head, cpo_cfg, cpo_heads, cpo_gamma, klent_alpha=klent_alpha)
        def _stat(idx: np.ndarray, hl: list[int]) -> dict[str, Any]:
            np_i, av_i = int(len(idx)), (idx[has_b[idx]] if len(idx) else np.empty(0, dtype=np.int64))
            na, nc = int(len(av_i)), (int(bldg_m[idx, acts_np[idx]].sum()) if np_i else 0)
            c_sub, ev_i = (sub_m[idx, acts_np[idx]].sum(axis=0) if np_i else np.zeros(8)), (av_i if len(av_i) else all_av)
            p_sub = (probs[ev_i][:, hl].mean(axis=1)[:, :, None] * sub_m[ev_i]).sum(axis=1).mean(axis=0) if len(ev_i) else np.zeros(8)
            p_sh = float((probs[all_av][:, hl].mean(axis=1) * bldg_m[all_av]).sum(axis=1).mean()) if len(all_av) else 0.0
            return {"n_plies": np_i, "n_avail": na, "uncond_chosen_rate": nc / max(1, np_i), "cond_avail_rate": na / max(1, np_i), "cond_chosen_rate": nc / max(1, na),
                    "cond_policy_prob": float(p_sub.sum()), "cond_policy_prob_shared": p_sh,
                    "subtype_chosen_share": {nm: float(c_sub[b] / max(1, nc)) for b, nm in enumerate(BUILDING_NAMES)},
                    "subtype_policy_prob": {nm: float(p_sub[b]) for b, nm in enumerate(BUILDING_NAMES)}}
        if not on_pol and "warmstart" in by_role: sel_out["warmstart"] = _stat(np.flatnonzero(roles_np == "warmstart"), [0])
        sel_out["L"] = _stat(np.flatnonzero(roles_np == "L"), [0])
        for k in range(kf): sel_out[f"F{k}"] = _stat(np.flatnonzero(roles_np == f"F{k}"), [1 + k])
        if kf > 0: sel_out["F_all"] = _stat(np.flatnonzero(np.isin(roles_np, [f"F{k}" for k in range(kf)])), list(range(1, 1 + kf)))
    mode = ("klent_cpo" if kf > 0 else "klent") if is_klent_step else (("ppo_cpo" if kf > 0 else "ppo") if is_ppo_step else "warmstart")
    rec = {"step": step, "mode": mode, "building_names": list(BUILDING_NAMES), "bldg_placed_mean": float(np.mean(bldg_vals)) if bldg_vals else 0.0, "selection": sel_out, "terminal_buildings": term_out}
    with (Path(output_dir) / "building_telemetry.jsonl").open("a", encoding="utf-8") as fh: fh.write(json.dumps(rec) + "\n")
    if "L" in sel_out:
        pp = ([f"warmstart(ch={sel_out['warmstart']['cond_chosen_rate']:.3f}, av={sel_out['warmstart']['cond_avail_rate']:.3f})"] if "warmstart" in sel_out else [])
        ls = sel_out["L"]
        pp.append(f"L(pi={ls['cond_policy_prob']:.3f}, ch={ls['cond_chosen_rate']:.3f}, av={ls['cond_avail_rate']:.3f})" if ls["n_plies"] else f"L(pi={ls['cond_policy_prob']:.3f})")
        if "F_all" in sel_out:
            pp.append(f"F_all(pi={sel_out['F_all']['cond_policy_prob']:.3f}, ch={sel_out['F_all']['cond_chosen_rate']:.3f}) [" + ", ".join(f"F{k}:pi={sel_out[f'F{k}']['cond_policy_prob']:.3f}/ch={sel_out[f'F{k}']['cond_chosen_rate']:.3f}" for k in range(kf)) + "]")
        logger.info(f"  bldg_prob[step={step}]: " + " | ".join(pp))
    if "all_seats" in term_out:
        rk = "L" if "L" in term_out else ("warmstart" if "warmstart" in term_out else "all_seats")
        em = f"  end_bldg[step={step}]: all={term_out['all_seats']['mean_total']:.2f} | {rk}={term_out[rk]['mean_total']:.2f} (" + ", ".join(f"{nm}={term_out[rk]['per_type'][nm]:.2f}" for nm in BUILDING_NAMES) + ")"
        if "F_all" in term_out: em += f" | F_all={term_out['F_all']['mean_total']:.2f} [" + ", ".join(f"F{k}={term_out[f'F{k}']['mean_total']:.2f}" for k in range(kf) if f"F{k}" in term_out) + "]"
        logger.info(em)
    return rec
