"""DinoBoard <-> DeepStruggle Battle Bridge & Differential Verification Utilities."""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import dinoboard_engine as eng

_DINOBOARD_ROOT = Path(__file__).resolve().parents[3]
_TS_CONFIG_DIR = _DINOBOARD_ROOT / "games" / "twilightstruggle" / "config"

WIN_REASON_LABELS = (
    "20_vp",
    "defcon_suicide",
    "europe_control",
    "wargames",
    "held_scoring",
    "final_scoring",
)


class MT19937_64:
    """Exact pure-Python replica of C++17 std::mt19937_64."""

    def __init__(self, seed: int) -> None:
        self.mt = [0] * 312
        self.mt[0] = int(seed) & 0xFFFFFFFFFFFFFFFF
        for i in range(1, 312):
            prev = self.mt[i - 1]
            self.mt[i] = (
                6364136223846793005 * (prev ^ (prev >> 62)) + i
            ) & 0xFFFFFFFFFFFFFFFF
        self.idx = 312

    def __call__(self) -> int:
        if self.idx >= 312:
            for i in range(312):
                y = (self.mt[i] & 0xFFFFFFFF80000000) | (
                    self.mt[(i + 1) % 312] & 0x7FFFFFFF
                )
                x = self.mt[(i + 156) % 312] ^ (y >> 1)
                if y & 1:
                    x ^= 0xB5026F5AA96619E9
                self.mt[i] = x & 0xFFFFFFFFFFFFFFFF
            self.idx = 0
        y = self.mt[self.idx]
        self.idx += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & 0xFFFFFFFFFFFFFFFF


def ensure_deepstruggle_on_path(deepstruggle_root: Optional[Union[str, Path]] = None):
    """Ensure DeepStruggle root and compiled ts_engine build dir are on sys.path."""
    root = Path(
        deepstruggle_root
        or os.environ.get("DEEPSTRUGGLE_ROOT")
        or Path.home() / "DeepStruggle"
    ).expanduser()
    candidates = [root / "build" / "release", root / "build", root]
    for p in candidates:
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    import ts_engine as ts  # type: ignore

    return ts, root


def _parse_opponent_mmd(spec: str) -> Tuple[str, float, float]:
    """Parse 'mmd:0.20:4.0' or 'puct' into (spec_str, tau, shrink)."""
    if spec.startswith("mmd:"):
        parts = spec.split(":")
        tau = float(parts[1]) if len(parts) > 1 and parts[1] else 0.20
        shrink = float(parts[2]) if len(parts) > 2 and parts[2] else 4.0
        return spec, tau, shrink
    return spec, 0.20, 4.0


class DeepStruggleAdapter:
    """Adapter wrapping both DeepStruggle player_agent specs and dict-based bot/ agents."""

    DICT_BOTS = ("strategic", "heuristic_bot", "event_heavy", "exploratory")

    def __init__(
        self,
        spec: str,
        role: str = "US",
        *,
        device: str = "cpu",
        temperature: float = 0.0,
        seed: Optional[int] = None,
        deepstruggle_root: Optional[Union[str, Path]] = None,
    ) -> None:
        self.ts, self.root = ensure_deepstruggle_on_path(deepstruggle_root)
        self.spec = spec.strip()
        self.role = role.upper()
        self.device = device
        self.temperature = float(temperature)
        self.seed = seed
        self._is_dict_bot = self.spec.lower() in self.DICT_BOTS
        self._agent: Any = None
        self._action_encoder: Any = None
        self._build_agent(role=self.role, seed=seed)

    def _build_agent(self, role: str, seed: Optional[int]) -> None:
        self.role = role.upper()
        low = self.spec.lower()
        if self._is_dict_bot:
            from bindings.action_encoder import ActionEncoder  # type: ignore
            from bot.event_heavy_bot import EventHeavyBot  # type: ignore
            from bot.exploratory_bot import ExploratoryBot  # type: ignore
            from bot.heuristic_bot import HeuristicBot  # type: ignore
            from bot.strategic_bot import StrategicBot  # type: ignore

            self._action_encoder = ActionEncoder
            if low == "strategic":
                self._agent = StrategicBot(self.role, rng_seed=seed)
            elif low == "heuristic_bot":
                self._agent = HeuristicBot(self.role)
            elif low == "event_heavy":
                self._agent = EventHeavyBot(self.role, rng_seed=seed)
            elif low == "exploratory":
                self._agent = ExploratoryBot(self.role, rng_seed=seed)
            self.name = getattr(self._agent, "name", self.spec)
        else:
            from tools.lib.player_agent import load_agent  # type: ignore

            self._agent = load_agent(self.spec, device=self.device)
            if seed is not None and hasattr(self._agent, "reseed"):
                self._agent.reseed(int(seed))
            self.name = getattr(self._agent, "name", self.spec)

    def reset(self, role: str, seed: Optional[int] = None) -> None:
        self.role = role.upper()
        if self._is_dict_bot:
            self._build_agent(role=self.role, seed=seed)
        else:
            if hasattr(self._agent, "reset"):
                self._agent.reset()
            if seed is not None and hasattr(self._agent, "reseed"):
                self._agent.reseed(int(seed))

    def select_action(self, ds_state: Any, seat: int) -> int:
        ts = self.ts
        if self._is_dict_bot:
            d = ds_state.to_dict()
            action_dict = self._agent.select_action(d, d.get("legal_actions", {}))
            if action_dict is None:
                raise RuntimeError(f"DeepStruggle dict bot '{self.spec}' returned None")
            micro = ts.MicroAction(
                ts.DecisionType(int(action_dict["decision_type"])),
                int(action_dict["primary_id"]),
                int(action_dict["secondary_id"]),
                int(action_dict["flags"]),
            )
            return int(self._action_encoder.encode(ds_state, micro))
        player = ts.Player.US if seat == 0 else ts.Player.USSR
        return int(self._agent.select_action(ds_state, player, temperature=self.temperature))


class DinoBoardTSAgent:
    """Observer-mode DinoBoard agent (never sees ground-truth hidden state)."""

    def __init__(
        self,
        mode: str = "heuristic",
        *,
        selector: str = "rule_v1",
        model_path: str = "",
        belief_model_path: str = "",
        providers: Optional[List[str]] = None,
        config_profile: str = "mcts",
        simulations: Optional[int] = None,
        time_limit_ms: Optional[float] = None,
        world_cap: Optional[int] = None,
        c_puct: Optional[float] = None,
        fpu_reduction: Optional[float] = None,
        opponent_selection: Optional[str] = None,
        leaf_batch_size: Optional[int] = None,
        search: Optional[Dict[str, Any]] = None,
        temperature: float = 0.0,
        observer_seed_base: int = 0xD1A0B0A7,
    ) -> None:
        self.mode = mode.lower()
        self.selector = selector
        self.model_path = str(model_path or "")
        self.belief_model_path = str(belief_model_path or "")
        self.providers = list(providers or [])
        self.temperature = float(temperature)
        self.observer_seed_base = int(observer_seed_base)
        self.config_profile = config_profile

        cfg = self._load_search_defaults(config_profile)
        self.simulations = int(simulations if simulations is not None else cfg["simulations"])
        if time_limit_ms is not None:
            self.time_limit_ms = float(time_limit_ms)
        elif simulations is not None:
            self.time_limit_ms = 0.0
        else:
            self.time_limit_ms = float(cfg["time_limit_ms"])
        self.world_cap = int(world_cap if world_cap is not None else cfg["world_cap"])
        self.c_puct = float(c_puct if c_puct is not None else cfg["c_puct"])
        self.fpu_reduction = float(
            fpu_reduction if fpu_reduction is not None else cfg["fpu_reduction"]
        )
        self.opponent_selection = str(
            opponent_selection if opponent_selection is not None else cfg["opponent_selection"]
        )
        self.leaf_batch_size = int(
            leaf_batch_size if leaf_batch_size is not None else cfg["leaf_batch_size"]
        )
        self.search = dict(search if search is not None else cfg["search"])
        if self.mode == "mcts" and not self.model_path:
            raise ValueError("DinoBoardTSAgent(mode='mcts') requires model_path")

        self.seat: int = 0
        self.observer_session: Optional[eng.GameSession] = None
        self.name = (
            f"Dino-{self.selector}"
            if self.mode == "heuristic"
            else f"Dino-MCTS({Path(self.model_path).name})"
        )

    @staticmethod
    def _load_search_defaults(profile: str) -> Dict[str, Any]:
        if profile == "mcts":
            p = _TS_CONFIG_DIR / "mcts.json"
            raw = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            return {
                "simulations": int(raw.get("simulations", 600)),
                "time_limit_ms": 0.0,
                "world_cap": int(raw.get("world_cap", 64)),
                "c_puct": float(raw.get("c_puct", 1.4)),
                "fpu_reduction": float(raw.get("fpu_reduction", 0.2)),
                "opponent_selection": str(raw.get("opponent_selection", "mmd:0.20:4.0")),
                "leaf_batch_size": 16,
                "search": dict(raw.get("search", {})),
            }
        online_p = _TS_CONFIG_DIR / "online_search.json"
        online = json.loads(online_p.read_text(encoding="utf-8"))
        prof = online["profiles"][profile]
        return {
            "simulations": int(
                prof.get("simulation_ceiling", prof.get("simulations_3s", 36000))
            ),
            "time_limit_ms": float(prof.get("time_limit_ms", 0.0)),
            "world_cap": int(prof.get("world_cap", 64)),
            "c_puct": float(prof.get("c_puct", 1.4)),
            "fpu_reduction": float(prof.get("fpu_reduction", 0.2)),
            "opponent_selection": str(prof.get("opponent_selection", "mmd:0.20:4.0")),
            "leaf_batch_size": int(prof.get("cpu", {}).get("leaf_batch_size", 16)),
            "search": dict(prof.get("search", {})),
        }

    @classmethod
    def from_spec(cls, spec: str, **overrides: Any) -> "DinoBoardTSAgent":
        s = spec.strip()
        if s in ("rule_v1", "rule", "random"):
            return cls(mode="heuristic", selector=s, **overrides)
        if s.startswith("heuristic:"):
            sel = s.split(":", 1)[1] or "rule_v1"
            return cls(mode="heuristic", selector=sel, **overrides)
        if s.startswith("mcts:"):
            rest = s.split(":", 1)[1]
            # Support mcts:<pv_path> or mcts:<pv_path>|<belief_path>
            if "|" in rest:
                pv, bel = rest.split("|", 1)
            else:
                pv, bel = rest, ""
            return cls(
                mode="mcts",
                model_path=pv,
                belief_model_path=bel or overrides.pop("belief_model_path", ""),
                **overrides,
            )
        raise ValueError(f"Unknown DinoBoardTSAgent spec: {spec!r}")

    def reset(self, seat: int, init_obs: Dict[str, Any], game_seed: int = 0) -> None:
        self.seat = int(seat)
        # Observer session uses an independent seed, strictly isolated from gt_gs seed.
        obs_seed = (self.observer_seed_base ^ (int(game_seed) * 0x9E3779B1 + seat)) & 0xFFFFFFFF
        self.observer_session = eng.GameSession(
            "twilightstruggle",
            seed=obs_seed,
            model_path=self.model_path if self.mode == "mcts" else "",
            use_filter=False,
            belief_model_path=self.belief_model_path if self.mode == "mcts" else "",
            providers=self.providers if self.mode == "mcts" else [],
        )
        self.observer_session.apply_initial_observation(self.seat, init_obs)
        # In external_obs_mode_, apply_initial_observation leaves the observer's own
        # initial-seed viz=0 slots unmasked; in TS, sync_core_from_schema maps both
        # hand_secret[0] and hand_secret[1] into one shared card_locations[] array, so
        # stale 1s in opponent's viz=0 slots can collide with our own hand. Mask viz=0
        # slots to kPlaceholderInt8 (-1) once at reset, matching make_masked_state().
        opp = 1 - self.seat
        for idx in range(110):
            self.observer_session._force_write_field("hand_secret", [opp, idx], -1)
            self.observer_session._force_write_field("tehran_peek_secret", [opp, idx], -1)
            self.observer_session._force_write_field("deck_secret", [idx], -1)
        self.observer_session._force_write_field("headline_secret_card", [opp], -1)

    def observe(self, trace: Dict[str, Any]) -> None:
        if self.observer_session is None:
            raise RuntimeError("DinoBoardTSAgent.observe called before reset()")
        self.observer_session.apply_observation(
            int(trace["action"]), trace["events"], trace["public_snapshot"]
        )

    def select_action(self) -> int:
        if self.observer_session is None:
            raise RuntimeError("DinoBoardTSAgent.select_action called before reset()")
        if self.mode == "heuristic":
            res = self.observer_session.get_heuristic_action(self.selector, self.temperature)
            return int(res["action"])
        opp_sel, tau, shrink = _parse_opponent_mmd(self.opponent_selection)
        res = self.observer_session.get_ai_action(
            simulations=self.simulations,
            temperature=self.temperature,
            c_puct=self.c_puct,
            opponent_selection=opp_sel,
            world_cap=self.world_cap,
            fpu_reduction=self.fpu_reduction,
            time_limit_ms=self.time_limit_ms,
            leaf_batch_size=self.leaf_batch_size,
            search=self.search,
            opponent_mmd_tau=tau,
            opponent_mmd_shrink=shrink,
        )
        return int(res["action"])


def _ds_acting_seat(ts: Any, ds_state: Any) -> int:
    dec = ds_state.ctx().decision_player
    if dec == ts.Player.NONE:
        dec = ds_state.phasing_player
    if dec == ts.Player.US:
        return 0
    if dec == ts.Player.USSR:
        return 1
    return 0


def assert_engine_sync(
    gt_gs: eng.GameSession,
    ds_state: Any,
    ts: Any,
    *,
    seed: int = 0,
    ply: int = 0,
    check_countries: bool = True,
) -> None:
    """Assert 100% bit-level parity between DinoBoard GameSession and DeepStruggle GameState."""
    st = gt_gs.get_state_dict()
    ds_term = bool(ts.Engine.is_terminal(ds_state))
    assert bool(gt_gs.is_terminal) == ds_term, (
        f"is_terminal mismatch seed={seed} ply={ply}: dino={gt_gs.is_terminal} ds={ds_term}"
    )

    if not ds_term:
        leg_dino = gt_gs.get_legal_actions()
        mask_ds = ts.get_flat_action_mask(ds_state, False, False)
        leg_ds = [i for i in range(220) if mask_ds[i]]
        assert leg_dino == leg_ds, (
            f"legal_actions mismatch seed={seed} ply={ply}: dino={leg_dino} ds={leg_ds}"
        )
        ds_cp = _ds_acting_seat(ts, ds_state)
        assert int(st["current_player"]) == ds_cp, (
            f"current_player mismatch seed={seed} ply={ply}: dino={st['current_player']} ds={ds_cp}"
        )
    else:
        u = float(ts.Engine.get_terminal_utility(ds_state))
        ds_winner = 0 if u > 0.0 else (1 if u < 0.0 else -1)
        assert int(st["winner"]) == ds_winner, (
            f"winner mismatch seed={seed} ply={ply}: dino={st['winner']} ds={ds_winner}"
        )

    assert int(st["victory_points"]) == int(ds_state.victory_points), (
        f"vp mismatch seed={seed} ply={ply}: dino={st['victory_points']} ds={ds_state.victory_points}"
    )
    assert int(st["defcon"]) == int(ds_state.defcon), (
        f"defcon mismatch seed={seed} ply={ply}: dino={st['defcon']} ds={ds_state.defcon}"
    )
    assert int(st["us_mil_ops"]) == int(ds_state.us_mil_ops) and int(
        st["ussr_mil_ops"]
    ) == int(ds_state.ussr_mil_ops), f"mil_ops mismatch seed={seed} ply={ply}"
    assert int(st["us_space_track"]) == int(ds_state.us_space_track) and int(
        st["ussr_space_track"]
    ) == int(ds_state.ussr_space_track), f"space_track mismatch seed={seed} ply={ply}"
    assert int(st["turn"]) == int(ds_state.turn), f"turn mismatch seed={seed} ply={ply}"
    assert int(st["action_round"]) == int(ds_state.action_round), (
        f"action_round mismatch seed={seed} ply={ply}"
    )
    assert int(st["current_phase"]) == int(ds_state.current_phase), (
        f"phase mismatch seed={seed} ply={ply}: dino={st['current_phase']} ds={int(ds_state.current_phase)}"
    )
    assert int(st["china_card_holder"]) == int(ds_state.china_card_holder) and bool(
        st["china_card_playable"]
    ) == bool(ds_state.china_card_playable), f"china_card mismatch seed={seed} ply={ply}"

    if check_countries:
        c_us = st["countries_us"]
        c_ussr = st["countries_ussr"]
        for cid in range(84):
            cs = ds_state.get_country(cid)
            if c_us[cid] != cs.us_influence or c_ussr[cid] != cs.ussr_influence:
                raise AssertionError(
                    f"country[{cid}] mismatch seed={seed} ply={ply}: "
                    f"dino=({c_us[cid]},{c_ussr[cid]}) ds=({cs.us_influence},{cs.ussr_influence})"
                )

    us_cnt = 0
    ussr_cnt = 0
    deck_cnt = 0
    loc_us_u = ts.CardLocation.HAND_US_UNKNOWN
    loc_us_k = ts.CardLocation.HAND_US_KNOWN
    loc_ussr_u = ts.CardLocation.HAND_USSR_UNKNOWN
    loc_ussr_k = ts.CardLocation.HAND_USSR_KNOWN
    loc_deck = ts.CardLocation.DRAW_DECK
    for cid in range(1, 111):
        loc = ds_state.get_card_location(cid)
        if loc == loc_us_u or loc == loc_us_k:
            us_cnt += 1
        elif loc == loc_ussr_u or loc == loc_ussr_k:
            ussr_cnt += 1
        elif loc == loc_deck:
            deck_cnt += 1
    assert st["hand_counts"] == [us_cnt, ussr_cnt], (
        f"hand_counts mismatch seed={seed} ply={ply}: dino={st['hand_counts']} ds={[us_cnt, ussr_cnt]}"
    )
    assert int(st["draw_deck_count"]) == deck_cnt, (
        f"draw_deck_count mismatch seed={seed} ply={ply}: dino={st['draw_deck_count']} ds={deck_cnt}"
    )


def classify_win_reason(st: Dict[str, Any], ds_state: Any, ts: Any) -> str:
    if ds_state.has_flag(ts.EffectBits.EUROPE_CONTROL_WIN):
        return "europe_control"
    if ds_state.has_flag(ts.EffectBits.WARGAMES_END):
        return "wargames"
    if ds_state.has_flag(ts.EffectBits.HELD_SCORING_LOSS):
        return "held_scoring"
    if int(st["defcon"]) <= 1:
        return "defcon_suicide"
    if abs(int(st["victory_points"])) >= 20:
        return "20_vp"
    return "final_scoring"


def play_bridge_game(
    seed: int,
    dino_seat: int,
    dino_agent: DinoBoardTSAgent,
    ds_agent: DeepStruggleAdapter,
    *,
    verify_sync: bool = True,
    max_plies: int = 1500,
) -> Dict[str, Any]:
    """Play one complete Twilight Struggle game between DinoBoard (observer) and DeepStruggle."""
    ts = ds_agent.ts
    gt_gs = eng.GameSession("twilightstruggle", seed)
    ds_state = ts.GameState()
    ts.Engine.init_game(ds_state, seed)
    ts.Engine.auto_advance_step(ds_state)
    ds_state.rng_state = 0
    step_rng = MT19937_64(seed)

    dino_agent.reset(dino_seat, gt_gs.extract_initial_observation(dino_seat), game_seed=seed)
    ds_seat = 1 - dino_seat
    ds_agent.reset("US" if ds_seat == 0 else "USSR", seed=seed + 101 * (ds_seat + 1))

    plies = 0
    while not gt_gs.is_terminal:
        if plies >= max_plies:
            raise RuntimeError(f"Exceeded max_plies={max_plies} at seed={seed}")
        if verify_sync:
            assert_engine_sync(gt_gs, ds_state, ts, seed=seed, ply=plies)

        cp = int(gt_gs.current_player)
        if cp == dino_seat:
            action = dino_agent.select_action()
            gt_leg = gt_gs.get_legal_actions()
            assert action in gt_leg, (
                f"DinoBoard observer chose illegal action {action} at seed={seed} ply={plies}; legal={gt_leg}"
            )
        else:
            action = ds_agent.select_action(ds_state, ds_seat)

        trace = gt_gs.apply_action_with_trace(action, dino_seat)
        dino_agent.observe(trace)

        ds_state.rng_state = step_rng()
        ts.Engine.step_flat(ds_state, int(action), True, False, False)
        ds_state.rng_state = 0
        plies += 1

    if verify_sync:
        assert_engine_sync(gt_gs, ds_state, ts, seed=seed, ply=plies)

    st = gt_gs.get_state_dict()
    winner = int(st["winner"])
    vp = int(st["victory_points"])  # >0 US ahead, <0 USSR ahead
    dino_vp = vp if dino_seat == 0 else -vp
    win_reason = classify_win_reason(st, ds_state, ts)
    return {
        "seed": seed,
        "dino_seat": dino_seat,
        "winner": winner,
        "dino_won": winner == dino_seat,
        "ds_won": winner == ds_seat,
        "draw": winner == -1,
        "victory_points": vp,
        "dino_vp": dino_vp,
        "turn": int(st["turn"]),
        "plies": plies,
        "win_reason": win_reason,
    }


def _elo_diff(win_rate: float) -> float:
    p = min(max(win_rate, 1e-4), 1.0 - 1e-4)
    return -400.0 * math.log10((1.0 / p) - 1.0)


def run_paired_arena(
    num_pairs: int,
    base_seed: int,
    dino_spec: Union[str, DinoBoardTSAgent],
    ds_spec: str,
    *,
    verify_sync: bool = True,
    dino_overrides: Optional[Dict[str, Any]] = None,
    ds_device: str = "cpu",
    ds_temperature: float = 0.0,
    deepstruggle_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run paired duplicate A-B-B-A matches (Game 1: Dino=US, Game 2: Dino=USSR per seed)."""
    dino_agent = (
        dino_spec
        if isinstance(dino_spec, DinoBoardTSAgent)
        else DinoBoardTSAgent.from_spec(dino_spec, **(dino_overrides or {}))
    )
    ds_agent = DeepStruggleAdapter(
        ds_spec,
        role="USSR",
        device=ds_device,
        temperature=ds_temperature,
        deepstruggle_root=deepstruggle_root,
    )

    games: List[Dict[str, Any]] = []
    win_reasons: Dict[str, int] = {k: 0 for k in WIN_REASON_LABELS}
    dino_wins = 0
    ds_wins = 0
    draws = 0
    us_wins = 0
    ussr_wins = 0
    dino_as_us_wins = 0
    dino_as_ussr_wins = 0
    total_dino_vp = 0
    total_plies = 0

    for pair_idx in range(num_pairs):
        seed = int(base_seed + pair_idx)
        for dino_seat in (0, 1):
            res = play_bridge_game(
                seed, dino_seat, dino_agent, ds_agent, verify_sync=verify_sync
            )
            games.append(res)
            total_dino_vp += res["dino_vp"]
            total_plies += res["plies"]
            reason = res["win_reason"]
            win_reasons[reason] = win_reasons.get(reason, 0) + 1
            if res["winner"] == 0:
                us_wins += 1
            elif res["winner"] == 1:
                ussr_wins += 1
            if res["dino_won"]:
                dino_wins += 1
                if dino_seat == 0:
                    dino_as_us_wins += 1
                else:
                    dino_as_ussr_wins += 1
            elif res["ds_won"]:
                ds_wins += 1
            else:
                draws += 1

    total_games = len(games)
    dino_score = (dino_wins + 0.5 * draws) / max(1, total_games)
    return {
        "num_pairs": num_pairs,
        "games": total_games,
        "dino_name": dino_agent.name,
        "ds_name": ds_agent.name,
        "dino_wins": dino_wins,
        "ds_wins": ds_wins,
        "draws": draws,
        "dino_win_rate": dino_score,
        "elo_diff": _elo_diff(dino_score),
        "us_wins": us_wins,
        "ussr_wins": ussr_wins,
        "us_win_rate": us_wins / max(1, total_games),
        "ussr_win_rate": ussr_wins / max(1, total_games),
        "dino_as_us_wins": dino_as_us_wins,
        "dino_as_ussr_wins": dino_as_ussr_wins,
        "avg_dino_vp": total_dino_vp / max(1, total_games),
        "avg_plies": total_plies / max(1, total_games),
        "win_reasons": win_reasons,
        "divergences": 0,
        "results": games,
    }
