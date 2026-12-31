"""Which past checkpoints the latest model plays in the pool share of selfplay.

`uniform`: every checkpoint in the window is equally likely; the engine draws
`max_distinct` of them each step.

`quality` (OpenAI Five, Berner et al. 2019, appendix N): each checkpoint has a
score q and a step's opponents are drawn from softmax(q), mixed with
`uniform_mix` of the uniform distribution. A new checkpoint enters at the
highest score in the pool and loses score whenever the latest model beats it in
a pool game (above `target_score`), so checkpoints the latest model has
outgrown fade from the draw while ones it still loses to keep or recover their
share (clamped at the pool's top score). The pool games' own outcomes drive
this: no evaluation games are added.

Pinned models (`opponent_pool_pinned_models`) allocate a fixed fraction `prob` of
the non-self pool slice to explicit specialist / anchor checkpoints (never
evicted by `opponent_pool_size`), with the remaining `1 - sum(prob)` distributed
across dynamic historical checkpoints.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

SAMPLING_MODES = ("quality", "uniform")
SEAT_INGEST_MODES = ("none", "win_policy_all_value", "full_pv", "value_only")
_STEP_RE = re.compile(r"model_step_(\d+)\.onnx$")


@dataclass(frozen=True)
class PinnedModel:
    model: str
    prob: float
    belief: str | None = None


@dataclass(frozen=True)
class SeatIngestConfig:
    mode: str = "none"
    patterns: tuple[str, ...] = ()
    win_margin: float = 0.0


@dataclass(frozen=True)
class PoolConfig:
    sampling: str = "quality"
    window: float = 1.0
    learning_rate: float = 0.01
    uniform_mix: float = 0.1
    max_distinct: int = 3
    max_size: int | None = None
    target_score: float = 0.0
    pinned_models: tuple[PinnedModel, ...] = ()
    seat_ingest: SeatIngestConfig = SeatIngestConfig()


def parse_pinned_models(raw_pinned: Any) -> tuple[PinnedModel, ...]:
    """Validate and parse `training.opponent_pool_pinned_models`."""
    if raw_pinned is None:
        return ()
    if not isinstance(raw_pinned, list):
        raise ValueError(
            f"training.opponent_pool_pinned_models must be a list, got {raw_pinned!r}"
        )
    parsed: list[PinnedModel] = []
    total_prob = 0.0
    for i, entry in enumerate(raw_pinned):
        if not isinstance(entry, dict):
            raise ValueError(
                f"training.opponent_pool_pinned_models[{i}] must be a dict, got {entry!r}"
            )
        model = entry.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                f"training.opponent_pool_pinned_models[{i}] must have a non-empty string 'model', "
                f"got {entry!r}"
            )
        if "prob" not in entry:
            raise ValueError(
                f"training.opponent_pool_pinned_models[{i}] must specify 'prob', got {entry!r}"
            )
        raw_prob = entry["prob"]
        if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
            raise ValueError(
                f"training.opponent_pool_pinned_models[{i}].prob must be a number in (0, 1], "
                f"got {raw_prob!r}"
            )
        prob = float(raw_prob)
        if not math.isfinite(prob) or not (0.0 < prob <= 1.0):
            raise ValueError(
                f"training.opponent_pool_pinned_models[{i}].prob must be in (0, 1], got {prob}"
            )
        raw_belief = entry.get("belief")
        if raw_belief is not None:
            if not isinstance(raw_belief, str):
                raise ValueError(
                    f"training.opponent_pool_pinned_models[{i}].belief must be a string, "
                    f"got {raw_belief!r}"
                )
            belief = raw_belief.strip() or None
        else:
            belief = None
        total_prob += prob
        parsed.append(PinnedModel(model=model.strip(), prob=prob, belief=belief))
    if total_prob > 1.0 + 1e-9:
        raise ValueError(
            f"training.opponent_pool_pinned_models sum of probs ({total_prob:.6f}) must be <= 1.0"
        )
    return tuple(parsed)


def _default_pinned_patterns(pinned_models: tuple[PinnedModel, ...]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (Path(p.model).stem or Path(p.model).name)
            for p in pinned_models
        )
    )


def _validate_pattern_list(raw_patterns: Any, key_name: str) -> tuple[str, ...]:
    if not isinstance(raw_patterns, (list, tuple)) or not all(
        isinstance(x, str) and bool(x) for x in raw_patterns
    ):
        raise ValueError(
            f"training.{key_name} must be a list of non-empty strings, got {raw_patterns!r}"
        )
    return tuple(raw_patterns)


def parse_seat_ingest_config(
    train_cfg: dict,
    pinned_models: tuple[PinnedModel, ...] = (),
) -> SeatIngestConfig:
    """Parse `opponent_pool_seat_ingest` (or legacy `opponent_pool_value_only_patterns`)."""
    raw_vo = train_cfg.get("opponent_pool_value_only_patterns")
    if raw_vo is not None:
        vo_patterns = _validate_pattern_list(raw_vo, "opponent_pool_value_only_patterns")
    else:
        vo_patterns = None

    raw_ingest = train_cfg.get("opponent_pool_seat_ingest")
    if raw_ingest is None:
        if vo_patterns is not None:
            return SeatIngestConfig(mode="value_only", patterns=vo_patterns, win_margin=0.0)
        return SeatIngestConfig(mode="none", patterns=(), win_margin=0.0)

    if isinstance(raw_ingest, str):
        mode = raw_ingest.strip()
        if mode not in SEAT_INGEST_MODES:
            raise ValueError(
                f"training.opponent_pool_seat_ingest must be one of {SEAT_INGEST_MODES}, "
                f"got {raw_ingest!r}"
            )
        if mode == "none":
            return SeatIngestConfig(mode="none", patterns=(), win_margin=0.0)
        patterns = _default_pinned_patterns(pinned_models)
        if not patterns:
            raise ValueError(
                f"training.opponent_pool_seat_ingest={mode!r} without explicit patterns "
                f"requires non-empty training.opponent_pool_pinned_models"
            )
        return SeatIngestConfig(mode=mode, patterns=patterns, win_margin=0.0)

    if isinstance(raw_ingest, dict):
        raw_mode = raw_ingest.get("mode")
        if not isinstance(raw_mode, str) or raw_mode.strip() not in SEAT_INGEST_MODES:
            raise ValueError(
                f"training.opponent_pool_seat_ingest.mode must be one of {SEAT_INGEST_MODES}, "
                f"got {raw_mode!r}"
            )
        mode = raw_mode.strip()
        raw_margin = raw_ingest.get("win_margin", 0.0)
        if isinstance(raw_margin, bool) or not isinstance(raw_margin, (int, float)):
            raise ValueError(
                f"training.opponent_pool_seat_ingest.win_margin must be a finite number, "
                f"got {raw_margin!r}"
            )
        win_margin = float(raw_margin)
        if not math.isfinite(win_margin):
            raise ValueError(
                f"training.opponent_pool_seat_ingest.win_margin must be finite, got {win_margin}"
            )
        raw_patterns = raw_ingest.get("patterns")
        if mode == "none":
            patterns = (
                _validate_pattern_list(raw_patterns, "opponent_pool_seat_ingest.patterns")
                if raw_patterns is not None else ()
            )
            return SeatIngestConfig(mode="none", patterns=patterns, win_margin=win_margin)
        if raw_patterns is None:
            patterns = _default_pinned_patterns(pinned_models)
            if not patterns:
                raise ValueError(
                    f"training.opponent_pool_seat_ingest.mode={mode!r} requires non-empty "
                    f"patterns or training.opponent_pool_pinned_models"
                )
        else:
            patterns = _validate_pattern_list(raw_patterns, "opponent_pool_seat_ingest.patterns")
            if not patterns:
                raise ValueError(
                    f"training.opponent_pool_seat_ingest.patterns must be non-empty when "
                    f"mode={mode!r}"
                )
        return SeatIngestConfig(mode=mode, patterns=patterns, win_margin=win_margin)

    raise ValueError(
        f"training.opponent_pool_seat_ingest must be a mode string or dict, got {raw_ingest!r}"
    )


def parse_pool_config(train_cfg: dict, max_distinct: int) -> PoolConfig:
    """`training.opponent_pool_*` keys; only meaningful with the pool enabled."""
    keys = (
        "opponent_pool_sampling",
        "opponent_pool_window",
        "opponent_pool_quality_lr",
        "opponent_pool_uniform_mix",
        "opponent_pool_size",
        "opponent_pool_target_score",
        "opponent_pool_pinned_models",
        "opponent_pool_seat_ingest",
        "opponent_pool_value_only_patterns",
    )
    if not train_cfg.get("opponent_pool_enabled", False):
        given = [k for k in keys if k in train_cfg]
        if given:
            raise ValueError(f"training.{given[0]} needs opponent_pool_enabled: true")
    raw_max_size = train_cfg.get("opponent_pool_size")
    if isinstance(raw_max_size, bool):
        raise ValueError(f"training.opponent_pool_size must be int >= 1, got {raw_max_size!r}")
    max_size = None if raw_max_size is None else int(raw_max_size)
    pinned_models = parse_pinned_models(train_cfg.get("opponent_pool_pinned_models"))
    seat_ingest = parse_seat_ingest_config(train_cfg, pinned_models)
    cfg = PoolConfig(
        sampling=str(train_cfg.get("opponent_pool_sampling", "quality")),
        window=float(train_cfg.get("opponent_pool_window", 1.0)),
        learning_rate=float(train_cfg.get("opponent_pool_quality_lr", 0.01)),
        uniform_mix=float(train_cfg.get("opponent_pool_uniform_mix", 0.1)),
        max_distinct=int(max_distinct),
        max_size=max_size,
        target_score=float(train_cfg.get("opponent_pool_target_score", 0.0)),
        pinned_models=pinned_models,
        seat_ingest=seat_ingest,
    )
    if cfg.sampling not in SAMPLING_MODES:
        raise ValueError(f"training.opponent_pool_sampling must be one of {SAMPLING_MODES}, "
                         f"got {cfg.sampling!r}")
    if not 0.0 < cfg.window <= 1.0:
        raise ValueError(f"training.opponent_pool_window must be in (0, 1], got {cfg.window}")
    if cfg.learning_rate <= 0.0:
        raise ValueError(f"training.opponent_pool_quality_lr must be > 0, got {cfg.learning_rate}")
    if not 0.0 <= cfg.uniform_mix <= 1.0:
        raise ValueError(f"training.opponent_pool_uniform_mix must be in [0, 1], got {cfg.uniform_mix}")
    if cfg.max_distinct < 1:
        raise ValueError(f"opponent_pool_max_distinct must be >= 1, got {cfg.max_distinct}")
    if cfg.max_size is not None and cfg.max_size < 1:
        raise ValueError(f"training.opponent_pool_size must be >= 1, got {cfg.max_size}")
    if not 0.0 <= cfg.target_score <= 1.0:
        raise ValueError(
            f"training.opponent_pool_target_score must be in [0, 1], got {cfg.target_score}"
        )
    return cfg


def checkpoint_step(path: str) -> int:
    m = _STEP_RE.search(Path(path).name)
    if m is None:
        raise ValueError(f"not a model_step_*.onnx checkpoint: {path}")
    return int(m.group(1))


@dataclass
class Selection:
    """A step's opponents. `inclusion[name]` is the chance the draw picked that
    checkpoint (quality mode), which the score update divides by."""
    paths: list[tuple[str, str]]
    pool_size: int
    probs: dict[str, float] = field(default_factory=dict)
    inclusion: dict[str, float] = field(default_factory=dict)


def _resolve_file_path(raw_path: str, models_dir: Path | None) -> str | None:
    p = Path(raw_path)
    if p.exists():
        return str(p.resolve())
    if not p.is_absolute() and models_dir is not None:
        cand = models_dir / p
        if cand.exists():
            return str(cand.resolve())
    return None


def _pick_pinned_subset(
    avail_pinned: list[tuple[str, str, float]],
    max_k: int,
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    """Pick from available pinned models according to normalized probabilities."""
    if not avail_pinned:
        return []
    if len(avail_pinned) == 1:
        return [(avail_pinned[0][0], avail_pinned[0][1])]
    probs = np.array([p for _, _, p in avail_pinned], dtype=np.float64)
    probs /= probs.sum()
    if len(avail_pinned) <= max_k and np.allclose(probs, probs[0], atol=1e-9):
        return [(pv, bp) for pv, bp, _ in avail_pinned]
    idx = int(rng.choice(len(avail_pinned), p=probs))
    return [(avail_pinned[idx][0], avail_pinned[idx][1])]


class OpponentPool:
    def __init__(
        self,
        cfg: PoolConfig,
        state: dict[str, Any] | None = None,
        *,
        max_size: int | None = None,
        target_score: float | None = None,
        models_dir: Path | str | None = None,
        belief_enabled: bool = False,
    ):
        if max_size is not None:
            if isinstance(max_size, bool) or max_size < 1:
                raise ValueError(f"training.opponent_pool_size must be >= 1, got {max_size}")
            cfg = replace(cfg, max_size=int(max_size))
        if target_score is not None:
            if not 0.0 <= target_score <= 1.0:
                raise ValueError(
                    f"training.opponent_pool_target_score must be in [0, 1], got {target_score}"
                )
            cfg = replace(cfg, target_score=float(target_score))
        self.cfg = cfg
        self.scores: dict[str, float] = dict((state or {}).get("scores", {}))
        self.models_dir: Path | None = Path(models_dir) if models_dir is not None else None
        self.belief_enabled: bool = bool(belief_enabled)

    def state(self) -> dict[str, Any]:
        return {
            "scores": self.scores,
            "max_size": self.cfg.max_size,
            "target_score": self.cfg.target_score,
        }

    def resolve_pinned_models(
        self,
        *,
        models_dir: Path | str | None = None,
        belief_enabled: bool | None = None,
    ) -> list[tuple[str, str, float]]:
        """Resolve existing pinned `(model_path, belief_path, prob)` entries."""
        mdir = Path(models_dir) if models_dir is not None else self.models_dir
        b_on = self.belief_enabled if belief_enabled is None else bool(belief_enabled)
        resolved: list[tuple[str, str, float]] = []
        for pm in self.cfg.pinned_models:
            pv = _resolve_file_path(pm.model, mdir)
            if pv is None:
                continue
            if pm.belief is not None:
                bp = _resolve_file_path(pm.belief, mdir) or ""
            elif b_on and mdir is not None:
                bp = ""
                for candidate in ("belief_latest.onnx", "belief_init.onnx"):
                    cand = mdir / candidate
                    if cand.exists():
                        bp = str(cand.resolve())
                        break
            else:
                bp = ""
            resolved.append((pv, bp, pm.prob))
        return resolved

    def candidates(self, pool_paths: list[tuple[str, str]], step: int) -> list[tuple[str, str]]:
        """Checkpoints inside the window (capped to `max_size` most recent),
        enrolling new ones at the top score."""
        pool_paths = [pb for pb in pool_paths if _STEP_RE.search(Path(pb[0]).name) is not None]
        if not pool_paths:
            self.scores = {}
            return []
        present = {Path(pv).name for pv, _ in pool_paths}
        self.scores = {n: q for n, q in self.scores.items() if n in present}
        top = max(self.scores.values(), default=0.0)
        for pv, _ in pool_paths:
            self.scores.setdefault(Path(pv).name, top)
        ordered = sorted(pool_paths, key=lambda pb: checkpoint_step(pb[0]))
        oldest = (1.0 - self.cfg.window) * step
        kept = [pb for pb in ordered if checkpoint_step(pb[0]) >= oldest] or ordered[-1:]
        if self.cfg.max_size is not None and len(kept) > self.cfg.max_size:
            kept = kept[-self.cfg.max_size:]
        return kept

    def probabilities(self, cands: list[tuple[str, str]]) -> np.ndarray:
        q = np.array([self.scores[Path(pv).name] for pv, _ in cands], dtype=np.float64)
        p = np.exp(q - q.max())
        p /= p.sum()
        return (1.0 - self.cfg.uniform_mix) * p + self.cfg.uniform_mix / len(cands)

    def select(
        self,
        pool_paths: list[tuple[str, str]],
        step: int,
        rng: np.random.Generator,
        *,
        models_dir: Path | str | None = None,
        belief_enabled: bool | None = None,
    ) -> Selection:
        cands = self.candidates(pool_paths, step)
        k = self.cfg.max_distinct
        avail_pinned = self.resolve_pinned_models(
            models_dir=models_dir, belief_enabled=belief_enabled
        )
        chosen_pinned: list[tuple[str, str]] = []
        if not avail_pinned:
            k_hist = k
        elif not cands:
            chosen_pinned = _pick_pinned_subset(avail_pinned, k, rng)
            k_hist = 0
        else:
            sum_pin = sum(p for _, _, p in avail_pinned)
            if sum_pin >= 1.0 - 1e-9:
                chosen_pinned = _pick_pinned_subset(avail_pinned, k, rng)
                k_hist = 0
            elif len(avail_pinned) <= k and all(p * k <= 1.0 + 1e-9 for _, _, p in avail_pinned):
                chosen_pinned = [
                    (pv, bp)
                    for pv, bp, p in avail_pinned
                    if p * k >= 1.0 or rng.random() < p * k
                ]
                k_hist = k - len(chosen_pinned)
            elif len(avail_pinned) == 1:
                pv, bp, p = avail_pinned[0]
                m_low = max(1, int(math.floor(1.0 / p)))
                m_high = min(k, m_low + 1)
                if m_low == m_high:
                    total_slots = m_low
                else:
                    q = (p - 1.0 / m_high) / (1.0 / m_low - 1.0 / m_high)
                    total_slots = m_low if rng.random() < q else m_high
                chosen_pinned = [(pv, bp)]
                k_hist = max(0, total_slots - 1)
            else:
                if rng.random() < sum_pin:
                    chosen_pinned = _pick_pinned_subset(avail_pinned, 1, rng)
                    k_hist = 0
                else:
                    k_hist = k

        if k_hist <= 0 or not cands:
            return Selection(paths=list(chosen_pinned), pool_size=len(cands))
        if self.cfg.sampling == "uniform":
            if not avail_pinned:
                return Selection(paths=list(cands), pool_size=len(cands))
            if len(cands) <= k_hist:
                picked = list(range(len(cands)))
            else:
                picked = sorted(rng.choice(len(cands), size=k_hist, replace=False).tolist())
            return Selection(
                paths=[cands[i] for i in picked] + chosen_pinned,
                pool_size=len(cands),
            )
        p = self.probabilities(cands)
        names = [Path(pv).name for pv, _ in cands]
        if len(cands) <= k_hist:
            picked = list(range(len(cands)))
            inclusion = np.ones(len(cands))
        else:
            # k_hist draws with replacement: inclusion = 1 - (1 - p)^k_hist exactly.
            picked = sorted(set(rng.choice(len(cands), size=k_hist, p=p).tolist()))
            inclusion = 1.0 - (1.0 - p) ** k_hist
        return Selection(
            paths=[cands[i] for i in picked] + chosen_pinned,
            pool_size=len(cands),
            probs={names[i]: float(p[i]) for i in range(len(cands))},
            inclusion={names[i]: float(inclusion[i]) for i in picked},
        )

    def update(self, selection: Selection, episodes: list[dict[str, Any]],
               weight: float = 1.0) -> dict[str, tuple[int, float]]:
        """Score the latest model's pool games and, in quality mode, lower each
        opponent by weight * lr * G * (score_rate - target_score) / (N * inclusion),
        clamped above at the pool's current top score: G pool games, N checkpoints
        in the candidate window. When `target_score == 0.0`, its expectation over
        the draw equals the per-game rule q -= lr / (N p) on every win; when
        `target_score > 0`, tough opponents against whom the learner scores below
        `target_score` recover back toward `top`.

        A game scores (z + 1) / 2 from the latest seat's terminal value z: with
        two players 1 for a win, 0 for a loss, 1/2 for a draw; with more, it
        follows the game's own outcome (loser-pays games reward not losing).

        Returns {checkpoint name: (games, latest's score)}."""
        games: dict[str, int] = defaultdict(int)
        score: dict[str, float] = defaultdict(float)
        for ep in episodes:
            opp = ep.get("pool_opponent")
            if not opp:
                continue
            name = Path(opp).name
            games[name] += 1
            z = ep["terminal_z_values"]
            score[name] += 0.5 if not z else min(1.0, max(0.0, (z[ep["latest_seat"]] + 1.0) / 2.0))
        total = sum(games.values())
        pinned_names = {Path(pm.model).name for pm in self.cfg.pinned_models}
        if self.cfg.sampling == "quality" and weight > 0.0 and selection.pool_size > 0:
            top = max(self.scores.values(), default=0.0)
            for name, n in games.items():
                if name in pinned_names:
                    continue
                if name not in selection.inclusion:
                    raise ValueError(f"pool game against {name}, which this step did not draw")
                delta = (
                    weight
                    * self.cfg.learning_rate
                    * total
                    * ((score[name] / n) - self.cfg.target_score)
                    / (selection.pool_size * selection.inclusion[name])
                )
                self.scores[name] = min(top, self.scores[name] - delta)
        return {name: (games[name], score[name]) for name in sorted(games)}


def format_pool_step(selection: Selection, results: dict[str, tuple[int, float]]) -> str:
    """`step_01750 p=0.21 14/20` per opponent played this step."""
    parts = []
    for name, (n, s) in results.items():
        p = selection.probs.get(name)
        prob = f" p={p:.2f}" if p is not None else ""
        label = f"step_{checkpoint_step(name):05d}" if _STEP_RE.search(name) else Path(name).stem
        parts.append(f"{label}{prob} {s:g}/{n}")
    return ", ".join(parts)
