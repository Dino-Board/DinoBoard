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
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

SAMPLING_MODES = ("quality", "uniform")
_STEP_RE = re.compile(r"model_step_(\d+)\.onnx$")


@dataclass(frozen=True)
class PoolConfig:
    sampling: str = "quality"
    window: float = 1.0
    learning_rate: float = 0.01
    uniform_mix: float = 0.1
    max_distinct: int = 3
    max_size: int | None = None
    target_score: float = 0.0


def parse_pool_config(train_cfg: dict, max_distinct: int) -> PoolConfig:
    """`training.opponent_pool_*` keys; only meaningful with the pool enabled."""
    keys = (
        "opponent_pool_sampling",
        "opponent_pool_window",
        "opponent_pool_quality_lr",
        "opponent_pool_uniform_mix",
        "opponent_pool_size",
        "opponent_pool_target_score",
    )
    if not train_cfg.get("opponent_pool_enabled", False):
        given = [k for k in keys if k in train_cfg]
        if given:
            raise ValueError(f"training.{given[0]} needs opponent_pool_enabled: true")
    raw_max_size = train_cfg.get("opponent_pool_size")
    if isinstance(raw_max_size, bool):
        raise ValueError(f"training.opponent_pool_size must be int >= 1, got {raw_max_size!r}")
    max_size = None if raw_max_size is None else int(raw_max_size)
    cfg = PoolConfig(
        sampling=str(train_cfg.get("opponent_pool_sampling", "quality")),
        window=float(train_cfg.get("opponent_pool_window", 1.0)),
        learning_rate=float(train_cfg.get("opponent_pool_quality_lr", 0.01)),
        uniform_mix=float(train_cfg.get("opponent_pool_uniform_mix", 0.1)),
        max_distinct=int(max_distinct),
        max_size=max_size,
        target_score=float(train_cfg.get("opponent_pool_target_score", 0.0)),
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


class OpponentPool:
    def __init__(
        self,
        cfg: PoolConfig,
        state: dict[str, Any] | None = None,
        *,
        max_size: int | None = None,
        target_score: float | None = None,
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

    def state(self) -> dict[str, Any]:
        return {
            "scores": self.scores,
            "max_size": self.cfg.max_size,
            "target_score": self.cfg.target_score,
        }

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

    def select(self, pool_paths: list[tuple[str, str]], step: int,
               rng: np.random.Generator) -> Selection:
        cands = self.candidates(pool_paths, step)
        k = self.cfg.max_distinct
        if self.cfg.sampling == "uniform" or not cands:
            return Selection(paths=cands, pool_size=len(cands))
        p = self.probabilities(cands)
        names = [Path(pv).name for pv, _ in cands]
        if len(cands) <= k:
            picked = list(range(len(cands)))
            inclusion = np.ones(len(cands))
        else:
            # k draws with replacement: inclusion = 1 - (1 - p)^k exactly.
            picked = sorted(set(rng.choice(len(cands), size=k, p=p).tolist()))
            inclusion = 1.0 - (1.0 - p) ** k
        return Selection(
            paths=[cands[i] for i in picked],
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
        if self.cfg.sampling == "quality" and weight > 0.0 and selection.pool_size > 0:
            top = max(self.scores.values(), default=0.0)
            for name, n in games.items():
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
        parts.append(f"step_{checkpoint_step(name):05d}{prob} {s:g}/{n}")
    return ", ".join(parts)
