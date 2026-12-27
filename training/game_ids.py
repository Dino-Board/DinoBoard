"""Game id variants. A registered id is <base>[_<side>|_bga][_tok|_rtok][_<N>p]: board side (`_a`),
Board Game Arena's maps only (`_bga`, Ark Nova), token encoder (`_tok`; `_rtok` with tokens for the
scoring regions), player count (`_3p`). Variants share the base game's configs and model folder."""
from __future__ import annotations

import re

_VARIANT_RE = re.compile(
    r"(_v\d+(?:_fix)?)?(_bga|_mw|_1st|_2019|_mix|_base|_pantheon|_agora|_pa|_alpine|_woodland|_both|_bird|_snake|_a_pulse|_pulse|_[a-z])?(_[rv]?tok)?(_v\d+(?:_fix)?)?(_\d+p)?(_2v2)?$"
)


def base_game_id(game_id: str) -> str:
    """'splendor_tok' -> 'splendor', 'harmonies_a_3p' -> 'harmonies', 'azul' -> 'azul'."""
    return _VARIANT_RE.sub("", game_id)


def is_team_2v2_game(game_id: str) -> bool:
    """Return True for 4-player partnership 2v2 variants (seats 0&2 vs 1&3)."""
    return game_id.endswith("_2v2") or "_2v2_" in game_id
