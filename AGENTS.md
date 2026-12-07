# DinoBoard — AI Work Instructions

## Before you start

Use the `/onboarding` skill before any non-trivial task.

## Hard rules

1. **No fallback** — fail immediately with throw; never `catch(...){return false;}`, `dict.get(key, default)`, or swallow errors. Use `dict["key"]`, not `.get()`.
2. **No Python rewrite of C++** — selfplay/eval/arena/MCTS/tail solver are all C++. Expose to Python via pybind11.
3. **AI must not read hidden info** — the framework structurally prevents AI decision paths from seeing other players' private data. There is no interface to pass ground-truth state to the AI. See `ALGORITHM_OVERVIEW.md`.
4. **GIL release** — heavy pybind11 work (MCTS / ONNX) must use `py::gil_scoped_release`.
5. **Training is config-driven** — `game.json` + `mcts.json` + `train.json` + `heuristic.json` + optional `belief.json`. Tune parameters without code changes. Self-play loss not decreasing is normal (opponents also get stronger).
6. **NEVER add `TD(λ)` / bootstrapped `V_search` value targets** — episodic board games (60–150+ plies) MUST always train the value head on pure terminal outcomes `z`. `value_target_td_lambda` was removed after causing severe bootstrap value collapse (opening plies receive `<0.1%` terminal weight; logged `v_loss` drops while real held-out MSE/correlation degrade). See `docs/EXTENDING_NETWORK_AND_SEARCH.md`.
7. **Training self-play MUST use PUCT with `world_cap`, NOT Gumbel** — all AlphaZero self-play training runs must use standard PUCT (`dirichlet_shaped: true`, `root_policy_temperature`, `playout_cap`, plus an appropriate `world_cap` — e.g. `100–300` or `0` for public stochastic games, `100–150` / `128` aligned to `kBeliefSamples` for belief-net games; never `world_cap=1` on stochastic games). Do **not** use `selfplay_search.algorithm: "gumbel"` for training (Gumbel is kept in the engine for optional inference/benchmarking only). See `docs/experiments/gumbel_worldcap_q_fluctuation/`.

## Task routing (use the corresponding skill)

| Task | Skill |
|------|-------|
| Add new game (state/rules/schema) | `/game-rules` |
| Add new game (encoder/tracker/registration/tests) | `/game-ai` |
| Config files | `/game-config` |
| Test acceptance | `/game-test` |
| Web frontend | `/web-dev` |
| Training hyperparameters / diagnose training | `/training` |
| Add custom network / pluggable search algorithm | Read `docs/EXTENDING_NETWORK_AND_SEARCH.md` |
| Modify MCTS / framework | Read `ALGORITHM_OVERVIEW.md` and `docs/EXTENDING_NETWORK_AND_SEARCH.md` first |

## After code changes

```bash
python3 setup.py build_ext --inplace
python3 scripts/run_tests.py -j 8
```
