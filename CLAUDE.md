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
7. **Choose search & `world_cap` empirically (respecting Gumbel `c_scale` & `K ∝ √sims` rules)** — for search-free on-policy training, prefer `klent` (`combo + Muon`, optional `cpo` + `symmetry_augmentation`). For periodic training eval, use zero-tuning `puct (c_puct=1.4, fpu_reduction=0.2, world_cap ≈ √S_bench)` (200 games / 12h ≈ 1% compute). For AlphaZero self-play, prefer `training.target_replay_ratio` (`< 1.0`, e.g. `0.8`, auto-scaling batches under `playout_cap`) and benchmark `gumbel` / `turn_gumbel` vs `puct` + `world_cap` via `scripts/search_arena.py` at the target simulation budget (never `world_cap=1` on stochastic games; scale `world_cap` roughly as `K ∝ √sims`, and keep low-sim training `gumbel_c_scale ≈ 1.0` to prevent entropy collapse). Built-in web play (`games/<game>/config/web.json`) MUST stay on stable, single-leaf `simulations: 100` plain `PUCT` (`search: {}`, no parallel slice batching). For high-sim online deployment (`3.0s/move`), default to plain `gumbel` (`gumbel_batch_slices: true`, universal scale anchor `gumbel_c_scale ≈ 1.0`, avoiding `turn_dag_share: true`), tuned at `1.0s` (`c → m → w`) and verified at `3.0s` against `puct (c_puct=1.4)`. See `docs/TRAINING_ALGORITHMS.md` and `new-game-playbook`.
8. **Every game records optimal online `3.0s` search parameters in `games/<game>/config/online_search.json` (and ships weights in `games/<game>/model/`)** — sync production weights to `games/<game>/model/{<variant>_2p.onnx, fp16/<variant>_2p.onnx, <variant>_belief_2p.onnx, fp16/<variant>_belief_2p.onnx}` (keeping `mtime(fp16) >= mtime(fp32)` and no `.bak` files in git) and record every game's optimal `3.0s` online search parameters (including per-model profiles, GPU/CPU `leaf_batch_size` and `sims_per_sec`, `world_cap`, `c_puct`, `search`, and endgame/tail-solver switches) in `games/<game>/config/online_search.json` (validated by `tests/framework/test_online_search_config.py`). Keep `config/web.json` strictly on lightweight `100`-sim single-leaf `PUCT` (`search: {}`). See `docs/INFERENCE_OPTIMIZATION.md` Section 4.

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
