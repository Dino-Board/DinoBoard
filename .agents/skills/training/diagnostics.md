# Training Diagnostics

Symptom-to-cause checklist, concurrent inference setup, config principles, and known training BUGs.

---

## Diagnostic Checklist

| # | Symptom | Likely Cause | Fix |
|---|---------|-------------|-----|
| 1 | Self-play loss not decreasing | Normal -- opponent also improves | Not a bug. Monitor eval win-rate instead. |
| 2 | Eval win-rate drops after initially rising | Learning rate too high causing catastrophic forgetting | Reduce lr or use cosine schedule with lower lr_min |
| 3 | Training loss NaN | Learning rate too high, or batch_size too small | Halve lr; ensure batch_size >= 256 |
| 4 | ONNX export fails | Feature dim mismatch between Python model and C++ encoder | Run `game_metadata(game_id)` to get correct dims from C++ |
| 5 | Selfplay episodes very slow | Missing selfplay_concurrency, or GIL not released | Enable selfplay_concurrency; verify pybind11 wrappers release GIL |
| 6 | "Unknown game" error at startup | Game not in manifest.json or not compiled | Check games/manifest.json `enabled: true`; rebuild with `python3 setup.py build_ext --inplace` |
| 7 | Value head outputs wrong shape | num_players mismatch | Verify game.json variants match C++ state's num_players |
| 8 | "Tuned a config knob, no effect on training/eval" | Param defined in config/profile but never forwarded through one of the layers (CLI → pipeline → worker → binding → C++). Each layer's own default silently absorbs the missing arg. | See [Always verify param-flow](#always-verify-param-flow) below. `grep -rn '<param>'` and walk the chain before assuming the change took effect. |
| 9 | Every selfplay game opens the same way / one pattern reused everywhere; `prior_ent` near 0, `prior_top1` near 1 while eval has stalled | Policy overconfidence / lock-in: PUCT keeps visiting what the prior already prefers, equally good alternatives never get searched | See [overconfidence.md](overconfidence.md) and [exploration.md](exploration.md): `opening_exploration` + `midgame_start` fork, exponential `root_policy_temperature`, shaped `dirichlet_total_alpha`, opponent pool |
| 10 | In pure self-play `v_loss` keeps falling but eval stalls; on freshly generated games the value's error is higher than the logged `v_loss`, and higher than a small regression on scoreboard numbers | Value overconfidence: value head memorises the outcomes of the games in the replay buffer (too many sample draws per game, window of too few games) | Keep sample reuse `< 1.0` (fewer `train_batches_per_step`, see [overconfidence.md](overconfidence.md) and [hyperparams.md](hyperparams.md)), `replay_buffer_size` >= 100 steps, fast exponential `temperature_schedule`, `score_head`, symmetry augmentation; probe & rollback policy: `value-overfit` skill |
| 11 | Logged `v_loss` drops dramatically (e.g. `< 0.05`) while held-out terminal `v_MSE` & `v_corr` get worse | **Bootstrap value collapse** caused by `TD(λ)` or mixing `V_search` into value targets | **NEVER** use `TD(λ)` or bootstrapped value targets in board-game selfplay (`value_target_td_lambda` is permanently removed and rejected). Always train on pure terminal `z` + `score_head` / `score_breakdown_head`. See `docs/EXTENDING_NETWORK_AND_SEARCH.md`. |

---

## Learning Rate Symptoms

### Too high
- Loss spikes / NaN early in training
- Eval win-rate oscillates or drops after initial rise
- Model "forgets" previously learned patterns

### Too low
- Win-rate improves very slowly (flat for hundreds of steps)
- Self-play games look random even after many steps
- No difference between early and late checkpoints

### Sweet spot indicators
- Smooth loss decrease (policy loss + value loss)
- Eval win-rate steadily climbs vs heuristic
- Policy entropy decreases gradually (not collapsing to 0)

---

## Batched Concurrent Inference

### Architecture
Without concurrency: each self-play game runs MCTS sequentially, one neural-net eval per sim.
With concurrency: multiple games run on threads; NN evals are batched and dispatched together.

Speedup: 3-10x depending on batch fill rate and model size.

### Config (train.json::training.selfplay_concurrency)

```json
"selfplay_concurrency": {
  "enabled": true,
  "leaf_batch_size": 16,
  "evaluator": {
    "batch_size": 512,
    "batch_timeout_us": 30,
    "max_queue_size": 65536,
    "intra_op_num_threads": 1,
    "num_inference_threads": 2,
    "providers": ["cuda", "cpu"]
  }
}
```

| Field | Tuning guidance |
|-------|----------------|
| leaf_batch_size | **Required when enabled.** Leaves collected per search via virtual loss (`8–16` for AlphaZero; `1` for `klent`/`ppo`). |
| batch_size | Use a **power of 2** (`128`, `256`, `512`, `1024`) to match CUDA Graph buckets without padding waste. |
| batch_timeout_us | Microseconds to wait for batch fill. 30 is aggressive (good for many concurrent games). Raise to 100-500 if few games. |
| max_queue_size | Must be `>= workers * leaf_batch_size` (validated at startup). |
| intra_op_num_threads | 1 for GPU/batched inference. |
| num_inference_threads | **Required when enabled.** Typically `2` per GPU (`2 * num_gpus`). |
| providers | Empty = CPU. Use short provider names like `["cuda", "cpu"]`, `["tensorrt", "cuda", "cpu"]`, or `["coreml", "cpu"]` (or CLI `--providers cuda,cpu`). |

### CLI flags
```bash
# Standard training
python3 -m training.cli --game splendor --output runs/splendor_run --workers 4

# With GPU provider
python3 -m training.cli --game splendor --output runs/splendor_run --workers 100 --providers cuda,cpu
```

### Opponent pool with concurrency
```json
"selfplay_concurrency": {
  "enabled": true,
  "opponent_pool_max_distinct": 3,
  "evaluator": { ... }
}
```
`opponent_pool_max_distinct`: max ONNX models loaded simultaneously. Each model gets its own inference batch queue. Memory usage scales linearly.

### Batched Inference Internals

**BatchedBeliefEvaluator**: mirrors `BatchedPolicyValueEvaluator` but for belief
net inference. Configured via the same `selfplay_concurrency.evaluator` block.
Automatically instantiated when `belief_model_path` is set and
`selfplay_concurrency.enabled` is true. Shares the batch-timeout / queue-size
knobs with the PV evaluator.

**EvaluatorPool**: manages multiple `BatchedPolicyValueEvaluator` instances (one
per distinct model path). `get_or_create(model_path)` deduplicates so concurrent
arena and opponent-pool games that reference the same checkpoint share a single
GPU/ONNX session. Used internally by the selfplay runner and arena runner.

**Hot-swap**: `MctsPVHeuristic::replace_evaluator(new_ptr)` swaps the underlying
evaluator pointer without re-creating the heuristic object. Used during training
when a new model checkpoint is exported to ONNX — the pipeline hot-swaps the
evaluator rather than tearing down and re-loading the full ONNX session from
scratch. The old evaluator is released after all in-flight sims drain.

---

## Config Principles

### Explicit real-knob rule
Every required config block/key must be present and explicit. MCTS profiles do
start from `_BASE_DICT` defaults, but profile files reject unknown fields and
loaders reject legacy/decorative knobs. This prevents silent misconfiguration
where you think a field is active but no runtime path consumes it.

### Banned legacy keys
These legacy keys cause a hard `ValueError` / `TypeError`:
- `heuristic_guidance_name` in `train.json::training` (use top-level `heuristic_guidance.name`)
- `heuristic_guidance_ratio` in `train.json::training` (use `heuristic_guidance.initial_ratio`)
- `heuristic_guidance_steps` in `train.json::training` (use `heuristic_guidance.steps`)
- `heuristic_temperature` in `train.json::training` (use `heuristic_guidance.temperature`)
- `decay_plies` in `temperature_schedule` or `root_policy_temperature` (linear decay was removed; use exponential `halflife_plies`)

### Independent selectors
Three separate heuristic selectors exist, each picks independently:
1. `train.json::heuristic_guidance.name` -- training-time guidance schedule
2. `heuristic.json::selectors.eval_vs_heuristic.name` -- eval baseline opponent
3. `heuristic.json::selectors.web.name` -- web "heuristic" difficulty opponent

Changing one does NOT affect the others.

### Profile field validation
Unknown fields in mcts.json, train.json::mcts.*, or web.json profiles raise ValueError with the field name and allowed set. This catches typos immediately.

---

## Always verify param-flow

When tuning anything (training cfg, MCTS knob, profile field, web setting), **don't assume your config change took effect — verify the param actually reaches the C++ kernel that uses it.** Every glue layer has its own default; a missing forward at any hop silently falls back to that default. The config file says X, the run uses Y, no error, no warning.

**The five-layer chain (typical training knob)**:
```
games/<id>/config/<file>.json
  ↓ training/mcts_profile.py::resolve_profile()       (profile loader)
  ↓ training/pipeline.py                              (selfplay/eval dispatch)
  ↓ pybind11 binding (bindings/py_engine.cpp)        (each Python kwarg mapped to a C++ param)
  ↓ engine/runtime/*_runner.cpp                       (per-episode SelfplayConfig / ArenaPlayerConfig)
  ↓ engine/search/net_mcts.cpp                        (the loop that actually reads the value)
```

Every web knob has the same shape but ends at `platform/game_service/sessions.py → get_ai_action()` (and `platform/game_service/pipeline.py` for precompute/analysis, plus `platform/static/wasm/worker.js` for GitHub Pages WASM mode) instead of selfplay_runner.

**Mandatory checks when tuning or adding a knob**:

1. `grep -rn '<param_name>' .` — every layer above must show a hit. If you only see the config and the C++ struct field, the middle is dead.
2. **Diff defaults across layers**. If `_BASE_DICT["x"]=0` but `py::arg("x")=3` and `SelfplayConfig::x=3`, anyone who skips a layer gets the wrong value. Make defaults agree.
3. **Avoid kwargs forwarding at glue boundaries.** `kwargs = dict(...); fn(**kwargs)` is exactly where new params silently get dropped — the dict literal lists what flows; a missing key is invisible. Spell every field at the binding call site.
4. **Test by setting a sentinel, not the production value.** Set the param to a deliberately weird value in config; if the run behaves identically to the default, the param isn't reaching the kernel.
5. **For web specifically**: web has the session entry point `platform/game_service/sessions.py` plus the analysis precompute path in `platform/game_service/pipeline.py`. Both need updating when a profile field becomes relevant to web — one missed file = one silently-wrong path.

**Past examples of this bug class**:
- **`top_k`**: `_BASE_DICT["top_k"]=0` was correct; `web.json::web_expert.top_k=3` was correct; but `_resolve_strength()` in the REST AI service of the time (`ai_service/sessions.py`, since removed) didn't read `profile.top_k`, and `decide()` didn't forward it to `get_ai_action()`. C++ binding's `py::arg("top_k") = 3` filled in. The web happened to behave correctly only because the binding default matched coup/liarsdice's `web_expert.top_k=3` by coincidence. If anyone had set 5, the web would've used 3 silently. Other 6 games' `web.json` had no `top_k` set, so they ran on the binding's default 3 — not the `_BASE_DICT` 0 the user thought.
- **Belief network temperature**: temperature config existed at the profile level but was dropped before reaching the C++ belief evaluator. Belief distributions came out at temperature 1.0 always, regardless of config. World sampling in MCTS drew from a biased prior. Bluff games (especially liar's dice) trained on corrupted hidden-state distributions for weeks; v_loss looked fine because the bias was self-consistent.

Both bugs were invisible to every test, every metric, and every loss curve. Only end-to-end gameplay degradation eventually surfaced them. **Check param-flow during the tuning task, not after a multi-week regression**.

---

## Known Training BUGs

### BUG-002: Value head scalar regression
**Symptom**: 2p game trains fine, 3p/4p game value head outputs garbage.
**Cause**: Value head outputting scalar instead of N-dim vector.
**Fix**: Value head must output num_players dimensions. Training targets use `z_values` (per-player vector), not scalar `z`.

### BUG-003: evaluate() returning false silently
**Symptom**: Training appears to run but eval never improves.
**Cause**: ONNX evaluation failure caught and returned as false, caller continued with garbage values.
**Fix**: evaluate() must throw on failure. `catch(...){return false}` is banned.

### BUG-006: Feature dim mismatch
**Symptom**: ONNX model loads but produces wrong outputs.
**Cause**: Python model created with hardcoded feature_dim that didn't match C++ encoder.
**Fix**: Always use `game_metadata(game_id)["feature_dim"]` from C++.

### BUG-015: Dirichlet applied during eval
**Symptom**: Eval results noisy and unreliable.
**Cause**: Eval profile accidentally inherited non-zero dirichlet from a shared config.
**Fix**: Dirichlet defaults to 0/0/0 in baseline. Only selfplay profile sets non-zero.

### BUG-016: Oversized / stale replay buffer
**Symptom**: Model adapts slowly to a newly improved policy or stays biased toward early random-play data.
**Cause**: `replay_buffer_size` spans many hundreds of steps (`500+` steps) of early random/weak play so fresh self-play data is drowned out.
**Fix**: Target ~`100-200` steps worth of samples (`replay_buffer_size >= 100 * samples_per_step`, with sample reuse `<= 1.0`). Never shrink the buffer to `10-20` steps — a tiny buffer drives sample reuse up and triggers severe value overfitting (see `overconfidence.md` and `/value-overfit`).

### BUG-018: Temperature in eval
**Symptom**: Eval games look random.
**Cause**: eval profile inherited temperature=1.0 from baseline.
**Fix**: Baseline temperature defaults to 0.0; eval profile should not override.

### BUG-019: Opponent pool memory leak
**Symptom**: Training process OOM after many steps.
**Cause**: Old ONNX models not unloaded when rotated out of opponent pool.
**Fix**: selfplay_concurrency.opponent_pool_max_distinct caps loaded models.

### BUG-038: GIL contention in concurrent selfplay
**Symptom**: Concurrent selfplay no faster than sequential.
**Cause**: pybind11 binding for MCTS not releasing GIL; ThreadPoolExecutor workers all block on GIL.
**Fix**: Wrap C++ work in `py::gil_scoped_release` in the pybind11 binding.

### DEC-001: Self-play loss not decreasing
**Decision**: Documented as normal behavior. Self-play loss is not a training quality signal because the opponent improves at the same rate. Eval win-rate vs fixed baseline is the correct metric.

### DEC-002: No gating
**Decision**: Selfplay always plays the latest model (AlphaZero), and the pipeline plays no latest-vs-best match and writes no `model_best.onnx` (only `models/model_latest.onnx` and periodic `models/model_step_*.onnx`). Gating never fed the training data, cost 2-5% of a run, and late in runs sat near 50%, so it decided nothing. Measure progress with the benchmark eval and head-to-head games between checkpoints (`value-overfit` skill).
