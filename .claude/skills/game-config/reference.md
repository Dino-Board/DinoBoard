# Game Configuration Reference

All config lives in `games/<id>/config/`. Seven files (`belief.json` optional; the other six required for every game), each with a distinct scope.

---

## game.json — Game-Level Properties

| Field | Type | Description |
|-------|------|-------------|
| game_id | string | Canonical ID (matches manifest.json) |
| display_name | string | Chinese display name for web UI |
| display_name_en | string | English display name for web UI |
| victory_mode | "winner_takes"\|"loser_pays" | `winner_takes` (default): 1 winner, N-1 losers. `loser_pays`: 1 loser, N-1 winners. Does NOT affect C++ value model (which reads `winners()`/`losers()` from state). Only consumer: the web platform's game sessions (`platform/game_service/sessions.py`). |
| players.min | int | Minimum player count |
| players.max | int | Maximum player count |
| max_game_plies | int | Maximum plies before forced termination (used by dirichlet_on_first_n_plies sentinel) |
| variants | object | Per-variant dimensions (keyed by variant_id) |
| variants.<v>.feature_dim | int | Input feature dimension for this variant (0 for variable-length token encoders) |
| variants.<v>.action_space | int | Action space size for this variant |
| variants.<v>.num_players | int | Player count for this variant |
| web_variants | object | Optional. Registered variant web games use per player count, e.g. `{"2": "splendor_tok"}`; its model is `games/<base>/model/<variant>_2p.onnx` (platform/model_paths.py). Default `<game_id>_<N>p`, else `<game_id>` |

Variant naming: base `<game_id>` for 2p, `<game_id>_3p`/`<game_id>_4p` for multi.

---

## mcts.json — MCTS Baseline (Flat, No Profile Names)

Shared knobs every profile inherits. All fields are optional (fall back to _BASE_DICT in mcts_profile.py).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| simulations | int | 200 | MCTS simulation count |
| world_cap | int | 0 | 0=every sim its own world; >0 caps K outer determinizations |
| c_puct | float | 1.4 | Exploration constant |
| temperature | float | 0.0 | Action selection temperature |
| temperature_schedule | object | (disabled) | `{enabled, initial, final, halflife_plies}` — KataGo exponential decay `final + (initial - final) * 0.5^(ply / halflife_plies)`; `halflife_plies > 0` when enabled and `initial != final` (legacy `decay_plies` is rejected) |
| dirichlet_alpha | float | 0.0 | Root noise alpha (off by default) |
| dirichlet_epsilon | float | 0.0 | Root noise weight |
| dirichlet_on_first_n_plies | int | -1 | -1 = whole game (resolved to max_game_plies) |
| opponent_selection | "puct"\|"prior" | "puct" | Non-root opponent node selection |
| tail_solve_enabled | bool | false | Enable tail solver |
| tail_solve_depth_limit | int | 10 | Tail solver depth |
| tail_solve_node_budget | int | 200000 | Tail solver node cap |
| tail_solve_auxiliary_weight | float | 0.0 | Tail solver aux score weight |
| ai_use_action_filter | bool | false | Enable TrainingActionFilter in AI |
| cover_root_edges | bool | false | Force at least 1 visit on every root child |
| fpu_reduction | float\|null | null | First-play urgency reduction (Leela/KataGo): unvisited children get Q = Q(parent) − r·sqrt(sum of visited priors). null keeps the legacy Q = 0. Splendor uses 0.2 for selfplay and eval |
| search | object | `{}` | Optional search algorithm block (default `{}` = PUCT). Supports `algorithm`: `"puct"`, `"gumbel"`, `"turn_gumbel"`, `"turn_beam"`, `"exact_bag"`, `"rollout"` plus algorithm-specific params validated by `training/search_schema.py` (see `docs/TRAINING_ALGORITHMS.md`). |

---

## train.json — Training Configuration

### Top-level blocks:

#### network
| Field | Type | Description |
|-------|------|-------------|
| type | "mlp" \| "token_transformer" \| registered custom | Built-in `"mlp"` / `"token_transformer"`, or any network registered via `register_network()` (see `docs/EXTENDING_NETWORK_AND_SEARCH.md`); unknown values are rejected. |
| hidden_layers | int[] | (mlp) Layer widths, e.g. [512,512,512,512] |
| activation | "relu" | (mlp) Activation function. Only `"relu"` is implemented; other values are rejected. |
| residual | bool | (mlp) Enable residual connections |
| block_size | int | (mlp) Layers per residual block (typically 2) |
| d_model / num_layers / num_heads / ffn_dim | int | (token_transformer) All four required; `d_model % num_heads == 0`. |
| attention | "matmul" \| "fused" | (token_transformer, optional, default "matmul") Exported attention graph only; weights and training are identical. "fused" emits onnxruntime's `com.microsoft::MultiHeadAttention` (long token sets, see `training/performance.md`). |
| relative_position_radius | int ≥ 1 | (token_transformer) Required exactly when the token layout has `token_positions`, rejected otherwise. Attention adds a learned per-head bias per clipped offset (dx, dy) in [-R, R]² between positioned tokens, one table shared by all blocks. |
| anchor_embedding | bool | (token_transformer, optional, default true) false drops the learned per-anchor embedding (needs a layout with anchors; anchors still bind actions), so with relative positions the network sees board positions only as offsets. |
| value_pool | "mean" \| "type_pool" | (token_transformer, optional, default `"mean"`) Value head pooling mode (`"type_pool"` pools per token type before combining — recommended for multi-entity games). |
| graph_sparse_mask | bool | (token_transformer, optional, default false) Enable star-global + relation-sparse attention mask (requires `global_token_types` / relation columns in `TokenLayout`). |

`token_transformer` needs an encoder that exposes a `TokenLayout`
(`engine.game_metadata(id)["token_layout"]`), i.e. a `_tok` variant such as
`splendor_tok`. Such variants share the base game's config directory, so the
transformer recipe lives in a separate file passed with
`--train-config games/<base>/config/train_transformer.json`. That file must not
carry an `mcts` block that differs from the base `train.json` (MCTS profiles
are always resolved from the base file).

#### training
| Field | Type | Description |
|-------|------|-------------|
| algorithm | "alphazero" \| "ppo" \| "klent" | Optional (default `"alphazero"`). Selects MCTS self-play, on-policy PPO, or KLENT (with `training.ppo` / `training.klent` blocks and optional nested `cpo` block; see `docs/TRAINING_ALGORITHMS.md`). Note: `value_target_td_lambda` is banned in AlphaZero. |
| optimizer | object | Optional (default `{"type": "adamw"}`). For `token_transformer`, prefer `{"type": "muon", "momentum": 0.95, "ns_steps": 5}` (orthogonalizes 2D trunk weights via Muon, keeps 1D/embeddings/heads on AdamW). |
| selfplay_search | object | (AlphaZero only, optional — **DO NOT set to `"gumbel"` / `"turn_gumbel"` in training!**) Legacy self-play search override validated by `training/search_schema.py`. All production MCTS training, warmup, and search fine-tuning MUST leave this unset (default `"puct"` with KataGo `root_policy_temperature` + `dirichlet_shaped`). |
| train_devices / on_policy_amp / on_policy_microbatch_size / async_selfplay | list / string / int / bool | (`klent` / `ppo` only, optional) Shared on-policy runtime knobs: CUDA train GPU list, bf16 AMP (`"auto"`/`"bf16"`/`"fp32"`), length-bucketed microbatch size (default `512`), and 1-step lag async multi-GPU selfplay. |
| steps | int | Total training steps |
| episodes_per_step | int | Self-play episodes per step |
| batch_size | int | Training batch size |
| learning_rate | float | Initial learning rate |
| lr_schedule.type | string | Schedule type: `"cosine"` (recommended), `"step"`, or `"constant"` |
| lr_schedule.lr_min | float | Minimum LR at end of cosine schedule |
| lr_schedule.gamma | float | Decay factor per step (step schedule only) |
| lr_schedule.step_size | int | Steps between decays (step schedule only) |
| grad_clip_norm | float | Gradient clipping norm (default 1.0) |
| weight_decay | float | L2 regularization weight (default 1e-4) |
| target_replay_ratio | float | Optional (> 0, recommended over static `train_batches_per_step`). Dynamic sample draws per newly recorded replay-buffer sample (`step_samples`); auto-scales minibatches under `playout_cap.full_search_prob`, opponent-pool seat filtering, exploration prefixes, and game-length drift via a checkpointed error-diffusion accumulator. |
| belief_target_replay_ratio | float | Optional (> 0, defaults to `target_replay_ratio`). Independent replay-ratio target for `belief_buffer` (which records all plies even when `playout_cap` filters PV samples). |
| train_batches_per_step | int | Static gradient updates per step (optional when `target_replay_ratio` is set; overridden if both are present). |
| replay_buffer_size | int | Max samples in replay buffer |
| simulations_start | int | Simulations override for initial steps (before model ready) |
| eval_benchmarks | string[] | Benchmark list, e.g. ["heuristic_free"] |
| opponent_pool_enabled | bool | Enable past-model opponent pool |
| opponent_pool_self_ratio | float | Fraction of games vs self (vs pool) |
| opponent_pool_sampling | string | `"quality"` (default): OpenAI Five quality scores, steered by the pool games' outcomes; `"uniform"`: every checkpoint in the window equally likely. See `training/hyperparams.md` |
| opponent_pool_window | float | (0, 1], default 1. Only checkpoints from the last `window` fraction of the run so far are opponents |
| opponent_pool_quality_lr | float | Default 0.01. Quality score lost per pool game the latest model wins (OpenAI Five's η) |
| opponent_pool_uniform_mix | float | [0, 1], default 0.1. Share of the uniform distribution mixed into the quality draw |
| playout_cap | object | KataGo playout cap randomization: `{"full_simulations": int, "fast_simulations": int, "full_search_prob": float}`. Each selfplay MCTS ply is a full search (root noise, training sample) with probability full_search_prob, else a fast search without noise whose sample is dropped. Replaces the profile's simulations; exclusive with simulations_start; requires selfplay_concurrency. Splendor transformer 800/150/0.25: 6.4x games/hour, 1.5x training samples/hour vs 2000 every ply |
| score_head | object | Training-only auxiliary head predicting the final score margin: `{"loss_weight": float, "scale": float}`, both > 0. Target per seat = (own score − best other score) / scale, MSE weighted by loss_weight. Needs the game's `final_score_extractor` (`has_final_score_extractor` in metadata); not exported to ONNX. Can be toggled across resumes |
| score_breakdown_head | object | Training-only auxiliary head predicting per-category score breakdown: `{"loss_weight": float, "scale": float}`. Requires the game's `score_breakdown_extractor`; not exported to ONNX. |
| ema | object | `{"decay": float}`, 0 < decay < 1. Exported ONNX models (selfplay/eval) use an exponential moving average of the weights, updated after every optimizer step; the checkpoint stores it as `ema_state_dict` |
| compact_replay | object | `{"features_dtype": "float16" \| "float32"}`. Replay buffer keeps features as numpy arrays in that dtype and policies sparse (densified per batch); selfplay returns numpy samples. Requires selfplay_concurrency. For large feature vectors (carcassonne_tok: up to ~15k floats, ~30 KB/sample in fp16 vs ~0.45 MB as Python float lists) |
| inference_precision | string | `"fp32"` (default) or `"fp16"`: selfplay/eval run an fp16 copy under `models/fp16/` (fp32 I/O); checkpoints stay fp32. Worth it when GPU-bound (Splendor d128 transformer: +38% sims/s) |
| opening_exploration | object | Random starting positions: `{"episode_ratio", "min_plies", "max_plies", "temperature", "uniform_mix"}`, all five required. With probability episode_ratio (in [0, 1]; 0 = off) an episode opens with uniform{min_plies..max_plies} unsearched plies sampled from the acting seat's raw policy P as `(1 − uniform_mix)·P^(1/temperature)/Z + uniform_mix/n`; those plies are never training samples. 1 ≤ min_plies ≤ max_plies < max_game_plies, temperature > 0, uniform_mix in [0, 1]. Works for every game. Logged as `expl_eps` / `expl_plies` |
| midgame_start | object | KataGo-style fast midgame play-in + tournament fork: `{"episode_ratio", "min_plies", "max_plies", "temperature", "fork_min_choices", "fork_max_choices"}`, all six required. Mutually exclusive per episode with `opening_exploration` (`opening.episode_ratio + midgame.episode_ratio <= 1.0`; `0` = off). Prefix plies `0 .. K-2` sample from masked raw policy at `temperature > 0` (`uniform_mix = 0`); final prefix ply `K-1` (when `fork_max_choices > 0`) draws `k = uniform{fork_min_choices..fork_max_choices}` clamped to `[1, n-1]` distinct legal moves without replacement and plays the highest-prior one (`0, 0` disables fork). Prefix plies are never training samples. Logged as `mid_eps` / `mid_plies` |
| symmetry_augmentation | bool | Default false (supported on `alphazero` and `klent`/`cpo`; unsupported on `ppo`). Each sampled training example gets a uniformly random board symmetry of the encoder (`IFeatureEncoder::symmetries`, `engine/core/feature_encoder.h`) applied at batch time to its features, policy target (or sampled `action_id` on `klent`/`cpo`), and legal mask (`training/symmetry.py`); the replay buffer is unchanged. Rejected when the encoder offers no symmetries. Encoders with static tables: board-agnostic hex grids get 12× D6 (`harmonies`, `burgundy` V2). Encoders with sample-dependent symmetries (`sample_symmetry_count` / `apply_sample_symmetry`): `carcassonne_tok` (4 quarter turns). How to give an encoder symmetries: `game-ai/encoder.md` |

When to use `playout_cap`, `score_head`, `ema` (and the MCTS `fpu_reduction`) and what they cost: `training/katago-techniques.md`. `opening_exploration`, `midgame_start`, and the selfplay-only MCTS exploration fields: `training/exploration.md` and `training/overconfidence.md`. Throughput knobs (`inference_precision`, concurrency, providers): `training/performance.md`.

#### training.selfplay_concurrency
| Field | Type | Description |
|-------|------|-------------|
| enabled | bool | Enable batched concurrent inference |
| opponent_pool_max_distinct | int | Max distinct models loaded simultaneously |
| leaf_batch_size | int | Leaves each MCTS search collects (virtual loss) before one batched evaluation; 1 = classic one-leaf search. Required when enabled. |
| eval_leaf_batch_size | int | Optional (defaults to `leaf_batch_size`). Dedicated `leaf_batch_size` used by synchronous periodic `eval` across all configured `evaluator.devices` GPUs (essential when 1-sim KLENT/PPO selfplay uses `leaf_batch_size: 1` while periodic eval runs deep `PUCT 2000-4000` search, e.g. `eval_leaf_batch_size: 16`). |
| evaluator.batch_size | int | Max batch for inference |
| evaluator.batch_timeout_us | int | Microseconds to wait for batch fill |
| evaluator.max_queue_size | int | Max pending requests; must be >= workers * leaf_batch_size |
| evaluator.intra_op_num_threads | int | ONNX intra-op threads |
| evaluator.num_inference_threads | int | Inference threads, each with its own ONNX session. Required when enabled. 2 on a single GPU; keep `workers * leaf_batch_size >= num_inference_threads * batch_size` (see `training/performance.md`). |
| evaluator.devices | list[int] | Optional GPU ids for the cuda/tensorrt providers (default device 0). Thread i uses `devices[i % n]`; `num_inference_threads` must be a multiple of n. CLI `--devices` overrides. |
| evaluator.providers | string[] | ONNX execution providers (empty = CPU) |

#### mcts (profile deltas)
Contains `selfplay` and `eval` profile deltas. Each overrides baseline fields.

Selfplay is the ONLY place dirichlet non-zero values belong.
Eval profile is used for the benchmark eval. There is no gating (AlphaZero): selfplay always plays the latest model (`models/model_latest.onnx`), and periodic checkpoints are saved as `models/model_step_*.onnx`.

Three exploration fields may appear only in `selfplay` (rejected in mcts.json,
web.json and `eval`); when and how to use them: `training/exploration.md`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| dirichlet_total_alpha | float ≥ 0 | 0.0 | Root noise sized by the position: total concentration summed over legal root moves (`total / N` when unshaped). Exclusive with `dirichlet_alpha > 0`; uses the same `dirichlet_epsilon` and `dirichlet_on_first_n_plies` |
| dirichlet_shaped | bool | false | KataGo shaped root Dirichlet (`computeDirichletAlphaDistribution`): requires `dirichlet_total_alpha > 0`. Splits `dirichlet_total_alpha` 50% uniformly (`1/N`) and 50% proportional to excess log-prior above mean capped at `max(0.01, 1/N)` |
| root_policy_temperature | float > 0, or `{"initial", "final", "halflife_plies"}` | 1.0 | Root prior of full selfplay searches becomes P^(1/T) before noise. Object form: KataGo exponential decay `final + (initial - final) * 0.5^(ply / halflife_plies)`; `halflife_plies > 0` when `initial != final` (legacy `decay_plies` is rejected). Fast `playout_cap` searches keep 1 |

With `--train-config` (e.g. `_tok` variants) these still go in the base
`train.json`, because MCTS profiles are resolved from it.

`uct2_arrival_visits` (bool, default true) may appear only here, in `selfplay`
and/or `eval` (it is rejected in mcts.json and web.json). It sets the parent
count (the sqrt numerator) of a non-root node's exploration term. true: the
traversals of the incoming edge that arrived at this node. false: the
incoming edge's visit count over all its outcomes (the behaviour before this
key existed), which overstates the count at an outcome of probability p by
1/p. Details: `UCT2 parent count` in engine/search/net_mcts.h.
Set it to false in both profiles to resume a run started with the old
behaviour unchanged. It reaches selfplay, eval vs heuristic and
`scripts/eval_model.py`; the web platform always uses true, and the `mcts_pv`
heuristic always uses false so its strength stays a fixed yardstick.

#### heuristic_guidance
| Field | Type | Description |
|-------|------|-------------|
| name | string | Heuristic name from heuristic.json::named |
| hold_steps | int | Steps before guidance starts decaying |
| steps | int | Absolute step at which the ratio reaches 0 (linear from hold_steps; must be > hold_steps; 0 = guidance off) |
| initial_ratio | float | Starting guidance ratio (1.0 = 100% heuristic) |
| temperature | float | Temperature for heuristic action selection |
| until_win_rate | object | Optional win-rate trigger (below); requires `steps: 0` |

Set `initial_ratio: 0.0` and `steps: 0` to disable guidance entirely.

`until_win_rate` = `{benchmark, threshold, decay_steps, max_hold_steps}`: hold
`initial_ratio` until an eval at step ≥ `hold_steps` shows `benchmark` (an
`eval_benchmarks` entry) win rate ≥ `threshold`, or `max_hold_steps` passes;
then decay linearly to 0 over `decay_steps`. The trigger step is saved in
`checkpoint.pt` (`guidance_trigger_step`) so `--resume` keeps the phase.

#### runtime
| Field | Type | Description |
|-------|------|-------------|
| workers | int | Optional (default 4). Concurrent selfplay games; CLI `--workers` overrides |
| eval_every | int | Steps between eval runs |
| eval_games | int | Games per eval run |
| save_every | int | Steps between checkpoint saves |
| seed | int | Optional fixed seed for reproducibility |

---

## web.json — Built-in Web UI Profile Deltas (Strictly 100-Sim Single-Leaf PUCT)

Three required profiles, each a flat object overriding baseline fields. Because the built-in web UI runs lightweight single-session play without GPU leaf-batch parallelism, **`web.json` MUST stay on stable `simulations: 100` plain `PUCT` (`"search": {}`)** across `web_expert`, `web_casual` (`<= 100`), and `analysis` — never enable `gumbel` or `gumbel_batch_slices` in `web.json` (enforced by `tests/framework/test_online_search_config.py`). High-budget `3.0s` optimal parameters belong in `online_search.json` below.

| Profile | Purpose |
|---------|---------|
| web_expert | Live built-in web AI (`simulations: 100`, `search: {}` plain PUCT, optional `world_cap` / `tail_solve_enabled`) |
| web_casual | Kept for schema compatibility (`simulations <= 100`, `search: {}` plain PUCT) |
| analysis | Drop-score / smart-hint pipeline (`simulations: 100`, `search: {}`). Only `simulations` and `world_cap` are consumed; the pipeline hard-codes `temperature=0.0`, `cover_root_edges=true`, and unfiltered PUCT search. |

Example:
```json
{
  "web_expert": { "simulations": 100, "world_cap": 32, "temperature": 0.0, "search": {} },
  "web_casual": { "simulations": 100, "world_cap": 32, "temperature": 0.0, "search": {} },
  "analysis":   { "simulations": 100, "world_cap": 32, "search": {} }
}
```

---

## online_search.json — Per-Game Optimal `3.0s` Online Deployment Parameters (Required)

Every game directory MUST maintain `games/<id>/config/online_search.json` as the single source of truth for its `3.0s/move` online production search setup (validated by `tests/framework/test_online_search_config.py`), so anyone cloning `DinoBoard` gets the complete optimal search configuration without reading external bridge repositories.

| Field | Type | Description |
|-------|------|-------------|
| game_id | string | Base game directory ID |
| target_move_budget_sec | float | Target move budget in seconds (`3.0`) |
| reference_hardware | string | Hardware baseline used to calibrate `sims_per_sec` / `simulations_3s` |
| default_profile | string | Key in `profiles` used by default in online production |
| profiles.<name>.status | string | `"tuned_3s_gumbel"` \| `"calibrated_3s_gumbel"` \| `"timed_puct_baseline"` |
| profiles.<name>.variant | string | Engine variant ID (must exist in `game.json::variants`) |
| profiles.<name>.model / belief_model | string | Relative paths to shipped ONNX weights under `games/<id>/model/` |
| profiles.<name>.budget_mode | string | `"fixed_simulations"` (`simulations_3s` + `time_limit_ms: 0`, required for Gumbel Sequential Halving) or `"wall_clock_ms"` (`time_limit_ms: 3000` + `simulation_ceiling`) |
| profiles.<name>.gpu / cpu | object | Hardware execution knobs: `leaf_batch_size` (`1..2048`), `sims_per_sec` (required for `fixed_simulations`), `prefer_fp16`, `intra_op_num_threads` |
| profiles.<name>.world_cap / c_puct / fpu_reduction / opponent_selection / temperature | number / string | Core MCTS / determinization parameters |
| profiles.<name>.search | object | Validated search dict (`{}` for PUCT; `{"algorithm": "gumbel", "gumbel_num_considered": 16, "gumbel_c_visit": 50.0, "gumbel_c_scale": ..., "gumbel_batch_slices": true, "gumbel_noise": false}` for tuned 3.0s Gumbel) |
| profiles.<name>.endgame_solver | object | Optional exact endgame / tail-solver policy (e.g., Carcassonne `solve_endgame` at `max_bag_tiles <= 4`, or Splendor `tail_solve_enabled: false` under hidden reserves) |

Multiple shipped checkpoints for the same game (e.g., `splendor`'s `tok_mcts` with `gumbel_c_scale: 0.5` vs `tok_klent` with `gumbel_c_scale: 1.0`, or `harmonies`'s `side_b` vs `side_a`) are recorded as separate named entries under `profiles`.

---

## heuristic.json — Named Heuristic Pool + Selectors

### named (heuristic pool)
Each entry has a `type` and type-specific fields:

| Type | Fields | Description |
|------|--------|-------------|
| "rule" | (none) | C++-registered rule heuristic |
| "mcts_pv" | simulations, c_puct, [model_path], [world_cap], [leaf_batch_size] | PV evaluator + MCTS. With model_path: ONNX model as PV. Without model_path: hand-written C++ PV evaluator (e.g. quoridor's rule_mcts_v1). |

`leaf_batch_size` (int >= 1, default 1) is forwarded to the heuristic's own MCTS, same
semantics as `selfplay_concurrency.leaf_batch_size`. With an ONNX `model_path` the
concurrent selfplay/eval entries share one batched evaluator across threads, so
`evaluator.max_queue_size` must be >= threads * this value.

`mcts_pv` fields are real runtime knobs. The C++ game registration reads
`heuristic.json::named.<name>.simulations/c_puct/model_path` when constructing
`MctsPVHeuristic`; do not duplicate these values as hard-coded constants in the
registration file.

### Three independent heuristic consumers

All three pick from the same named pool but are configured independently — changing one does not affect the others.

| Consumer | Configured in | Purpose |
|----------|--------------|---------|
| Selfplay guidance | `train.json::heuristic_guidance.name` | Early training uses heuristic instead of MCTS for a fraction of episodes |
| Eval baseline | `heuristic.json::selectors.eval_vs_heuristic` | Opponent for eval benchmark (model vs heuristic) |
| Web fallback | `heuristic.json::selectors.web` | Fallback AI selector when no trained ONNX model exists for the requested player count (and for backend `heuristic` difficulty) |

Each selector in heuristic.json: `{ "name": "<named_key>", "temperature": 0.0 }`

---

## belief.json — Belief Network (Optional)

Only for hidden-information games whose hidden holdings are conditioned on public actions. **All new games and V2 upgrades uniformly use the Autoregressive Transformer Belief Network with `"training": { "loss": "sequence_nll" }`** (see `game-ai/belief-net.md`); `"mlp"`, `"per_entity"`, `"ce"`, `"bce"`, `"mse"`, and flat-MLP trunks remain accepted by the loader for legacy games (`coup`, `liarsdice`, `maskmen`, early `autoregressive` configs) only.

| Field | Type | Description |
|-------|------|-------------|
| type | "autoregressive"\|"mlp"\|"per_entity" | Use autoregressive joint sequence modeling (`sequence_layout()`, `engine/core/belief_sequence.h`) with a Token Transformer context encoder for all new/V2 designs. `mlp` and `per_entity` are **legacy backward-compatibility only**. |
| architecture / transformer trunk | int[] / object | Context trunk specification (Token Transformer trunk for new/V2 models; `int[]` hidden widths on legacy MLP trunks) |
| head | int[] | Autoregressive step decoder hidden layer widths over `[context, prefix]` |
| activation | "relu" | Activation function on MLP heads/legacy trunks (`"relu"` required by current MLP validator) |
| batch_norm | bool | Legacy MLP trunk batch normalization |
| residual | bool | Legacy MLP trunk residual connections |
| block_size | int | Legacy MLP trunk layers per residual block |
| embedding_dim | int | Legacy `per_entity` only |
| training.loss | "sequence_nll"\|"ce"\|"bce"\|"mse" | Always `"sequence_nll"` for autoregressive belief networks (`"ce"`/`"bce"`/`"mse"` are legacy-only) |

Belief is enabled by engine capability plus the presence of `belief.json`.
There is no `enabled` field. Belief logit temperature is framework-fixed at
`1.0` and must not be configured.

---

## Profile Resolution Architecture

```
resolve_profile(game_id, profile_name):
  1. Start with _BASE_DICT (in-code defaults, all zeros for dirichlet)
  2. Overlay mcts.json (game's shared baseline)
  3. Overlay profile delta:
     - selfplay/eval -> train.json["mcts"][name]
     - web_expert/web_casual/analysis -> web.json[name]
  4. Resolve dirichlet_on_first_n_plies sentinel (-1 -> max_game_plies)
  5. Validate (opponent_selection in {puct,prior}, tail_solve needs trigger)
  6. Return frozen MctsProfile dataclass
```

Profile names: `selfplay`, `eval`, `web_expert`, `web_casual`, `analysis`

All five profiles share the same mcts.json baseline. Dirichlet defaults to 0/0/0 in baseline -- only selfplay sets non-zero.

---

## Config Principles

- No silent fallbacks for real knobs: MCTS profiles start from explicit
  `_BASE_DICT` defaults plus `mcts.json` and profile deltas, while loaders reject
  unknown fields and missing required top-level config blocks.
- MCTS profile files (`mcts.json`, `train.json::mcts`, `web.json`) reject
  unknown fields via `training.mcts_profile`. Other config files validate only
  the fields their loaders know about; add explicit loader validation when a
  new knob is meant to be real.
- Legacy keys `heuristic_guidance_*` / `heuristic_temperature` at train.json::training level hard-fail with ValueError.
- Heuristic guidance (train.json), eval baseline (heuristic.json::selectors.eval_vs_heuristic), and web hint (heuristic.json::selectors.web) are three independent selectors — changing one does not affect the others.
- `opponent_selection` is set in mcts.json baseline only (inherited by all profiles). Never overridden per-profile, never a wire field.

---

## CLI Flags (training.cli)

| Flag | Description |
|------|-------------|
| `--init-from <path.pt>` | Warmstart from existing checkpoint weights |
| `--resume <output_dir>` | Resume interrupted training from checkpoint.pt in that directory |
| `--resume-buffer` / `--no-resume-buffer` | On `--resume`, reuse (default) or discard the persisted `replay_buffer.npz` / `belief_buffer.npz` saved on graceful stop |
| `--devices <ids>` | Comma-separated GPU IDs (e.g. `"0,1"`) overriding `evaluator.devices` |
| `--workers <n>` | Override `runtime.workers` concurrent selfplay worker count |
| `--providers <comma-sep>` | Override selfplay_concurrency.evaluator.providers (e.g. `"coreml,cpu"` or `"cuda,cpu"`) |
| `--train-config <path>` | Override train.json path |
| `--config-override <path.json>` | Deep-merge a JSON object file into train config |
| `--belief-config <path>` | Override belief.json path |
| `--eval-benchmark <onnx_path ...>` | Additional ONNX models to benchmark against during eval |
| `--safe-mode` | Enable MCTS safe mode: validate DAG edges at every descent step. Slower but catches hash/schema bugs. |

Example:
```bash
python -m training.cli --game coup --output runs/coup_test \
  --init-from output/coup/step_500.pt \
  --providers "coreml,cpu" \
  --config-override overrides/coup_lr.json
```

---

## Example: Minimal Config Set (Love Letter)

```
games/loveletter/config/
  game.json          — game_id, display_name, players, max_game_plies, variants
  mcts.json          — {"c_puct": 1.6, "opponent_selection": "prior"}
  train.json         — network + training + mcts.{selfplay,eval} + heuristic_guidance + runtime
  web.json           — 100-sim single-leaf PUCT (web_expert + web_casual + analysis)
  online_search.json — optimal 3.0s online deployment search profiles (GPU/CPU leaf_batch_size, sims_per_sec, search)
  heuristic.json     — named pool + selectors
```
