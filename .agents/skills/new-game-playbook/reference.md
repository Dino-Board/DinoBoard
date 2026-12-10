# New Game & V2 Iteration Playbook Reference

End-to-end engineering checklist for adding a new game or upgrading a game to V2 in DinoBoard. Complements `/onboarding`, `/game-rules`, `/game-ai`, `/game-test`, `/training`, `/value-overfit`, and `/eval-model`.

## 1. Official Rulebook & Open-Source Differential Testing

- Download the official rulebook PDF (plus FAQ/errata; if targeting BGA, check BGA edition rules, board variants, and exact tie-breakers) before implementing `IGameRules`.
- Search GitHub for open-source rule engines (BGA PHP/JS, Python/C++/Rust) to serve as an independent oracle.
- Run `>= 1,000` random and heuristic differential-test games with matched RNG/deals comparing legal action sets, turn order, VP/resource deltas, phase transitions, end triggers, and tie-breakers until zero mismatches remain.
- Pass DinoBoard framework contracts (`pytest tests/framework/ -k <game>`) covering hidden-info masking, schema/hash alignment (`BUG-037`), perspective rotation, and deterministic replay.

## 2. Strategy-Driven Token Transformer Encoder

### Research first
- Study BGG / forum / high-level strategy guides to identify decisive tactical signals (tempo, turn-order value, opponent blocking/denial threats, immediate-vs-endgame VP, region/set completion races, resource conversion efficiency).
- Inspect peer DinoBoard `token_transformer` implementations:
  - Dense board + supply (`<= ~120` tokens): `games/harmonies/` (`tok_v2`), `games/burgundy/` (V2).
  - Large/graph-structured board with sparse attention: `games/carcassonne/` (`rtok_v2`), `games/brass/`.
  - Card / tableau / market games: `games/arknova/`, `games/6nimmit/`, `games/splendor/`, `games/jaipur/`, `games/forestshuffle/`.

### Encoding design rules
- **Dense vs Sparse Attention (`graph_sparse_mask`)**:
  - Prefer **Full Dense Attention** (`graph_sparse_mask = false`) when `N_tokens <= ~120` so supply/market/storage tokens attend directly to all board cells.
  - Enable `graph_sparse_mask = true` when token count is large or graph-local (`carcassonne`, `brass`). Verify `global_token_types` and relation edges preserve 1-hop paths between supply/hand/player and board tokens.
- **`RelationBias` (`rel_key_col` + `rel_link_col`)**:
  - `training/model.py` constructs edges via `links @ key^T + (links @ key^T)^T`. Writing only `rel_links` without matching `rel_key` on target tokens silently yields **0 edges**.
  - Keep own-vs-opponent region/group IDs strictly disjoint. Always run a verification script checking active edge counts `> 0` for intended pairs and `== 0` for isolated pairs.
- **2D Spatial Geometry, Canonicalization & Board-Agnostic Generalization**:
  - Enable `token_positions = true` with `relative_position_radius` covering board diameter (e.g., `6` for hex boards).
  - For multi-board/random-board games, set `anchor_embedding = false` and `entity_id = 0` on board cells so the model generalizes across layouts instead of memorizing static cell IDs.
  - Keep cell features **isotropic** (rely on 2D relative position rather than directional neighbor one-hots) so D4/D6 symmetry augmentation works with empty `column_map`.
  - Canonicalize order-invariant state in `IGameState` (e.g., sort dice `a <= b`).
- **FP16 Tensor Core Alignment**: Pad `token_dim` to a multiple of `8` (`64`, `80`, `96`).
- **Lossless Identity & Previews**: Use exact one-hot IDs for distinct cards/techs instead of lossy summary buckets; attach cheap legal-move, cost, immediate-VP, completion, and 2p opponent denial features onto target tokens; audit all pending/interrupt sub-phases so the network is never blind to pending tiles/cards.

## 3. Strategy-Driven Belief Network

See `/game-ai` → `belief-net.md`, `belief-sampling.md`, and `history-chain-encoding.md`.

- **When to build one**: Build a learned belief net when hidden player state (hands, roles, objectives) depends strongly on public play history (bluffing, drafting, bidding, suit exhaustion). Skip when unseen randomness is strictly independent of player choices (uniform bag/deck draw handled by `IBeliefTracker::randomize_unseen`).
- **Feature design**: Derive features from forum deduction guides — reverse+pad public action/claim/pass history chains, revealed card counts, color/suit shortages, public tempo signals.
- **Reference games**:
  - Categorical / joint bluff posteriors: `games/coup/`, `games/liarsdice/`, `games/maskmen/`.
  - Autoregressive card-hand posteriors: `games/6nimmit/`, `games/arknova/`, `games/brass/` (`config/belief.json` with `"type": "autoregressive"`, `"loss": "sequence_nll"`).
- **Barrier invariant**: `IBeliefFeatureExtractor` reads only perspective-masked state and public tracker summaries; `IBeliefLabelExtractor` is GT-side training-only.

## 4. Light Guidance Teacher (Never Over-Guide)

- **Teacher priority**: (1) frozen previous-version model (`MctsPVHeuristic::make_from_onnx`, keeping the V1 encoder registered separately + FP16 sidecar), (2) verified strong open-source AI, (3) fast C++ rule heuristic distilled from forum strategy guides.
- **Keep guidance short & light**: Use only enough guidance to clear early random noise without imprinting teacher blind spots or causing policy lock-in:
  - Strong V1 teacher: `initial_ratio: 0.50–0.65`, `hold_steps: 5–10`, `steps: 30–50` (`< 3%` of total training).
  - Rule heuristic: `initial_ratio: 0.8–1.0`, `hold_steps: 5–15`, `steps: 40–80`.
- Wire the teacher as `eval_heuristic` in `train.json` to track exact crossover and margin over time.

## 5. Training Algorithm, Sample Augmentation & Anti-Overfitting

Cross-check `docs/TRAINING_ALGORITHMS.md`, `/training` → `overconfidence.md`, `katago-techniques.md`, and `/value-overfit`.

Across **all** algorithms (`alphazero`, `klent`, `ppo`):
- **Pure terminal `z` targets only**: never `TD(λ)` / GAE / bootstrapped `V_search`.
- **Optimizer**: prefer `"optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 }` for `token_transformer` models.

### Track A — AlphaZero (MCTS Self-Play + Replay Buffer)

#### Sample Symmetry Augmentation (`training.symmetry_augmentation: true`)
- **Board-agnostic geometric augmentation**: Even when printed boards are asymmetric, if cell colors/numbers/regions are encoded dynamically as isotropic token features (`entity_id=0`, `anchor_embedding=false`), the outer lattice still admits exact point-group symmetry — e.g., **12× D6** (6 rotations × 2 reflections) on centered hex grids (`harmonies`, `burgundy` V2) or **8× D4** on square grids. Applied on the fly per batch row (`training/symmetry.py`) with zero replay-buffer growth; can be enabled cleanly during `--resume`.
- **Static vs sample-dependent**: Prefer static `IFeatureEncoder::symmetries()` (`anchor_map[old] = new`, `action_map[old] = new`, `position_affine = {a,b,c,d,e,f}`, identity at index `0`); use `apply_sample_symmetry()` only when canonicalization depends on the sample (`carcassonne`).

#### KataGo & Anti-Overfitting Checklist
- **Sample reuse `< 1.0`**: `(batch_size * train_batches_per_step) / new_samples_per_step < 1.0`.
- **Replay buffer `>= 100` steps**: size `>= 100 * new_samples_per_step` with `"compact_replay": {"features_dtype": "float16"}`.
- **Pure terminal `z` targets only**: never `TD(λ)` / bootstrapped `V_search`.
- **`playout_cap`**: `full / fast ≈ 4:1` (e.g., `192/48` or `256/64`), `full_search_prob: 0.25` (disable if using `selfplay_search: gumbel`).
- **`score_head`**: `loss_weight: 0.5`; choose `scale` so untrained `s_loss ≈ (margin_std / scale)^2 ≈ 0.1`.
- **`score_breakdown_head`**: `loss_weight: 0.25`, scaled per VP category when available.
- **`ema`**: `decay: 0.99` (`0.99–0.995`) to smooth exported selfplay/eval models.
- **Exploration**: fast exponential `temperature_schedule` (`0.85 → 0.1, halflife_plies: ~0.08 * avg_plies`), `opening_exploration` (`episode_ratio: 0.25`), KataGo `midgame_start` (`episode_ratio: 0.15`), `opponent_pool_enabled: true` (`self_ratio: 0.75`, `max_distinct: 2..4`).
- **Self-play search (empirical choice: Gumbel / `turn_gumbel` or PUCT + `world_cap`)**: Choose empirically via `scripts/search_arena.py` at the target training budget (never `world_cap=1` on stochastic games). For PUCT enable `dirichlet_shaped: true` + `root_policy_temperature` + `playout_cap`. For Gumbel keep `gumbel_rescale_values: false` and **do NOT set training `gumbel_c_scale` too small** (keep `~1.0` at low training sims ~64–256 to preserve `policy_kl` and avoid entropy collapse; save small `0.1–0.3` for high-sim inference).
- **`fpu_reduction`**: `~0.2` in `mcts.json` / `mcts.eval` for PUCT search; always A/B verify via `scripts/search_arena.py` before locking in.
- Monitor `prior_ent`, `policy_kl`, and fixed-benchmark eval win rate — never treat falling `v_loss` alone as progress.

### Track B — KLENT / PPO (Search-Free On-Policy + Muon / CPO)
- **`klent` (`combo + Muon`)** is the preferred search-free option (high throughput, naturally resists entropy collapse, matches/beats long-trained MCTS on Splendor 12h):
  - `training.klent`: `alpha: 0.03`, `beta: 0.3`, `epochs: 2`, `minibatch_size: 4096`, `q_loss_weight: 1.0`, `value_loss_weight: 0.5`, `zero_init_q: true`; paired with `optimizer: "muon"`, `learning_rate: 3e-4`, `episodes_per_step: 2048`, `leaf_batch_size: 1`, `score_head`, `opponent_pool_enabled: true` (`self_ratio: 0.8`), optional `ema` (`0.99`) and `cpo` (`matchup_mode: "vs_leader"`, `kl_to_leader: 0.5`, `num_followers: 3..4`, `off_policy_weight: 0.5`, `is_clip: 2.0`).
  - Prefer a short AlphaZero + guidance warmstart followed by `--init-from <warmstart>/checkpoint.pt` (`initial_ratio: 0.0`).
  - Shared on-policy runtime knobs: `on_policy_amp: "auto"`, `on_policy_microbatch_size: 512`, `async_selfplay: true` (multi-GPU).
  - Healthy logs: `kl ≈ 0.0012–0.0020`, `q_ev ≈ 0.78–0.85`, `ent0/ent1 ≈ 1.20–1.35` (and CPO `ess ≈ 0.60–0.90`).
- **`ppo`**: Use lower `learning_rate: 1e-4` on `TokenTransformerPVNet` (`3e-4` oscillates), `entropy_coef: 0.003–0.01`, `clip: 0.2`, `epochs: 3`.
- **Incompatibilities**: Neither `klent` nor `ppo` supports `selfplay_search`, `playout_cap`, `score_breakdown_head`, `symmetry_augmentation`, or `tail_solve_enabled` (`ppo` also disallows `ema`).

## 6. Throughput Tuning

Cross-check `/training` → `performance.md`:

- Run CUDA FP16 inference (`"inference_precision": "fp16"`, `DINO_PREFER_FP16=1`, NVIDIA libs in `LD_LIBRARY_PATH`, `--providers cuda --devices ...`).
- **Power-of-2 CUDA Graph buckets**: Set `evaluator.batch_size` to a power of 2 (`128`, `256`, `512`, `1024`, `4096`) — never non-power-of-2 values like `384` (which pads to `512` and wastes 25% compute).
- Sweep `(episodes_per_step, workers, leaf_batch_size, evaluator.batch_size, num_inference_threads)` for 2–3 minutes before a long run. Keep `workers == episodes_per_step` (or `1024–2048` with `leaf_batch_size: 1` for `klent`/`ppo`); for AlphaZero prefer smaller `leaf_batch_size` (`8` or `16`) on throughput ties to reduce virtual-loss noise; target `~95–100%` GPU utilization.
- Keep `network` identical between local warmup `train.json` and multi-GPU cluster config (`train_multigpu.json`) for seamless `--resume`.

## 7. V2 Iteration: Tune Search Algorithm with V1

Before launching V2 training (or deploying any AlphaZero/KLENT/PPO model), benchmark search algorithms empirically using the trained V1 ONNX model via `scripts/search_arena.py`:

```bash
# 1. Calibrate equal per-move wall-clock budgets on target GPU
python scripts/search_arena.py calibrate --agents agents.json --names puct_a gumbel_a --games 3

# 2. Paired-seed swapped-seat round-robin with Bradley-Terry Elo + 95% CI
python scripts/search_arena.py match --agents agents.json --names puct_a gumbel_a puct_fpu \
  --games-per-pair 200 --threads 64 --out runs/<id>_search_tune.json
```

- **Gumbel / `turn_gumbel`**: Tune `gumbel_num_considered`, `gumbel_c_visit`, `gumbel_c_scale`, slice-aligned `world_cap`, and always keep **`gumbel_rescale_values: false`** (`true` loses `-30` to `-89 Elo`).
  - **Multi-action deterministic turns (`harmonies`, `burgundy`)**: Narrow `gumbel_num_considered` (`16 → 4`, `+61.4 Elo` at 200 sims). Switch to `turn_gumbel` with `turn_batch_slices: true`, `turn_dag_share: true`, and **`turn_max_tau: 0.0`** (`3.4×–4.2×` single-table GPU speedup, `+20.5 Elo` at equal time). **Do NOT enable Softmax-Max backup (`turn_max_tau > 0` / `turn_max_mix > 0`)** — Maximizer's Bias drops `-52.5 Elo`.
  - **`c_scale` rule**: AlphaZero self-play (low sims) → `~1.0`; high-sim inference on AlphaZero/PPO models → `0.1–0.3`; high-sim inference on **KLENT models** (`ent ≈ 1.3`) → **`~1.0`**.
- **`turn_beam`** (multi-action deterministic turns): Fast deduplicated whole-turn GPU beam + CRN rerank (`11k–14k evals/s`). **MUST set `turn_beam_root_prior_bonus ≈ 0.05`** (`0.0` suffers value-hallucination collapse `-91.8 Elo`; `0.05` reverses `+144 Elo`) and keep **`turn_beam_opp_plies: 0`** (opponent lookahead beam drops `-112` to `-174 Elo`).
- **PUCT**: Tune `c_puct`, `fpu_reduction` (`0.0 / 0.15 / 0.2 / 0.3`), `uct2_arrival_visits`, `world_cap`, `leaf_batch_size`, `playout_cap`, `tail_solve`.
- **`world_cap` budget scaling (`K ∝ √sims`)**: With slice-aligned CRN (`wk = slice % K`), the old `gcd(m_active, K)` aliasing bug is gone. Scale `world_cap` roughly as **`K ∝ √sims`** (Double Progressive Widening — e.g. `~32` at 1k sims, `~80–128` at 6.5k sims, `~128–256` at 20k sims) and validate `world_cap = 0` vs `K ∈ [0.75√N, 2.5√N]` directly at the target deployment budget.
- Write the winning training-budget recipe into V2 `mcts.selfplay` / `selfplay_search` (for AlphaZero) and the winning eval/deployment recipe into `mcts.eval` and `mcts.json`. Freeze V1 as a light guidance teacher (`v1_teacher_mcts`) + `eval_heuristic`, and start V2 training.

## Known Issues

- **Sparse mask isolating supply/hand from board**: Enabling `graph_sparse_mask = true` without routing market/storage tokens through `global_token_types` or `rel_links` blinds the network to placement interactions; prefer Full Dense when `N_tokens <= ~120`.
- **Silent zero-edge `RelationBias`**: Populating `rel_links` without setting matching `rel_key` on target tokens compiles and runs cleanly with zero relation edges; always assert non-zero edge counts per token-type pair before training.
- **CUDA Graph bucket padding**: Non-power-of-2 `evaluator.batch_size` (e.g., `384`) silently rounds up to `512` and drops throughput by ~20–25%.
- **Over-scaled `score_head`**: Setting `score_head.scale` too small makes `s_loss` dominate `v_loss`; always size `scale` from measured margin std so initial `s_loss ≈ 0.1`.
- **`turn_gumbel` Softmax-Max (`turn_max_tau > 0`) & `gumbel_rescale_values: true`**: Both amplify neural value noise and cause severe Elo drops (`-52.5 Elo` and `-30` to `-89 Elo`); keep `turn_max_tau: 0.0` and `gumbel_rescale_values: false`.
- **`turn_beam` without root prior bonus**: `turn_beam_root_prior_bonus: 0.0` systematically picks value-head hallucinations (`-91.8 Elo`); always regularize with `~0.05` and disable opponent multi-ply beam (`turn_beam_opp_plies: 0`).
