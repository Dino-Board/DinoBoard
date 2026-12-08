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
  - Card / tableau / market games: `games/arknova/`, `games/6nimmit/`, `games/splendor/`, `games/jaipur/`.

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

## 5. Sample Augmentation & KataGo Anti-Overfitting Configuration

Cross-check `/training` → `overconfidence.md`, `katago-techniques.md`, and `/value-overfit`:

### Sample Symmetry Augmentation (`training.symmetry_augmentation: true`)
- **Board-agnostic geometric augmentation**: Even when printed boards are asymmetric, if cell colors/numbers/regions are encoded dynamically as isotropic token features (`entity_id=0`, `anchor_embedding=false`), the outer lattice still admits exact point-group symmetry — e.g., **12× D6** (6 rotations × 2 reflections) on centered hex grids (`harmonies`, `burgundy` V2) or **8× D4** on square grids. Applied on the fly per batch row (`training/symmetry.py`) with zero replay-buffer growth; can be enabled cleanly during `--resume`.
- **Static vs sample-dependent**: Prefer static `IFeatureEncoder::symmetries()` (`anchor_map[old] = new`, `action_map[old] = new`, `position_affine = {a,b,c,d,e,f}`, identity at index `0`); use `apply_sample_symmetry()` only when canonicalization depends on the sample (`carcassonne`).

### KataGo & Anti-Overfitting Checklist
- **Sample reuse `< 1.0`**: `(batch_size * train_batches_per_step) / new_samples_per_step < 1.0`.
- **Replay buffer `>= 100` steps**: size `>= 100 * new_samples_per_step` with `"compact_replay": {"features_dtype": "float16"}`.
- **Pure terminal `z` targets only**: never `TD(λ)` / bootstrapped `V_search`.
- **`playout_cap`**: `full / fast ≈ 4:1` (e.g., `192/48` or `256/64`), `full_search_prob: 0.25`.
- **`score_head`**: `loss_weight: 0.5`; choose `scale` so untrained `s_loss ≈ (margin_std / scale)^2 ≈ 0.1`.
- **`score_breakdown_head`**: `loss_weight: 0.25`, scaled per VP category when available.
- **`ema`**: `decay: 0.99` to smooth exported selfplay/eval models.
- **Exploration**: fast exponential `temperature_schedule` (`0.85 → 0.1, halflife_plies: 12`), `opening_exploration` (`episode_ratio: 0.25`), KataGo `midgame_start` (`episode_ratio: 0.15`), `opponent_pool_enabled: true` (`self_ratio: 0.75`, `max_distinct: 2`).
- **Self-play search (MANDATORY: PUCT + `world_cap`, NO Gumbel)**: All future AlphaZero training MUST use PUCT (`dirichlet_shaped: true` + `root_policy_temperature` + `playout_cap`) with an appropriate `world_cap` (`0` or `100–300` for public stochastic draws; `100–150` / `128` aligned to `kBeliefSamples` for belief-net games; never `world_cap=1` on stochastic games). Do **not** use `selfplay_search.algorithm: "gumbel"` for training.
- **`fpu_reduction`**: `~0.2` in `mcts.json` / `mcts.eval` for PUCT search; always A/B verify via `scripts/search_arena.py` before locking in.
- Monitor `prior_ent`, `policy_kl`, and fixed-benchmark eval win rate — never treat falling `v_loss` alone as progress.

## 6. Throughput Tuning

Cross-check `/training` → `performance.md`:

- Run CUDA FP16 inference (`"inference_precision": "fp16"`, `DINO_PREFER_FP16=1`, NVIDIA libs in `LD_LIBRARY_PATH`, `--providers cuda --devices ...`).
- **Power-of-2 CUDA Graph buckets**: Set `evaluator.batch_size` to a power of 2 (`128`, `256`, `512`) — never non-power-of-2 values like `384` (which pads to `512` and wastes 25% compute).
- Sweep `(episodes_per_step, workers, leaf_batch_size, evaluator.batch_size, num_inference_threads)` for 2–3 minutes before a long run. Keep `workers == episodes_per_step`; prefer smaller `leaf_batch_size` (`8` or `16`) on throughput ties to reduce virtual-loss noise; target `~95–100%` GPU utilization.
- Keep `network` identical between local warmup `train.json` and multi-GPU cluster config (`train_multigpu.json`) for seamless `--resume`.

## 7. V2 Iteration: Tune Search Algorithm with V1

Before launching V2 training, benchmark search algorithms empirically using the trained V1 ONNX model via `scripts/search_arena.py`:

```bash
# 1. Calibrate equal per-move wall-clock budgets on target GPU
python scripts/search_arena.py calibrate --agents agents.json --names puct_a gumbel_a --games 3

# 2. Paired-seed swapped-seat round-robin with Bradley-Terry Elo + 95% CI
python scripts/search_arena.py match --agents agents.json --names puct_a gumbel_a puct_fpu \
  --games-per-pair 200 --threads 64 --out runs/<id>_search_tune.json
```

- **For training self-play (MANDATORY PUCT + `world_cap` — never Gumbel)**: Tune PUCT knobs (`c_puct`, `fpu_reduction` `0.0 / 0.15 / 0.2 / 0.3`, `uct2_arrival_visits`, `world_cap`, `leaf_batch_size`, `playout_cap`, `tail_solve`) and write the winning PUCT config into `mcts.selfplay` / `selfplay_search`.
- **For benchmark evaluation matches (`mcts.eval`) & production inference (`mcts.json`)**: Benchmark tuned `gumbel` (`gumbel_num_considered`, `gumbel_c_visit`, `gumbel_c_scale`, `gumbel_rescale_values`, slice-aligned `world_cap`) against tuned `puct` at equal wall-clock budget; use whichever wins empirically (`gumbel` or `puct`) for benchmark evaluation matches and deployment.
- Freeze V1 as a light guidance teacher (`v1_teacher_mcts`) + `eval_heuristic`, and start V2 training.

## Known Issues

- **Sparse mask isolating supply/hand from board**: Enabling `graph_sparse_mask = true` without routing market/storage tokens through `global_token_types` or `rel_links` blinds the network to placement interactions; prefer Full Dense when `N_tokens <= ~120`.
- **Silent zero-edge `RelationBias`**: Populating `rel_links` without setting matching `rel_key` on target tokens compiles and runs cleanly with zero relation edges; always assert non-zero edge counts per token-type pair before training.
- **CUDA Graph bucket padding**: Non-power-of-2 `evaluator.batch_size` (e.g., `384`) silently rounds up to `512` and drops throughput by ~20–25%.
- **Over-scaled `score_head`**: Setting `score_head.scale` too small makes `s_loss` dominate `v_loss`; always size `scale` from measured margin std so initial `s_loss ≈ 0.1`.
