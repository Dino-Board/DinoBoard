---
description: "End-to-end new-game engineering & V2 playbook — official rulebook + open-source differential testing, forum-strategy Token Transformer / sparse attention / RelationBias encoding, belief network design, light guidance teacher, training track selection (AlphaZero + symmetry/KataGo anti-overfit vs KLENT/PPO + Muon/CPO), CUDA FP16 throughput sweep, and V1-based search algorithm tuning (Gumbel / turn_gumbel / turn_beam / PUCT) for V2"
---

# New Game & V2 Iteration Playbook

Follow this 7-step SOP whenever adding a new board game to DinoBoard, designing a Token Transformer encoder or belief network, adding symmetry augmentation, configuring AlphaZero/KLENT/PPO/KataGo/guidance/throughput, or upgrading to V2:

1. **Rulebook & Differential Testing**: Download the official rulebook PDF (plus BGA/edition errata) and differential-test `>= 1,000` games against an open-source reference engine.
2. **Strategy-Driven Token Transformer Encoder**: Research BGG/forum strategy guides and peer DinoBoard games (`harmonies`, `carcassonne`, `brass`, `burgundy`, `arknova`, `6nimmit`, `forestshuffle`); choose dense vs sparse attention (`graph_sparse_mask`), verify `RelationBias` edges, canonicalize order-invariant state (e.g., sort dice), keep cell features isotropic, and preserve board-agnosticism & FP16 8-dim alignment.
3. **Strategy-Driven Belief Network**: For action-conditioned hidden info, read human deduction guides and follow `coup`/`liarsdice`/`maskmen` or `6nimmit`/`arknova`/`brass` patterns (`/game-ai` → `belief-net.md`).
4. **Light Guidance Only**: Bootstrap briefly with frozen V1 > open-source AI > compact strategy heuristic — keep guidance short and modest (`< 3%` of total steps) before pure self-play. For `klent`/`ppo`, run a brief AlphaZero + guidance warmstart and launch via `--init-from`.
5. **Training Track, Symmetry Augmentation & Anti-Overfitting** (pure terminal `z` only — **never** TD(λ)/GAE; prefer `muon` for `token_transformer`):
   - **AlphaZero track**: Implement board point-group symmetries (`IFeatureEncoder::symmetries()` + `symmetry_augmentation: true`, e.g. 12× D6 on hex grids even when printed boards are asymmetric, as long as encoding is board-agnostic & isotropic) and follow the full KataGo + anti-overfit checklist (`/training` → `overconfidence.md`, `katago-techniques.md`, `/value-overfit`).
   - **KLENT / PPO track** (`docs/TRAINING_ALGORITHMS.md`): `klent` (`combo + Muon`: `alpha=0.03, beta=0.3, epochs=2, lr=3e-4, episodes_per_step=2048, leaf_batch_size=1`, optional `ema` & `cpo`) is the preferred search-free option. Do **not** enable `selfplay_search`, `playout_cap`, `score_breakdown_head`, `symmetry_augmentation`, or `tail_solve_enabled` on `klent`/`ppo`.
6. **Throughput Sweep**: Follow `/training` → `performance.md` (FP16 CUDA Graphs, power-of-2 `evaluator.batch_size`, `workers`/`leaf_batch_size`/`num_inference_threads` sweep).
7. **V2 Search Tuning via V1**: Before training V2 (or deploying any AlphaZero/KLENT/PPO model), run `scripts/search_arena.py` using the frozen V1 model at equal wall-clock budget:
   - Benchmark **Gumbel / `turn_gumbel` / `turn_beam`** vs **PUCT + `world_cap`** at the game's actual training (AlphaZero) and eval/deployment simulation budgets, and use whichever wins empirically.
   - **Gumbel `c_scale` rule**: Keep `gumbel_c_scale ≈ 1.0` during low-sim AlphaZero self-play (avoid entropy collapse) and for **KLENT** model inference (`ent ≈ 1.3`); high-sim inference on AlphaZero/PPO models can use smaller `0.1–0.3`. Always keep `gumbel_rescale_values: false`.
   - **Multi-action deterministic turns (`harmonies`, `burgundy`)**: Narrow `gumbel_num_considered` (`16 → 4`); for `turn_gumbel` use `turn_batch_slices: true` + `turn_dag_share: true` + **`turn_max_tau: 0.0`** (Softmax-Max backup causes Maximizer's Bias `-52.5 Elo`); for `turn_beam` always set **`turn_beam_root_prior_bonus ≈ 0.05`** (`0.0` drops `-91.8 Elo`) and **`turn_beam_opp_plies: 0`**.
   - **`world_cap` scaling (`K ∝ √sims`)**: With slice-aligned CRN, scale `world_cap` roughly as `K ∝ √sims` and validate `0` vs `~1–2 × √sims` at the target budget.

Read [reference.md](reference.md) for the complete checklist, symmetry augmentation contract, KataGo & KLENT/CPO config tables, encoding pitfalls, and verification commands.
