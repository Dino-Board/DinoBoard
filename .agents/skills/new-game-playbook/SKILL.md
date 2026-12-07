---
description: "End-to-end new-game engineering & V2 playbook — official rulebook + open-source differential testing, forum-strategy Token Transformer / sparse attention / RelationBias encoding, belief network design, light guidance teacher, sample symmetry augmentation & KataGo anti-overfit hyperparams, CUDA FP16 throughput sweep, and V1-based search algorithm tuning for V2"
---

# New Game & V2 Iteration Playbook

Follow this 7-step SOP whenever adding a new board game to DinoBoard, designing a Token Transformer encoder or belief network, adding symmetry augmentation, configuring KataGo/guidance/throughput, or upgrading to V2:

1. **Rulebook & Differential Testing**: Download the official rulebook PDF (plus BGA/edition errata) and differential-test `>= 1,000` games against an open-source reference engine.
2. **Strategy-Driven Token Transformer Encoder**: Research BGG/forum strategy guides and peer DinoBoard games (`harmonies`, `carcassonne`, `brass`, `burgundy`, `arknova`, `6nimmit`); choose dense vs sparse attention (`graph_sparse_mask`), verify `RelationBias` edges, canonicalize order-invariant state (e.g., sort dice), keep cell features isotropic, and preserve board-agnosticism & FP16 8-dim alignment.
3. **Strategy-Driven Belief Network**: For action-conditioned hidden info, read human deduction guides and follow `coup`/`liarsdice`/`maskmen` or `6nimmit`/`arknova`/`brass` patterns (`/game-ai` → `belief-net.md`).
4. **Light Guidance Only**: Bootstrap briefly with frozen V1 > open-source AI > compact strategy heuristic — keep guidance short and modest (`< 3%` of total steps) before pure self-play.
5. **Sample Symmetry Augmentation & KataGo Anti-Overfitting**: Implement board point-group symmetries (`IFeatureEncoder::symmetries()` + `symmetry_augmentation: true`, e.g. 12× D6 on hex grids even when printed boards are asymmetric, as long as encoding is board-agnostic & isotropic) and follow the full KataGo + anti-overfit checklist (`/training` → `overconfidence.md`, `katago-techniques.md`, `/value-overfit`).
6. **Throughput Sweep**: Follow `/training` → `performance.md` (FP16 CUDA Graphs, power-of-2 `evaluator.batch_size`, `workers`/`leaf_batch_size`/`num_inference_threads` sweep).
7. **V2 Search Tuning via V1**: Before training V2, run `scripts/search_arena.py` using the frozen V1 model:
   - **Training self-play (MANDATORY PUCT + `world_cap`)**: Tune PUCT knobs (`c_puct`, `fpu_reduction`, `world_cap`, `leaf_batch_size`, `playout_cap`, `uct2_arrival_visits`) for `mcts.selfplay` / `selfplay_search`. **Never use Gumbel for training.**
   - **Eval / benchmark matches / deployment (`mcts.eval`, `mcts.json`)**: Benchmark tuned `gumbel` vs tuned `puct` at equal wall-clock budget and pick whichever wins empirically for benchmark evaluation matches and production inference.

Read [reference.md](reference.md) for the complete checklist, symmetry augmentation contract, KataGo config table, encoding pitfalls, and verification commands.
