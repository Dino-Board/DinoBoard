# Training Hyperparameter Guide

How to pick training hyperparameters by game type. All values go in config files under `games/<id>/config/`.

---

## Game Type Classification

| Type | Examples | Key properties |
|------|----------|---------------|
| Deterministic, perfect info | tictactoe, quoridor | No randomness, no hidden state, tail-solvable |
| Public stochastic / tile & bag draw | azul, carcassonne, harmonies, burgundy | Public randomness (bag/dice/tile stack), no opponent hand deduction; often multi-action deterministic turns (`harmonies`, `burgundy`) |
| Card market + partial hidden info | splendor, jaipur, arknova, brass, forestshuffle | Deck draws + private hands/reserves; heavy entity interaction (`token_transformer` + Autoregressive Transformer belief net when hidden hands/objectives are action-conditioned) |
| Bluff / mixed strategy | coup, liarsdice, loveletter, maskmen, werewolf | Requires approximate mixed strategies; Autoregressive Transformer belief net when hidden state is action-conditioned, plus opponent pool to prevent strategy collapse |
| Simultaneous action | 6nimmit | All players commit before reveal; see `games/6nimmit/` for the canonical implementation |

---

## c_puct (mcts.json baseline)

| Game type | Recommended | Rationale |
|-----------|-------------|-----------|
| Deterministic, deep (quoridor) | 1.4-1.6 | Standard; balanced explore/exploit |
| Hidden-info, moderate branching (splendor) | 1.4-1.8 | Slightly higher to explore diverse determinizations |
| Bluff-heavy (coup, liarsdice, 6nimmit) | 1.6-2.0 | Higher exploration needed to probe bluff/challenge space; current configs use 2.0 |
| Wide action space, low hidden info | 1.4-1.6 | Standard; world_cap helps more than c_puct tuning |

---

## opponent_selection (mcts.json baseline)

| Value | When to use |
|-------|-------------|
| "puct" | Default. Deterministic games, games with moderate hidden info |
| "prior" | Bluff-heavy hidden-info games (loveletter, coup, 6nimmit, liarsdice). Mitigates ISMCTS strategy fusion / opponent omniscience at non-root opponent nodes. |

Set in mcts.json baseline ONLY. All profiles inherit it. Never override per-profile.

---

## world_cap (mcts.json baseline)

`world_cap` trades off random-world sampling variance (`O(1/√K)`) against post-chance subtree depth (`sims / K`). Now that Gumbel uses slice-aligned CRN (`wk = slice % K`, fixing the legacy `gcd(m_active, K)` aliasing bug), the optimal `world_cap` scales roughly as **`K ∝ √sims`** (Double Progressive Widening) — do **not** assume `world_cap = 0` is always optimal at high budgets (e.g., 3s Splendor `w=100` beats `w=0` by `+34.9 Elo`), and do **not** copy a tiny `world_cap` tuned at `400–1000` sims directly to `20k–60k` sims.

| Setting | When |
|---------|------|
| `~1–2 × √sims` (Progressive Widening) | General starting point at target deployment budget (e.g. `~32` at 1k sims, `~80–128` at 6.5k sims, `~128–256` at 20k sims). Always A/B validate against `world_cap = 0` via `scripts/search_arena.py` at the target budget. |
| `0` (unlimited) | Best when every sim needs fresh randomness and deep post-chance trees add little (e.g. Carcassonne tile draws where `w=0` beats `w=100`). |
| `64–150` (`128` aligned to `kBeliefSamples`) | Belief-net games (to amortize determinization cost) and medium-sim self-play on stochastic games. |

- **Never set a tiny fixed `world_cap` (such as `1` or `16`) on stochastic/dice/bag-draw games** at high simulation counts — it caps world diversity and amplifies Q-value variance by 10×–40× (see `docs/experiments/gumbel_worldcap_q_fluctuation/README.md`).
- **Training self-play vs periodic eval vs high-sim deployment search**:
  - **MCTS Self-Play Training & Fine-Tuning (`PUCT` ONLY — Gumbel training is FORBIDDEN)**: Always use default **`puct`** with KataGo exploration (`c_puct: 1.4`, `fpu_reduction: 0.2`, `root_policy_temperature: 1.25 -> 1.1`, `dirichlet_shaped: true`). **Never set `selfplay_search.algorithm` to `"gumbel"` or `"turn_gumbel"`** — Gumbel's target `softmax(log pi + sigma(Q))` has no finite-entropy fixed point, forbids `root_policy_temperature` and Dirichlet noise, and coupling low `c_scale` at medium/high sims locks up interior nodes (`azul_tok` failure mode).
  - **Periodic training eval**: Use zero-tuning **`puct` (`c_puct: 1.4`, `fpu_reduction: 0.2`, `world_cap ≈ √S_bench` on stochastic games, `S_bench = 2000–4000` with `eval_leaf_batch_size: 16` on heavy Eurogames)**.
  - **High-sim deployment (`3.0s/move`)**: Tune plain **`gumbel`** (`gumbel_batch_slices: true`, `gumbel_c_visit: 50.0`, avoiding `turn_dag_share: true`) at `1.0s` (`c → m → w`), then enforce a **mandatory equal-wall-clock `3.0s` gatekeeper match against `puct (c_puct=1.4, w=w_3s*, lb_puct*)`** on fresh held-out seeds — ship `gumbel` **only** if it beats or ties `puct=1.4`; otherwise deploy the upgraded `puct=1.4` profile (see `new-game-playbook` Step 7).

---

## tail_solve (mcts.json baseline + profile override)

| Field | Typical values | Notes |
|-------|---------------|-------|
| tail_solve_enabled | false (baseline), true (eval/web_expert) | Requires C++ TailSolveTrigger registered in GameBundle |
| tail_solve_depth_limit | 6-10 | Deeper = stronger endgame but slower |
| tail_solve_node_budget | 100K-1M | Node cap for alpha-beta search |
| tail_solve_auxiliary_weight | 0.0-0.01 | Blend aux score into value; 0 = pure win/loss |

Only for games that can implement `do_action_deterministic` cleanly. Games with heavy randomness (loveletter, coup, liarsdice) have too much stochasticity to freeze into a deterministic search — not worth implementing.

---

## Network Architecture (train.json::network)

### Width by game complexity

| Game complexity | Width | Depth (layers) | Residual | block_size |
|----------------|-------|----------------|----------|------------|
| Simple (tictactoe) | 128 | 4 | false | 2 |
| Medium (loveletter) | 256 | 4 | false | 2 |
| Complex (splendor, quoridor) | 512 | 12 | true | 2 |
| Very complex (coup w/ belief) | 256 | 12 | true | 2 |

### Rules of thumb
- Residual connections essential for depth >= 6; `block_size: 2` (pairs of layers per residual block) is standard.
- On modern multi-core CPUs or GPUs, going from 256 to 512 width has modest throughput cost — prefer 512 for MLP models when hardware allows, and prefer `token_transformer` + `muon` (or `adamw`) for complex entity-rich games.
- Activation (MLP): always `"relu"` (no benefit from alternatives in this architecture).

### Token transformer (`network.type: "token_transformer"`)

A set transformer over entity tokens (cards, nobles, players, bank...) instead
of one flat MLP input. Each slot gets a per-type projection plus an entity-id
embedding and **no positional embedding**, so interchangeable slots (cards
within a tier) are treated symmetrically; entity-bound actions (buy / reserve
a specific card) are scored by a pointer head on that card's token. The ONNX
input stays the flat feature vector, so the C++ inference path is unchanged.

When to use: state is a set of entities with per-entity actions — card
markets (Splendor) or a board's placed pieces and candidate cells
(Carcassonne). For small fixed states the MLP is simpler and as good.
Actions whose target has no fixed slot (a board cell, whose token moves as
the set changes) use **anchors**: each token carries an anchor id unique in
the state, and `anchor_action` binds (anchor, pointer head) to an action
(mirror `CarcassonneTokenEncoder`). Collections without a natural cap (an Ark
Nova hand) use a **variable-length** layout (`variable_tokens`, mirror
`ArknovaTokenEncoder`): one token per entity present, token type in column 3,
anchor or global bindings only, `feature_dim` 0; batches are padded to
`padded_token_count` of their longest encoding (no TensorRT).

How to enable for a game:
1. Write a token encoder whose `token_layout()` returns a `TokenLayout`
   (contract on the struct in `engine/core/feature_encoder.h`) and register
   it as a separate variant id (mirror `splendor_tok`). The base game keeps
   its MLP encoder, so old checkpoints stay valid.
2. Put the network in a separate train file passed with `--train-config`
   (mirror `games/splendor/config/train_transformer*.json`; fields: game-config).

Sizing (modern `token_transformer` + `muon` recipes):
- **Light/medium games (`splendor`, `jaipur`, `6nimmit`)**: `d_model 128, num_layers 4, num_heads 4, ffn_dim 256` (~0.6M params), or scale up to `d_model 256, num_layers 6` (~4M) for high-ceiling production runs (check [performance.md](performance.md) before scaling).
- **Medium/heavy strategy games (`harmonies`, `burgundy`, `carcassonne`, `brass`, `arknova`, `forestshuffle`)**: `d_model 192–256, num_layers 6, num_heads 6–8, ffn_dim 384–512` (~2.7M–4M params) with `RelationBias` (`rel_key_col` + `rel_link_col`), `attention: "fused"`, and `optimizer: { "type": "muon", "momentum": 0.95, "ns_steps": 5 }`.
- **Spatial / graph options**: Grids use `token_positions` + `relative_position_radius` (`carcassonne_tok`, `harmonies_tok`, `burgundy`). Prefer Full Dense Attention when `N_tokens <= ~120`; enable `graph_sparse_mask: true` only for large/graph-local boards (`carcassonne`, `brass`).

---

## Training Steps & Scale by Algorithm

| Regime | Typical steps | Episodes/step | Notes |
|--------|--------------|---------------|-------|
| Legacy CPU / small games (`tictactoe`, `loveletter`, `quoridor`) | 1k–10k | 50–100 | Skill emerges at ~200–3000 steps |
| GPU AlphaZero (`splendor`, `harmonies`, `burgundy`, `carcassonne`, `arknova`) | 3k–20k | 256–512 | Keep `sample_reuse < 1.0`, `buffer >= 100` steps, `playout_cap` 4:1 |
| GPU KLENT / PPO (`splendor`, `forestshuffle`, `burgundy`) | 3k–60k | 1024–2048 | Search-free on-policy (`leaf_batch_size: 1`), high throughput (~50k+ smp/s); see `docs/TRAINING_ALGORITHMS.md` |

"Emergence" = a new play style or strategy pattern appears in selfplay (e.g. Coup starts bluffing, Quoridor starts using walls offensively). Judge by watching replays and fixed-benchmark evals, not by loss curves alone.

---

## Learning Rate & Optimizer

### By algorithm, network, and game complexity

| Config | Optimizer | lr | Examples / Notes |
|--------|-----------|-----|---------|
| Small MLP (2–4 layers, no residual) | `adamw` | 3e-4 ~ 5e-4 | tictactoe (5e-4), loveletter (3e-4) |
| Large MLP, public/light hidden | `adamw` | 2e-4 ~ 3e-4 | quoridor (3e-4), azul (3e-4), splendor (2e-4) |
| Large MLP, bluff/mixed strategy | `adamw` | 1e-4 ~ 1.5e-4 | coup (1.5e-4), liarsdice (1e-4); noisier value signal |
| `token_transformer` AlphaZero | `muon` (preferred) / `adamw` | 3e-4 ~ 5e-4 | `muon` (`momentum: 0.95, ns_steps: 5`) consistently improves `token_transformer` across PUCT/PPO/KLENT |
| `token_transformer` **KLENT** | `muon` | **3e-4** | Pair with `alpha: 0.03, beta: 0.3, epochs: 2` (`docs/TRAINING_ALGORITHMS.md`) |
| `token_transformer` **PPO** | `muon` | **1e-4** | `3e-4` oscillates on `TokenTransformerPVNet`; keep `1e-4` + `entropy_coef: 0.003–0.01` |

### lr_schedule
Always use cosine schedule: `{ "type": "cosine", "lr_min": <lr/50 to lr/20> }`

Example: `lr=3e-4, lr_min=4e-6` (or `lr=2e-4, lr_min=4e-6`).

---

## Batch Size and Replay

Target **sample reuse below 1**: `reuse = batch_size * train_batches_per_step / new samples per step` (with `playout_cap`, count only the recorded full-search plies), with a replay buffer of about 100 or more steps of data. Every sample of a game carries the same win/loss label, so high reuse trains each game's one label many times and the value head memorises outcomes instead of generalising (symptom: diagnostics.md row 10). Carcassonne and Harmonies turned overconfident at reuse near 2 and recovered below 1, confirmed by fresh-game value probes and head-to-head games against the old runs: see the `value-overfit` skill.

| Field | Typical | Notes |
|-------|---------|-------|
| batch_size | 256-1024 | Larger = smoother gradients but slower per-step |
| train_batches_per_step | 4-12 | Together with batch_size sets sample reuse |
| replay_buffer_size | 20000-400000 | Size by how many steps of data to retain: `buffer = episodes_per_step * avg_plies * N_steps`. More steps = more diversity but older samples. |

### Replay buffer and mixed-strategy oscillation

For bluff / mixed-strategy games (Coup, Liar's Dice), replay buffer size directly affects strategy oscillation. The buffer acts as an inertial damper: gradient direction reflects the average over all samples in the buffer, not just the latest step. When the buffer is small, it turns over fast and the network chases recent trends. When large, old samples from both sides of the equilibrium coexist in the buffer and their gradients partially cancel, stabilizing the strategy.

**Empirical observation**: the oscillation period is roughly 2x the number of steps the buffer holds. With the default buffer (~50 steps of data), Coup's bluff rate oscillates with a period of ~100 steps. Increasing to 200 steps of data (buffer=400,000 for Coup) roughly doubles the period and reduces the amplitude.

For bluff games, prefer a large buffer (150-200 steps of data) over the default. The tradeoff is that the network trains on older data, but for mixed-strategy convergence the stabilization effect outweighs the staleness cost.

---

## Dirichlet Root Noise (train.json::mcts.selfplay ONLY)

| Field | Purpose | Typical values |
|-------|---------|---------------|
| dirichlet_alpha | Noise concentration. Lower = more uniform, higher = more peaked. | 0.167 (quoridor), 0.33 (splendor), 1.0-1.2 (short games) |
| dirichlet_epsilon | Noise weight (0=no noise, 1=all noise). | 0.25 (standard) |
| dirichlet_on_first_n_plies | -1 = whole game. | -1 for most; explicit value to restrict noise to opening |

### alpha by action space
- Rule of thumb for fixed `dirichlet_alpha`: `alpha ~ 10 / action_space_size` (tictactoe `1.0`, loveletter `1.0`, coup `0.5-1.2`, quoridor `0.17`).
- **Preferred for variable or wide branching (`N >= 20`)**: set `dirichlet_alpha: 0.0`, `dirichlet_total_alpha: 10.83`, and `dirichlet_shaped: true` (KataGo adaptive + log-prior shaped concentration: 50% uniform `1/N` + 50% excess log-prior capped at `max(0.01, 1/N)`). See [exploration.md](exploration.md) and [overconfidence.md](overconfidence.md).

---

## temperature_schedule (train.json::mcts.selfplay)

```json
"temperature_schedule": {
  "enabled": true,
  "initial": 0.8,
  "final": 0.1,
  "halflife_plies": 5
}
```

Uses **KataGo-style exponential halflife decay** (`Search::interpolateEarly` in KataGo):
`T(ply) = final + (initial - final) * 0.5^(ply / halflife_plies)`.
(Legacy linear `decay_plies` has been completely removed and raises `ValueError`.)

**Rule: follow KataGo's early-decay rhythm (`halflife_plies ~ 0.08 * avg_game_plies`).**
Played-move temperature picks the move actually executed from finished visit counts; it does not change search or policy targets, only the trajectory and terminal `z` labels. Sampling noisy moves deep into a game degrades play and corrupts value labels ([overconfidence.md](overconfidence.md)). Position diversity comes from `opening_exploration` + `midgame_start` ([exploration.md](exploration.md)), not from a slow played-move temperature.

- **KataGo reference (`selfplay8b20.cfg`)**: `initial: 0.8`, `final: 0.1`, `halflife_plies: 19` on ~240-ply 19x19 Go (`19 / 240 ~ 8%`).
  - At `1 * halflife_plies` (~8% of game): `50%` decayed (`T = 0.45`) — opening moves still branch cleanly.
  - At `2 * halflife_plies` (~16% of game): `75%` decayed (`T = 0.275`).
  - At `3 * halflife_plies` (~24% of game): `87.5%` decayed (`T = 0.188`) — smoothly enters near-greedy play without a step cliff.
- **Per-game `halflife_plies` (`7%-10%` of real `plies=` in `train.log`, NOT `max_game_plies`)**:
  `6 nimmt!` (~24 plies): `2`; `Azul` (~54): `4.5`; `Jaipur` (~55): `5`; `Splendor` (~59): `5`; `Quoridor` (~60): `5`; `Harmonies` (~128): `10`; `Carcassonne` (~142): `11`; `Ark Nova` (~220): `18`.
- **Empirical impact**: in `6 nimmt!` and `Harmonies`, slow temperature schedules stalled post-guidance progress because flatter network search distributions sampled blunders throughout the midgame; switching to fast early decay to `0.1` immediately restored head-to-head gains.
- **Startup verification**: printed at launch as `temperature_schedule: enabled (exp), initial=..., final=..., halflife_plies=...`.
- **Bluff / mixed-strategy games (`coup`, `liarsdice`)**: keep flat `temperature: 1.0` (`enabled: false`) or higher `final` when equilibrium play itself mixes actions.

---

## Heuristic Guidance (train.json::heuristic_guidance)

| Field | Description |
|-------|-------------|
| name | Key into heuristic.json::named |
| hold_steps | Steps at full guidance ratio before decay starts |
| steps | **Absolute** step at which the ratio reaches 0 (linear decay from `hold_steps` to `steps`; must be > `hold_steps`). E.g. hold 100 / steps 1000 = 100 held + 900 decaying |
| initial_ratio | 1.0 = 100% heuristic actions. 0.5 = 50/50. Default: **1.0**. `0.0` with `steps: 0` disables guidance. |
| temperature | Heuristic action temperature. Default: **1.0** for games requiring mixed strategies (bluff/hidden-info), **0.0** (greedy) otherwise. |
| until_win_rate | Hold until the eval win rate reaches a threshold, then decay (`steps: 0`; schema in `game-config/reference.md`). One 100-game eval is ±10%: raise `eval_games`. |

Guidance duration (prefer **light, short** guidance so the policy never locks onto the teacher):
- Default for new training / V2 runs (`< 3%` of total steps): `initial_ratio: 0.65-0.85, hold_steps: 5-15, steps: 30-80` (just enough to escape cold-start draws/random play, then let pure self-play take over — see `new-game-playbook/reference.md`).
- Adaptive cutoff: use `until_win_rate` (`steps: 0`) when the heuristic's strength relative to early training is uncertain. Avoid long `1000-2000`-step full-ratio schedules, which cause policy lock-in and waste self-play budget.

Policy target (`p` label) by teacher type: `mcts_pv` teachers (ONNX PV or C++ PV evaluator + MCTS) supervise the teacher's post-search visit distribution `p` (matching training-phase MCTS), whereas non-MCTS `rule` teachers supervise a strict one-hot `p` label on the chosen action.

---

## Opponent Pool (train.json::training)

| Field | Default | Description |
|-------|---------|-------------|
| opponent_pool_enabled | false | Self-play vs past checkpoints |
| opponent_pool_self_ratio | 0.5 | Fraction of games vs current model |
| opponent_pool_sampling | quality | `quality` or `uniform` (below) |
| opponent_pool_window | 1.0 | Opponents only from the last `window` fraction of the run so far |
| opponent_pool_quality_lr | 0.01 | Score lost per pool game the latest model wins |
| opponent_pool_uniform_mix | 0.1 | Uniform share mixed into the quality draw |

Enable for bluff/deception games (coup, liarsdice) where playing only against self leads to exploitable strategies. The pool prevents strategy collapse.

`selfplay_concurrency.opponent_pool_max_distinct`: max distinct ONNX models loaded for concurrent pool play (memory bound; 3 is typical). Each step draws that many opponents; every pool game of the step plays one of them.

Opponents are the run's `model_step_*.onnx` checkpoints (`training/opponent_pool.py`):

- `uniform` draws them all with equal chance. Late in a run most are early checkpoints the latest model beats almost every game: pool games spent on them teach little.
- `quality` (OpenAI Five, Berner et al. 2019, appendix N) gives each checkpoint a score q and draws from softmax(q) mixed with `uniform_mix` of uniform. A checkpoint enters at the top score and loses `lr / (N p)` for each pool game the latest model wins against it (a game scores (z + 1) / 2 from the latest seat's terminal value: 1 for a 2-player win, 1/2 for a draw), N being the checkpoints in the window. Checkpoints the latest model has outgrown fade from the draw; ones it still loses to keep their share, and the uniform mix keeps revisiting old ones so a forgotten weakness shows up. It uses only the pool games' own outcomes: no evaluation games. Pool games during heuristic guidance count `1 - guidance ratio`. Scores live in `models/opponent_pool.json` and survive `--resume`; the step log lists each opponent played with its draw probability and the latest model's score (`vs step_01750 p=0.21 14/20`).
- `window` (Bansal et al. 2018, opponents from Uniform(δv, v)) drops early checkpoints outright; `window = 0.5` is their δ = 0.5. Useful when early networks play too weakly to be worth a game, with either sampling.

---

## Belief Network (belief.json)

All new games and V2 upgrades requiring a learned belief network **uniformly adopt the Autoregressive Transformer Belief Network** trained with `"loss": "sequence_nll"` (see `/game-ai` → `belief-net.md`):
- **Unified architecture**: a Token Transformer context trunk encodes perspective-masked public entities and tracker-derived public behavioral/event tokens once per root position (`d_model: 128–256`, `num_layers: 2–4`, aligned to multiples of 8 for FP16 Tensor Cores), while a compact autoregressive step head (`128–256` width) scores the next hidden element conditioned on `[context, prefix]` over the exact uniform-deal log-prior (`engine/core/belief_sequence.h`).
- **Deprecated legacy types (do NOT use for new games or V2)**: `"type": "mlp"` (`"ce"`, `"bce"`, `"mse"` + categorical/IPF post-processing in `coup`/`liarsdice`/`maskmen`), `"type": "per_entity"`, and flat-feature MLP trunks exist strictly for legacy backward compatibility.

Belief logit temperature is framework-fixed at `1.0` and must not appear in `belief.json`; loaders reject it. Belief net trains alongside PV net — one update cycle per selfplay step using belief samples emitted by the same episodes. No separate training run needed.
