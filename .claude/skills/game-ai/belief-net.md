# Learned Belief Network Reference (Unified Autoregressive Transformer)

## When to use

Uniform `randomize_unseen` degenerates when opponents' hidden state (private hands, secret objectives, hidden roles, concealed dice) is strongly conditioned on public action history — e.g. drafting/passing cards from a display, paying away or discarding synergy cards, bidding, or bluffing. A learned belief network replaces the uniform prior with an action-conditioned joint posterior over unseen elements.

Do **not** add a learned belief network when hidden state comes purely from public uniform randomness without private player selection (e.g. blind bag draws or unpeeked shuffled draw decks); faithful `IBeliefTracker::randomize_unseen` over the remaining multiset is already exact.

## Unified architecture: Autoregressive Transformer Belief Network

All new games and V2 upgrades that require a learned belief network **uniformly use an Autoregressive Transformer Belief Network** trained with `"loss": "sequence_nll"` over `engine/core/belief_sequence.h`:

1. **Autoregressive joint deal factorization** (`belief_sequence.h`):
   - Hidden holdings across `segments` (opponents / hidden zones) are generated one element at a time in canonical ascending class order out of the observer's unseen pool.
   - At each step, the model predicts residual logits over `classes`, which are **added directly to the exact uniform-deal log-prior** (elements outside the pool, violating ascending order, or leaving too few elements to finish the segment receive `-inf`).
   - **Exactness & zero-init guarantee**: every sampled sequence is guaranteed to be a valid joint deal satisfying card exclusivity and hand-size conservation; zero-initializing the final output projection starts training from the exact uniform legal deal, so the network only learns deviations from uniform.
2. **Two-stage Transformer context + lightweight step decoder**:
   - **Context encoder (Token Transformer)**: encodes the perspective-masked public state and tracker-derived public behavioral history as structured tokens **once per MCTS root position**.
   - **Autoregressive step head**: consumes the cached Transformer position representation together with the step `prefix` (`prefix_dim(layout)` floats: elements assigned to each segment so far, active-segment one-hot, and previous-element one-hot) to score the next hidden element across all unique prefixes in batch (`IBeliefEvaluator::evaluate_steps`, two-input ONNX `features` + `prefix`).

## Structured token encoding rules (no flat / reverse-pad chains)

Encode public deduction signals as **structured tokens** aligned with the game's Token Transformer design — never as monolithic hand-crafted flat vectors or `Maskmen`-style fixed-length reverse+pad MLP chains:

- **Candidate & entity tokens**: emit tokens for cards/elements in the unseen pool and public board/tableau/discard entities, carrying intrinsic attributes, unseen-pool availability, public `known` / `maybe` flags, and opponent synergy / marginal-VP affinity wrt their visible board.
- **Perspective-rotated player tokens**: rotate all seat indices relative to the observer (`rel_seat = (abs_seat - perspective_player + N) % N`, `0 = me`), exposing public hand sizes, open slot capacities, and explicit **unrealized / latent points**.
- **Public event & behavioral history tokens (stored on `IBeliefTracker`)**:
  - Reconstruct public history (cards drafted vs passed in a display, tags/suits discarded as costs, claims, challenges, bids) strictly from `observe_public_event` on `IBeliefTracker` — **never** on `IGameState` schema (keeps DAG node hashes narrow and avoids snapshot bloat).
  - Emit bounded recent public events as event tokens (or per-kind behavioral count features attached to entity/player tokens) with perspective-rotated actor seats. Never build fixed-length reverse-ordered zero-padded flat blocks for feed-forward MLPs.
  - **Tracker-null safe**: if `tracker == nullptr`, emit clean empty/default event state without dereferencing null.

## GameBundle & C++ engine interfaces

```cpp
// engine/core/game_registry.h — inside GameBundle
std::unique_ptr<IBeliefFeatureExtractor> belief_feature_extractor;
std::string                              belief_model_path;
std::unique_ptr<IBeliefLabelExtractor>   belief_label_extractor;
```

- **`IBeliefFeatureExtractor`** (`engine/core/belief_feature_extractor.h`):
  - Reads **only** `masked_state` (`viz=0` slots replaced by `kPlaceholder*` sentinels) and `const IBeliefTracker*`.
  - Declares `sequence_layout()` returning `BeliefSequenceLayout{classes, segments}` with `output_logit_count() == classes` (exposed in `game_metadata()` as `belief_sequence_layout`).
- **`IBeliefLabelExtractor`** (`engine/core/belief_label_extractor.h`):
  - **GT-side training plumbing only** — reads `truth_state` during self-play sample emission (`hand_counts` = true hidden holdings per opponent segment, `remaining` = observer's unseen pool, `alive_per_opp` = active mask). Structurally unreachable from MCTS or AI sessions.
- **`IBeliefEvaluator`** (`engine/core/belief_evaluator.h`):
  - Runtime ONNX evaluator (`OnnxBeliefEvaluator`). Runs `evaluate_steps(features, prefixes, rows, logits)` for the two-input autoregressive graph. When `belief_model_path` is empty, `prepare_for_root` is a no-op and `randomize_unseen` falls back cleanly to uniform legal deal sampling.

## Tracker integration (`prepare_for_root` & runtime cost rules)

1. At MCTS root (`IBeliefTracker::prepare_for_root`), build `belief_sequence::Problem{pool, sizes}` strictly from `viz=1` slots + public tracker state (never peek at `viz=0` slots — `BUG-032`).
2. Draw a batch of `kBeliefSamples` (typically `128`, matching `world_cap`) complete joint deals in one `belief_sequence::sample(...)` call (one `evaluate_steps` call per hidden card position, deduplicating identical prefixes).
3. Cache the sampled deals behind `std::shared_ptr<const ...>` tagged with `(root_player, perspective_state_hash)`:
   - MCTS clones the tracker for every world and inner simulation; storing deals behind `shared_ptr` makes tracker cloning `O(1)`.
   - `evaluate_steps` runs on a lightweight CPU ORT session on the search thread so small root prefix batches never queue behind large GPU PV leaf batches.
4. At each world entry, `randomize_unseen` picks one cached joint deal, writes the opponent hidden slots, and shuffles the remaining unseen pool into hidden deck/discard slots.
5. Training logs report `b_loss` (nats per hidden element) and `b_gain` (nats gained over the exact uniform deal prior; `b_gain > 0` measures true hand-reading skill beyond card counting).

## Invariants

- **Fixed logit temperature (`1.0`)**: belief logit temperature is framework-fixed at `board_ai::kBeliefTemperature = 1.0`. Never add `temperature` to `belief.json` (loaders reject it) or apply ad-hoc temperature scaling in trackers.
- **DEC-004 (independent PV & belief pipelines)**: belief net has its own ONNX file (`<game>_belief_<N>p.onnx` + optional `fp16/` sidecar), config (`games/<id>/config/belief.json`), and replay buffer (`belief_buffer.npz`), co-trained automatically alongside the PV net in `training.cli`.

## Deprecated legacy patterns (do NOT use for new games or V2)

Older implementations in the repository remain supported by config loaders strictly for backward compatibility and **must not** be copied into new games or V2 iterations:
- Flat categorical / marginal / expected-count MLPs (`"type": "mlp"` with `"ce"`, `"bce"`, or `"mse"` in `coup`, `liarsdice`, `maskmen`) and per-game IPF / weighted-urn posterior post-processing;
- Shared flat-card MLPs (`"type": "per_entity"`);
- Early flat-feature MLP trunks inside `"type": "autoregressive"` (`architecture: [256, ...]` over hand-packed flat vectors) and `Maskmen`-style fixed-length reverse+pad flat history chains.
