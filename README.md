# DinoBoard

**中文版:** [README_CN.md](README_CN.md) | **Play online (in-browser WASM + ONNX AI, no install):** [dino-board.github.io/DinoBoard](https://dino-board.github.io/DinoBoard/)

> **Drop a rulebook. Ship a superhuman AI.**
>
> Tell an LLM "add Azul" in one sentence — it reads the rulebook,
> writes the C++ rules engine, runs the full test suite, trains an
> AI, and optionally generates the web frontend. You just sign off.

An AlphaZero-style framework for **general board games**, turning
"rule engine + AI decision + human verification (built-in web UI or
external test platform API)" into an end-to-end loop that stays
trustworthy under LLM-assisted development.

---

## Core mechanisms

Three mechanisms keep the rules engine and AI decision path
trustworthy even under vibe coding:

1. **Per-field visibility tagging** — each game declares a per-slot
   "who can see this" tag. The framework walks this manifest once to
   produce a **masked observation view** shared by snapshot, hash,
   and encoder. Hidden slots structurally read as a placeholder —
   truth can never leak through.

2. **Physical GT/AI separation** — ground truth advances the game;
   per-player AI sessions only see the message stream. The AI has no
   interface to obtain a truth pointer. Structural safety, not
   contractual.

3. **Recommended web frontend (or API-connected test platform)** —
   training metrics can look fine while the AI throws a winning move;
   a human spots it within 30 seconds of play. A built-in web UI is
   recommended, though games integrated with an external test
   platform via the `GameSession` API (such as current medium/heavy
   strategy games like Ark Nova, Brass: Birmingham, and Forest
   Shuffle) don't need one.

See [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md) for the full
algorithm walkthrough.

---

## Games (25)

| Game | Type | 2p | 3p | 4p | Web UI |
|------|------|----|----|----|--------|
| TicTacToe | perfect info | ✓ | — | — | ✓ |
| Quoridor | perfect info | ✓ | — | — | ✓ |
| Azul | random | ✓ | ✗ | ✗ | ✓ |
| Splendor (incl. 4p 2v2) | random + light hidden info | ✓ | ✗ | ✗ | ✓ |
| Love Letter | random + hidden info | ✓ | ✓ | ✓ | ✓ |
| Coup | bluff | ✗ | ✗ | ✗ | (gated) |
| 6 nimmt! | simultaneous + hidden info | ✓ | ✗ | ✗ | ✓ |
| Liar's Dice | bluff | ✓ | ✓ | ✓ | ✓ |
| Harmonies (Side A/B & Pulse) | random | ✓ | ✗ | ✗ | ✓ |
| Jaipur | random + hidden info | ✓ | — | — | ✓ |
| Carcassonne | random + hidden info | ✓ | — | — | ✓ |
| Maskmen | hidden info | — | ✓ | ✗ | ✓ |
| Ark Nova (Base + Marine Worlds) | random + hidden info | ✗ | — | — | — |
| Brass: Birmingham | random + hidden info | ✓ | — | — | — |
| The Castles of Burgundy (2019 & 1st Ed.) | random (dice + bag draw) | ✓ | — | — | ✓ |
| Forest Shuffle (Base / Alpine + Woodland Edge) | random + hidden info | ✓ | — | — | — |
| 7 Wonders Duel (Base / Pantheon + Agora) | random + hidden info | ✗ | — | — | (gated) |
| Ticket to Ride | random + hidden info | ✗ | — | — | (gated) |
| Sea Salt & Paper (Base / Salt + Pepper) | random + hidden info | ✗ | — | — | — |
| Wingspan (BGA Competitive / Full 180) | random + hidden info | ✗ | — | — | — |
| Brass: Lancashire | random + hidden info | ✗ | ✗ | ✗ | — |
| Castle Combo (Base + Out of the Woods) | random + hidden info | ✗ | — | — | — |
| Terraforming Mars | random + hidden info | ✗ | — | — | — |
| Lost Ruins of Arnak (Bird / Snake Temple) | random + hidden info | ✗ | — | — | — |
| The White Castle | random + hidden info | ✗ | ✗ | ✗ | — |

> Cell legend: ✓ = trained network available (or built-in Web UI), ✗ = supported variant (C++ rules engine & encoder ready) without a trained network yet, — = not supported / no built-in Web UI.

---

## Quick start

### Requirements

- **C++17 compiler** — Mac: `xcode-select --install`; Linux:
  `apt install build-essential`
- **Python >= 3.9** with `pybind11` and `torch`
- **ONNX Runtime** — Mac: `brew install onnxruntime`; Linux/Windows:
  bundled in the repo or download from
  [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases)

### Build

```bash
python3 -m pip install -e .
python3 -c "import dinoboard_engine; print(dinoboard_engine.available_games())"
```

### Pretrained Model Weights

Pretrained `.onnx` model weights are decoupled from Git history so clones stay small and fast.
All trained FP32 weights are hosted on **GitHub Releases** ([`models-v1`](https://github.com/Dino-Board/DinoBoard/releases/tag/models-v1)) and indexed with exact SHA256 checksums and URLs in [`models/manifest.json`](models/manifest.json).

Use `scripts/sync_models.py` to pull weights into `games/<game>/model/` (and automatically generate local GPU `fp16/*.onnx` caches):

```bash
# 1. Pull all pretrained models + auto-generate GPU fp16/*.onnx caches:
python3 scripts/sync_models.py

# 2. Pull online-play models only (skip teacher/benchmark models; add --no-fp16 on CPU-only machines):
python3 scripts/sync_models.py --online-only --no-fp16

# 3. Pull specific game(s) only (e.g., on a single-game training server):
python3 scripts/sync_models.py --game burgundy,splendor

# 4. Optional download mirror for mainland China servers:
GITHUB_MIRROR=https://ghfast.top python3 scripts/sync_models.py --game burgundy

# 5. Verify local checksums against models/manifest.json or refresh local fp16/ caches offline:
python3 scripts/sync_models.py --verify
python3 scripts/sync_models.py --fp16-only

# 6. Maintainers — publish newly trained FP32 ONNX weight(s) to Release & update models/manifest.json:
python3 scripts/sync_models.py --publish games/<game>/model/<variant>_2p.onnx
```

### Test

```bash
python3 setup.py build_ext --inplace
python3 scripts/run_tests.py -j 8
```

`scripts/run_tests.py` runs pytest files in parallel without requiring
`pytest-xdist`, with isolated per-worker ONNX model caches. Use
`python3 scripts/run_tests.py --serial` when reproducing a file-order issue.

### Train

```bash
GAME=splendor
RUN_DIR=runs/${GAME}_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"

# CPU (adjust --workers to your core count)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python3 -m training.cli --game "$GAME" --output "$RUN_DIR"     --workers 4 > "$RUN_DIR/train.log" 2>&1 &

# GPU/CoreML: add --providers cuda,cpu or --providers coreml,cpu
# Token transformer on several GPUs:
#   python3 -m training.cli --game splendor_tok \
#     --train-config games/splendor/config/train_transformer_kata_guided.json \
#     --output runs/splendor_tok --providers cuda,cpu --devices 0,1
```

### Web play

```bash
python3 scripts/sync_models.py --online-only --no-fp16   # pull trained web models first
cd platform && python -m uvicorn app:app --host 0.0.0.0 --port 8000
open http://localhost:8000
```

---

## Adding a new game

1. Mirror the closest existing game's implementation
2. Copy `tests/<closest>/test_checklist.py`, change `GAME = "..."`
3. Iterate on test failures — `pytest tests/<new_game>/` all-green
   means "game is ready"
4. `python -m training.cli --game <id>` kicks off training
5. Verify via the web UI (recommended) or an external test platform over the `GameSession` API

---

## Scope boundaries

DinoBoard is built on AlphaZero / ISMCTS with a god-view visibility
schema. Two structural mismatches don't fit:

1. **Precise mixed-strategy equilibria** (Texas Hold'em) — AlphaZero/ISMCTS trains deterministic policies and cannot converge to exact Nash mixed equilibria; approximate mixing (Coup / Liar's Dice bluffs) is in scope
2. **Closed-eye phases** (Werewolf night) — `viz` is a deterministic god-view function and cannot represent higher-order uncertainty ("not knowing whether an opponent gained information")

---

## Docs

- [FEATURES_OVERVIEW.md](FEATURES_OVERVIEW.md) — capabilities at a glance
- [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md) — algorithm walkthrough
- [docs/TRAINING_ALGORITHMS.md](docs/TRAINING_ALGORITHMS.md) — Training algorithms configuration guide (AlphaZero / PPO / KLENT)
- [docs/EXTENDING_NETWORK_AND_SEARCH.md](docs/EXTENDING_NETWORK_AND_SEARCH.md) — modular networks, plugin search registry & TD(λ) ban
- [docs/INFERENCE_OPTIMIZATION.md](docs/INFERENCE_OPTIMIZATION.md) — ONNX opset 17, fused attention, CUDA Graphs, IoBinding & FP16 sidecar
- [docs/FRAMEWORK_DESIGN_RATIONALE.md](docs/FRAMEWORK_DESIGN_RATIONALE.md) — design motivation
- [docs/experiments/](docs/experiments/README.md) — reproducible experiment bundles (Splendor KLENT 1h & 12h, CRN Gumbel 4-game tuning, Gumbel/world_cap Q-fluctuation analysis, Harmonies multi-action search)
- `docs/games/<game>_api.md` — per-game API integration specifications (`docs/games/*.md`, including `arknova_api.md`, `brass_api.md`, `burgundy_api.md`, `forestshuffle_api.md`, `sevenwondersduel_api.md`, `tickettoride_api.md`, `thewhitecastle_api.md`)
