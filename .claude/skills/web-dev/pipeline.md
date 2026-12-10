# AI Pipeline, Advanced Operations & Replay

## 1. AI Pipeline — Single-Tier AI & Precompute

DinoBoard uses a **unified single AI tier** configured per game in `games/<id>/config/web.json` (`web_expert` & `analysis` both set to `simulations: 100`, with each game's tuned `search` block such as `gumbel` / `turn_gumbel`, plus `c_puct`, `world_cap`, `fpu_reduction`, `tail_solve`, etc.). If a requested player count has no trained ONNX model on disk, `sessions.py` falls back gracefully to the registered heuristic selector, while the sidebar automatically disables unsupported player counts (`暂不支持` / `N/A`) based on `/api/games/available`'s `supported_ai_players`.

Every human-to-play position runs MCTS **once** (precompute). The result serves two purposes:
- Smart hint (if requested)
- Drop-score analysis (after human plays)

### Pipeline state machine

```
[AI move done] → [done] → start precompute (background)
     ↓ human plays
[queued] — submitted to thread pool, waiting for worker
     ↓
[analyzing] — wait for precompute, read action_values[chosen], compute drop
     ↓
[ai_thinking] — AI's MCTS decision
     ↓
[done] — trigger next precompute, loop

Error path: any exception → [error] (with pipe["error"] message)
```

`[analyzing]` is a cache read, NOT a new MCTS. Only when precompute failed (cancelled, timeout) does it run inline MCTS as fallback.

### Multi-step AI turns: backend walks ONE action, frontend loops

A pipeline worker invocation computes and commits **exactly one** AI action. For games where one player takes multiple sub-actions in a row (intra-turn multi-action like Jaipur's exchange phases, Harmonies' select-slot → place-tokens → take-card sequence, or Burgundy's bonus sub-phases), **do not loop in the worker**. The frontend `app.js` `pollPipeline` loop already drives this:

```
[ai action arrives] → animate → render → if current_player still ∈ ai_players:
    POST /ai-action again → next worker invocation → next single action → ...
```

Looping inside the worker collapses every sub-action into a single transition that overwrites `pipe["ai_action"]` / `pipe["ai_action_info"]`. The frontend only ever sees the LAST sub-action; every intermediate animation is lost. If a multi-action AI turn appears to "stall" or "skip steps", fix it at the **game-rules level** (`do_action_fast` / phase machine / `legal_actions`).

### Drop-score calculation

From the precompute MCTS result, each root edge has N-dim Q values:
- `best_wr = (root_values[human_player] + 1) / 2`
- `actual_wr = (action_values[chosen][human_player] + 1) / 2`
- `drop = (best_wr - actual_wr) * 100`

Thresholds: ≥5% = mistake (warn), ≥10% = blunder.

---

## 2. Advanced Operations (Framework-Provided)

All handled by the framework — game code does NOT implement these:

| Operation | Mechanism |
|-----------|-----------|
| **Undo** | Loops `step-back`, skipping AI responses and consecutive same-player moves (via `last_actor`). Cancels pipeline & active animations (`cancelTransition()`), rebuilds session, triggers new precompute. |
| **Smart hint** | Reuses precompute result. If precompute still running, waits up to 8s. Does not trigger additional MCTS. |
| **Win-rate toggle** | Controls info-panel win-rate pill + mistake markers. Default state from `config.showWinrateDefault` (MUST be `false` for hidden-info games — root values include true hidden state). |
| **Replay viewer** | Available on **all** terminal games (and via JSON upload). Supports `1x`/`2x` playback speed, jump to mistake/blunder, toggle hidden-info reveal (`ctx.revealHidden`), and explicit `Exit replay` button. |

> **Turn ownership invariant**: `POST /api/games/{id}/action` only accepts actions when `gs.current_player == sess["human_player"]` and `!actor_is_opaque`. AI turns always execute via `/ai-action`.

### Interaction & Async-Race Safety

- **Generation guards (`sessionGen`, `playGen`, `renderGen`)**: `app.js` increments `sessionGen` on every new game and calls `cancelTransition()` before starting a new game, undoing, or entering replay — stale async callbacks are ignored and never overwrite current state.
- **Game-over modal guard (`gameOverShown`)**: Prevents the terminal modal from popping repeatedly when the user toggles checkboxes or triggers re-renders at game end.

---

## 3. C++ Components for Web

Two C++ functions registered on `GameBundle` that the web frontend consumes:

### StateSerializer
`(const IGameState&) -> AnyMap` — serializes game state to JSON for the frontend.

The frontend receives this via `GET /api/games/{session_id}` under `gameState.state`. Framework fields (`current_player`, `legal_actions`, `winner`, `human_player`, etc.) stay at the top level; game-specific serializer fields are not merged into the top-level object.

### ActionDescriptor
`(ActionId) -> AnyMap` — translates an action ID to a human-readable description. Used by `formatOpponentMove` and `formatSuggestedMove` in the frontend.

---

## 4. Framework-Provided UI

`createApp` injects these automatically — game code does NOT implement them:

| Feature | Description |
|---------|-------------|
| Auto-Fit & Zoom controls | `ResizeObserver` Auto-Fit (~92% viewport, `[50%, 125%]`), per-game manual zoom persisted at `dino_board_zoom.<gameId>`, click percentage to reset to Auto-Fit |
| Supported player counts | Automatically disables unsupported player-count buttons (`暂不支持` / `N/A`) from `/api/games/available`'s `supported_ai_players` |
| Variant switcher | Optional `config.variants` buttons in Start card (e.g. Harmonies Side A / Side B), forwarded as `variant` to `POST /api/games` |
| Sidebar collapse | Toggle button; triggers `refs.refit()` automatically |
| Info panel | Turn indicator, opponent move pill, win-rate pill, suggestion pill, custom extensions |
| Replay viewer | Available after any finished game; `1x`/`2x` speed, mistake/blunder jump, `Exit replay`, frame-synced text & non-blocking `reveal` toast |
| i18n | `t(key)` with auto language detection (`zh` / `en`) |

### Allowed imports (game JS should only import these)

| Module | Exports | Use |
|--------|---------|-----|
| `/static/general/app.js` | `createApp(config)` | **Only** entry point |
| `/static/general/i18n.js` | `t`, `tList`, `register`, `getLang`, `setLang` | Translation |
| `/static/general/api.js` | `apiGet`, `apiPost`, `API_BASE` | Only for non-standard API calls (rare) |

**Do NOT import** `sidebar`, `modal`, `info_panel`, `replay`, `animate`, `layout`, `pipeline` — these are framework-internal. Influence info panel content via `config.extensions` or `config.formatOpponentMove`.

---

## 5. Replay Format & Playback Semantics

Unified JSON format for online games and evaluation scripts:

```json
{
  "game_id": "burgundy",
  "seed": 42,
  "players": { "player_0": {"name": "model", "type": "model"}, ... },
  "result": {"winner": 0, "draw": false, "total_plies": 75},
  "action_history": [42, 130, 5, ...],
  "frames": [...]
}
```

- `frames` optional — online games include full frames with analysis; eval scripts only include `action_history`, frontend builds frames on load via `POST /api/replay/build`.
- **Frame-sync semantics**: When animating step `idx` (from `allFrames[idx - 1]` to `allFrames[idx]`), the info panel displays the move being animated (`allFrames[idx - 1]`'s board transitions via `frame`'s action) so move description and board animation stay synchronized instead of jumping a ply ahead.
- **Autoplay**: Clicking Play at the terminal frame restarts from frame 0 automatically; pausing cancels the active sleep immediately (`wakeable sleep` + `playGen`) so no duplicate playback loops can ever run concurrently.

---

## 6. Internal API Endpoints

Handled by `createApp` internally — game code does not call these directly:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/games/available` | GET | Game list, display names, `has_web`, `supported_ai_players` |
| `/api/games` | POST | Create session (accepts `game_id`, `seed`, `human_player`, `num_players`, `difficulty`, optional `variant`) |
| `/api/games/{id}` | GET | Get viewer-filtered state |
| `/api/games/{id}/action` | POST | Submit human action (rejected unless `current_player == human_player`) |
| `/api/games/{id}/ai-action` | POST | Trigger single AI move |
| `/api/games/{id}/ai-hint` | POST | Get hint from precompute |
| `/api/games/{id}/step-back` | POST | Undo single ply (looped by frontend for logical undo) |
| `/api/games/{id}/pipeline` | GET | Poll AI status |
| `/api/games/{id}/replay` | GET | Get replay frames |
| `/api/replay/build` | POST | Build frames from `action_history` |

---

## 7. GitHub Pages Static WASM + ONNX Runtime Web Mode

`scripts/build_gh_pages.py` bundles all enabled web games into a 100% static browser-local site (Emscripten WASM C++ engine + self-hosted `onnxruntime-web` running inside a Web Worker, with ONNX models cached in the browser Cache API):

- **Transparent API transport**: In static builds, HTML injects `window.__DINOBOARD_PAGES__ = { basePath }`. `platform/static/general/api.js` detects this flag and routes every `apiGet` / `apiPost` call to `platform/static/wasm/local_api.js` → `worker.js` instead of HTTP `fetch`.
- **Frontend compatibility rules**:
  - **NEVER call raw `fetch('/api/...')`** in game JS — always go through `createApp` or `apiGet`/`apiPost` from `/static/general/api.js` so static Pages builds work identically to FastAPI.
  - Keep static `/static/...` and `/games/...` paths as plain string literals in `.html`/`.js` so `build_gh_pages.py::rewrite_text_for_base_path()` rewrites them cleanly for sub-path hosting (e.g. `/DinoBoard/...`).
  - Whenever adding a new C++ source file under `engine/` (e.g. a new search algorithm), also add it to `scripts/build_gh_pages.py::compile_wasm()` (games' own `.cpp` files are picked up automatically from `games/manifest.json`).
