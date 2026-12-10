# createApp API Reference

Source: `platform/static/general/app.js`

---

## createApp(config)

Entry point for every game frontend. Called from `games/<id>/web/<id>.js`.

### Config Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `gameId` | string | yes | Game identifier (matches `games/manifest.json` and `game.json`) |
| `players` | `{min, max}` | no | Player count range (default `{min: 2, max: 2}`). Shows player-count selector when `max > 2`. Counts without a trained ONNX model are automatically disabled and labeled `暂不支持` / `N/A` using `/api/games/available`'s `supported_ai_players`. |
| `defaultNumPlayers` | int | no | Initial player count selection (default `players.min`; auto-falls back to first supported AI player count if unsupported) |
| `variants` | `{id, label}[]` | no | Optional board/version switcher rendered in the Start card when length > 1 (e.g. Harmonies `[{id:'harmonies_a_tok', label:...}, {id:'harmonies_tok', label:...}]`). Selected `id` is sent as `variant` in `POST /api/games`. |
| `defaultVariant` | string | no | Default variant `id` when `variants` is provided (defaults to `variants[0].id`) |
| `variantLabel` | string | no | Optional custom label above the variant buttons (defaults to `t('sidebar.label_variant')`) |
| `onVariantChange` | `(variantId, ctx) => void` | no | Called when user toggles variant buttons before/between games |
| `renderBoard` | `(container, gameState, ctx) => void` | yes | Renders the board into `refs.boardCol` |
| `renderPlayerArea` | `(container, gameState, ctx) => void` | no | Renders below-board player info into `refs.playerArea` |
| `getPlayerSymbol` | `(playerIdx) => string` | no | Human-readable label for a seat (e.g. `"蓝方(P0)"` / `"Black"`) |
| `defaultSeat` | string | no | Default seat picker choice: `'0'` (default), `'random'`, or `'last'` |
| `hideSeatPicker` | bool | no | Hide seat-selection UI; human fixed to last seat. Used by simultaneous-action games (6 nimmt!). |
| `showWinrateDefault` | bool | no | Default state of win-rate toggle (default `true`; hidden-info games MUST set `false`) |
| `describeTransition` | `(prevState, newState, actionInfo, actionId) => step[]` | no | Animation descriptor (strongly recommended) |
| `formatOpponentMove` | `(actionInfo, actionId, actorIdx) => string` | no | Human-readable move description for info panel & replay list |
| `formatSuggestedMove` | `(actionInfo, actionId, actorIdx) => string` | no | Human-readable hint/suggestion text |
| `onGameStart` | `() => void` | no | Called after session created — reset local UI selection state here |
| `onUndo` | `() => void` | no | Called after undo completes — reset local UI selection state here |
| `onActionSubmitted` | `() => void` | no | Called when human submits an action — clear pending draft/selection here |
| `onReplayFrames` | `(allFrames) => void` | no | Called when replay frames are loaded |
| `gameIntro` | string | no | Brief guidance text shown in sidebar until opponent's first move |
| `customGameOverModal` | `(gs, humanPlayer) => {title, text} \| null` | no | Custom game-over modal title/body (return `null` to fall back to default winner/loser/draw text) |
| `aiStepPause` | int | no | Delay in ms between consecutive AI actions (default `200`) |
| `extensions` | array | no | Custom info-panel extension renderers, each with `render(el, gameState)` |

> **Obsolete fields (do NOT use)**:
> - `difficulties` / `defaultDifficulty`: AI is unified to a single tier (`simulations: 100` in `games/*/config/web.json` with per-game tuned search parameters); the sidebar no longer renders a difficulty selector.
> - `gameTitle`: legacy unused field (title comes from the game switcher & `<title>`).

---

## ctx Object

Passed to `renderBoard` and `renderPlayerArea`. Properties:

| Property | Type | Description |
|----------|------|-------------|
| `canPlay` | bool (getter) | True when it is the human's turn and the game is active (not busy, not polling AI, not terminal, not in replay). Gate ALL board clicks and auto-submit shortcuts on this. |
| `state` | object (getter) | Internal state: `sessionId`, `gameState`, `humanPlayer`, `aiPlayers`, `busy`, `replayMode`, `difficulty`, `variant` |
| `revealHidden` | bool (getter) | True **only** during replay when the user has enabled "Reveal opponent hidden info in replay". Gate ALL opponent-private rendering (hands, face-down reserves, hidden tiles) on this — never bypass during live play. |
| `submitAction(actionId)` | function | Submit a legal action. Validates `legal_actions` and `canPlay` before sending. |
| `rerender()` | function | Force re-render of board + player area + info panel (also triggers Auto-Fit `refit`). |
| `setInfoStatus(text)` | function | **Deprecated no-op** (`info_panel.js` removed the dedicated status pill). Do NOT rely on it — render transient selection/sub-phase prompts as a contextual action banner inside the board. |

---

## gameState Object

Returned from backend, available as `ctx.state.gameState` or passed directly to `renderBoard`.

| Field | Type | Description |
|-------|------|-------------|
| `current_player` | int | Whose turn it is (0-indexed) |
| `is_terminal` | bool | Game is over |
| `winner` | int | Winner index (`-1` for draw; see `winners` for shared victory) |
| `winners` | int[] | List of winning player indices (for shared-victory games) |
| `losers` | int[] | List of losing player indices (for `loser_pays` games such as 6 nimmt! / Maskmen) |
| `victory_mode` | string | `'winner_takes'` (default) or `'loser_pays'` |
| `legal_actions` | int[] | Currently legal action IDs (empty when `legal_actions_hidden` is true) |
| `legal_actions_hidden` | bool | True when active actor is an AI holding hidden info |
| `human_player` | int | Human's seat index |
| `ai_players` | int[] | AI seat indices |
| `state` | object | Game-specific state dict from C++ `StateSerializer` (filtered to viewer's legal visibility) |
| `action_info` | object | Info about the action just played (set in response to `/action`) |
| `last_action_info` | object | Info about the last action played (set client-side after AI moves) |
| `last_action_id` | int | Last action ID |
| `last_action_actor` | int | Who played the last action |
| `events` | array | Public events emitted by the last action (used for simultaneous reveals etc.) |
| `num_players` | int | Number of players in this session |
| `ply_index` | int | Current ply number (in replay frames) |
| `last_actor` | string | Tag of last actor (e.g. `"player_0"`) for undo loop |
| `is_turn_start` | bool | Whether this is the start of a logical turn |

Game-specific fields live under `gameState.state` (not merged into top level). Access them as `gameState.state.factories`, `gameState.state.players`, etc.

---

## describeTransition

`describeTransition(prevState, newState, actionInfo, actionId)` returns an animation step array. For the complete step type reference, pitfalls, cancellability, and multi-phase choreography guide, use the `/web-animation` skill.
