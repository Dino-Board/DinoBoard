# Web Frontend Patterns

Common patterns, directory structure, browser verification workflow, and pre-ship checklist for game web frontends.

---

## i18n Setup

Every game frontend must use the platform i18n system. Import and register translations at the top of your game JS file.

```javascript
import { createApp } from '/static/general/app.js';
import { t, tList, register } from '/static/general/i18n.js';

register({
  zh: {
    'mygame.action_take': '拿取',
    'mygame.action_pass': '跳过',
    'mygame.card_names': ['公爵', '刺客', '队长', '大使', '伯爵夫人'],
  },
  en: {
    'mygame.action_take': 'Take',
    'mygame.action_pass': 'Pass',
    'mygame.card_names': ['Duke', 'Assassin', 'Captain', 'Ambassador', 'Contessa'],
  },
});
```

- Key format: `<game_id>.<semantic_name>`
- Use `t('key')` for strings, `t('key', { param: value })` for interpolation (`{param}` in template).
- Use `tList('key')` for array-valued entries (color names, card names).
- Lookup order: current language -> `'en'` fallback -> key itself (visible "missing" rather than blank).
- Language detection: localStorage `dinoboard.lang`, then `navigator.language`. Toggle triggers page reload.

---

## Allowed Imports

Game JS files may import from:

| Module | Exports |
|--------|---------|
| `/static/general/app.js` | `createApp` |
| `/static/general/i18n.js` | `t`, `tList`, `register`, `getLang`, `setLang` |
| `/static/general/api.js` | `apiPost`, `apiGet`, `API_BASE` (rarely needed directly) |

Do NOT import from `sidebar.js`, `animate.js`, `layout.js`, `info_panel.js`, `replay.js`, `modal.js`, `pipeline.js` — these are internal to the platform.

Also **never call raw `fetch('/api/...')`** in game JS — always use `apiGet`/`apiPost` from `/static/general/api.js` so the game works seamlessly in GitHub Pages browser-local WASM mode (`window.__DINOBOARD_PAGES__`). Keep `/static/...` asset URLs as plain string literals so `scripts/build_gh_pages.py` can rewrite `basePath`.

---

## Seat Rotation

For multiplayer games, rotate the display so the human player always appears at the "bottom" or "self" position.

```javascript
function rotatedIndex(absoluteIdx, humanPlayer, numPlayers) {
  return (absoluteIdx - humanPlayer + numPlayers) % numPlayers;
}

// In renderBoard:
const myIdx = ctx.state.humanPlayer;
const numP = gameState.num_players || 2;
for (let abs = 0; abs < numP; abs++) {
  const display = rotatedIndex(abs, myIdx, numP);
  // display=0 is always "me", display=1 is "next clockwise", etc.
}
```

For `getPlayerSymbol`, return labels in absolute indexing (the platform handles rotation for display).

---

## Hidden Info, Replay & Auto-Submit Guards

Four recurring real-world bugs to prevent by construction:

1. **Always gate opponent private rendering on `ctx.revealHidden`**:
   - Live play: opponent hands / face-down reserves stay face-down (and backend strips them anyway).
   - Replay with "Reveal opponent hidden info" checked: `ctx.revealHidden === true` and `gameState.state` carries truth — render opponent cards face-up! (Missing this gate made Maskmen unable to inspect opponent hands during replay.)
2. **Always gate auto-submit helpers on `ctx.canPlay && !ctx.state.replayMode`**:
   - If your UI auto-submits trivial choices (e.g. Coup losing your last influence card), NEVER fire `ctx.submitAction()` during replay or when `!ctx.canPlay`.
3. **Never inherit dark-sidebar colors into light modals/flyers**:
   - Explicitly set `color: #1e293b` (or dark foreground) on white cards, popups, and reveal modals so light text never becomes white-on-white.
4. **Reset local UI draft state in `onGameStart`, `onUndo`, and `onActionSubmitted`**:
   - Clears stale selected die/card/hex highlights immediately whenever a session resets or an action commits.

---

## Board Variants Pattern

When a game has multiple board layouts or rulesets with distinct registered engine variants (e.g. Harmonies Side A River `harmonies_a_tok` vs Side B Islands `harmonies_tok`):
1. Ensure every variant is declared in `games/<id>/config/game.json` under `variants` and registered in C++.
2. Pass `variants` + `defaultVariant` to `createApp(...)`:
   ```javascript
   variants: [
     { id: 'harmonies_a_tok', label: t('harm.variant_a') },
     { id: 'harmonies_tok', label: t('harm.variant_b') },
   ],
   defaultVariant: 'harmonies_tok',
   ```
3. Read geometry/action layout from `gameState.state` (e.g. `board_side`, `board_columns`, `action_layout`) instead of hardcoding a single variant's constants, and show the active variant clearly in the board header.

---

## Directory Structure

```
games/<id>/web/
  index.html      -- minimal HTML shell (loads game JS as module)
  <id>.js         -- main game frontend (imports createApp, registers i18n, calls createApp)
  styles.css      -- game-specific styles (loaded by index.html)
```

### index.html template

```html
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DinoBoard - MyGame</title>
  <script>(function(){var l=localStorage.getItem('dinoboard.lang');if(!l){l=(navigator.language||'').toLowerCase().indexOf('zh')===0?'zh':'en';}document.title='DinoBoard - '+(l==='zh'?'我的游戏':'MyGame');})();</script>
  <link rel="stylesheet" href="/static/common.css">
  <link rel="stylesheet" href="/static/general/layout.css">
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <script type="module" src="<id>.js"></script>
</body>
</html>
```

### Typical game JS template

```javascript
import { createApp } from '/static/general/app.js';
import { t, tList, register } from '/static/general/i18n.js';

register({ zh: { /* ... */ }, en: { /* ... */ } });

const uiState = { selected: null };
function resetUi() { uiState.selected = null; }

function renderBoard(container, gs, ctx) {
  if (!gs) { container.innerHTML = ''; return; }
  // Build/update DOM. Gate interactivity on ctx.canPlay.
  // Gate opponent-private display on ctx.revealHidden.
  // Call ctx.submitAction(actionId) on spatial clicks.
}

function describeTransition(prev, next, actionInfo, actionId) {
  const steps = [];
  // Build fly/popup/reveal steps comparing prev vs next state.
  return steps;
}

createApp({
  gameId: '<id>',
  players: { min: 2, max: 4 },
  renderBoard,
  describeTransition,
  getPlayerSymbol: (idx) => t(`<id>.player_${idx}`),
  formatOpponentMove: (info, actionId, actor) => { /* ... */ },
  formatSuggestedMove: (info, actionId, actor) => { /* ... */ },
  showWinrateDefault: true, // set false for hidden-info games!
  onGameStart: resetUi,
  onUndo: resetUi,
  onActionSubmitted: resetUi,
});
```

---

## Browser E2E Verification Loop (Mandatory Before Shipping)

Static code inspection misses visual clipping, contrast bugs, and animation timing glitches. Always verify against a running local server:

1. Start local web server (`python platform/app.py` on port `8000`; never touch isolated production bridge services on `:8765`/`:8768`/`:8771`).
2. Open `/games/<id>/` in a real browser and **capture screenshots** before start, mid-game, and at terminal/replay.
3. Verify geometry via DevTools/CDP:
   - `.board-content` `getBoundingClientRect().top >= 0` and `left >= 0` (zero edge clipping under Auto-Fit!).
   - Unsupported player counts display `暂不支持` and are `disabled`.
   - Zero console errors / uncaught rejections.
4. Play through real turns: human action → animation → AI response → Hint → Undo → Terminal modal → **Replay autoplay (`1x` and `2x`)** + Pause + Prev/Next + `Exit replay`.
5. Run backend web tests: `PYTHONPATH=.:build pytest tests/framework/test_web_config.py tests/framework/test_web_hidden_actions.py tests/framework/test_web_no_hidden_info.py tests/framework/test_web_public_hand_size.py`.

---

## Pre-Ship Checklist (23 items)

### Functionality
1. [ ] `createApp` called with correct `gameId` matching `manifest.json` & `game.json`
2. [ ] `renderBoard` renders all game state; empty state handled (`gs === null`)
3. [ ] All legal actions reachable via natural spatial interaction (no action-ID buttons)
4. [ ] `ctx.canPlay` gating on all clicks and auto-submit helpers (`&& !ctx.state.replayMode`)
5. [ ] `ctx.submitAction(actionId)` called with valid ID from `legal_actions`
6. [ ] Multi-step actions tracked in local state, reset in `onGameStart`/`onUndo`/`onActionSubmitted`
7. [ ] Hidden-info games: `showWinrateDefault: false` AND opponent-private UI gated on `ctx.revealHidden`
8. [ ] Multi-variant games: `variants` + `defaultVariant` wired, active variant clearly displayed

### Animation
9. [ ] `describeTransition` defined and returns steps for every action type
10. [ ] `fly` steps have valid `from`/`to` selectors against `prevState` DOM (no hidden/0×0 targets)
11. [ ] `width`/`height` explicit whenever `from` is a container; `onStart`/`hideFrom`/`hideTo` chosen cleanly
12. [ ] `reveal` used for private-info events; `popup` used for ephemeral status/scores
13. [ ] Swaps/reshuffles use `mode: 'sequence'` or staged timing so sprites don't collide

### Visual & Layout
14. [ ] Spatial anchoring: no layout shift when contents change
15. [ ] Current player indicator visible and prominent; legal actions have hover feedback
16. [ ] Touch targets >= 44px; WCAG AA contrast verified (no white-on-white flyers/modals)
17. [ ] Auto-Fit verified in browser screenshots (no top/left/bottom clipping on desktop or narrow screens)

### i18n
18. [ ] All user-visible strings use `t()` / `tList()` (including tooltips & banner labels)
19. [ ] Both `zh` and `en` translations registered
20. [ ] No hardcoded Chinese/English text in `renderBoard`

### Verification
21. [ ] End-to-end browser walkthrough (start, play, AI move, hint, undo, replay autoplay 1x/2x, exit replay) passed with screenshots checked
22. [ ] Framework web pytest suite passed (`test_web_config`, `test_web_hidden_actions`, `test_web_no_hidden_info`, `test_web_public_hand_size`)
23. [ ] GitHub Pages WASM compatibility verified (no raw `fetch('/api/...')`, plain `/static/...` literals; any new `engine/*.cpp` listed in `scripts/build_gh_pages.py`)

---

## Known UI BUGs & Fixes

- **BUG-020**: Animation flyer sizing wrong under CSS `transform:scale()` — fixed in `animate.js` (auto-detects scale from rendered rect vs `offsetWidth`).
- **BUG-035**: `reveal` modal blocks replay autoplay — fixed in `animate.js` by rendering a **non-blocking top banner toast** (`.anim-reveal-toast`) during replay autoplay and `revealHidden` playback (live play keeps blocking modal + keyboard `Enter`/`Space`/`Escape` dismiss).
- **Top-clip under Auto-Fit `scale > 1`**: Games overriding `.board-stage { align-items: flex-start }` clipped at `y < 0` when `transformOrigin` was `center` — fixed in `layout.js` by auto-anchoring `originY = 'top'` whenever `alignItems` is `flex-start`/`start`.
- **Zero-rect flyers shooting to `(0, 0)`**: Fixed in `animate.js` with zero-rect guards (`w === 0 && h === 0`), though games should still keep selectors valid.
- **Replay pause coroutine leak / frame-text desync**: Fixed in `replay.js` with `playGen`/`renderGen`, wakeable sleep, and pre-transition display frame alignment.

---

## Reference Implementations

| Game | File | Best for |
|------|------|----------|
| Burgundy | `games/burgundy/web/burgundy.js` | Heavy Euro inline-SVG 37-hex estates (10 official boards), 8 interrupt sub-phases, rich tooltips |
| Harmonies | `games/harmonies/web/harmonies.js` | `variants` Side A / Side B switcher, dynamic `board_columns`/`action_layout`, multi-step turns |
| Azul | `games/azul/web/azul.js` | Multi-phase settlement animation (action → round-end → bonus highlights) |
| Splendor | `games/splendor/web/splendor.js` | Complex multi-step interactions (buy = gems + card), stable screen-slot reconciliation |
| 6 nimmt! | `games/6nimmit/web/6nimmit.js` | Simultaneous-action + `run` steps, `hideSeatPicker` config |
| Coup | `games/coup/web/coup.js` | `group` with `mode: 'sequence'` + `hideTo`, `reveal` + hidden-info handling, `showWinrateDefault: false` |
| Love Letter | `games/loveletter/web/loveletter.js` | `reveal` (Priest peek / Baron compare), card play animation, guard guess modal, `revealHidden` usage |
