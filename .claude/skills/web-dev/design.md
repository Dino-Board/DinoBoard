# Web Frontend Design Principles

Hard rules for every game's web frontend. Mandatory reading before touching any frontend code.

---

## 1. Natural Interaction (No Naive Button Mapping)

**Rule**: Actions must NOT be mapped naively to individual buttons. Design interactions as the player would naturally play the physical game.

- Clicking a card to play it, not selecting from a dropdown of action IDs.
- Clicking/dragging a tile to a slot, not pressing "Place tile at row 2".
- Clicking a board position (or SVG hex) to place/move, not typing coordinates.
- Multi-step actions (e.g. "take 3 gems", "pick die → click depot/estate hex") use sequential spatial clicks with clear pending-selection state, not a single form.

**Anti-pattern**: A row of buttons labeled "Action 0", "Action 1", ... "Action N" is never acceptable.

### Heavy Euro / Interrupt Sub-phases
For games with interrupt bonus sub-phases (e.g. Burgundy's 8 bonus sub-phases, Harmonies' interleaved token/card/cube placement):
- Display a prominent **contextual action banner** explaining why normal turn controls are paused and what choice is expected right now.
- Highlight **only** legal targets for the active sub-phase; dim or lock unrelated controls.
- For icon-dense tiles/buildings/knowledge cards, provide **hover tooltips** with concise rule summaries (localized zh/en) so players never need to memorize IDs.

---

## 2. Spatial Anchoring & Auto-Fit Scaling

**Rule**: Fixed game regions must have fixed screen positions and sizes. Never let a container shrink or shift when its contents change.

- Board area: fixed size, fixed position. Empty slots show ghost/placeholder backgrounds.
- Player areas: fixed height per player. Empty hand slots remain as placeholders.
- Supply/market: fixed grid dimensions. Taken items leave visible gaps or empty-slot styling.
- Score/status: fixed position in layout. Never push content down when scores grow.

**Anti-pattern**: A hand area that collapses to zero height when empty, causing the board to jump upward.

### Inline SVG for Hex / Irregular Boards
- For hex grids or irregular maps (e.g. Burgundy's 37-hex estates across 10 official boards), render with **inline SVG** (`viewBox` + `<g data-hex="...">` click delegation).
- SVG stays razor-sharp at any Auto-Fit zoom factor, gives exact geometric hit-testing, and avoids CSS pixel-drift across zoom levels.

### Auto-Fit Scaling (`layout.js`)
- `buildLayout(gameId)` automatically scales `.board-content` via `ResizeObserver` to fit ~92% of the viewport (`[50%, 125%]`, capped at `100%` before a board renders) so small boards (Tic-Tac-Toe, Love Letter) and large boards (Burgundy, 4p Azul/Splendor) present a consistent visual size with zero clipping.
- Manual `+`/`-` zoom is persisted **per game** (`dino_board_zoom.<gameId>`); clicking the percentage button resets to Auto-Fit.
- Avoid overriding `.board-stage { align-items: flex-start !important }` unless strictly necessary (e.g., keeping dice/cards above a centered modal). `layout.js` automatically switches `transformOrigin` to `top` for top-aligned stages so `scale > 1` never clips above `y = 0`.

---

## 3. Animation Rules

All state transitions must be animated via `describeTransition(prevState, newState, actionInfo, actionId)`. See `/web-animation` for full details.

### Timing
- Default fly duration: 350ms (`speedScale` applied automatically in replay: 0.8x at 1x, 0.45x at 2x)
- Inter-step gap: 60ms (automatic)
- Popup duration: 900ms default
- Max total transition: 30s hard cap
- All transitions are **cancellable** via `cancelTransition()` on New Game / Undo / Replay scrubbing — never assume an animation always runs to completion.

### Step sequencing
- Steps in the array execute sequentially (with 60ms gap).
- Use `flyGroup` or `group` for parallel sub-animations within a step.
- Use `{ type: 'group', mode: 'sequence', children: [...] }` when a sub-chain must run sequentially inside a composite step (e.g., swap/reshuffle without flying sprites colliding head-on).
- Use `pause` for explicit timing control between steps.

### hideFrom vs onStart
- `hideFrom: true` — hides the source element (`visibility:hidden`, preserves layout).
- `hideTo: true` — hides destination element during flight until landing.
- `onStart(srcEl)` — preferred when source has a meaningful empty-state background. Mutate the DOM to show "post-take" state.
- Never hide a container to hide its contents — the empty container's background is meaningful layout.

### popup bubbles
- Use for score changes, status notifications (`+5`, `BLOCKED`).
- Target a specific element for spatial context.
- Popups auto-expand horizontally (`min-width: 60px; width: auto; max-width: 280px`) so multi-character or Chinese labels are never clipped.

### reveal modals (live) vs non-blocking toast (replay)
- Use `reveal` for private-info reveals (Priest peek, Baron compare, card draws).
- In **live play**: blocks animation chain until acknowledged via click OR `Enter`/`Space`/`Escape`.
- In **replay autoplay** (and replay with `revealHidden` enabled): the engine automatically renders `reveal` as a **non-blocking top banner toast** (`.anim-reveal-toast`) so it never covers the board or stalls playback.
- Never use `reveal` for public information — use the info panel or `popup`.

---

## 4. Visual Clarity

### Contrast and sizing
- Interactive elements: minimum 44x44px touch target.
- Text on colored backgrounds: WCAG AA contrast ratio (4.5:1 for body text).
- **Explicit dark text on light cards/modals**: never let dark-sidebar light text (`#e2e8f0`) inherit onto white cards, flyers, or modals (classic white-on-white bug).
- Current player indicator: prominent (border, glow, or dedicated badge), not subtle opacity change.
- Disabled/unavailable elements: visibly distinct (opacity + `cursor:not-allowed` + no hover effect).

### State distinction
- Selected vs unselected: clear visual difference (border + scale/glow, not just color).
- Legal vs illegal targets: legal targets get hover effect; illegal targets show nothing on hover.
- Your turn vs opponent's turn: board interaction enabled/disabled + visual cue.
- Terminal state: clear "game over" signal (modal shown once via `gameOverShown` guard + disabled board).

### Color usage
- Player colors: high-contrast, colorblind-friendly palette.
- Status colors: green=positive, red=negative, blue=info, yellow=warning (standard semantics).
- Never rely on color alone — add shape/icon/text as secondary signal.

---

## 5. CSS Pitfalls

- Never use `display:none` for layout-participating elements — use `visibility:hidden` (preserves space).
- Fixed-dimension containers: use `min-height` not `height` to allow content overflow without layout break.
- Transform scale on board container: animation engine accounts for this (flyer sizing uses rendered rect) and guards against zero-sized/unmounted elements (`width === 0 && height === 0`) so flyers never jump to `(0, 0)`.
- z-index layering: board=1, player-area=1, anim-overlay=9999, flying-sprites=10001, popup=10002, reveal-modal=10003, game-over-modal=40000.
- Mobile: rely on `layout.js` Auto-Fit `transform: scale()` on `.board-content`, not viewport-width font tricks.

---

## 6. Layout Framework

The platform provides `buildLayout(gameId)` which creates:
- `refs.sidebar` — left sidebar (340px desktop; 280px below 1200px; 260px overlay on phone)
- `refs.boardCol` — main board area (flexible)
- `refs.playerArea` — below-board player area (optional, used by `renderPlayerArea`)
- `refs.infoCol` — right info panel (340px; full-width below 900px)
- `refs.stage` — outer stage container (wraps `boardCol` + `infoCol` + `playerArea`; Auto-Fit & zoom controls target `.board-content` inside it)
- `refs.refit()` — schedules a `requestAnimationFrame` Auto-Fit recalculation (called automatically by `app.js` after renders and replay frame updates)

Games render into `refs.boardCol` and optionally `refs.playerArea`. Never create custom layout containers outside this structure.

---

## Summary Checklist

Before shipping any game frontend:
- [ ] No action-ID buttons — all interactions are spatial/natural
- [ ] All containers have fixed dimensions (no layout shift)
- [ ] Every action has `describeTransition` animation
- [ ] Touch targets >= 44px; high contrast verified (no white-on-white flyers/modals)
- [ ] Current player clearly indicated; legal actions have hover feedback
- [ ] Disabled state visually distinct
- [ ] Auto-Fit fits cleanly with zero top/left/bottom clipping across desktop & narrow viewports
- [ ] `reveal` used for private-info, `popup` for ephemeral status
- [ ] No `display:none` on layout-participating elements
- [ ] Visually verified in a real browser (screenshots + full turn/AI/undo/replay walkthrough)

---

## Reference Implementations

| Game | File | Best for |
|------|------|----------|
| Burgundy | `games/burgundy/web/burgundy.js` | Heavy Euro inline-SVG hex maps (10 official estates), 8 interrupt sub-phases, rich hover tooltips |
| Harmonies | `games/harmonies/web/harmonies.js` | Board variant switching (`variants`: Side A River / Side B Islands), dynamic `board_columns`/`action_layout`, multi-step turns |
| Azul | `games/azul/web/azul.js` | Spatial anchoring (fixed factory grid + center pool + 5-row pattern/wall boards), multi-phase settlement animation |
| Splendor | `games/splendor/web/splendor.js` | Complex multi-step natural interactions (gem picking → confirm, card buy/reserve with spatial click) |
| 6 nimmt! | `games/6nimmit/web/6nimmit.js` | Simultaneous-action game (commit-area with face-down → reveal → per-card apply sequence) |
| Coup | `games/coup/web/coup.js` | Stage action-panel design, sequential reshuffle flights (`mode: 'sequence'` + `hideTo`), `reveal` for hidden info |
| Love Letter | `games/loveletter/web/loveletter.js` | Card play with target selection + guess modal, `reveal` (Priest peek / Baron compare), `revealHidden` replay |
