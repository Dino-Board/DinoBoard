# Web Animation Reference

Source: `platform/static/general/animate.js`

---

## 1. How It Works

`describeTransition(prevState, newState, actionInfo, actionId)` returns a `step[]` array.

**Key mental model**: the engine executes all steps on the **OLD DOM** (still showing `prevState`), then the caller re-renders the entire board to `newState`. This means:

- All `from`/`to` selectors resolve against the old DOM.
- After the animation chain finishes, everything snaps to `newState` — anything not animated just "pops".
- If `describeTransition` throws or any step fails, the engine silently falls back to instant re-render.
- Every active transition is **cancellable** via `cancelTransition()` (invoked automatically by `app.js` / `replay.js` on New Game, Undo, or scrubbing): active overlays, flyers, popups, toasts, and hidden elements are cleaned up immediately.

Animations are purely cosmetic transitions — they never mutate game state.

---

## 2. Step Types

### `fly` — move a floating sprite between two positions

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `from` | string\|Element | — | CSS selector or element (start position) |
| `to` | string\|Element | — | CSS selector or element (end position) |
| `createElement` | `() => Element` | — | Creates the visual flying sprite (set explicit text/background colors — never rely on inherited dark-theme colors) |
| `duration` | int | 350 | Flight duration ms (scaled by `speedScale` in replay) |
| `width` | int | (auto) | **Always set explicitly** when `from` is a container bigger than the thing flying |
| `height` | int | (auto) | Same — explicit size prevents inheriting container dimensions |
| `hideFrom` | bool | false | Hide source element (`visibility:hidden`, preserves layout). Only when source has no meaningful empty state |
| `hideTo` | bool | false | Hide destination element (`visibility:hidden`) during flight until landing — prevents visual duplication when target already renders content |
| `onStart` | `(srcEl) => void` | — | Mutate source DOM to "post-take" state. **Preferred over `hideFrom`** when the empty container background matters |
| `onComplete` | `() => void` | — | Update DOM after flight (e.g. decrement counter text) so later steps see correct state |

> **Zero-rect guard**: If `from` or `to` resolves to a missing or `0×0` element (`display:none` / unmounted / collapsed), `animate.js` safely skips the flight instead of flying to/from `(0, 0)`. Still, fix broken selectors rather than relying on the guard.

### `flyGroup` — parallel flights

`{ type: 'flyGroup', flights: [fly, fly, ...] }` — all flights run simultaneously, finishes when the slowest completes. Flights inside should use similar durations — mismatched speeds look jarring.

### `group` — parallel OR sequential composite steps

- Parallel (default): `{ type: 'group', children: [step, step, ...] }` — any mix of step types running simultaneously.
- Sequential: `{ type: 'group', mode: 'sequence', children: [step, step, ...] }` — runs children one after another inside a group (e.g. Coup challenge reshuffle: return old card → draw replacement card without sprites colliding head-on!).

### `popup` — floating text that fades away

`{ type: 'popup', target, content, duration: 900 }` — anchored to target element, floats up and fades out. For score changes, status text (`"+5"`, `"BLOCKED"`, `"+12 分"`).

Optional fields: `className` (extra CSS class), `width` (optional override), `height` (default 28). By default popups auto-size horizontally (`min-width: 60px; width: auto; max-width: 280px; white-space: nowrap`) so multi-character or Chinese labels are never clipped.

### `reveal` — private-info reveal (live modal / replay toast)

`{ type: 'reveal', title, body, buttonText: t('animate.reveal_btn_ack') }` — for private-info reveals (Priest peek, Baron compare, card draws). Optional `className` for styling.

- **Live play**: shows a centered blocking modal until the player clicks the button OR presses `Enter` / `Space` / `Escape`. Do NOT set `timeoutMs` — ensuring the player reads it is the point.
- **Replay autoplay & `revealHidden` replay**: automatically rendered as a **non-blocking top banner toast** (`.anim-reveal-toast`) for `1,400ms` (autoplay) or `1,100ms` (`revealHidden`, overridable via `step.timeoutMs`, scaled by `speedScale`) so it never covers the board or blocks scrubbing/playback.

### `run` — DOM mutation between animation phases

`{ type: 'run', fn: () => { ... } }` — synchronous DOM mutation callback. **Critical for multi-phase animations** where later flights need the DOM to reflect an intermediate state.

### `fadeOut` / `highlight` / `pause`

| Step | Fields | Description |
|------|--------|-------------|
| `fadeOut` | `target`, `duration` (350) | Fade element to transparent |
| `highlight` | `target`, `className` (`"anim-highlight"`), `duration` (600) | Briefly add CSS class |
| `pause` | `duration` (200) | Explicit wait for timing control (scaled by `speedScale` in replay) |

---

## 3. Maintaining Intermediate State Between Flights

A single action is often a chain of flights (buy card = gems fly to bank + card flies to player). Between steps, the DOM must show the correct intermediate state — otherwise later steps capture rects from wrong positions.

**Mechanisms, in order of preference:**

1. **`onStart(srcEl)`** — called after rect capture, before flight. Mutate the source to show "post-take" state (e.g. show empty-slot ghost). The sprite flies away while the container remains visible with its empty background. **Use when the source has a meaningful empty state.**
2. **`hideFrom: true` / `hideTo: true`** — hides source or destination (`visibility:hidden`). Simple, preserves layout. Use `hideFrom` only when "completely gone" is the right visual; use `hideTo` when swapping into an already-occupied slot.
3. **`onComplete`** — called after flight finishes. Update text or counters so subsequent steps see correct numbers.

After ALL animations complete (or on `cancelTransition()`), the engine restores hidden elements and triggers a full re-render to `newState`.

---

## 4. Multi-Phase Choreography

Most animation bugs come from multi-phase sequences. The general pattern:

```
flyGroup (parallel flights)  →  pause  →  run (update DOM)  →  more flights  →  popup
```

### Example: 6 nimmt! card placement with row overflow

1. `flyGroup` — all row cards fly to player's penalty pile in parallel
2. `run` — clear row slots in DOM, update pile count, restore visibility
3. `pause` (250ms) — let player see the cleared row
4. `fly` — placed card flies into the now-empty row slot

Without the `run` between steps 1 and 4, step 4 would see the row still full from the old DOM.

### Example: Coup challenge-and-reshuffle (avoiding head-on collisions)

```javascript
{
  type: 'group',
  mode: 'sequence',
  children: [
    { type: 'fly', from: cardSel, to: deckSel, hideFrom: true, ... },
    { type: 'fly', from: deckSel, to: cardSel, hideTo: true, ... },
  ],
}
```

### Example: Azul round-end settlement

1. `flyGroup` — take tiles from factory
2. `pause` (200ms) — settlement separator
3. Per filled row: `fly` (300ms) pattern→wall + `popup` (450ms) score + `pause` (40ms)
4. `group` — all floor penalty popups in parallel
5. `pause` (300ms) — bonus separator
6. `group` — bonus highlights in parallel
7. `group` — bonus score popups in parallel

---

## 5. Common Pitfalls

### Flying sprite inherits container size
- **Symptom**: tile flies from factory/depot but appears huge.
- **Cause**: `width`/`height` omitted on `fly` — auto-sized from the container rect instead of the tile.
- **Fix**: always set explicit `width` and `height` when `from` is a container.

### Flying sprite flies to/from top-left `(0, 0)`
- **Symptom**: sprite shoots out of the top-left corner of the viewport.
- **Cause**: selector matched an element with `display:none` or zero bounding box (hidden tab/collapsed section).
- **Fix**: use `visibility:hidden` for layout-participating slots, or target an always-visible anchor (`data-*`). `animate.js` guards against `0×0` rects by skipping, so broken targets silently degrade instead of jumping to `(0, 0)`.

### White-on-white text in flyers or reveal modals
- **Symptom**: text on a white flying card or reveal modal is invisible.
- **Cause**: light foreground color inherited from body/sidebar theme.
- **Fix**: set explicit dark text color (e.g. `color: #1e293b`) on every light-background sprite or modal body.

### Object disappears mid-chain, reappears on re-render
- **Symptom**: step 1 flies object away with `hideFrom`, step 2 needs that object's position but it's gone.
- **Fix**: use `onComplete` or a `run` step to maintain intermediate DOM state manually.

### Hidden element blocks underlying content
- **Symptom**: tile covers a dashed outline. Tile flies away with `hideFrom`, but outline stays invisible.
- **Cause**: `visibility:hidden` preserves layout and can mask underlying styling depending on stacking.
- **Fix**: use `onStart` instead — mutate/restyle the element to its empty-slot state.

### Stale selectors after `run` mutation
- **Symptom**: `run` step clears a row, subsequent `fly` can't find `[data-row-slot="..."]`.
- **Fix**: design `run` mutations to preserve `data-*` anchor containers, or capture elements before the mutation.

### Parallel steps accidentally sequential (or vice versa)
- Steps in the top-level array are sequential by default. Wrap in `flyGroup` or `group` for parallel execution; use `{ type: 'group', mode: 'sequence', children }` for sequential sub-chains.

---

## 6. `data-*` Selector Convention

`describeTransition` locates DOM elements via CSS selectors. Rendering functions must add stable `data-*` attributes.

**Hard requirement**: `data-player="<idx>"` on every player area — popup targeting depends on it.

For SVG boards (e.g. Burgundy hex estates), put `data-hex="<idx>"` on each hex `<g>` — `getBoundingClientRect()` works accurately on SVG elements under CSS `transform: scale()`.

---

## 7. Replay Mode

The engine accepts `options = { autoplay, replay, revealHidden, speedScale }`. During replay:

- `speedScale`: `0.8` at `1x` autoplay, `0.45` at `2x` autoplay (all fly/popup/pause durations scale automatically).
- `reveal`: switches from blocking modal to a non-blocking top banner toast (`.anim-reveal-toast`) whenever `autoplay` or `revealHidden` is true.
- Between frames during autoplay, `replay.js` holds the settled board for `STEP_GAP_MS` (`900ms` at `1x`, `450ms` at `2x`; `300ms` on the initial `step 0` frame).
- Clicking Pause / Prev / Next / Exit immediately calls `cancelTransition()` and wakes any sleeping autoplay timer.

**Game code must do nothing special for replay inside `describeTransition`.** Keep `describeTransition` pure — the engine handles replay differences automatically.

---

## 8. Timing Reference

### Framework constants

| Constant | Value |
|----------|-------|
| `DEFAULT_DURATION` | 350ms |
| `STEP_GAP` | 60ms |
| `MAX_QUEUE_MS` | 30,000ms |
| `STEP_GAP_MS` (`replay.js` 1x / 2x) | 900ms / 450ms (300ms on step 0) |
| `speedScale` (live / replay 1x / replay 2x) | `1.0` / `0.8` / `0.45` |
| `reveal` toast duration (replay) | `1,400ms` (autoplay) / `1,100ms` (`revealHidden`) × `speedScale` (or `step.timeoutMs`) |

### Recommended durations by content type

| Content | Duration | Rationale |
|---------|----------|-----------|
| Token/gem/tile fly | 320–400ms | Small, crisp |
| Card fly | 450–600ms | Larger, needs time to read |
| Dramatic reveal fly | 800–1,200ms | Player needs to process |
| Score popup | 450–900ms | Brief, anchored |
| Settlement inter-item pause | 40–100ms | Rapid but visible sequence |
| Phase separator pause | 200–300ms | Let player register phase change |

---

## 9. Minimum Checklist

Every `describeTransition` must satisfy:

1. Physical movement (take, place, move) → at least one `fly` / `flyGroup`
2. Non-physical action (declare, challenge, pass/bonus) → at least one `popup`
3. Private info reveal (Priest peek, Baron compare) → `reveal`, NOT `popup`
4. `width`/`height` set explicitly on every `fly` whose `from` is a container
5. Explicit text & background colors on every `createElement()` sprite
6. Multi-phase chains use `run` steps (and `mode: 'sequence'` / `hideTo` for swaps)

---

## 10. Reference Implementations

| Game | File | Best for |
|------|------|----------|
| Burgundy | `games/burgundy/web/burgundy.js` | SVG `<g data-hex>` target flights (depot → storage → hex estate) + VP popups |
| Azul | `games/azul/web/azul.js` | Multi-phase settlement animation (`flyGroup` → `pause` → per-tile `fly`+`popup` → floor penalty `group` → bonus highlights) |
| Splendor | `games/splendor/web/splendor.js` | Complex multi-step interactions (buy = gem flights + card flight in parallel; reserve = card + gold + deck refill) |
| 6 nimmt! | `games/6nimmit/web/6nimmit.js` | Simultaneous-action + `run` steps (reveal all commits → per-card apply with eat/append via `run` DOM mutations) |
| Coup | `games/coup/web/coup.js` | `group` with `mode: 'sequence'` + `hideTo` reshuffle flights, `reveal` modals, high-contrast popup bubbles |
| Love Letter | `games/loveletter/web/loveletter.js` | `reveal` (Priest peek / Baron compare) + card play animation |
