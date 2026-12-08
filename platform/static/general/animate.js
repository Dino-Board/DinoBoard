import { t } from './i18n.js';

/**
 * General-purpose animation engine for game transitions.
 *
 * Games provide describeTransition(prevState, newState, actionInfo, actionId)
 * which returns an array of animation steps. This module executes them on the
 * current DOM (still showing the old state), then the caller re-renders.
 *
 * Supports:
 *   - Cooperative cancellation via cancelTransition() so pausing replay,
 *     stepping rapidly, undoing, or starting a new game immediately tears
 *     down mid-flight sprites and modals without leaving stale DOM behind.
 *   - group with optional `mode: 'sequence'` (sequential) or default parallel.
 *   - Zero-rect guards so detached / hidden elements never fly to/from (0, 0).
 *   - Non-blocking toast presentation for `reveal` steps during replay
 *     autoplay or when full information is already revealed in replay.
 */

const DEFAULT_DURATION = 350;
const STEP_GAP = 60;
const MAX_QUEUE_MS = 30000;
const REPLAY_AUTOPLAY_REVEAL_MS = 1400;
const REPLAY_REVEALED_TOAST_MS = 1100;

let activeCancel = null;

export function cancelTransition() {
  if (activeCancel) {
    const fn = activeCancel;
    activeCancel = null;
    try { fn(); } catch (_) {}
  }
}

export async function playTransition(steps, options = {}) {
  if (!steps || !steps.length) return;

  // Cancel any prior in-flight transition cleanly before starting a new one.
  cancelTransition();

  const overlay = document.createElement('div');
  overlay.className = 'anim-overlay';
  document.body.appendChild(overlay);

  const hidden = [];
  const cleanups = [];
  let aborted = false;

  const abortNow = () => {
    if (aborted) return;
    aborted = true;
    while (cleanups.length) {
      const fn = cleanups.pop();
      try { fn(); } catch (_) {}
    }
  };
  activeCancel = abortNow;

  const speedScale = (typeof options.speedScale === 'number' && options.speedScale > 0)
    ? options.speedScale
    : (options.autoplay ? 0.8 : 1.0);

  const deadline = Date.now() + MAX_QUEUE_MS;
  const ctx = {
    autoplay: !!options.autoplay,
    replay: !!options.replay,
    revealHidden: !!options.revealHidden,
    speedScale,
    isAborted: () => aborted,
    addCleanup: (fn) => cleanups.push(fn),
    scaleMs: (ms) => Math.max(40, Math.round(ms * speedScale)),
  };

  try {
    for (let i = 0; i < steps.length; i++) {
      if (aborted || Date.now() > deadline) break;
      try {
        await executeStep(overlay, steps[i], hidden, ctx);
      } catch (e) {
        console.warn('[anim] step skipped:', e);
      }
      if (aborted) break;
      if (i < steps.length - 1) await abortableSleep(ctx.scaleMs(STEP_GAP), ctx);
    }
  } finally {
    if (activeCancel === abortNow) activeCancel = null;
    abortNow();
    for (const el of hidden) {
      el.style.visibility = '';
    }
    overlay.remove();
  }
}

function abortableSleep(ms, ctx) {
  if (!ctx || ctx.isAborted()) return Promise.resolve();
  return new Promise(resolve => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(tid);
      resolve();
    };
    const tid = setTimeout(finish, ms);
    ctx.addCleanup(finish);
  });
}

function resolveEl(ref) {
  if (!ref) return null;
  if (typeof ref === 'string') return document.querySelector(ref);
  if (ref instanceof HTMLElement) return ref;
  return null;
}

function getVisibleRect(ref) {
  const el = resolveEl(ref);
  if (!el) return null;
  const rect = el.getBoundingClientRect();
  // Guard against detached / display:none / collapsed elements whose rect
  // collapses to (0,0,0,0), which would otherwise shoot flyers to the top-left.
  if (rect.width <= 0 && rect.height <= 0) return null;
  return rect;
}

async function executeStep(overlay, step, hidden, ctx) {
  if (!step || !step.type || ctx.isAborted()) return;
  switch (step.type) {
    case 'fly': return stepFly(overlay, step, hidden, ctx);
    case 'flyGroup': return stepFlyGroup(overlay, step, hidden, ctx);
    case 'group': return stepGroup(overlay, step, hidden, ctx);
    case 'popup': return stepPopup(overlay, step, ctx);
    case 'run': return stepRun(step, ctx);
    case 'fadeOut': return stepFadeOut(step, ctx);
    case 'highlight': return stepHighlight(step, ctx);
    case 'pause': return abortableSleep(ctx.scaleMs(step.duration || 200), ctx);
    case 'reveal': return stepReveal(step, ctx);
  }
}

// Non-blocking toast used for reveal steps during replay autoplay (and
// manual replay when hidden info is already shown on the board), so the
// user can always click Pause / Prev / Next without a full-screen modal
// blocking the controls.
async function stepRevealToast(step, ctx) {
  if (ctx.isAborted()) return;
  const toast = document.createElement('div');
  toast.className = 'anim-reveal-toast';
  if (step.title) {
    const h = document.createElement('div');
    h.className = 'anim-reveal-toast-title';
    h.textContent = step.title;
    toast.appendChild(h);
  }
  const bodyEl = document.createElement('div');
  bodyEl.className = 'anim-reveal-toast-body';
  if (step.body instanceof HTMLElement) {
    bodyEl.appendChild(step.body);
  } else if (typeof step.body === 'string') {
    bodyEl.innerHTML = step.body;
  }
  toast.appendChild(bodyEl);
  document.body.appendChild(toast);

  const baseMs = step.timeoutMs || (ctx.revealHidden ? REPLAY_REVEALED_TOAST_MS : REPLAY_AUTOPLAY_REVEAL_MS);
  const dur = ctx.scaleMs(baseMs);
  try {
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(tid);
        resolve();
      };
      toast.addEventListener('click', finish);
      const tid = setTimeout(finish, dur);
      ctx.addCleanup(finish);
    });
  } finally {
    toast.remove();
  }
}

// Blocking modal used during live play for private-info reveals (Love Letter
// Priest peek, Baron compare, Coup challenge reveal). During replay autoplay
// or full-info replay, delegates to non-blocking stepRevealToast so playback
// controls stay reachable and autoplay never stalls behind a dimmed screen.
async function stepReveal(step, ctx) {
  if (ctx.isAborted()) return;
  if (ctx.autoplay || (ctx.replay && ctx.revealHidden)) {
    return stepRevealToast(step, ctx);
  }

  const backdrop = document.createElement('div');
  backdrop.className = 'anim-reveal-backdrop';
  const panel = document.createElement('div');
  panel.className = 'anim-reveal-panel' + (step.className ? (' ' + step.className) : '');
  if (step.title) {
    const h = document.createElement('div');
    h.className = 'anim-reveal-title';
    h.textContent = step.title;
    panel.appendChild(h);
  }
  const bodyEl = document.createElement('div');
  bodyEl.className = 'anim-reveal-body';
  if (step.body instanceof HTMLElement) {
    bodyEl.appendChild(step.body);
  } else if (typeof step.body === 'string') {
    bodyEl.innerHTML = step.body;
  }
  panel.appendChild(bodyEl);

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'anim-reveal-btn';
  btn.textContent = step.buttonText || t('animate.reveal_btn_ack');
  panel.appendChild(btn);
  backdrop.appendChild(panel);
  document.body.appendChild(backdrop);

  try {
    await new Promise((resolve) => {
      let done = false;
      let tid = null;
      const onKey = (ev) => {
        if (ev.key === 'Enter' || ev.key === 'Escape' || ev.key === ' ') {
          ev.preventDefault();
          finish();
        }
      };
      const finish = () => {
        if (done) return;
        done = true;
        if (tid) clearTimeout(tid);
        document.removeEventListener('keydown', onKey);
        resolve();
      };
      btn.addEventListener('click', finish);
      document.addEventListener('keydown', onKey);
      ctx.addCleanup(finish);
      if (step.timeoutMs && step.timeoutMs > 0) {
        tid = setTimeout(finish, step.timeoutMs);
      }
      btn.focus();
    });
  } finally {
    backdrop.remove();
  }
}

async function stepRun(step, ctx) {
  if (ctx.isAborted()) return;
  if (typeof step.fn === 'function') step.fn();
}

async function stepFlyGroup(overlay, step, hidden, ctx) {
  if (!step.flights || !step.flights.length || ctx.isAborted()) return;
  await Promise.all(
    step.flights.map(flight =>
      stepFly(overlay, flight, hidden, ctx).catch(e => {
        console.warn('[anim] flight in group skipped:', e);
      })
    )
  );
}

async function stepGroup(overlay, step, hidden, ctx) {
  if (!step.children || !step.children.length || ctx.isAborted()) return;
  // Support mode: 'sequence' (used by e.g. Coup reshuffle) as well as default parallel.
  if (step.mode === 'sequence') {
    for (let i = 0; i < step.children.length; i++) {
      if (ctx.isAborted()) break;
      try {
        await executeStep(overlay, step.children[i], hidden, ctx);
      } catch (e) {
        console.warn('[anim] sequence child skipped:', e);
      }
      if (i < step.children.length - 1 && !ctx.isAborted()) {
        await abortableSleep(ctx.scaleMs(STEP_GAP), ctx);
      }
    }
    return;
  }
  await Promise.all(
    step.children.map(child =>
      executeStep(overlay, child, hidden, ctx).catch(e => {
        console.warn('[anim] group child skipped:', e);
      })
    )
  );
}

async function stepPopup(overlay, step, ctx) {
  if (ctx.isAborted()) return;
  const rect = getVisibleRect(step.target);
  if (!rect) return;
  const dur = ctx.scaleMs(step.duration || 900);

  const el = document.createElement('div');
  el.className = 'anim-popup' + (step.className ? (' ' + step.className) : '');
  if (step.content instanceof HTMLElement) {
    el.appendChild(step.content);
  } else {
    el.textContent = String(step.content != null ? step.content : '');
  }

  // Center around target without forcing a narrow fixed 60px box that clips
  // multi-word labels (like Chinese action bubbles).
  const styleObj = {
    position: 'fixed',
    left: (rect.left + rect.width / 2) + 'px',
    top: (rect.top + rect.height / 2) + 'px',
    pointerEvents: 'none',
    zIndex: '10002',
    animationDuration: dur + 'ms',
  };
  if (step.width != null) {
    styleObj.width = step.width + 'px';
    styleObj.marginLeft = (-step.width / 2) + 'px';
  } else {
    styleObj.minWidth = '56px';
    styleObj.marginLeft = '0';
  }
  if (step.height != null) {
    styleObj.height = step.height + 'px';
    styleObj.marginTop = (-step.height / 2) + 'px';
  } else {
    styleObj.minHeight = '28px';
  }
  Object.assign(el.style, styleObj);
  overlay.appendChild(el);
  if (step.width == null) {
    const measuredW = el.offsetWidth;
    if (measuredW > 0) el.style.marginLeft = (-measuredW / 2) + 'px';
  }
  if (step.height == null) {
    const measuredH = el.offsetHeight;
    if (measuredH > 0) el.style.marginTop = (-measuredH / 2) + 'px';
  }
  await abortableSleep(dur, ctx);
  el.remove();
}

async function stepFly(overlay, step, hidden, ctx) {
  if (ctx.isAborted()) return;
  const fromRect = getVisibleRect(step.from);
  const toRect = getVisibleRect(step.to);
  if (!fromRect || !toRect) return;

  const dur = ctx.scaleMs(step.duration || DEFAULT_DURATION);

  let flyer;
  if (step.createElement) {
    flyer = step.createElement();
  } else {
    const srcEl = resolveEl(step.from);
    flyer = srcEl ? srcEl.cloneNode(true) : null;
  }
  if (!flyer) return;

  const srcElForScale = resolveEl(step.from);
  let scale = 1;
  if (srcElForScale && srcElForScale.offsetWidth > 0) {
    scale = fromRect.width / srcElForScale.offsetWidth;
  }
  const w = step.width != null ? step.width * scale : fromRect.width;
  const h = step.height != null ? step.height * scale : fromRect.height;
  const startLeft = fromRect.left + fromRect.width / 2 - w / 2;
  const startTop = fromRect.top + fromRect.height / 2 - h / 2;
  const endLeft = toRect.left + toRect.width / 2 - w / 2;
  const endTop = toRect.top + toRect.height / 2 - h / 2;

  Object.assign(flyer.style, {
    position: 'fixed',
    left: startLeft + 'px',
    top: startTop + 'px',
    width: w + 'px',
    height: h + 'px',
    transition: `left ${dur}ms ease-in-out, top ${dur}ms ease-in-out`,
    pointerEvents: 'none',
    zIndex: '10001',
    margin: '0',
  });
  overlay.appendChild(flyer);

  const srcEl = resolveEl(step.from);
  if (step.onStart && srcEl) {
    try { step.onStart(srcEl); } catch (e) { console.warn('[anim] onStart failed:', e); }
  }
  if (step.hideFrom && srcEl) {
    srcEl.style.visibility = 'hidden';
    hidden.push(srcEl);
  }
  const dstEl = resolveEl(step.to);
  if (step.hideTo && dstEl) {
    dstEl.style.visibility = 'hidden';
    hidden.push(dstEl);
  }

  await new Promise(resolve => {
    if (ctx.isAborted()) { resolve(); return; }
    let raf1 = 0, raf2 = 0, done = false;
    const finish = () => {
      if (done) return;
      done = true;
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
      resolve();
    };
    ctx.addCleanup(finish);
    raf1 = requestAnimationFrame(() => {
      if (done) return;
      raf2 = requestAnimationFrame(() => {
        if (done) return;
        flyer.style.left = endLeft + 'px';
        flyer.style.top = endTop + 'px';
        finish();
      });
    });
  });

  await abortableSleep(dur + 20, ctx);
  flyer.remove();

  if (!ctx.isAborted() && step.onComplete) {
    try { step.onComplete(); } catch (e) { console.warn('[anim] onComplete failed:', e); }
  }
}

async function stepFadeOut(step, ctx) {
  if (ctx.isAborted()) return;
  const el = resolveEl(step.target);
  if (!el) return;
  const dur = ctx.scaleMs(step.duration || DEFAULT_DURATION);
  el.style.transition = `opacity ${dur}ms ease`;
  el.style.opacity = '0';
  await abortableSleep(dur, ctx);
}

async function stepHighlight(step, ctx) {
  if (ctx.isAborted()) return;
  const el = resolveEl(step.target);
  if (!el) return;
  const dur = ctx.scaleMs(step.duration || 600);
  const cls = step.className || 'anim-highlight';
  el.classList.add(cls);
  ctx.addCleanup(() => el.classList.remove(cls));
  await abortableSleep(dur, ctx);
  el.classList.remove(cls);
}
