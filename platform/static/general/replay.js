import { apiGet, API_BASE } from './api.js';
import { cancelTransition } from './animate.js';
import { t } from './i18n.js';

export function createReplayController(infoCol, config) {
  const panel = document.createElement('div');
  panel.className = 'analysis-panel';
  panel.hidden = true;
  panel.innerHTML = `
    <div class="analysis-controls">
      <button class="replay-btn" data-action="first" type="button">${t('replay.btn_first')}</button>
      <button class="replay-btn" data-action="play" type="button">${t('replay.btn_play')}</button>
      <button class="replay-btn" data-action="prev" type="button">${t('replay.btn_prev')}</button>
      <button class="replay-btn" data-action="next" type="button">${t('replay.btn_next')}</button>
      <button class="replay-btn" data-action="speed" type="button">1x</button>
      <button class="replay-btn" data-action="warn" type="button">${t('replay.btn_warn')}</button>
      <button class="replay-btn" data-action="blunder" type="button">${t('replay.btn_blunder')}</button>
      <button class="replay-btn" data-action="exit" type="button">${t('replay.btn_exit')}</button>
    </div>
    <div class="analysis-step-card" id="analysis-step">${t('replay.dash')}</div>
    <div class="analysis-list" id="analysis-list"></div>
  `;
  infoCol.appendChild(panel);

  let frames = null;
  let step = 0;
  let lastRenderedStep = -1;
  let playing = false;
  let speedFast = false;  // false = 1x, true = 2x
  let timer = null;
  let sleepResolve = null;
  let playGen = 0;
  let renderGen = 0;
  let onRenderFrame = null;
  let onExit = null;
  let onPlayStateChange = null;
  let resolveActor = null;
  let alwaysVisible = false;

  const stepEl = panel.querySelector('#analysis-step');
  const listEl = panel.querySelector('#analysis-list');
  const btns = {};
  panel.querySelectorAll('[data-action]').forEach(b => { btns[b.dataset.action] = b; });

  function wakeSleep() {
    if (timer) { clearTimeout(timer); timer = null; }
    if (sleepResolve) {
      const r = sleepResolve;
      sleepResolve = null;
      r();
    }
  }

  function stopTimer() {
    const wasPlaying = playing;
    playGen++;
    playing = false;
    wakeSleep();
    cancelTransition();
    if (wasPlaying && onPlayStateChange) onPlayStateChange(false);
  }

  function sleep(ms) {
    wakeSleep();
    return new Promise(r => {
      sleepResolve = r;
      timer = setTimeout(() => {
        timer = null;
        sleepResolve = null;
        r();
      }, ms);
    });
  }

  function frameLines(frame) {
    const total = frames.length;
    const idx = frames.indexOf(frame);

    if (frame.__terminal_display) {
      return {
        line1: t('replay.frame_terminal', { idx: idx + 1, total }),
        line2: t('replay.dash'),
        line3: t('replay.dash'),
      };
    }

    const actorName = resolveActor ? resolveActor(frame.actor) : frame.actor;
    const actor = frame.actor === 'start' ? '' : actorName;

    const actorIdx = (typeof frame.actor === 'string' && frame.actor.startsWith('player_'))
      ? parseInt(frame.actor.slice('player_'.length), 10) : null;
    const moveText = config.formatOpponentMove
      ? config.formatOpponentMove(frame.action_info, frame.action_id, actorIdx)
      : (frame.action_id !== null && frame.action_id !== undefined
          ? t('replay.action_unknown', { id: frame.action_id })
          : t('replay.action_start'));
    const move = frame.actor === 'start' ? t('replay.action_start') : moveText;

    const aiStats = frame.ai_stats || null;
    const tailSolved = !!(aiStats && aiStats.tail_solved);

    const nextFrame = (idx + 1 < frames.length) ? frames[idx + 1] : null;
    const nextAiStats = nextFrame ? (nextFrame.ai_stats || null) : null;
    const nextTailSolved = !!(nextAiStats && nextAiStats.tail_solved);
    const nextTailOutcome = nextAiStats ? nextAiStats.tail_solve_outcome : 0;

    const parts1 = [t('replay.frame_count', { idx: idx + 1, total })];
    if (actor) parts1.push(actor);
    parts1.push(frame.is_terminal ? move + ' · ' + t('replay.terminal_suffix') : move);
    if (tailSolved) parts1.push(t('replay.tail_solved'));
    const line1 = parts1.join(' · ');

    const a = frame.analysis;
    let line2 = t('replay.dash');
    let line3 = t('replay.dash');
    if (nextTailSolved && !tailSolved) {
      let humanWrPct;
      let suffix;
      if (nextTailOutcome === 1) {
        humanWrPct = '0.0%';
        suffix = t('replay.tail_solved_paren');
      } else if (nextTailOutcome === 2) {
        humanWrPct = '100.0%';
        suffix = t('replay.tail_solved_paren');
      } else if (nextTailOutcome === 3) {
        humanWrPct = '50.0%';
        suffix = t('replay.tail_solved_draw_paren');
      } else {
        humanWrPct = '--';
        suffix = t('replay.tail_solved_paren');
      }
      line2 = t('replay.winrate_proven', { wr: humanWrPct, suffix });
    } else if (a) {
      const wr = (a.best_win_rate * 100).toFixed(1) + '%';
      const drop = a.drop_score.toFixed(1) + '%';
      line2 = t('replay.winrate_drop', { wr, drop });
      if (frame.action_id !== a.best_action && a.best_action_info) {
        const bestText = config.formatSuggestedMove
          ? config.formatSuggestedMove(a.best_action_info, a.best_action, actorIdx)
          : t('replay.action_unknown', { id: a.best_action });
        line3 = t('replay.recommend', { move: bestText });
      } else if (frame.action_id === a.best_action) {
        line3 = t('replay.optimal_inline');
      }
    }
    return { line1, line2, line3 };
  }

  function updateControlsAndList(targetStep) {
    if (!frames || !frames.length) return;
    const frame = frames[targetStep];
    const total = frames.length;

    const lines = frameLines(frame);
    stepEl.textContent = lines.line1 + '\n' + lines.line2 + '\n' + lines.line3;

    btns.first.disabled = playing || targetStep <= 0;
    btns.prev.disabled = playing || targetStep <= 0;
    btns.next.disabled = playing || targetStep >= total - 1;
    btns.play.disabled = false;
    btns.play.textContent = playing ? t('replay.btn_pause') : t('replay.btn_play');
    btns.speed.disabled = false;
    btns.speed.textContent = speedFast ? '2x' : '1x';
    btns.exit.disabled = false;

    let hasBlunder = false, hasWarn = false;
    for (const f of frames) {
      if (f.analysis) {
        if (f.analysis.drop_score >= 10) hasBlunder = true;
        if (f.analysis.drop_score >= 5) hasWarn = true;
      }
    }
    btns.blunder.disabled = playing || !hasBlunder;
    btns.warn.disabled = playing || !hasWarn;

    listEl.innerHTML = '';
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      const item = document.createElement('div');
      item.className = 'analysis-item' + (i === targetStep ? ' current' : '');

      const a = f.analysis;
      if (a) {
        const sev = a.drop_score >= 10 ? 'blunder' : (a.drop_score >= 5 ? 'warn' : '');
        if (sev) item.classList.add(sev);
      }

      const ln = frameLines(f);
      item.innerHTML =
        '<div>' + ln.line1 + '</div>' +
        '<div>' + ln.line2 + '</div>' +
        '<div>' + ln.line3 + '</div>';

      if (playing) {
        item.style.cursor = 'default';
        item.style.opacity = '0.55';
      } else {
        item.addEventListener('click', () => {
          step = i;
          renderPanel();
        });
      }
      listEl.appendChild(item);
    }

    const currentItem = listEl.querySelector('.current');
    if (currentItem) currentItem.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  async function renderPanel() {
    if (!frames || !frames.length) return;
    const myGen = ++renderGen;
    cancelTransition();

    const targetStep = step;
    const prevFrame = (lastRenderedStep >= 0 && lastRenderedStep < frames.length)
      ? frames[lastRenderedStep] : null;
    const willAnimateForward = prevFrame !== null && targetStep === lastRenderedStep + 1;

    // When animating forward sequentially (step k -> k+1), keep the step card
    // displaying step k (the move currently flying on screen!) until the flight
    // finishes, then switch the card to step k+1's pre-move analysis.
    if (!willAnimateForward) {
      updateControlsAndList(targetStep);
    } else {
      btns.play.textContent = playing ? t('replay.btn_pause') : t('replay.btn_play');
      btns.first.disabled = playing || targetStep <= 0;
      btns.prev.disabled = playing || targetStep <= 0;
      btns.next.disabled = playing || targetStep >= frames.length - 1;
    }

    lastRenderedStep = targetStep;

    if (onRenderFrame) {
      await onRenderFrame(frames[targetStep], frames, prevFrame, {
        autoplay: playing,
        speedScale: speedFast ? 0.45 : 0.85,
      });
    }
    if (myGen !== renderGen || !frames) return;

    if (willAnimateForward) {
      updateControlsAndList(targetStep);
    }
  }

  function jumpToSeverity(minDrop) {
    if (!frames) return;
    const start = step + 1;
    const len = frames.length;
    for (let offset = 0; offset < len; offset++) {
      const i = (start + offset) % len;
      if (frames[i].analysis && frames[i].analysis.drop_score >= minDrop) {
        stopTimer();
        step = i;
        renderPanel();
        return;
      }
    }
  }

  btns.first.addEventListener('click', () => { stopTimer(); step = 0; renderPanel(); });
  btns.prev.addEventListener('click', () => { stopTimer(); step = Math.max(0, step - 1); renderPanel(); });
  btns.next.addEventListener('click', () => { stopTimer(); step = Math.min((frames || []).length - 1, step + 1); renderPanel(); });
  btns.speed.addEventListener('click', () => {
    speedFast = !speedFast;
    btns.speed.textContent = speedFast ? '2x' : '1x';
  });
  btns.exit.addEventListener('click', () => {
    if (onExit) onExit();
  });

  btns.play.addEventListener('click', async () => {
    if (!frames || !frames.length) return;
    if (playing) {
      stopTimer();
      updateControlsAndList(step);
      return;
    }
    const max = frames.length - 1;
    // Clicking Play while sitting on the terminal frame (the default landing
    // position when entering replay) rewinds to the start automatically.
    if (step >= max) {
      step = 0;
      lastRenderedStep = -1;
    }
    const myPlayGen = ++playGen;
    playing = true;
    if (onPlayStateChange) onPlayStateChange(true);
    updateControlsAndList(step);

    while (playing && playGen === myPlayGen) {
      await renderPanel();
      if (!playing || playGen !== myPlayGen || !frames) break;
      const curMax = frames.length - 1;
      if (step >= curMax) {
        stopTimer();
        updateControlsAndList(step);
        break;
      }
      // Step 0 ("start") and step 1 ("pre-move 1") both show the exact same
      // initial board; use a shorter beat on step 0 so autoplay doesn't stall
      // twice on the identical opening board.
      const baseHold = (step === 0) ? 350 : (speedFast ? 420 : 900);
      await sleep(baseHold);
      if (!playing || playGen !== myPlayGen || !frames) break;
      step++;
    }
  });

  btns.blunder.addEventListener('click', () => jumpToSeverity(10));
  btns.warn.addEventListener('click', () => jumpToSeverity(5));

  function renderEmpty() {
    stepEl.textContent = t('replay.empty_title');
    listEl.innerHTML = '';
    const hint = document.createElement('div');
    hint.className = 'analysis-item';
    hint.style.cursor = 'default';
    hint.style.opacity = '0.65';
    hint.textContent = t('replay.empty_hint');
    listEl.appendChild(hint);
    for (const k of Object.keys(btns)) btns[k].disabled = true;
    btns.play.textContent = t('replay.btn_play');
    btns.speed.textContent = speedFast ? '2x' : '1x';
  }

  function applyVisibility() {
    if (frames && frames.length) {
      panel.hidden = false;
      return;
    }
    if (alwaysVisible) {
      panel.hidden = false;
      renderEmpty();
    } else {
      panel.hidden = true;
    }
  }

  function withTerminalFrame(rawFrames) {
    if (!rawFrames || !rawFrames.length) return rawFrames;
    const last = rawFrames[rawFrames.length - 1];
    if (!last || !last.is_terminal) return rawFrames;
    const tail = {
      ...last,
      __terminal_display: true,
      analysis: null,
      action_info: null,
      action_id: null,
      actor: 'start',
      ply_index: (typeof last.ply_index === 'number') ? last.ply_index + 1 : last.ply_index,
    };
    return rawFrames.concat([tail]);
  }

  return {
    async enter(sessionId) {
      stopTimer();
      const data = await apiGet(API_BASE + '/' + sessionId + '/replay');
      frames = withTerminalFrame(data.frames);
      step = Math.max(0, frames.length - 1);
      lastRenderedStep = -1;
      playing = false;
      panel.hidden = false;
      renderPanel();
      return data;
    },
    enterWithFrames(framesData) {
      stopTimer();
      frames = withTerminalFrame(framesData);
      step = 0;
      lastRenderedStep = -1;
      playing = false;
      panel.hidden = false;
      renderPanel();
    },
    exit() {
      stopTimer();
      renderGen++;
      frames = null;
      lastRenderedStep = -1;
      playing = false;
      applyVisibility();
    },
    setAlwaysVisible(flag) {
      alwaysVisible = !!flag;
      applyVisibility();
    },
    isActive() { return frames !== null; },
    rerender() {
      if (!frames || !frames.length) return;
      lastRenderedStep = -1;
      renderPanel();
    },
    onRenderFrame(fn) { onRenderFrame = fn; },
    onExit(fn) { onExit = fn; },
    onPlayStateChange(fn) { onPlayStateChange = fn; },
    isPlaying() { return playing; },
    setResolveActor(fn) { resolveActor = fn; },
    getPanel() { return panel; },
  };
}
