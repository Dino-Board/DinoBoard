import { t } from './i18n.js';

function zoomKeyFor(gameId) {
  return 'dino_board_zoom.' + (gameId || 'default');
}

function injectZoomControls(stage, target, boardCol, gameId) {
  const el = document.createElement('div');
  el.className = 'zoom-controls';
  el.innerHTML =
    '<button class="zoom-btn" data-zoom="out" type="button" title="' + t('layout.zoom_out_title') + '">−</button>' +
    '<button class="zoom-value" data-zoom="auto" type="button" title="' + t('layout.zoom_auto_title') + '">100%</button>' +
    '<button class="zoom-btn" data-zoom="in" type="button" title="' + t('layout.zoom_in_title') + '">+</button>';
  document.body.appendChild(el);

  const key = zoomKeyFor(gameId);
  const storedRaw = (() => {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  })();
  // Default to auto-fit so every game (from compact TicTacToe/Love Letter
  // to wide 4p Azul/Splendor/Burgundy) fills the viewport comfortably at a
  // consistent visual scale without manual zooming on every game switch.
  let manualZoom = storedRaw ? parseInt(storedRaw, 10) : null;
  if (manualZoom !== null && (!Number.isFinite(manualZoom) || manualZoom < 30 || manualZoom > 180)) {
    manualZoom = null;
  }
  let currentZoom = manualZoom || 100;
  const valueEl = el.querySelector('.zoom-value');

  function applyScale(pct, isAuto) {
    currentZoom = pct;
    const scale = pct / 100;
    const natW = Math.max(target.offsetWidth, target.scrollWidth);
    const natH = Math.max(target.offsetHeight, target.scrollHeight);
    const availW = Math.max(200, stage.clientWidth - 32);
    const availH = Math.max(200, stage.clientHeight - 32);

    // Center when the scaled board fits within the viewport AND the stage
    // itself is vertically centered; anchor to top when the stage is
    // top-aligned (e.g. maskmen/liarsdice flex-start) or when zoomed larger
    // than the viewport, so top/left edges never clip above y=0.
    const stageStyle = getComputedStyle(stage);
    const isTopAligned = stageStyle.alignItems === 'flex-start' || stageStyle.alignItems === 'start';
    const originY = (isTopAligned || natH * scale > availH) ? 'top' : 'center';
    const originX = (natW * scale > availW) ? 'left' : 'center';
    target.style.transformOrigin = `${originX} ${originY}`;
    target.style.transform = `scale(${scale})`;
    valueEl.textContent = isAuto ? `${pct}%` : `${pct}%*`;
    valueEl.classList.toggle('manual', !isAuto);
  }

  function computeAutoZoom() {
    const availW = Math.max(240, stage.clientWidth - 32);
    const availH = Math.max(240, stage.clientHeight - 32);
    const natW = Math.max(target.offsetWidth, target.scrollWidth);
    const natH = Math.max(target.offsetHeight, target.scrollHeight);
    if (natW <= 0 || natH <= 0) return 100;

    // Before a game board is actually rendered (only the 340px info column
    // is visible), never zoom UP past 100% — just fit down if needed on
    // narrow mobile screens.
    const hasBoard = boardCol && boardCol.childElementCount > 0;
    const maxScale = hasBoard ? 1.25 : 1.0;
    const minScale = 0.50;

    // Target ~92% of the available stage box so every game looks roughly
    // the same comfortable size with breathing room on all 4 sides.
    const rawScale = Math.min(availW / natW, availH / natH) * 0.92;
    const clamped = Math.max(minScale, Math.min(maxScale, rawScale));
    return Math.round(clamped * 20) * 5;
  }

  let rafId = 0;
  function refit() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(() => {
      rafId = 0;
      if (manualZoom !== null) {
        applyScale(manualZoom, false);
      } else {
        applyScale(computeAutoZoom(), true);
      }
    });
  }

  el.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-zoom]');
    if (!btn) return;
    const mode = btn.dataset.zoom;
    if (mode === 'auto') {
      manualZoom = null;
      try { localStorage.removeItem(key); } catch (_) {}
      applyScale(computeAutoZoom(), true);
      return;
    }
    const base = manualZoom !== null ? manualZoom : currentZoom;
    manualZoom = mode === 'in'
      ? Math.min(180, base + 5)
      : Math.max(30, base - 5);
    try { localStorage.setItem(key, String(manualZoom)); } catch (_) {}
    applyScale(manualZoom, false);
  });

  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(() => refit());
    ro.observe(stage);
    ro.observe(target);
  } else {
    window.addEventListener('resize', refit);
  }

  refit();
  return { refit };
}

export function buildLayout(gameId) {
  document.body.innerHTML = '';

  const main = document.createElement('main');
  main.className = 'layout';

  const sidebar = document.createElement('aside');
  sidebar.className = 'sidebar';

  const stage = document.createElement('section');
  stage.className = 'board-stage';
  stage.id = 'board-stage';

  const content = document.createElement('div');
  content.className = 'board-content';
  content.id = 'board-content';

  const tableArea = document.createElement('div');
  tableArea.className = 'table-area';

  const boardCol = document.createElement('div');
  boardCol.className = 'game-board-col';
  boardCol.id = 'play-area';

  const infoCol = document.createElement('div');
  infoCol.className = 'info-col';

  tableArea.appendChild(boardCol);
  tableArea.appendChild(infoCol);

  const playerArea = document.createElement('div');
  playerArea.className = 'player-area';
  playerArea.id = 'player-area';

  content.appendChild(tableArea);
  content.appendChild(playerArea);

  stage.appendChild(content);

  main.appendChild(sidebar);
  main.appendChild(stage);
  document.body.appendChild(main);

  const toggle = document.createElement('button');
  toggle.className = 'sidebar-toggle';
  toggle.type = 'button';
  toggle.title = t('layout.sidebar_toggle_title');
  toggle.textContent = '◀';
  document.body.appendChild(toggle);

  const zoomCtrl = injectZoomControls(stage, content, boardCol, gameId);

  toggle.addEventListener('click', () => {
    const collapsed = main.classList.toggle('sidebar-collapsed');
    toggle.classList.toggle('collapsed', collapsed);
    toggle.textContent = collapsed ? '▶' : '◀';
    zoomCtrl.refit();
  });

  if (window.matchMedia && window.matchMedia('(max-width: 720px)').matches) {
    main.classList.add('sidebar-collapsed');
    toggle.classList.add('collapsed');
    toggle.textContent = '▶';
    zoomCtrl.refit();
  }

  return { sidebar, boardCol, infoCol, playerArea, stage, refit: zoomCtrl.refit };
}
