/* Main-thread transport bridge for GitHub Pages (browser-local WASM + ONNX Runtime Web).
 *
 * Activated ONLY when `window.__DINOBOARD_PAGES__` is injected by the static
 * Pages build. Local FastAPI development never loads this module.
 */

let worker = null;
let readyPromise = null;
let nextReqId = 1;
const pending = new Map();
let toastEl = null;
let toastHideTimer = 0;

function formatMB(bytes) {
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function updateProgressToast(msg) {
  if (typeof document === 'undefined' || !document.body) return;
  if (!toastEl) {
    toastEl = document.createElement('div');
    toastEl.style.cssText = [
      'position:fixed',
      'left:16px',
      'bottom:16px',
      'z-index:50000',
      'padding:8px 14px',
      'border-radius:10px',
      'background:rgba(15,23,42,0.92)',
      'color:#f8fafc',
      'font-size:12px',
      'font-weight:600',
      'box-shadow:0 8px 24px rgba(0,0,0,0.28)',
      'border:1px solid rgba(148,163,184,0.35)',
      'pointer-events:none',
      'transition:opacity 0.25s ease',
    ].join(';');
    document.body.appendChild(toastEl);
  }
  if (toastHideTimer) { clearTimeout(toastHideTimer); toastHideTimer = 0; }
  const isZh = (typeof navigator !== 'undefined' && (navigator.language || '').toLowerCase().startsWith('zh'));

  if (msg.stage === 'downloading') {
    const pct = msg.total > 0 ? Math.min(100, Math.round((msg.loaded / msg.total) * 100)) : 0;
    const sizeText = msg.total > 0
      ? `${formatMB(msg.loaded)} / ${formatMB(msg.total)} (${pct}%)`
      : formatMB(msg.loaded);
    toastEl.textContent = isZh
      ? `正在加载本地 AI 模型 (${msg.model})：${sizeText}`
      : `Downloading local AI model (${msg.model}): ${sizeText}`;
    toastEl.style.opacity = '1';
  } else if (msg.stage === 'compiling') {
    toastEl.textContent = isZh
      ? `正在初始化本地 AI 引擎 (${msg.model})…`
      : `Initializing local AI engine (${msg.model})…`;
    toastEl.style.opacity = '1';
  } else if (msg.stage === 'ready' || msg.stage === 'cache_hit') {
    toastEl.textContent = isZh
      ? `本地 AI 模型已就绪 (${msg.model})`
      : `Local AI model ready (${msg.model})`;
    toastEl.style.opacity = '1';
    toastHideTimer = setTimeout(() => {
      if (toastEl) toastEl.style.opacity = '0';
    }, 1400);
  }
}

function getWorker() {
  if (worker) return readyPromise;
  const cfg = window.__DINOBOARD_PAGES__ || {};
  const basePath = cfg.basePath || '';
  worker = new Worker(basePath + '/static/wasm/worker.js');
  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === 'model_progress') {
      updateProgressToast(msg);
      return;
    }
    const entry = pending.get(msg.id);
    if (!entry) return;
    pending.delete(msg.id);
    if (msg.ok) entry.resolve(msg.data);
    else entry.reject(new Error(msg.error || 'Local worker error'));
  };
  worker.onerror = (err) => {
    const e = new Error(err && err.message ? err.message : 'WASM worker crashed');
    for (const entry of pending.values()) entry.reject(e);
    pending.clear();
  };
  readyPromise = new Promise((resolve, reject) => {
    const id = nextReqId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type: 'init', basePath });
  });
  return readyPromise;
}

export async function localRequest(method, url, body) {
  await getWorker();
  return new Promise((resolve, reject) => {
    const id = nextReqId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type: 'req', method, url, body });
  });
}
