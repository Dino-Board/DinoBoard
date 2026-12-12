import { createApp } from '/static/general/app.js';
import { register, t, getLang } from '/static/general/i18n.js';

// ── i18n strings ──────────────────────────────────────────────────────────
register({
  zh: {
    'ttr.title': '铁路环游（北美基础版）',
    'ttr.intro': '收集车厢卡并抢占北美铁路线，完成秘密目标卡并争夺最长连续路径（+10分）。点击高亮线路修路，点击右侧展示牌或牌堆摸牌；悬停目标卡可在地图高亮起终点城市。',
    'ttr.p0': '蓝方 (P0)',
    'ttr.p1': '红方 (P1)',
    'ttr.you': '你',
    'ttr.trains': '剩余车厢',
    'ttr.hand': '手牌',
    'ttr.tickets': '目标卡',
    'ttr.longest': '最长路',
    'ttr.route_vp': '线路分',
    'ttr.final_vp': '总分',
    'ttr.train_deck': '车厢牌堆',
    'ttr.ticket_deck': '目标牌堆',
    'ttr.blind_sub': '盲摸 1 张',
    'ttr.ticket_sub': '摸 3 留 ≥1',
    'ttr.faceup_title': '面朝上展示区',
    'ttr.discard_cnt': '弃牌 {n}',
    'ttr.wild_tag': '万能',
    'ttr.draw_tag': '可拿',
    'ttr.my_hand': '我的车厢手牌',
    'ttr.my_tickets': '我的目标卡（悬停高亮地图）',
    'ttr.opp_reveal': '对手手牌与目标卡',
    'ttr.opp_hidden': '对手持有 {cards} 张车厢卡、{tickets} 张秘密目标卡',
    'ttr.final_round': '最终回合！剩余 {n} 步',
    'ttr.phase_init': '开局密选目标卡：请至少保留 2 张（双方提交后随机定先手）',
    'ttr.phase_init_wait': '等待对手秘密选择初始目标卡...',
    'ttr.phase_main_my': '你的回合：点击高亮线路修路，或从右侧摸车厢卡 / 摸目标卡',
    'ttr.phase_main_opp': '对手思考中...',
    'ttr.phase_draw2_my': '请摸第 2 张车厢卡（不可拿展示区彩色机车卡）',
    'ttr.phase_draw2_opp': '对手正在摸第 2 张车厢卡...',
    'ttr.phase_pay_my': '请选择占领「{a} — {b}」的支付方案（长度 {len}）',
    'ttr.phase_pay_opp': '对手正在选择支付方案...',
    'ttr.phase_keep_my': '保留新摸到的目标卡：请至少保留 1 张',
    'ttr.phase_keep_opp': '对手正在挑选目标卡...',
    'ttr.phase_terminal': '对局结束 — 已公开双方目标卡与最终计分',
    'ttr.modal_init_title': '选择初始目标卡',
    'ttr.modal_init_hint': '至少保留 2 张（已选 {n}/{total}）',
    'ttr.modal_keep_title': '选择保留的目标卡',
    'ttr.modal_keep_hint': '至少保留 1 张（已选 {n}/{total}）',
    'ttr.modal_pay_title': '选择修路支付方式：{a} — {b}',
    'ttr.modal_pay_hint': '长度 {len}（+{vp} 分）',
    'ttr.confirm': '确认保留 ({n} 张)',
    'ttr.pass': '无路可走：跳过',
    'ttr.done': '已完成 ✓',
    'ttr.todo': '未连通',
    'ttr.pts': '{n}分',
    'ttr.len_vp': '长 {len} · +{vp}分',
    'ttr.claimed_by': '已被 {who} 占领',
    'ttr.locked_twin': '2人局双线互斥已封锁',
    'ttr.click_claim': '点击占领此线路',
    'ttr.cannot_afford': '手牌或车厢不足',
    'ttr.all_wild': '全机车支付：{w} 张万能',
    'ttr.pay_combo': '{c} ×{n}',
    'ttr.pay_combo_w': '{c} ×{n} + 万能 ×{w}',
    'ttr.bd_line': '线路 {r} · 目标 {tk} · 最长奖 {lg} = 总分 {tot}',
    'ttr.move_faceup': '明拿 {color} 车厢卡',
    'ttr.move_blind': '盲摸 1 张车厢卡',
    'ttr.move_tickets': '摸取目标卡',
    'ttr.move_claim': '占领 {a}—{b} ({len}格)',
    'ttr.move_pay_cw': '支付 {n}×{color} + {w}×万能',
    'ttr.move_pay_c': '支付 {color} 车厢卡',
    'ttr.move_pay_w': '全万能机车支付',
    'ttr.move_keep': '保留目标卡 (共 {n} 张)',
    'ttr.move_pass': '跳过回合',
    'ttr.col_0': '粉', 'ttr.col_1': '白', 'ttr.col_2': '蓝',
    'ttr.col_3': '黄', 'ttr.col_4': '橙', 'ttr.col_5': '黑',
    'ttr.col_6': '红', 'ttr.col_7': '绿', 'ttr.col_8': '万能', 'ttr.col_9': '灰',
  },
  en: {
    'ttr.title': 'Ticket to Ride (USA)',
    'ttr.intro': 'Collect train cards to claim North American railway routes, complete secret destination tickets, and earn the +10 Longest Path bonus. Click glowing routes or supply cards; hover tickets to highlight endpoints.',
    'ttr.p0': 'Blue (P0)',
    'ttr.p1': 'Red (P1)',
    'ttr.you': 'You',
    'ttr.trains': 'Trains',
    'ttr.hand': 'Hand',
    'ttr.tickets': 'Tickets',
    'ttr.longest': 'Longest',
    'ttr.route_vp': 'Routes',
    'ttr.final_vp': 'Total',
    'ttr.train_deck': 'Train Deck',
    'ttr.ticket_deck': 'Tickets',
    'ttr.blind_sub': 'Blind draw 1',
    'ttr.ticket_sub': 'Draw 3, keep ≥1',
    'ttr.faceup_title': 'Face-Up Supply',
    'ttr.discard_cnt': 'Discard {n}',
    'ttr.wild_tag': 'Wild',
    'ttr.draw_tag': 'Draw',
    'ttr.my_hand': 'Your Train Cards',
    'ttr.my_tickets': 'Your Destination Tickets (hover to highlight)',
    'ttr.opp_reveal': 'Opponent Hand & Tickets',
    'ttr.opp_hidden': 'Opponent holds {cards} train cards, {tickets} secret tickets',
    'ttr.final_round': 'Final Round! {n} turn(s) left',
    'ttr.phase_init': 'Setup: choose at least 2 initial destination tickets (first player chosen after both commit)',
    'ttr.phase_init_wait': 'Waiting for opponent to commit initial tickets...',
    'ttr.phase_main_my': 'Your turn: claim a glowing route, draw train cards, or draw tickets',
    'ttr.phase_main_opp': 'Opponent is thinking...',
    'ttr.phase_draw2_my': 'Draw your 2nd train card (face-up Wild forbidden)',
    'ttr.phase_draw2_opp': 'Opponent is drawing their 2nd train card...',
    'ttr.phase_pay_my': 'Choose payment for {a} — {b} (length {len})',
    'ttr.phase_pay_opp': 'Opponent is choosing payment...',
    'ttr.phase_keep_my': 'Keep at least 1 of the drawn destination tickets',
    'ttr.phase_keep_opp': 'Opponent is selecting tickets...',
    'ttr.phase_terminal': 'Game Over — all tickets revealed and scored',
    'ttr.modal_init_title': 'Select Initial Tickets',
    'ttr.modal_init_hint': 'Keep at least 2 ({n}/{total} selected)',
    'ttr.modal_keep_title': 'Select Drawn Tickets',
    'ttr.modal_keep_hint': 'Keep at least 1 ({n}/{total} selected)',
    'ttr.modal_pay_title': 'Choose Payment: {a} — {b}',
    'ttr.modal_pay_hint': 'Length {len} (+{vp} VP)',
    'ttr.confirm': 'Confirm ({n} kept)',
    'ttr.pass': 'Pass Turn',
    'ttr.done': 'Done ✓',
    'ttr.todo': 'Open',
    'ttr.pts': '{n} pts',
    'ttr.len_vp': 'Len {len} · +{vp} VP',
    'ttr.claimed_by': 'Claimed by {who}',
    'ttr.locked_twin': 'Locked (2p double-route rule)',
    'ttr.click_claim': 'Click to claim route',
    'ttr.cannot_afford': 'Insufficient cards or trains',
    'ttr.all_wild': 'All Wild: {w}× Wild',
    'ttr.pay_combo': '{c} ×{n}',
    'ttr.pay_combo_w': '{c} ×{n} + Wild ×{w}',
    'ttr.bd_line': 'Routes {r} · Tickets {tk} · Longest {lg} = Total {tot}',
    'ttr.move_faceup': 'Draw face-up {color}',
    'ttr.move_blind': 'Blind draw train card',
    'ttr.move_tickets': 'Draw destination tickets',
    'ttr.move_claim': 'Claim {a}—{b} (len {len})',
    'ttr.move_pay_cw': 'Pay {n}×{color} + {w}×Wild',
    'ttr.move_pay_c': 'Pay with {color}',
    'ttr.move_pay_w': 'Pay with all Wilds',
    'ttr.move_keep': 'Keep {n} ticket(s)',
    'ttr.move_pass': 'Pass',
    'ttr.col_0': 'Pink', 'ttr.col_1': 'White', 'ttr.col_2': 'Blue',
    'ttr.col_3': 'Yellow', 'ttr.col_4': 'Orange', 'ttr.col_5': 'Black',
    'ttr.col_6': 'Red', 'ttr.col_7': 'Green', 'ttr.col_8': 'Wild', 'ttr.col_9': 'Gray',
  },
});

// ── Exact Static Map & Catalog (synced 1-to-1 with ttr_data.cpp) ──────────
const ROUTE_VP = [0, 1, 2, 4, 7, 10, 15];

const COLOR_HEX = [
  '#ec4899', // 0 pink
  '#f8fafc', // 1 white
  '#2563eb', // 2 blue
  '#facc15', // 3 yellow
  '#f97316', // 4 orange
  '#1e293b', // 5 black
  '#dc2626', // 6 red
  '#16a34a', // 7 green
  '#a855f7', // 8 wild
  '#94a3b8', // 9 gray
];

const PLAYER_HEX = ['#2563eb', '#dc2626'];

// 36 Cities: [en, zh, xNorm, yNorm, labelDx, labelDy, anchor]
const CITIES = [
  ['Atlanta',         '亚特兰大',   0.780552, 0.366869,   0,  15, 'middle'],
  ['Boston',          '波士顿',     0.945173, 0.793558,   8,  -6, 'start'],
  ['Calgary',         '卡尔加里',   0.234724, 0.871470,   0, -10, 'middle'],
  ['Charleston',      '查尔斯顿',   0.871931, 0.356411,   9,   4, 'start'],
  ['Chicago',         '芝加哥',     0.683942, 0.596423,   0, -10, 'middle'],
  ['Dallas',          '达拉斯',     0.554548, 0.220979,  -8,   3, 'end'],
  ['Denver',          '丹佛',       0.390276, 0.451056,   0, -10, 'middle'],
  ['Duluth',          '德卢斯',     0.563616, 0.685840,   0, -10, 'middle'],
  ['El Paso',         '埃尔帕索',   0.377720, 0.185421,   0,  15, 'middle'],
  ['Helena',          '海伦娜',     0.332729, 0.677473,   0, -10, 'middle'],
  ['Houston',         '休斯敦',     0.595354, 0.162937,   0,  15, 'middle'],
  ['Kansas City',     '堪萨斯城',   0.554897, 0.477201,  -9,  -6, 'end'],
  ['Las Vegas',       '拉斯维加斯', 0.207520, 0.335495,   0, -10, 'middle'],
  ['Little Rock',     '小石城',     0.623256, 0.344384,   8,  12, 'start'],
  ['Los Angeles',     '洛杉矶',     0.144740, 0.250261,  -9,   5, 'end'],
  ['Miami',           '迈阿密',     0.903669, 0.125288,   0,  15, 'middle'],
  ['Montreal',        '蒙特利尔',   0.875418, 0.877745,   0, -10, 'middle'],
  ['Nashville',       '纳什维尔',   0.731027, 0.418636,   0, -10, 'middle'],
  ['New Orleans',     '新奥尔良',   0.686035, 0.180192,   0,  15, 'middle'],
  ['New York',        '纽约',       0.893903, 0.683748,   9,   3, 'start'],
  ['Oklahoma City',   '俄克拉荷马', 0.535365, 0.350136,  -9,   2, 'end'],
  ['Omaha',           '奥马哈',     0.534668, 0.551454,  -9,  -4, 'end'],
  ['Phoenix',         '菲尼克斯',   0.261579, 0.240326,   0,  15, 'middle'],
  ['Pittsburgh',      '匹兹堡',     0.811593, 0.617862,   0, -10, 'middle'],
  ['Portland',        '波特兰',     0.082310, 0.690546,  -8,   3, 'end'],
  ['Raleigh',         '罗利',       0.844727, 0.452102,   9,   3, 'start'],
  ['Saint Louis',     '圣路易斯',   0.638253, 0.474587,   0, -10, 'middle'],
  ['Salt Lake City',  '盐湖城',     0.262626, 0.496549,   0, -10, 'middle'],
  ['San Francisco',   '旧金山',     0.068359, 0.402426,  -6,  -9, 'start'],
  ['Santa Fe',        '圣菲',       0.382952, 0.318239,   9,   3, 'start'],
  ['Sault St. Marie', '苏圣玛丽',   0.688477, 0.782577,   0, -10, 'middle'],
  ['Seattle',         '西雅图',     0.103585, 0.766890,  -8,   1, 'end'],
  ['Toronto',         '多伦多',     0.795201, 0.751726,   0, -10, 'middle'],
  ['Vancouver',       '温哥华',     0.108119, 0.845848,   0, -10, 'middle'],
  ['Washington',      '华盛顿',     0.901576, 0.550931,   9,   4, 'start'],
  ['Winnipeg',        '温尼伯',     0.453404, 0.855260,   0, -10, 'middle'],
];

// 90 2p canonical routes: [u, v, len, color(0..7 or 9=gray), twinId, isDoubleGray]
const ROUTES = [
  [ 0,  3, 2, 9, -1, 0], [ 0, 15, 5, 2, -1, 0], [ 0, 17, 1, 9, -1, 0],
  [ 0, 18, 4, 3,  4, 0], [ 0, 18, 4, 4,  3, 0], [ 0, 25, 2, 9, -1, 1],
  [ 1, 16, 2, 9, -1, 1], [ 1, 19, 2, 3,  8, 0], [ 1, 19, 2, 6,  7, 0],
  [ 2,  9, 4, 9, -1, 0], [ 2, 31, 4, 9, -1, 0], [ 2, 33, 3, 9, -1, 0],
  [ 2, 35, 6, 1, -1, 0], [ 3, 15, 4, 0, -1, 0], [ 3, 25, 2, 9, -1, 0],
  [ 4,  7, 3, 6, -1, 0], [ 4, 21, 4, 2, -1, 0], [ 4, 23, 3, 4, 18, 0],
  [ 4, 23, 3, 5, 17, 0], [ 4, 26, 2, 1, 20, 0], [ 4, 26, 2, 7, 19, 0],
  [ 4, 32, 4, 1, -1, 0], [ 5,  8, 4, 6, -1, 0], [ 5, 10, 1, 9, -1, 1],
  [ 5, 13, 2, 9, -1, 0], [ 5, 20, 2, 9, -1, 1], [ 6,  9, 4, 7, -1, 0],
  [ 6, 11, 4, 4, 28, 0], [ 6, 11, 4, 5, 27, 0], [ 6, 20, 4, 6, -1, 0],
  [ 6, 21, 4, 0, -1, 0], [ 6, 22, 5, 1, -1, 0], [ 6, 27, 3, 3, 33, 0],
  [ 6, 27, 3, 6, 32, 0], [ 6, 29, 2, 9, -1, 0], [ 7,  9, 6, 4, -1, 0],
  [ 7, 21, 2, 9, -1, 1], [ 7, 30, 3, 9, -1, 0], [ 7, 32, 6, 0, -1, 0],
  [ 7, 35, 4, 5, -1, 0], [ 8, 10, 6, 7, -1, 0], [ 8, 14, 6, 5, -1, 0],
  [ 8, 20, 5, 3, -1, 0], [ 8, 22, 3, 9, -1, 0], [ 8, 29, 2, 9, -1, 0],
  [ 9, 21, 5, 6, -1, 0], [ 9, 27, 3, 0, -1, 0], [ 9, 31, 6, 3, -1, 0],
  [ 9, 35, 4, 2, -1, 0], [10, 18, 2, 9, -1, 0], [11, 20, 2, 9, -1, 1],
  [11, 21, 1, 9, -1, 1], [11, 26, 2, 0, 53, 0], [11, 26, 2, 2, 52, 0],
  [12, 14, 2, 9, -1, 0], [12, 27, 3, 4, -1, 0], [13, 17, 3, 1, -1, 0],
  [13, 18, 3, 7, -1, 0], [13, 20, 2, 9, -1, 0], [13, 26, 2, 9, -1, 0],
  [14, 22, 3, 9, -1, 0], [14, 28, 3, 0, 62, 0], [14, 28, 3, 3, 61, 0],
  [15, 18, 6, 6, -1, 0], [16, 19, 3, 2, -1, 0], [16, 30, 5, 5, -1, 0],
  [16, 32, 3, 9, -1, 0], [17, 23, 4, 3, -1, 0], [17, 25, 3, 5, -1, 0],
  [17, 26, 2, 9, -1, 0], [19, 23, 2, 1, 71, 0], [19, 23, 2, 7, 70, 0],
  [19, 34, 2, 4, 73, 0], [19, 34, 2, 5, 72, 0], [20, 29, 3, 2, -1, 0],
  [22, 29, 3, 9, -1, 0], [23, 25, 2, 9, -1, 0], [23, 26, 5, 7, -1, 0],
  [23, 32, 2, 9, -1, 0], [23, 34, 2, 9, -1, 0], [24, 27, 6, 2, -1, 0],
  [24, 28, 5, 0, 82, 0], [24, 28, 5, 7, 81, 0], [24, 31, 1, 9, -1, 1],
  [25, 34, 2, 9, -1, 1], [27, 28, 5, 1, 86, 0], [27, 28, 5, 4, 85, 0],
  [30, 32, 2, 9, -1, 0], [30, 35, 6, 9, -1, 0], [31, 33, 1, 9, -1, 1],
];

// 30 Destination Tickets: [u, v, pts]
const TICKETS = [
  [ 6,  8,  4], [10, 11,  5], [ 0, 19,  6], [ 2, 27,  7], [ 4, 18,  7],
  [ 7, 10,  8], [ 9, 14,  8], [17, 30,  8], [ 0, 16,  9], [ 4, 29,  9],
  [14, 31,  9], [20, 30,  9], [ 7,  8, 10], [15, 32, 10], [ 5, 19, 11],
  [ 6, 23, 11], [13, 35, 11], [22, 24, 11], [ 1, 15, 12], [10, 35, 12],
  [ 2, 22, 13], [16, 18, 13], [29, 33, 13], [ 4, 14, 16], [ 0, 28, 17],
  [17, 24, 17], [14, 15, 20], [16, 33, 20], [14, 19, 21], [19, 31, 22],
];

const SVG_W = 742;
const SVG_H = 492;
const CITY_PT = CITIES.map((c) => [
  Math.round((44 + c[2] * 638) * 10) / 10,
  Math.round((452 - c[3] * 408) * 10) / 10,
]);

// ── UI State ──────────────────────────────────────────────────────────────
let ticketSelKey = '';
let ticketSelMask = 0;
let hoveredCities = new Set();
let hoverArcPair = null;   // [u, v] temporary hover
let pinnedTicket = null;   // { tid, u, v } click-to-pin destination ticket

function resetUi() {
  ticketSelKey = '';
  ticketSelMask = 0;
  hoveredCities = new Set();
  hoverArcPair = null;
  pinnedTicket = null;
}

function cityName(id) {
  const c = CITIES[id];
  if (!c) return `#${id}`;
  return getLang() === 'zh' ? c[1] : c[0];
}

function colorName(c) {
  return t('ttr.col_' + c);
}

function seatLabel(p, humanPlayer) {
  const base = t('ttr.p' + p);
  return p === humanPlayer ? `${base} · ${t('ttr.you')}` : base;
}

function isTicketCompleted(routeOwner, player, u, v) {
  if (!Array.isArray(routeOwner)) return false;
  const visited = new Uint8Array(CITIES.length);
  const q = [u];
  visited[u] = 1;
  while (q.length) {
    const cur = q.shift();
    if (cur === v) return true;
    for (let r = 0; r < ROUTES.length; r++) {
      if (routeOwner[r] !== player) continue;
      const [a, b] = ROUTES[r];
      const nxt = a === cur ? b : (b === cur ? a : -1);
      if (nxt >= 0 && !visited[nxt]) {
        visited[nxt] = 1;
        q.push(nxt);
      }
    }
  }
  return false;
}

// Minimum additional trains needed to connect (u, v) using own routes (cost 0) + open routes (cost len)
function shortestRemainingTrains(routeOwner, player, u, v) {
  if (!Array.isArray(routeOwner)) return -1;
  const n = CITIES.length;
  const INF = 1e9;
  const dist = new Int32Array(n).fill(INF);
  const used = new Uint8Array(n);
  dist[u] = 0;
  for (let iter = 0; iter < n; iter++) {
    let cur = -1;
    let best = INF;
    for (let i = 0; i < n; i++) {
      if (!used[i] && dist[i] < best) { best = dist[i]; cur = i; }
    }
    if (cur < 0 || cur === v) break;
    used[cur] = 1;
    for (let r = 0; r < ROUTES.length; r++) {
      const [a, b, len, , twin] = ROUTES[r];
      if (a !== cur && b !== cur) continue;
      const nxt = a === cur ? b : a;
      const ow = routeOwner[r] ?? -1;
      let w = INF;
      if (ow === player) {
        w = 0;
      } else if (ow < 0) {
        const twinOw = twin >= 0 ? (routeOwner[twin] ?? -1) : -1;
        if (twinOw < 0) w = len; // 2p double-route lock respected!
      }
      if (w < INF && dist[cur] + w < dist[nxt]) {
        dist[nxt] = dist[cur] + w;
      }
    }
  }
  return dist[v] >= INF ? -1 : dist[v];
}

function legalActionSet(gs) {
  return new Set(Array.isArray(gs.legal_actions) ? gs.legal_actions : []);
}

function countBits(m) {
  let c = 0;
  while (m) { c += (m & 1); m >>= 1; }
  return c;
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function updateCityHighlights(boardEl) {
  if (!boardEl) return;
  const activeSet = new Set(hoveredCities);
  const arcPair = hoverArcPair || (pinnedTicket ? [pinnedTicket.u, pinnedTicket.v] : null);
  if (pinnedTicket) {
    activeSet.add(pinnedTicket.u);
    activeSet.add(pinnedTicket.v);
  }
  boardEl.querySelectorAll('[data-city-ring]').forEach((el) => {
    const cid = Number(el.dataset.cityRing);
    el.style.display = activeSet.has(cid) ? '' : 'none';
  });
  boardEl.querySelectorAll('[data-city-label]').forEach((el) => {
    const cid = Number(el.dataset.cityLabel);
    el.classList.toggle('is-highlighted', activeSet.has(cid));
  });
  const arc = boardEl.querySelector('[data-ticket-arc="1"]');
  if (arc) {
    if (arcPair && arcPair[0] >= 0 && arcPair[1] >= 0) {
      const [x1, y1] = CITY_PT[arcPair[0]];
      const [x2, y2] = CITY_PT[arcPair[1]];
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - Math.min(48, Math.hypot(x2 - x1, y2 - y1) * 0.14);
      arc.setAttribute('d', `M ${x1} ${y1} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2} ${y2}`);
      arc.style.display = '';
    } else {
      arc.style.display = 'none';
    }
  }
}

function setHoverTicket(boardEl, u, v, showArc = true) {
  hoveredCities = (u >= 0 && v >= 0) ? new Set([u, v]) : new Set();
  hoverArcPair = (showArc && u >= 0 && v >= 0) ? [u, v] : null;
  updateCityHighlights(boardEl);
}

// ── Board Rendering ───────────────────────────────────────────────────────
function renderBoard(container, gs, ctx) {
  container.innerHTML = '';
  if (!gs) return;
  const st = gs.state || gs;

  const human = ctx.state.humanPlayer;
  const phase = st.phase ?? 1;
  const canPlay = ctx.canPlay;
  const legal = canPlay ? legalActionSet(gs) : new Set();
  const routeOwner = st.route_owner || [];
  const pendingRoute = st.pending_route ?? -1;

  const root = document.createElement('div');
  root.className = 'ttr-board-root';
  container.appendChild(root);

  // ── 1. Top Contextual Banner ────────────────────────────────────────────
  const banner = document.createElement('div');
  banner.className = 'ttr-banner';
  let bannerMsg = '';
  if (gs.is_terminal || st.is_terminal) {
    banner.classList.add('is-terminal');
    bannerMsg = t('ttr.phase_terminal');
  } else if (phase === 0) {
    const myPending = st.acts_mask ? st.acts_mask[human] === 1 : (gs.current_player === human);
    if (canPlay && myPending) {
      banner.classList.add('is-subphase');
      bannerMsg = t('ttr.phase_init');
    } else {
      bannerMsg = t('ttr.phase_init_wait');
    }
  } else if (phase === 2) {
    if (canPlay) {
      banner.classList.add('is-subphase');
      bannerMsg = t('ttr.phase_draw2_my');
    } else {
      bannerMsg = t('ttr.phase_draw2_opp');
    }
  } else if (phase === 3) {
    if (canPlay && pendingRoute >= 0) {
      const [ua, ub, rlen] = ROUTES[pendingRoute];
      banner.classList.add('is-subphase');
      bannerMsg = t('ttr.phase_pay_my', { a: cityName(ua), b: cityName(ub), len: rlen });
    } else {
      bannerMsg = t('ttr.phase_pay_opp');
    }
  } else if (phase === 4) {
    if (canPlay) {
      banner.classList.add('is-subphase');
      bannerMsg = t('ttr.phase_keep_my');
    } else {
      bannerMsg = t('ttr.phase_keep_opp');
    }
  } else {
    if (canPlay) {
      banner.classList.add('is-my-turn');
      bannerMsg = t('ttr.phase_main_my');
    } else {
      bannerMsg = t('ttr.phase_main_opp');
    }
  }

  const bText = document.createElement('div');
  bText.className = 'ttr-banner-text';
  bText.textContent = bannerMsg;
  banner.appendChild(bText);

  const bBadges = document.createElement('div');
  bBadges.className = 'ttr-banner-badges';

  if (st.final_turns_left >= 0 && !(gs.is_terminal || st.is_terminal)) {
    const fin = document.createElement('span');
    fin.className = 'ttr-badge ttr-badge-final';
    fin.textContent = t('ttr.final_round', { n: st.final_turns_left });
    bBadges.appendChild(fin);
  }

  if (!(gs.is_terminal || st.is_terminal)) {
    const turnBadge = document.createElement('span');
    turnBadge.className = `ttr-badge ${gs.current_player === 0 ? 'ttr-badge-p0' : 'ttr-badge-p1'}`;
    turnBadge.textContent = seatLabel(gs.current_player, human);
    bBadges.appendChild(turnBadge);
  }

  if (canPlay && legal.has(157)) {
    const passBtn = document.createElement('button');
    passBtn.type = 'button';
    passBtn.className = 'ttr-pass-btn';
    passBtn.textContent = t('ttr.pass');
    passBtn.addEventListener('click', () => ctx.submitAction(157));
    bBadges.appendChild(passBtn);
  }

  banner.appendChild(bBadges);
  root.appendChild(banner);

  // ── 1b. BGA Route Scoring & Rules Reference Strip ───────────────────────
  const refStrip = document.createElement('div');
  refStrip.className = 'ttr-ref-strip';
  refStrip.innerHTML = getLang() === 'zh'
    ? `<span><strong>修路得分：</strong>1格→1分 · 2格→2分 · 3格→4分 · 4格→7分 · 5格→10分 · 6格→15分</span>` +
      `<span><strong>最长路：</strong>+10分</span>` +
      `<span><strong>终局触发：</strong>车厢 ≤ 2</span>`
    : `<span><strong>Route VP:</strong> 1→1 · 2→2 · 3→4 · 4→7 · 5→10 · 6→15</span>` +
      `<span><strong>Longest:</strong> +10 VP</span>` +
      `<span><strong>Endgame:</strong> ≤ 2 trains</span>`;
  root.appendChild(refStrip);

  // ── 1c. Dedicated Subphase Drawer (ABOVE map — NEVER covers Southern US cities!) ──
  const subDrawerSlot = document.createElement('div');
  subDrawerSlot.className = 'ttr-drawer-slot';
  root.appendChild(subDrawerSlot);

  // ── 2. Main Row: SVG Map + Right Supply Column ──────────────────────────
  const mainRow = document.createElement('div');
  mainRow.className = 'ttr-main-row';
  root.appendChild(mainRow);

  const mapWrap = document.createElement('div');
  mapWrap.className = 'ttr-map-wrap';
  mainRow.appendChild(mapWrap);

  const tooltip = document.createElement('div');
  tooltip.className = 'ttr-map-tooltip';
  mapWrap.appendChild(tooltip);

  const showTip = (html) => {
    if (!html) {
      tooltip.classList.remove('visible');
      tooltip.textContent = '';
    } else {
      tooltip.textContent = html;
      tooltip.classList.add('visible');
    }
  };

  // Build SVG USA Map
  const svg = svgEl('svg', { class: 'ttr-map-svg', viewBox: `0 0 ${SVG_W} ${SVG_H}` });

  // Subtle decorative parchment continent outline & ocean tint
  svg.appendChild(svgEl('rect', { x: 0, y: 0, width: SVG_W, height: SVG_H, fill: '#e6eef2' }));
  // Stylized North America landmass silhouette
  svg.appendChild(svgEl('path', {
    d: 'M 38 62 L 130 42 L 260 44 L 415 48 L 545 64 L 635 46 L 705 70 L 726 112 L 692 178 L 698 228 L 664 295 L 675 375 L 686 436 L 656 446 L 632 390 L 584 374 L 538 408 L 468 418 L 430 446 L 380 412 L 298 408 L 222 392 L 130 374 L 74 328 L 46 250 L 38 156 Z',
    fill: '#f5ecd7',
    stroke: '#b99f77',
    'stroke-width': 2.2,
    'stroke-linejoin': 'round',
  }));
  // Subtle Great Lakes accent
  svg.appendChild(svgEl('ellipse', { cx: 525, cy: 146, rx: 32, ry: 11, fill: '#d6e5ed', opacity: 0.75 }));
  svg.appendChild(svgEl('ellipse', { cx: 560, cy: 162, rx: 20, ry: 8, fill: '#d6e5ed', opacity: 0.75 }));

  // Route Layer
  const routesLayer = svgEl('g');
  svg.appendChild(routesLayer);

  for (let r = 0; r < ROUTES.length; r++) {
    const [u, v, len, col, twin, isDG] = ROUTES[r];
    const [x1, y1] = CITY_PT[u];
    const [x2, y2] = CITY_PT[v];
    const dx = x2 - x1;
    const dy = y2 - y1;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;
    const nx = -uy;
    const ny = ux;

    // Offset parallel twin routes slightly so both are clearly separated
    let off = 0;
    if (twin >= 0) {
      off = r < twin ? -4.8 : 4.8;
    }
    const sx = x1 + nx * off;
    const sy = y1 + ny * off;
    const ex = x2 + nx * off;
    const ey = y2 + ny * off;

    const owner = routeOwner[r] ?? -1;
    const twinOwner = twin >= 0 ? (routeOwner[twin] ?? -1) : -1;
    const locked = owner < 0 && twin >= 0 && twinOwner >= 0;
    const actionId = 11 + r;
    const isLegal = canPlay && legal.has(actionId);
    const isPending = phase === 3 && pendingRoute === r;

    const g = svgEl('g', {
      class: 'ttr-route-group' +
        (isLegal ? ' is-legal' : '') +
        (isPending ? ' is-pending' : '') +
        (locked ? ' is-locked' : ''),
      'data-route-id': r,
    });

    // Glow underlay for legal / pending routes
    if (isLegal || isPending) {
      g.appendChild(svgEl('line', {
        class: 'ttr-route-glow',
        x1: sx, y1: sy, x2: ex, y2: ey,
      }));
    }

    // Draw individual train car segments along the route
    const pad = Math.min(11, dist * 0.16);
    const usable = Math.max(10, dist - 2 * pad);
    const segStep = usable / len;
    const segGap = Math.min(2.6, segStep * 0.18);
    const segLen = Math.max(3, segStep - segGap);
    const fillCol = owner >= 0 ? PLAYER_HEX[owner] : COLOR_HEX[col];
    const strokeCol = owner >= 0
      ? '#0f172a'
      : (col === 1 ? '#475569' : (col === 5 ? '#64748b' : '#1e293b'));
    const trackW = owner >= 0 ? 7.2 : 5.6;

    // Dark outline rail
    g.appendChild(svgEl('line', {
      x1: sx + ux * pad, y1: sy + uy * pad,
      x2: ex - ux * pad, y2: ey - uy * pad,
      stroke: isDG && owner < 0 ? '#64748b' : 'rgba(30,41,59,0.28)',
      'stroke-width': owner >= 0 ? 8.8 : (isDG ? 7.6 : 6.4),
      'stroke-linecap': 'round',
    }));

    for (let k = 0; k < len; k++) {
      const a0 = pad + k * segStep + segGap * 0.5;
      const a1 = a0 + segLen;
      const px0 = sx + ux * a0;
      const py0 = sy + uy * a0;
      const px1 = sx + ux * a1;
      const py1 = sy + uy * a1;
      g.appendChild(svgEl('line', {
        x1: px0, y1: py0, x2: px1, y2: py1,
        stroke: strokeCol,
        'stroke-width': trackW + 1.4,
        'stroke-linecap': 'butt',
      }));
      g.appendChild(svgEl('line', {
        x1: px0, y1: py0, x2: px1, y2: py1,
        stroke: fillCol,
        'stroke-width': trackW - 0.8,
        'stroke-linecap': 'butt',
      }));
      if (owner >= 0) {
        g.appendChild(svgEl('line', {
          x1: px0 + ux * 1.2, y1: py0 + uy * 1.2,
          x2: px1 - ux * 1.2, y2: py1 - uy * 1.2,
          stroke: 'rgba(255,255,255,0.65)',
          'stroke-width': 1.4,
          'stroke-linecap': 'round',
        }));
      }
    }

    // Generous transparent hit target for easy hover & clicking
    const hit = svgEl('line', {
      x1: sx, y1: sy, x2: ex, y2: ey,
      stroke: 'transparent',
      'stroke-width': 13,
      style: isLegal ? 'cursor:pointer' : 'cursor:default',
    });
    hit.addEventListener('mouseenter', () => {
      const colTxt = colorName(col);
      let status = '';
      if (owner >= 0) status = t('ttr.claimed_by', { who: seatLabel(owner, human) });
      else if (locked) status = t('ttr.locked_twin');
      else if (isLegal) status = t('ttr.click_claim');
      else status = t('ttr.cannot_afford');
      const meHand = (st.players?.[human]?.hand_counts) || [];
      const wildCnt = meHand[8] || 0;
      let handInfo = '';
      if (owner < 0 && !locked) {
        if (col === 9) {
          let bestC = 0, bestN = 0;
          for (let ci = 0; ci < 8; ci++) {
            if ((meHand[ci] || 0) > bestN) { bestN = meHand[ci] || 0; bestC = ci; }
          }
          handInfo = getLang() === 'zh'
            ? ` · 手牌最多：${colorName(bestC)}×${bestN} + 万能×${wildCnt}`
            : ` · Best hand: ${colorName(bestC)}×${bestN} + Wild×${wildCnt}`;
        } else {
          const have = meHand[col] || 0;
          handInfo = getLang() === 'zh'
            ? ` · 手牌：${colTxt}×${have} + 万能×${wildCnt}`
            : ` · Hand: ${colTxt}×${have} + Wild×${wildCnt}`;
        }
      }
      showTip(`${cityName(u)} — ${cityName(v)} · ${colTxt} · ${t('ttr.len_vp', { len, vp: ROUTE_VP[len] })}${handInfo} · ${status}`);
      setHoverTicket(root, u, v, false);
    });
    hit.addEventListener('mouseleave', () => {
      showTip('');
      setHoverTicket(root, -1, -1, false);
    });
    if (isLegal) {
      hit.addEventListener('click', () => ctx.submitAction(actionId));
    }
    g.appendChild(hit);
    routesLayer.appendChild(g);
  }

  // Golden dashed ticket arc overlay (between hovered or pinned destination endpoints)
  const ticketArc = svgEl('path', {
    class: 'ttr-ticket-arc',
    'data-ticket-arc': '1',
    d: '',
    style: 'display:none',
  });
  svg.appendChild(ticketArc);

  // City Nodes & Labels Layer
  const citiesLayer = svgEl('g');
  svg.appendChild(citiesLayer);

  for (let i = 0; i < CITIES.length; i++) {
    const [cx, cy] = CITY_PT[i];
    const [, , , , ldx, ldy, anchor] = CITIES[i];

    const ring = svgEl('circle', {
      class: 'ttr-city-ring-highlight',
      cx, cy, r: 11,
      'data-city-ring': i,
      style: hoveredCities.has(i) ? '' : 'display:none',
    });
    citiesLayer.appendChild(ring);

    const node = svgEl('circle', {
      class: 'ttr-city-node',
      cx, cy, r: 5.2,
      fill: '#fef3c7',
      stroke: '#1e293b',
      'stroke-width': 2,
    });
    citiesLayer.appendChild(node);

    const lbl = svgEl('text', {
      class: 'ttr-city-label' + (hoveredCities.has(i) ? ' is-highlighted' : ''),
      x: cx + ldx,
      y: cy + ldy,
      'text-anchor': anchor,
      'data-city-label': i,
    });
    lbl.textContent = cityName(i);
    citiesLayer.appendChild(lbl);
  }

  mapWrap.appendChild(svg);

  // ── 2b. Overlay Submodals (Phase 0 Init Tickets, Phase 4 Keep Tickets, Phase 3 Payment) ──
  if (canPlay && (phase === 0 || phase === 4)) {
    const me = (st.players || [])[human] || {};
    const offered = Array.isArray(me.offered_tickets) ? me.offered_tickets : [];
    if (offered.length > 0) {
      const key = `${st.ply}_${phase}_${offered.join(',')}`;
      const minKeep = phase === 0 ? 2 : 1;
      if (ticketSelKey !== key) {
        ticketSelKey = key;
        ticketSelMask = (1 << offered.length) - 1; // default select all offered
      }

      const modal = document.createElement('div');
      modal.className = 'ttr-submodal';

      const mTitle = document.createElement('div');
      mTitle.className = 'ttr-submodal-title';
      const titleSpan = document.createElement('span');
      titleSpan.textContent = phase === 0 ? t('ttr.modal_init_title') : t('ttr.modal_keep_title');
      const hintSpan = document.createElement('span');
      hintSpan.className = 'ttr-submodal-hint';
      const updateHint = () => {
        const cnt = countBits(ticketSelMask);
        hintSpan.textContent = phase === 0
          ? t('ttr.modal_init_hint', { n: cnt, total: offered.length })
          : t('ttr.modal_keep_hint', { n: cnt, total: offered.length });
      };
      updateHint();
      mTitle.appendChild(titleSpan);
      mTitle.appendChild(hintSpan);
      modal.appendChild(mTitle);

      const grid = document.createElement('div');
      grid.className = 'ttr-ticket-offer-grid';
      if (offered.length < 3) {
        grid.style.gridTemplateColumns = `repeat(${offered.length}, 1fr)`;
      }

      const confirmBtn = document.createElement('button');
      confirmBtn.type = 'button';
      confirmBtn.className = 'ttr-confirm-btn';

      const syncConfirm = () => {
        const cnt = countBits(ticketSelMask);
        const aid = 150 + ticketSelMask - 1;
        const ok = cnt >= minKeep && legal.has(aid);
        confirmBtn.disabled = !ok;
        confirmBtn.textContent = t('ttr.confirm', { n: cnt });
        updateHint();
      };

      offered.forEach((tid, idx) => {
        const [tu, tv, pts] = TICKETS[tid] || [0, 0, 0];
        const done = isTicketCompleted(routeOwner, human, tu, tv);
        const card = document.createElement('div');
        card.className = 'ttr-offer-card' + ((ticketSelMask & (1 << idx)) ? ' selected' : '');

        const top = document.createElement('div');
        top.className = 'ttr-offer-top';
        const chk = document.createElement('span');
        chk.textContent = (ticketSelMask & (1 << idx)) ? '☑' : '☐';
        const ptsEl = document.createElement('span');
        ptsEl.className = 'ttr-offer-pts';
        ptsEl.textContent = t('ttr.pts', { n: pts });
        top.appendChild(chk);
        top.appendChild(ptsEl);
        card.appendChild(top);

        const citiesEl = document.createElement('div');
        citiesEl.className = 'ttr-offer-cities';
        citiesEl.textContent = `${cityName(tu)} ↔ ${cityName(tv)}`;
        card.appendChild(citiesEl);

        const stEl = document.createElement('div');
        stEl.className = 'ttr-offer-status' + (done ? ' done' : '');
        const needTr = done ? 0 : shortestRemainingTrains(routeOwner, human, tu, tv);
        stEl.textContent = done
          ? t('ttr.done')
          : (needTr > 0
            ? (getLang() === 'zh' ? `未连通 · 最短约 ${needTr} 车厢` : `Open · min ${needTr} trains`)
            : (getLang() === 'zh' ? '已被封锁' : 'Blocked'));
        card.appendChild(stEl);

        card.addEventListener('mouseenter', () => setHoverTicket(root, tu, tv, true));
        card.addEventListener('mouseleave', () => setHoverTicket(root, -1, -1, true));
        card.addEventListener('click', () => {
          ticketSelMask ^= (1 << idx);
          const sel = !!(ticketSelMask & (1 << idx));
          card.classList.toggle('selected', sel);
          chk.textContent = sel ? '☑' : '☐';
          syncConfirm();
        });
        grid.appendChild(card);
      });
      modal.appendChild(grid);

      const actRow = document.createElement('div');
      actRow.className = 'ttr-submodal-actions';
      confirmBtn.addEventListener('click', () => {
        const aid = 150 + ticketSelMask - 1;
        if (legal.has(aid)) ctx.submitAction(aid);
      });
      syncConfirm();
      actRow.appendChild(confirmBtn);
      modal.appendChild(actRow);
      subDrawerSlot.appendChild(modal);
    }
  } else if (canPlay && phase === 3 && pendingRoute >= 0) {
    const [ua, ub, rlen] = ROUTES[pendingRoute];
    const modal = document.createElement('div');
    modal.className = 'ttr-submodal';

    const mTitle = document.createElement('div');
    mTitle.className = 'ttr-submodal-title';
    const titleSpan = document.createElement('span');
    titleSpan.textContent = t('ttr.modal_pay_title', { a: cityName(ua), b: cityName(ub) });
    const hintSpan = document.createElement('span');
    hintSpan.className = 'ttr-submodal-hint';
    hintSpan.textContent = t('ttr.modal_pay_hint', { len: rlen, vp: ROUTE_VP[rlen] });
    mTitle.appendChild(titleSpan);
    mTitle.appendChild(hintSpan);
    modal.appendChild(mTitle);

    const pGrid = document.createElement('div');
    pGrid.className = 'ttr-pay-grid';

    for (let aid = 101; aid <= 149; aid++) {
      if (!legal.has(aid)) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'ttr-pay-btn';

      if (aid === 149) {
        const sw = document.createElement('span');
        sw.className = 'ttr-card-swatch ttr-col-8';
        sw.textContent = '★';
        btn.appendChild(sw);
        const lbl = document.createElement('span');
        lbl.textContent = t('ttr.all_wild', { w: rlen });
        btn.appendChild(lbl);
      } else {
        const off = aid - 101;
        const c = Math.floor(off / 6);
        const w = off % 6;
        const nCol = rlen - w;
        const sw = document.createElement('span');
        sw.className = `ttr-card-swatch ttr-col-${c}`;
        btn.appendChild(sw);
        const lbl = document.createElement('span');
        lbl.textContent = w > 0
          ? t('ttr.pay_combo_w', { c: colorName(c), n: nCol, w })
          : t('ttr.pay_combo', { c: colorName(c), n: nCol });
        btn.appendChild(lbl);
      }
      btn.addEventListener('click', () => ctx.submitAction(aid));
      pGrid.appendChild(btn);
    }

    modal.appendChild(pGrid);
    subDrawerSlot.appendChild(modal);
  }

  // ── 2c. Right Supply Column (Train Deck + Ticket Deck + 5 Face-Up Cards) ─
  const supply = document.createElement('div');
  supply.className = 'ttr-supply-col';
  mainRow.appendChild(supply);

  const deckRow = document.createElement('div');
  deckRow.className = 'ttr-deck-row';

  // Train blind deck (action 9)
  const trainDeckLegal = canPlay && legal.has(9);
  const trainDeck = document.createElement('div');
  trainDeck.className = 'ttr-deck-card' + (trainDeckLegal ? ' is-legal' : ' is-disabled');
  trainDeck.dataset.trainDeck = '1';
  trainDeck.innerHTML =
    `<div class="ttr-deck-title">${t('ttr.train_deck')}</div>` +
    `<div class="ttr-deck-count">${st.train_deck_size ?? 0}</div>` +
    `<div class="ttr-deck-sub">${t('ttr.blind_sub')}</div>`;
  if (trainDeckLegal) {
    trainDeck.addEventListener('click', () => ctx.submitAction(9));
  }
  deckRow.appendChild(trainDeck);

  // Ticket deck (action 10)
  const ticketDeckLegal = canPlay && legal.has(10);
  const ticketDeck = document.createElement('div');
  ticketDeck.className = 'ttr-deck-card ttr-ticket-deck' + (ticketDeckLegal ? ' is-legal' : ' is-disabled');
  ticketDeck.dataset.ticketDeck = '1';
  ticketDeck.innerHTML =
    `<div class="ttr-deck-title">${t('ttr.ticket_deck')}</div>` +
    `<div class="ttr-deck-count">${st.ticket_deck_size ?? 0}</div>` +
    `<div class="ttr-deck-sub">${t('ttr.ticket_sub')}</div>`;
  if (ticketDeckLegal) {
    ticketDeck.addEventListener('click', () => ctx.submitAction(10));
  }
  deckRow.appendChild(ticketDeck);
  supply.appendChild(deckRow);

  const dCounts = st.discard_counts || [];
  const discSum = dCounts.reduce((a, b) => a + b, 0);
  const supLabel = document.createElement('div');
  supLabel.className = 'ttr-supply-label';
  const discPill = document.createElement('span');
  discPill.className = 'ttr-discard-pill';
  discPill.textContent = t('ttr.discard_cnt', { n: discSum });
  if (discSum > 0) {
    const parts = [];
    for (let c = 0; c < 9; c++) {
      if ((dCounts[c] || 0) > 0) parts.push(`${colorName(c)}×${dCounts[c]}`);
    }
    discPill.title = (getLang() === 'zh' ? '公开弃牌堆：' : 'Public discard: ') + parts.join(' · ');
    discPill.addEventListener('mouseenter', () => showTip((getLang() === 'zh' ? '公开弃牌堆：' : 'Public discard: ') + parts.join(' · ')));
    discPill.addEventListener('mouseleave', () => showTip(''));
  }
  const fTitle = document.createElement('span');
  fTitle.textContent = t('ttr.faceup_title');
  supLabel.appendChild(fTitle);
  supLabel.appendChild(discPill);
  supply.appendChild(supLabel);

  // Expand face_up_counts into 5 ordered slots
  const faceupCards = [];
  const fCounts = st.face_up_counts || [];
  for (let c = 0; c < 9; c++) {
    const cnt = fCounts[c] || 0;
    for (let k = 0; k < cnt; k++) faceupCards.push(c);
  }

  const faceupList = document.createElement('div');
  faceupList.className = 'ttr-faceup-list';
  for (let slot = 0; slot < 5; slot++) {
    const slotEl = document.createElement('div');
    slotEl.className = 'ttr-faceup-slot';
    if (slot < faceupCards.length) {
      const c = faceupCards[slot];
      const isLeg = canPlay && legal.has(c);
      const card = document.createElement('div');
      card.className = `ttr-train-card ttr-col-${c}` + (isLeg ? ' is-legal' : ' is-disabled');
      card.dataset.faceupColor = String(c);

      const left = document.createElement('div');
      left.className = 'ttr-card-left';
      const sw = document.createElement('span');
      sw.className = `ttr-card-swatch ttr-col-${c}`;
      sw.textContent = c === 8 ? '★' : '';
      const nm = document.createElement('span');
      nm.className = 'ttr-card-name';
      nm.textContent = colorName(c);
      left.appendChild(sw);
      left.appendChild(nm);
      card.appendChild(left);

      const tag = document.createElement('span');
      tag.className = 'ttr-card-tag';
      tag.textContent = c === 8 ? t('ttr.wild_tag') : (isLeg ? t('ttr.draw_tag') : '');
      if (tag.textContent) card.appendChild(tag);

      if (isLeg) {
        card.addEventListener('click', () => ctx.submitAction(c));
      }
      slotEl.appendChild(card);
    }
    faceupList.appendChild(slotEl);
  }
  supply.appendChild(faceupList);
  updateCityHighlights(root);
}

// ── Player Area Rendering ─────────────────────────────────────────────────
function renderPlayerArea(container, gs, ctx) {
  container.innerHTML = '';
  if (!gs) return;
  const st = gs.state || gs;
  if (!Array.isArray(st.players)) return;

  const human = ctx.state.humanPlayer;
  const opp = 1 - human;
  const routeOwner = st.route_owner || [];
  const isTerm = !!(gs.is_terminal || st.is_terminal);
  const revealOpp = isTerm || ctx.revealHidden;
  const boardRoot = document.querySelector('.ttr-board-root');

  const root = document.createElement('div');
  root.className = 'ttr-player-root';
  container.appendChild(root);

  // ── 1. Two Seat Summary Cards ───────────────────────────────────────────
  const seatsRow = document.createElement('div');
  seatsRow.className = 'ttr-seats-row';
  root.appendChild(seatsRow);

  for (const p of [human, opp]) {
    const pd = st.players[p] || {};
    const card = document.createElement('div');
    card.className = `ttr-seat-card is-p${p}` + (!isTerm && gs.current_player === p ? ' is-active' : '');
    card.dataset.playerSeat = String(p);

    const head = document.createElement('div');
    head.className = 'ttr-seat-head';
    const nameEl = document.createElement('div');
    nameEl.className = 'ttr-seat-name';
    nameEl.textContent = seatLabel(p, human);
    head.appendChild(nameEl);

    const vpPill = document.createElement('span');
    vpPill.className = 'ttr-stat-pill';
    vpPill.dataset.vp = String(p);
    if (isTerm) {
      vpPill.textContent = `${t('ttr.final_vp')}: ${pd.final_vp ?? 0}`;
    } else if (p === human && Array.isArray(pd.tickets) && pd.tickets.length > 0) {
      let doneCnt = 0, donePts = 0, openPts = 0;
      for (const tid of pd.tickets) {
        const [tu, tv, pts] = TICKETS[tid] || [0, 0, 0];
        if (isTicketCompleted(routeOwner, human, tu, tv)) { doneCnt++; donePts += pts; }
        else { openPts += pts; }
      }
      vpPill.textContent = getLang() === 'zh'
        ? `线路 ${pd.route_vp ?? 0} · 目标 ${doneCnt}/${pd.tickets.length} (+${donePts}/-${openPts})`
        : `Routes ${pd.route_vp ?? 0} · Tickets ${doneCnt}/${pd.tickets.length} (+${donePts}/-${openPts})`;
    } else {
      vpPill.textContent = `${t('ttr.route_vp')}: ${pd.route_vp ?? 0}`;
    }
    head.appendChild(vpPill);
    card.appendChild(head);

    const stats = document.createElement('div');
    stats.className = 'ttr-seat-stats';

    const trPill = document.createElement('span');
    trPill.className = 'ttr-stat-pill' + ((pd.trains_left ?? 45) <= 2 ? ' warn' : '');
    trPill.textContent = `🚂 ${t('ttr.trains')}: ${pd.trains_left ?? 0}`;
    stats.appendChild(trPill);

    const hPill = document.createElement('span');
    hPill.className = 'ttr-stat-pill';
    hPill.textContent = `🃏 ${t('ttr.hand')}: ${pd.hand_count ?? 0}`;
    stats.appendChild(hPill);

    const tPill = document.createElement('span');
    tPill.className = 'ttr-stat-pill';
    tPill.textContent = `🎫 ${t('ttr.tickets')}: ${pd.ticket_count ?? 0}`;
    stats.appendChild(tPill);

    const lPill = document.createElement('span');
    lPill.className = 'ttr-stat-pill';
    lPill.textContent = `📏 ${t('ttr.longest')}: ${pd.longest_path ?? 0}`;
    stats.appendChild(lPill);

    card.appendChild(stats);

    if (isTerm) {
      const bd = document.createElement('div');
      bd.className = 'ttr-seat-breakdown';
      bd.textContent = t('ttr.bd_line', {
        r: pd.route_vp ?? 0,
        tk: (pd.ticket_vp >= 0 ? `+${pd.ticket_vp}` : `${pd.ticket_vp}`),
        lg: `+${pd.longest_bonus_vp ?? 0}`,
        tot: pd.final_vp ?? 0,
      });
      card.appendChild(bd);
    }
    seatsRow.appendChild(card);
  }

  // ── 2. My Hand + Destination Tickets ────────────────────────────────────
  const htRow = document.createElement('div');
  htRow.className = 'ttr-hand-tickets-row';
  root.appendChild(htRow);

  const me = st.players[human] || {};
  const myHandBox = document.createElement('div');
  myHandBox.className = 'ttr-panel-box';
  myHandBox.dataset.myHand = '1';

  const handTitle = document.createElement('div');
  handTitle.className = 'ttr-panel-title';
  handTitle.innerHTML = `<span>${t('ttr.my_hand')}</span><span>${me.hand_count ?? 0}</span>`;
  myHandBox.appendChild(handTitle);

  const handGrid = document.createElement('div');
  handGrid.className = 'ttr-hand-grid';
  const hc = me.hand_counts || [];
  for (let c = 0; c < 9; c++) {
    const cnt = hc[c] || 0;
    const slot = document.createElement('div');
    slot.className = `ttr-hand-slot ttr-col-${c}` + (cnt === 0 ? ' is-zero' : '');
    slot.innerHTML = `<div class="ttr-hand-slot-cnt">${cnt}</div><div class="ttr-hand-slot-lbl">${colorName(c)}</div>`;
    handGrid.appendChild(slot);
  }
  myHandBox.appendChild(handGrid);
  htRow.appendChild(myHandBox);

  // My Tickets (+ revealed Opponent Tickets if terminal or replay revealHidden)
  const tkBox = document.createElement('div');
  tkBox.className = 'ttr-panel-box';
  tkBox.dataset.myTickets = '1';

  const tkTitle = document.createElement('div');
  tkTitle.className = 'ttr-panel-title';
  tkTitle.innerHTML = `<span>${getLang() === 'zh' ? '我的目标卡（悬停预览 · 点击固定）' : 'Your Tickets (hover preview · click to pin)'}</span><span>${(me.tickets || []).length}</span>`;
  tkBox.appendChild(tkTitle);

  const tkList = document.createElement('div');
  tkList.className = 'ttr-tickets-list';
  for (const tid of (me.tickets || [])) {
    const [tu, tv, pts] = TICKETS[tid] || [0, 0, 0];
    const done = isTicketCompleted(routeOwner, human, tu, tv);
    const needTr = done ? 0 : shortestRemainingTrains(routeOwner, human, tu, tv);
    const isPinned = pinnedTicket && pinnedTicket.tid === tid;
    const chip = document.createElement('div');
    chip.className = 'ttr-ticket-chip' + (done ? ' is-done' : '') + (isPinned ? ' is-pinned' : '');
    const distTag = done
      ? ''
      : (needTr > 0
        ? `<span class="ttr-ticket-dist">${needTr}🚂</span>`
        : `<span class="ttr-ticket-dist blocked">✕</span>`);
    chip.innerHTML =
      `<span>${done ? '✓' : (isPinned ? '📌' : '○')} ${cityName(tu)} ↔ ${cityName(tv)}</span>` +
      `<span class="ttr-ticket-right">${distTag}<span class="ttr-ticket-pts-mini">${pts}</span></span>`;
    chip.addEventListener('mouseenter', () => setHoverTicket(boardRoot, tu, tv, true));
    chip.addEventListener('mouseleave', () => setHoverTicket(boardRoot, -1, -1, true));
    chip.addEventListener('click', () => {
      if (pinnedTicket && pinnedTicket.tid === tid) {
        pinnedTicket = null;
      } else {
        pinnedTicket = { tid, u: tu, v: tv };
      }
      tkList.querySelectorAll('.ttr-ticket-chip').forEach((el) => el.classList.remove('is-pinned'));
      if (pinnedTicket) chip.classList.add('is-pinned');
      updateCityHighlights(boardRoot);
    });
    tkList.appendChild(chip);
  }
  tkBox.appendChild(tkList);

  const oppData = st.players[opp] || {};
  if (revealOpp) {
    const oppTitle = document.createElement('div');
    oppTitle.className = 'ttr-panel-title';
    oppTitle.style.marginTop = '4px';
    const oppHandSummary = (oppData.hand_counts || [])
      .map((n, c) => (n > 0 ? `${colorName(c)}×${n}` : ''))
      .filter(Boolean)
      .join(' ');
    oppTitle.innerHTML = `<span>${t('ttr.opp_reveal')}</span><span>${oppHandSummary || '0'}</span>`;
    tkBox.appendChild(oppTitle);

    const oppTkList = document.createElement('div');
    oppTkList.className = 'ttr-tickets-list';
    for (const tid of (oppData.tickets || [])) {
      const [tu, tv, pts] = TICKETS[tid] || [0, 0, 0];
      const done = isTicketCompleted(routeOwner, opp, tu, tv);
      const chip = document.createElement('div');
      chip.className = 'ttr-ticket-chip is-opp' + (done ? ' is-done' : '');
      chip.innerHTML =
        `<span>${done ? '✓' : '✗'} ${cityName(tu)} ↔ ${cityName(tv)}</span>` +
        `<span class="ttr-ticket-pts-mini">${pts}</span>`;
      chip.addEventListener('mouseenter', () => setHoverTicket(boardRoot, tu, tv));
      chip.addEventListener('mouseleave', () => setHoverTicket(boardRoot, -1, -1));
      oppTkList.appendChild(chip);
    }
    tkBox.appendChild(oppTkList);
  } else {
    const note = document.createElement('div');
    note.className = 'ttr-opp-hidden-note';
    note.textContent = t('ttr.opp_hidden', {
      cards: oppData.hand_count ?? 0,
      tickets: oppData.ticket_count ?? 0,
    });
    tkBox.appendChild(note);
  }

  htRow.appendChild(tkBox);
}

// ── Animations ────────────────────────────────────────────────────────────
function describeTransition(prev, next, actionInfo) {
  if (!prev || !next || !actionInfo) return null;
  const actor = prev.current_player;
  const tp = actionInfo.type || '';
  const steps = [];

  if (tp === 'draw_face_up' && typeof actionInfo.color === 'number') {
    const c = actionInfo.color;
    steps.push({
      type: 'fly',
      from: `[data-faceup-color="${c}"]`,
      to: `[data-player-seat="${actor}"]`,
      createElement: () => {
        const el = document.createElement('div');
        el.className = `ttr-fly-sprite ttr-col-${c}`;
        el.textContent = colorName(c);
        return el;
      },
      width: 58,
      height: 30,
      duration: 300,
    });
  } else if (tp === 'draw_blind') {
    steps.push({
      type: 'fly',
      from: '[data-train-deck="1"]',
      to: `[data-player-seat="${actor}"]`,
      createElement: () => {
        const el = document.createElement('div');
        el.className = 'ttr-fly-sprite';
        el.style.background = '#334155';
        el.style.color = '#f8fafc';
        el.textContent = '🃏';
        return el;
      },
      width: 42,
      height: 30,
      duration: 280,
    });
  } else if (tp === 'draw_tickets') {
    steps.push({
      type: 'fly',
      from: '[data-ticket-deck="1"]',
      to: `[data-player-seat="${actor}"]`,
      createElement: () => {
        const el = document.createElement('div');
        el.className = 'ttr-fly-sprite';
        el.style.background = '#78350f';
        el.style.color = '#fde68a';
        el.textContent = '🎫';
        return el;
      },
      width: 42,
      height: 30,
      duration: 280,
    });
  }

  const pSt = prev.state || prev;
  const nSt = next.state || next;
  const prevVp = pSt.players?.[actor]?.route_vp ?? 0;
  const nextVp = nSt.players?.[actor]?.route_vp ?? prevVp;
  if (nextVp > prevVp) {
    steps.push({
      type: 'popup',
      target: `[data-vp="${actor}"]`,
      content: `+${nextVp - prevVp} VP`,
      className: 'popup-bonus',
      duration: 850,
    });
  }

  return steps.length ? steps : null;
}

// ── Move Formatting (Opponent Last Move / Hint / Replay) ──────────────────
function formatMove(info, aid) {
  if (!info) return t('replay.action_unknown', { id: aid });
  const tp = info.type || '';
  switch (tp) {
    case 'draw_face_up':
      return t('ttr.move_faceup', { color: colorName(info.color ?? 0) });
    case 'draw_blind':
      return t('ttr.move_blind');
    case 'draw_tickets':
      return t('ttr.move_tickets');
    case 'claim_route': {
      const r = ROUTES[info.route];
      const a = r ? cityName(r[0]) : (info.city_a || '?');
      const b = r ? cityName(r[1]) : (info.city_b || '?');
      return t('ttr.move_claim', { a, b, len: info.length ?? (r ? r[2] : '?') });
    }
    case 'pay_color_wild': {
      const w = info.wilds ?? 0;
      const c = colorName(info.color ?? 0);
      return w > 0
        ? (getLang() === 'zh' ? `支付 ${c} + ${w}×万能` : `Pay ${c} + ${w}×Wild`)
        : t('ttr.move_pay_c', { color: c });
    }
    case 'pay_all_wild':
      return t('ttr.move_pay_w');
    case 'keep_tickets':
      return t('ttr.move_keep', { n: countBits(info.mask ?? 0) });
    case 'pass':
      return t('ttr.move_pass');
    default:
      if (aid === 158) return getLang() === 'zh' ? '秘密保留车票' : 'Kept secret tickets';
      return t('replay.action_unknown', { id: aid });
  }
}

createApp({
  gameId: 'tickettoride',
  gameTitle: t('ttr.title'),
  gameIntro: t('ttr.intro'),
  players: { min: 2, max: 2 },
  renderBoard,
  renderPlayerArea,
  describeTransition,
  formatOpponentMove: formatMove,
  formatSuggestedMove: formatMove,
  getPlayerSymbol: (idx) => t('ttr.p' + idx),
  defaultSeat: '0',
  showWinrateDefault: true,
  onGameStart: resetUi,
  onUndo: resetUi,
});
