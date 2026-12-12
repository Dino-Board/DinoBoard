import { createApp } from '/static/general/app.js';
import { register, t } from '/static/general/i18n.js';

// ── i18n strings ──────────────────────────────────────────────────────────
register({
  zh: {
    'bg.title': '勃艮第城堡',
    'bg.intro': '点选骰子后，直接点击数字仓库拿板块、点击储藏槽放板块（再点庄园高亮格）、点击货物出售，或用2银币买黑市。悬停任意板块/知识可看效果。',
    'bg.player_0': '蓝方(P0)',
    'bg.player_1': '红方(P1)',
    'bg.you': '你',
    'bg.phase_round': '阶段 {phase} · 第 {round}/5 轮',
    'bg.phase_bonus': '阶段完成奖励 +{vp}分',
    'bg.white_die': '白骰 {d}',
    'bg.order': '顺位',
    'bg.upcoming': '本阶段待上货',
    'bg.black_market': '黑市 (2🪙)',
    'bg.bought_done': '本回合已买',
    'bg.board_n': '庄园 #{n}',
    'bg.storage': '储藏区 (上限3)',
    'bg.goods': '待售货物',
    'bg.sold': '已售',
    'bg.knowledge': '已激活知识',
    'bg.no_goods': '无',
    'bg.die_n': '骰子{n}: {v}',
    'bg.free_act': '城堡自由行动 ×{n}',
    'bg.take_workers': '换工人 (+{w}👷{s})',
    'bg.skip_end': '跳过 / 结束回合',
    'bg.buy_mode_normal': '正常(骰子)',
    'bg.buy_mode_silver': '银币买(2🪙)',
    'bg.buy_mode_workers': '工人买(2👷)',
    'bg.prompt_choose_castle': '开局选址：请点击庄园中亮起的深绿城堡格放置起始城堡',
    'bg.prompt_place_hex': '放置板块 [{tile}]：请点击庄园中亮起的六边形格',
    'bg.prompt_discard': '储藏区已满：请点击 1 个现有储藏槽将其丢弃，以容纳 [{tile}]',
    'bg.prompt_townhall': '市政厅免费放置：点击储藏区板块放置到庄园，或点跳过',
    'bg.prompt_warehouse': '仓库免费出售：点击待售货物出售，或点跳过',
    'bg.prompt_bld_take': '建筑效果：从上方数字仓库免费拿取 1 个亮起板块，或点跳过',
    'bg.prompt_ship_depot': '船只效果：点击上方 1 个亮起数字仓库拿走全部货物',
    'bg.prompt_ship_pair': '或选相邻双仓(#5)：',
    'bg.prompt_ship_keep': '货物槽不足：请选择要收入的货物颜色',
    'bg.prompt_your_turn': '你的回合：选择骰子，点击仓库拿取 / 储藏槽放置 / 货物出售 / 买黑市',
    'bg.prompt_opp_turn': '等待对手行动...',
    'bg.prompt_terminal': '对局已结束',
    'bg.cat_area': '区域',
    'bg.cat_bonus': '颜色奖',
    'bg.cat_livestock': '牲畜',
    'bg.cat_goods': '卖货',
    'bg.cat_res': '哨塔/余资',
    'bg.cat_know': '知识终局',
    'bg.move_take': '用骰{d}拿取 {dep}号仓 [{slot}]',
    'bg.move_sell': '用骰{d}出售 {c}号货物',
    'bg.move_workers': '用骰{d}换取工人',
    'bg.move_place_slot': '用骰{d}选中储藏槽 #{s}',
    'bg.move_place_hex': '放置到庄园格 #{h} (点数{die})',
    'bg.move_buy_black': '花2银币买黑市 [{s}]',
    'bg.move_buy_depot': '花2银币买 {dep}号仓',
    'bg.move_buy_workers': '花2工人买板块 [{s}]',
    'bg.move_discard': '丢弃储藏槽 #{s}',
    'bg.move_ship': '船只拿取 {dep}号仓货物',
    'bg.move_ship_pair': '船只拿取 {d1}+{d2}号仓货物',
    'bg.move_ship_keep': '保留 {c}号货物',
    'bg.move_skip': '跳过 / 结束回合',
  },
  en: {
    'bg.title': 'The Castles of Burgundy',
    'bg.intro': 'Pick a die, then click a depot tile to take, a storage slot to place (then a lit duchy hex), goods to sell, or the Black Market to buy for 2 silver. Hover any tile/knowledge for details.',
    'bg.player_0': 'Blue (P0)',
    'bg.player_1': 'Red (P1)',
    'bg.you': 'You',
    'bg.phase_round': 'Phase {phase} · Round {round}/5',
    'bg.phase_bonus': 'Area bonus +{vp} VP',
    'bg.white_die': 'White {d}',
    'bg.order': 'Order',
    'bg.upcoming': 'Upcoming goods',
    'bg.black_market': 'Black Market (2🪙)',
    'bg.bought_done': 'Bought',
    'bg.board_n': 'Board #{n}',
    'bg.storage': 'Storage (max 3)',
    'bg.goods': 'Goods',
    'bg.sold': 'Sold',
    'bg.knowledge': 'Knowledge',
    'bg.no_goods': 'None',
    'bg.die_n': 'Die {n}: {v}',
    'bg.free_act': 'Castle free action ×{n}',
    'bg.take_workers': 'Take Workers (+{w}👷{s})',
    'bg.skip_end': 'Skip / End Turn',
    'bg.buy_mode_normal': 'Normal (Die)',
    'bg.buy_mode_silver': 'Buy (2🪙)',
    'bg.buy_mode_workers': 'Buy (2👷)',
    'bg.prompt_choose_castle': 'Setup: click a highlighted dark-green castle hex on your duchy',
    'bg.prompt_place_hex': 'Place [{tile}]: click a highlighted hex on your duchy',
    'bg.prompt_discard': 'Storage full: click an existing storage slot to discard for [{tile}]',
    'bg.prompt_townhall': 'Town Hall: click a storage tile to place for free, or Skip',
    'bg.prompt_warehouse': 'Warehouse: click a goods stack to sell for free, or Skip',
    'bg.prompt_bld_take': 'Building bonus: click a highlighted depot tile to take for free, or Skip',
    'bg.prompt_ship_depot': 'Ship: click a highlighted numbered depot to take all its goods',
    'bg.prompt_ship_pair': 'Or adjacent pair (#5):',
    'bg.prompt_ship_keep': 'Goods slots full: choose which goods color to keep',
    'bg.prompt_your_turn': 'Your turn: choose a die, then take / place / sell / buy black market',
    'bg.prompt_opp_turn': 'Waiting for opponent...',
    'bg.prompt_terminal': 'Game Over',
    'bg.cat_area': 'Areas',
    'bg.cat_bonus': 'Bonus',
    'bg.cat_livestock': 'Animals',
    'bg.cat_goods': 'Goods',
    'bg.cat_res': 'Tower/Res',
    'bg.cat_know': 'Know',
    'bg.move_take': 'Take D{dep}[{slot}] (die {d})',
    'bg.move_sell': 'Sell goods #{c} (die {d})',
    'bg.move_workers': 'Take workers (die {d})',
    'bg.move_place_slot': 'Select storage #{s} (die {d})',
    'bg.move_place_hex': 'Place at hex #{h} (die {die})',
    'bg.move_buy_black': 'Buy Black [{s}] (2 silver)',
    'bg.move_buy_depot': 'Buy Depot #{dep} (2 silver)',
    'bg.move_buy_workers': 'Buy slot [{s}] (2 workers)',
    'bg.move_discard': 'Discard storage #{s}',
    'bg.move_ship': 'Ship take goods D{dep}',
    'bg.move_ship_pair': 'Ship take D{d1}+D{d2}',
    'bg.move_ship_keep': 'Keep goods #{c}',
    'bg.move_skip': 'Skip / End turn',
  },
});

// ── Constants matching games/burgundy/burgundy_data.h ────────────────────
const ACT_TAKE_D0 = 0;       // 0..11
const ACT_TAKE_D1 = 12;      // 12..23
const ACT_SELL_D0 = 24;      // 24..29
const ACT_SELL_D1 = 30;      // 30..35
const ACT_WORKERS_D0 = 36;
const ACT_WORKERS_D1 = 37;
const ACT_PLACE_D0 = 38;     // 38..40
const ACT_PLACE_D1 = 41;     // 41..43
const ACT_PLACE_HEX = 44;    // 44..80
const ACT_BUY_BLACK = 81;    // 81..84
const ACT_BUY_DEPOT = 85;    // 85..96
const ACT_BUY_WORKERS = 97;  // 97..112 (0..11 depot, 12..15 black)
const ACT_DISCARD = 113;     // 113..115
const ACT_SHIP_DEPOT = 116;  // 116..121
const ACT_SHIP_PAIR = 122;   // 122..127
const ACT_SHIP_KEEP = 128;   // 128..133
const ACT_SKIP = 134;

const PHASE_NAMES = ['A', 'B', 'C', 'D', 'E'];
const PHASE_BONUS = [10, 8, 6, 4, 2];

const HEX_Q = [
   0,  1,  2,  3,
  -1,  0,  1,  2,  3,
  -2, -1,  0,  1,  2,  3,
  -3, -2, -1,  0,  1,  2,  3,
  -3, -2, -1,  0,  1,  2,
  -3, -2, -1,  0,  1,
  -3, -2, -1,  0,
];
const HEX_R = [
  -3, -3, -3, -3,
  -2, -2, -2, -2, -2,
  -1, -1, -1, -1, -1, -1,
   0,  0,  0,  0,  0,  0,  0,
   1,  1,  1,  1,  1,  1,
   2,  2,  2,  2,  2,
   3,  3,  3,  3,
];
const HEX_DIE = [
  6, 5, 4, 3,
  2, 1, 6, 5, 4,
  5, 4, 3, 1, 2, 3,
  6, 1, 2, 6, 5, 4, 1,
  2, 5, 4, 3, 1, 2,
  6, 1, 2, 5, 6,
  3, 4, 1, 3,
];

const BOARD_COLORS = [
  [1, 3, 3, 2, 1, 1, 3, 2, 0, 1, 1, 0, 2, 0, 0, 5, 5, 5, 3, 5, 5, 5, 0, 0, 4, 0, 0, 1, 0, 4, 2, 0, 0, 4, 2, 2, 0], // #1
  [2, 2, 2, 3, 0, 0, 5, 1, 4, 4, 0, 0, 5, 1, 5, 3, 0, 5, 3, 2, 0, 5, 2, 5, 0, 1, 2, 0, 0, 0, 1, 0, 4, 1, 1, 0, 3], // #2
  [1, 1, 1, 1, 5, 5, 3, 5, 5, 0, 4, 2, 2, 5, 0, 0, 0, 2, 3, 2, 0, 0, 0, 0, 2, 2, 0, 0, 3, 1, 4, 4, 3, 0, 1, 5, 0], // #3
  [3, 1, 0, 5, 1, 1, 0, 5, 5, 0, 0, 0, 5, 3, 4, 1, 1, 1, 2, 2, 4, 5, 0, 3, 2, 0, 0, 0, 0, 4, 0, 2, 2, 5, 0, 2, 3], // #4
  [1, 0, 0, 5, 1, 1, 0, 4, 4, 0, 3, 2, 5, 5, 5, 0, 0, 1, 2, 3, 0, 0, 2, 3, 1, 2, 5, 0, 0, 1, 0, 3, 5, 2, 2, 0, 4], // #5
  [2, 2, 3, 5, 2, 0, 0, 5, 0, 1, 1, 4, 5, 0, 0, 2, 0, 0, 3, 5, 0, 0, 2, 0, 0, 4, 5, 0, 2, 4, 1, 1, 5, 3, 1, 1, 3], // #6
  [2, 3, 3, 5, 2, 1, 1, 1, 5, 5, 4, 0, 0, 4, 1, 5, 2, 0, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 5, 4, 2, 0, 5, 3, 3, 2], // #7
  [0, 0, 5, 0, 5, 3, 2, 3, 0, 0, 2, 4, 2, 2, 5, 0, 1, 2, 4, 1, 2, 0, 5, 1, 1, 1, 4, 0, 0, 3, 1, 3, 5, 0, 5, 0, 0], // #8
  [0, 0, 3, 2, 0, 0, 1, 1, 5, 0, 0, 1, 1, 5, 5, 3, 2, 2, 4, 5, 3, 2, 5, 5, 2, 4, 0, 1, 2, 0, 0, 0, 1, 4, 3, 0, 0], // #9
  [5, 0, 1, 3, 1, 5, 0, 1, 0, 1, 1, 1, 0, 2, 0, 0, 0, 0, 0, 0, 2, 3, 2, 2, 4, 2, 4, 5, 0, 0, 4, 2, 5, 3, 5, 5, 3], // #10
];

const COL_BG_LIGHT = ['#f3e3c3', '#c8f0a8', '#fef08a', '#68b484', '#cbd5e1', '#93c5fd'];
const COL_BG_FILL  = ['#dfb978', '#86d658', '#facc15', '#236b40', '#94a3b8', '#3b82f6'];
const COL_NAME_ZH  = ['建筑', '牲畜', '知识', '城堡', '矿井', '船只'];
const COL_NAME_EN  = ['Building', 'Livestock', 'Knowledge', 'Castle', 'Mine', 'Ship'];

const BLD_INFO = [
  { icon: '🏪', zh: '市场', en: 'Market', descZh: '从数字仓库免费拿取1个船只或牲畜', descEn: 'Take 1 Ship or Livestock from any numbered depot' },
  { icon: '🪚', zh: '木匠', en: 'Carpenter', descZh: '从数字仓库免费拿取1个建筑', descEn: 'Take 1 Building from any numbered depot' },
  { icon: '⛪', zh: '教堂', en: 'Church', descZh: '从数字仓库免费拿取1个矿井/知识/城堡', descEn: 'Take 1 Mine, Knowledge, or Castle from any depot' },
  { icon: '📦', zh: '仓库', en: 'Warehouse', descZh: '免费出售1种货物（无需骰子）', descEn: 'Sell 1 goods type without a die' },
  { icon: '🏠', zh: '旅社', en: 'Boarding', descZh: '立即获得 +4 工人', descEn: 'Gain +4 workers immediately' },
  { icon: '🏦', zh: '银行', en: 'Bank', descZh: '立即获得 +2 银币', descEn: 'Gain +2 silverlings immediately' },
  { icon: '🏛️', zh: '市政', en: 'Town Hall', descZh: '立即免费从储藏区再放1个板块', descEn: 'Place a 2nd tile from storage for free' },
  { icon: '🗼', zh: '哨塔', en: 'Watchtower', descZh: '立即获得 +4 分', descEn: 'Gain +4 VP immediately' },
];

const ANIMAL_INFO = [
  { icon: '🐑', zh: '羊', en: 'Sheep' },
  { icon: '🐄', zh: '牛', en: 'Cattle' },
  { icon: '🐖', zh: '猪', en: 'Pig' },
  { icon: '🐓', zh: '鸡', en: 'Chicken' },
];

const KNOWLEDGE_DESC_ZH = {
  1: '同一城镇可放重复建筑',
  2: '阶段末每个矿井额外 +1 工人',
  3: '每次卖货获得 2 银币（原1）',
  4: '每次卖货额外 +1 工人',
  5: '放船可拿相邻2个仓库的货物',
  6: '可用2银币买任意仓库，或用2工人买任意板块',
  7: '每次放牲畜每块同类牌额外 +1 分',
  8: '每个工人可调整骰子 ±2（原±1）',
  9: '放建筑时骰子免费 ±1',
  10: '放牲畜/船时骰子免费 ±1',
  11: '放城堡/矿井/知识时骰子免费 ±1',
  12: '从数字仓库拿板块时骰子免费 ±1',
  13: '换工人动作额外 +1 银币',
  14: '换工人动作获得 4 工人（原2）',
  15: '终局：每种已售出货物 +2 分',
  16: '终局：每个仓库建筑 +4 分',
  17: '终局：每个哨塔建筑 +4 分',
  18: '终局：每个木匠建筑 +4 分',
  19: '终局：每个教堂建筑 +4 分',
  20: '终局：每个市场建筑 +4 分',
  21: '终局：每个旅社建筑 +4 分',
  22: '终局：每个银行建筑 +4 分',
  23: '终局：每个市政厅建筑 +4 分',
  24: '终局：每种庄园牲畜 +4 分',
  25: '终局：每个已售货物块 +1 分',
  26: '终局：每个颜色奖励牌 +3 分',
};

const KNOWLEDGE_DESC_EN = {
  1: 'Duplicate buildings allowed in same town',
  2: 'Each mine also gives +1 worker at phase end',
  3: 'Gain 2 silverlings when selling goods',
  4: 'Gain +1 worker when selling goods',
  5: 'Ship may take goods from 2 adjacent depots',
  6: 'May buy from any depot (2 silver) or any tile (2 workers)',
  7: '+1 VP per scoring livestock tile when placing animals',
  8: 'Each worker adjusts die by ±2',
  9: 'Free ±1 die when placing Buildings',
  10: 'Free ±1 die when placing Livestock/Ships',
  11: 'Free ±1 die when placing Castles/Mines/Knowledge',
  12: 'Free ±1 die when taking tiles from depots',
  13: '+1 silverling when taking workers',
  14: 'Take 4 workers instead of 2',
  15: 'Endgame: +2 VP per distinct sold goods color',
  16: 'Endgame: +4 VP per Warehouse',
  17: 'Endgame: +4 VP per Watchtower',
  18: 'Endgame: +4 VP per Carpenter',
  19: 'Endgame: +4 VP per Church',
  20: 'Endgame: +4 VP per Market',
  21: 'Endgame: +4 VP per Boarding House',
  22: 'Endgame: +4 VP per Bank',
  23: 'Endgame: +4 VP per Town Hall',
  24: 'Endgame: +4 VP per distinct animal type',
  25: 'Endgame: +1 VP per sold goods tile',
  26: 'Endgame: +3 VP per bonus tile',
};

const KNOWLEDGE_SHORT_ZH = {
  1: '重建筑', 2: '矿+工', 3: '卖+2银', 4: '卖+1工',
  5: '船双仓', 6: '银工买', 7: '畜+1/块', 8: '工±2',
  9: '建±1', 10: '畜船±1', 11: '堡矿知±1', 12: '拿±1',
  13: '换+1银', 14: '换4工', 15: '货种×2', 16: '仓×4',
  17: '哨×4', 18: '木×4', 19: '教×4', 20: '市×4',
  21: '旅×4', 22: '银×4', 23: '政×4', 24: '畜种×4',
  25: '售块×1', 26: '色奖×3',
};

const KNOWLEDGE_SHORT_EN = {
  1: 'DupBld', 2: 'Mine+W', 3: 'Sell2Ag', 4: 'Sell+W',
  5: '2Depots', 6: 'BuyAny', 7: 'Anim+1', 8: 'W±2',
  9: 'Bld±1', 10: 'Ani/Shp', 11: 'Cas/Min', 12: 'Take±1',
  13: 'W+1Ag', 14: '4Work', 15: 'GdTyp×2', 16: 'Whs×4',
  17: 'Twr×4', 18: 'Crp×4', 19: 'Chr×4', 20: 'Mkt×4',
  21: 'Brd×4', 22: 'Bnk×4', 23: 'TH×4', 24: 'AniTp×4',
  25: 'Sld×1', 26: 'Bon×3',
};

const AREA_POINTS = [0, 1, 3, 6, 10, 15, 21, 28, 36];
const COLOR_TOTAL_HEXES = [12, 6, 6, 4, 3, 6];

// Exact 6-neighbor axial adjacency + connected region map (matches burgundy_data.h BoardTopology)
const HEX_INDEX_BY_QR = new Map();
for (let h = 0; h < 37; h++) HEX_INDEX_BY_QR.set(`${HEX_Q[h]},${HEX_R[h]}`, h);
const HEX_ADJ = Array.from({ length: 37 }, (_, h) => {
  const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, -1], [-1, 1]];
  const out = [];
  for (const [dq, dr] of dirs) {
    const nb = HEX_INDEX_BY_QR.get(`${HEX_Q[h] + dq},${HEX_R[h] + dr}`);
    if (nb !== undefined) out.push(nb);
  }
  return out;
});

const BOARD_REGION_CACHE = new Map();
function getBoardRegions(boardId) {
  const bid = Math.max(0, Math.min(9, boardId));
  if (BOARD_REGION_CACHE.has(bid)) return BOARD_REGION_CACHE.get(bid);
  const cols = BOARD_COLORS[bid];
  const hexRegion = new Array(37).fill(-1);
  const regions = [];
  for (let h = 0; h < 37; h++) {
    if (hexRegion[h] >= 0) continue;
    const rid = regions.length;
    const c = cols[h];
    const members = [];
    const q = [h];
    hexRegion[h] = rid;
    while (q.length) {
      const cur = q.shift();
      members.push(cur);
      for (const nb of HEX_ADJ[cur]) {
        if (hexRegion[nb] < 0 && cols[nb] === c) {
          hexRegion[nb] = rid;
          q.push(nb);
        }
      }
    }
    regions.push({ id: rid, color: c, hexes: members });
  }
  const info = { hexRegion, regions };
  BOARD_REGION_CACHE.set(bid, info);
  return info;
}

// ── 0ms Floating Rich Hover Card (BGA-style) ─────────────────────────────
let bgHoverEl = null;
function ensureBgHover() {
  if (!bgHoverEl) {
    bgHoverEl = document.createElement('div');
    bgHoverEl.id = 'bg-hover-card';
    bgHoverEl.className = 'bg-hover-card';
    document.body.appendChild(bgHoverEl);
  }
  return bgHoverEl;
}
function hideBgHover() {
  if (bgHoverEl) bgHoverEl.style.display = 'none';
}
function positionBgHover(e) {
  if (!bgHoverEl || bgHoverEl.style.display === 'none') return;
  const pad = 14;
  const w = bgHoverEl.offsetWidth || 250;
  const h = bgHoverEl.offsetHeight || 90;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  if (x + w > window.innerWidth - 8) x = Math.max(8, e.clientX - w - pad);
  if (y + h > window.innerHeight - 8) y = Math.max(8, e.clientY - h - pad);
  bgHoverEl.style.left = `${x}px`;
  bgHoverEl.style.top = `${y}px`;
}
function attachBgHover(el, htmlFn) {
  if (!el) return;
  el.addEventListener('mouseenter', (e) => {
    const html = htmlFn();
    if (!html) return;
    const card = ensureBgHover();
    card.innerHTML = html;
    card.style.display = 'block';
    positionBgHover(e);
  });
  el.addEventListener('mousemove', positionBgHover);
  el.addEventListener('mouseleave', hideBgHover);
}

function isEn() {
  return (localStorage.getItem('dinoboard.lang') || '').startsWith('en');
}

function tileColor(tid) {
  if (tid < 0) return -1;
  if (tid < 8) return 0;
  if (tid < 20) return 1;
  if (tid < 46) return 2;
  if (tid === 46) return 3;
  if (tid === 47) return 4;
  if (tid === 48) return 5;
  return -1;
}

function tileMeta(tid) {
  if (tid < 0) return { color: -1, icon: '', short: '', sub: '', full: '' };
  const en = isEn();
  if (tid < 8) {
    const b = BLD_INFO[tid];
    return {
      color: 0,
      icon: b.icon,
      short: en ? b.en : b.zh,
      sub: '',
      full: (en ? b.en + ': ' + b.descEn : b.zh + '：' + b.descZh),
    };
  }
  if (tid < 20) {
    const a = Math.floor((tid - 8) / 3);
    const cnt = 2 + ((tid - 8) % 3);
    const ai = ANIMAL_INFO[a];
    return {
      color: 1,
      icon: ai.icon,
      short: '×' + cnt,
      sub: '',
      full: (en
        ? `${ai.en} ×${cnt} — Scores +${cnt} VP + all matching ${ai.en} in the same pasture`
        : `${ai.zh} ×${cnt} — 放置得 +${cnt}分 + 同牧场内所有同类${ai.zh}数量`),
    };
  }
  if (tid < 46) {
    const k = tid - 20 + 1;
    const desc = en ? KNOWLEDGE_DESC_EN[k] : KNOWLEDGE_DESC_ZH[k];
    const tag = en ? KNOWLEDGE_SHORT_EN[k] : KNOWLEDGE_SHORT_ZH[k];
    return {
      color: 2,
      icon: '#' + k,
      short: tag,
      sub: '#' + k,
      full: (en ? `Knowledge #${k}: ${desc}` : `知识 #${k}：${desc}`),
    };
  }
  if (tid === 46) return { color: 3, icon: '🏰', short: en ? 'Castle' : '城堡', sub: '', full: en ? 'Castle: gain 1 free action (any die value 1–6)' : '城堡：立即获得1次任意点数(1~6)的自由行动' };
  if (tid === 47) return { color: 4, icon: '⛏️', short: en ? 'Mine' : '矿井', sub: '', full: en ? 'Mine: +1 silverling at end of each phase (+1 worker with #2)' : '矿井：每阶段结束获得 +1 银币（有#2时额外 +1 工人）' };
  return { color: 5, icon: '⛵', short: en ? 'Ship' : '船只', sub: '', full: en ? 'Ship: take all goods from 1 depot & advance turn order' : '船只：从1个仓库拿取全部货物并推进顺位轨' };
}

function hasK(mask, k) {
  return ((mask >>> 0) & (1 << (k - 1))) !== 0;
}

function dieDistance(a, b) {
  const d = (b - a + 6) % 6;
  return d <= 3 ? d : 6 - d;
}

function workersNeeded(fromDie, toDie, kMask, freePm1) {
  let d = dieDistance(fromDie, toDie);
  if (freePm1 && d > 0) d -= 1;
  if (d <= 0) return 0;
  return hasK(kMask, 8) ? Math.ceil(d / 2) : d;
}

function placeFreePm1(kMask, col) {
  if (col === 0) return hasK(kMask, 9);
  if (col === 1 || col === 5) return hasK(kMask, 10);
  if (col === 2 || col === 3 || col === 4) return hasK(kMask, 11);
  return false;
}

// ── UI local selection state ─────────────────────────────────────────────
const uiState = {
  selectedDie: 0,       // 0 = die0, 1 = die1
  buyMode: 'normal',    // 'normal' | 'silver' | 'workers' (only relevant with #6)
};

function resetUi() {
  uiState.selectedDie = 0;
  uiState.buyMode = 'normal';
}

function syncSelectedDie(st, legalSet) {
  const cp = st.current_player;
  const p = st.players[cp];
  if (!p) return;
  const d0 = p.dice[0] || 0;
  const d1 = p.dice[1] || 0;

  const hasD0Act = (() => {
    for (let i = ACT_TAKE_D0; i < ACT_TAKE_D0 + 12; i++) if (legalSet.has(i)) return true;
    for (let i = ACT_SELL_D0; i < ACT_SELL_D0 + 6; i++) if (legalSet.has(i)) return true;
    for (let i = ACT_PLACE_D0; i < ACT_PLACE_D0 + 3; i++) if (legalSet.has(i)) return true;
    if (legalSet.has(ACT_WORKERS_D0)) return true;
    return false;
  })();
  const hasD1Act = (() => {
    for (let i = ACT_TAKE_D1; i < ACT_TAKE_D1 + 12; i++) if (legalSet.has(i)) return true;
    for (let i = ACT_SELL_D1; i < ACT_SELL_D1 + 6; i++) if (legalSet.has(i)) return true;
    for (let i = ACT_PLACE_D1; i < ACT_PLACE_D1 + 3; i++) if (legalSet.has(i)) return true;
    if (legalSet.has(ACT_WORKERS_D1)) return true;
    return false;
  })();

  if (uiState.selectedDie === 1 && !hasD1Act) uiState.selectedDie = 0;
  if (uiState.selectedDie === 0 && !hasD0Act && hasD1Act) uiState.selectedDie = 1;
  if (d0 === 0 && d1 > 0 && hasD1Act) uiState.selectedDie = 1;

  // Reset buyMode if #6 buy actions are not available
  let hasDepotSilver = false;
  for (let i = ACT_BUY_DEPOT; i < ACT_BUY_DEPOT + 12; i++) if (legalSet.has(i)) { hasDepotSilver = true; break; }
  let hasAnyWorkers = false;
  for (let i = ACT_BUY_WORKERS; i < ACT_BUY_WORKERS + 16; i++) if (legalSet.has(i)) { hasAnyWorkers = true; break; }
  if (uiState.buyMode === 'silver' && !hasDepotSilver) uiState.buyMode = 'normal';
  if (uiState.buyMode === 'workers' && !hasAnyWorkers) uiState.buyMode = 'normal';
}

function tileHoverHtml(tid, extraLines = []) {
  const meta = tileMeta(tid);
  if (tid < 0) return '';
  const en = isEn();
  const cName = en ? COL_NAME_EN[meta.color] : COL_NAME_ZH[meta.color];
  const extras = extraLines.filter(Boolean).map((l) => `<div class="bg-hc-extra">${l}</div>`).join('');
  return `<div class="bg-hc-hdr col-${meta.color}"><span>${meta.icon} ${meta.short}</span><span class="bg-hc-tag">${cName}</span></div>` +
    `<div class="bg-hc-body">${meta.full}${extras}</div>`;
}

function makeTileNode(tid, extraOpts = {}) {
  const wrap = document.createElement('div');
  wrap.className = 'bg-tile-wrap';
  if (extraOpts.clickable) wrap.classList.add('clickable');
  if (extraOpts.selected) wrap.classList.add('selected-slot');
  if (extraOpts.dataAttr) {
    for (const [k, v] of Object.entries(extraOpts.dataAttr)) {
      wrap.setAttribute(k, String(v));
    }
  }

  const tile = document.createElement('div');
  const meta = tileMeta(tid);
  if (tid < 0) {
    tile.className = 'bg-tile empty';
    tile.textContent = '—';
  } else {
    tile.className = 'bg-tile col-' + meta.color;
    const ic = document.createElement('div');
    ic.className = 'bg-tile-icon' + (meta.color === 2 ? ' is-k-num' : '');
    ic.textContent = meta.icon;
    const lb = document.createElement('div');
    lb.className = 'bg-tile-lbl';
    lb.textContent = meta.short;
    tile.appendChild(ic);
    tile.appendChild(lb);
    attachBgHover(wrap, () => tileHoverHtml(tid, extraOpts.extraLines || (extraOpts.extraTitle ? [extraOpts.extraTitle] : [])));
  }
  wrap.appendChild(tile);

  if (extraOpts.costText) {
    const cp = document.createElement('span');
    cp.className = 'bg-cost-pill' + (extraOpts.costClass ? ' ' + extraOpts.costClass : '');
    cp.textContent = extraOpts.costText;
    wrap.appendChild(cp);
  }

  if (extraOpts.onClick) {
    wrap.addEventListener('click', (e) => {
      e.stopPropagation();
      hideBgHover();
      extraOpts.onClick();
    });
  }
  return wrap;
}

// ── Hex Geometry & SVG Duchy Rendering ───────────────────────────────────
const SVG_NS = 'http://www.w3.org/2000/svg';
const HEX_R_PX = 29;
const SQRT3 = Math.sqrt(3);

function axialToPixel(q, r) {
  return {
    x: HEX_R_PX * SQRT3 * (q + r / 2),
    y: HEX_R_PX * 1.5 * r,
  };
}

function hexPoints(cx, cy, radius) {
  const pts = [];
  for (let i = 0; i < 6; i++) {
    const angle = (Math.PI / 180) * (60 * i - 30);
    pts.push(`${(cx + radius * Math.cos(angle)).toFixed(1)},${(cy + radius * Math.sin(angle)).toFixed(1)}`);
  }
  return pts.join(' ');
}

function buildDuchySvg(st, seat, boardId, legalSet, canInteract, activeDieVal, pendingKind, pendingSlot, ctx) {
  const p = st.players[seat];
  const bColors = BOARD_COLORS[Math.max(0, Math.min(9, boardId))];
  const regInfo = getBoardRegions(boardId);
  const ph = Math.max(0, Math.min(4, st.phase || 0));
  const cbc = st.color_bonus_claimed || [0, 0, 0, 0, 0, 0];
  const en = isEn();

  // Per-color filled count on this duchy
  const colFilled = [0, 0, 0, 0, 0, 0];
  for (let h = 0; h < 37; h++) {
    if (p.duchy[h] >= 0) colFilled[bColors[h]]++;
  }

  // Compute bounds
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const centers = [];
  for (let h = 0; h < 37; h++) {
    const pt = axialToPixel(HEX_Q[h], HEX_R[h]);
    centers.push(pt);
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  const pad = HEX_R_PX + 10;
  const vbX = minX - pad;
  const vbY = minY - pad;
  const vbW = (maxX - minX) + pad * 2;
  const vbH = (maxY - minY) + pad * 2;

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `${vbX.toFixed(1)} ${vbY.toFixed(1)} ${vbW.toFixed(1)} ${vbH.toFixed(1)}`);
  svg.classList.add('bg-duchy-svg');

  const isActingSeat = canInteract && st.current_player === seat;
  const isHexPhase = isActingSeat && (pendingKind === 1 || pendingKind === 8);

  // Determine tile color being placed if pendingKind === 1 (for worker cost display)
  let placingCol = -1;
  let placingDieMode = 0;
  if (pendingKind === 1 && pendingSlot >= 0 && pendingSlot < 3) {
    placingCol = tileColor(p.storage[pendingSlot]);
    placingDieMode = st.pending_param1; // 0=d0, 1=d1, 2=free
  }

  const hexGroups = new Array(37);

  for (let h = 0; h < 37; h++) {
    const { x, y } = centers[h];
    const reqCol = bColors[h];
    const placedTid = p.duchy[h];
    const hexDie = HEX_DIE[h];
    const aid = ACT_PLACE_HEX + h;
    const isLegal = isHexPhase && legalSet.has(aid);
    const rid = regInfo.hexRegion[h];
    const reg = regInfo.regions[rid];
    const regFilled = reg.hexes.filter((xIdx) => p.duchy[xIdx] >= 0).length;
    const regSize = reg.hexes.length;
    const regVp = AREA_POINTS[Math.min(8, regSize)] || 0;
    const phVp = PHASE_BONUS[ph] || 0;

    const g = document.createElementNS(SVG_NS, 'g');
    g.classList.add('bg-hex-g');
    g.setAttribute('data-hex', String(h));
    g.setAttribute('data-region', String(rid));
    if (isLegal) g.classList.add('clickable');

    const poly = document.createElementNS(SVG_NS, 'polygon');
    poly.classList.add('bg-hex-poly');
    poly.setAttribute('points', hexPoints(x, y, HEX_R_PX - 1.4));
    poly.setAttribute('fill', placedTid >= 0 ? COL_BG_FILL[reqCol] : COL_BG_LIGHT[reqCol]);
    poly.setAttribute('stroke', placedTid >= 0 ? '#3f2f17' : '#7a6949');
    poly.setAttribute('stroke-width', placedTid >= 0 ? '1.8' : '1.1');
    g.appendChild(poly);

    let wCost = 0;
    if (placedTid >= 0) {
      const inner = document.createElementNS(SVG_NS, 'polygon');
      inner.setAttribute('points', hexPoints(x, y, HEX_R_PX - 4.2));
      inner.setAttribute('fill', 'none');
      inner.setAttribute('stroke', 'rgba(255,255,255,0.45)');
      inner.setAttribute('stroke-width', '1.1');
      g.appendChild(inner);

      const meta = tileMeta(placedTid);
      const ic = document.createElementNS(SVG_NS, 'text');
      ic.setAttribute('x', x.toFixed(1));
      ic.setAttribute('y', (y - 3).toFixed(1));
      ic.setAttribute('text-anchor', 'middle');
      ic.setAttribute('dominant-baseline', 'central');
      ic.setAttribute('font-size', meta.color === 2 ? '11' : '15');
      if (meta.color === 2) {
        ic.setAttribute('font-weight', '900');
        ic.setAttribute('fill', '#5c3d00');
      }
      ic.textContent = meta.icon;
      g.appendChild(ic);

      const lb = document.createElementNS(SVG_NS, 'text');
      lb.setAttribute('x', x.toFixed(1));
      lb.setAttribute('y', (y + 12).toFixed(1));
      lb.setAttribute('text-anchor', 'middle');
      lb.setAttribute('dominant-baseline', 'central');
      lb.setAttribute('font-size', '8.8');
      lb.setAttribute('font-weight', '800');
      lb.setAttribute('fill', reqCol === 3 ? '#f0fdf4' : '#111827');
      lb.textContent = meta.short;
      g.appendChild(lb);
    } else {
      // Empty hex: show die pip number
      const circle = document.createElementNS(SVG_NS, 'circle');
      circle.setAttribute('cx', x.toFixed(1));
      circle.setAttribute('cy', y.toFixed(1));
      circle.setAttribute('r', '10.5');
      circle.setAttribute('fill', 'rgba(255,255,255,0.74)');
      circle.setAttribute('stroke', 'rgba(15,23,42,0.28)');
      circle.setAttribute('stroke-width', '1');
      g.appendChild(circle);

      const num = document.createElementNS(SVG_NS, 'text');
      num.setAttribute('x', x.toFixed(1));
      num.setAttribute('y', (y + 0.5).toFixed(1));
      num.setAttribute('text-anchor', 'middle');
      num.setAttribute('dominant-baseline', 'central');
      num.setAttribute('font-size', '12.5');
      num.setAttribute('font-weight', '900');
      num.setAttribute('fill', '#1e293b');
      num.textContent = String(hexDie);
      g.appendChild(num);

      // Worker cost badge when placing a tile with a specific die
      if (isLegal && pendingKind === 1 && placingDieMode < 2) {
        const dieVal = p.dice[placingDieMode] || activeDieVal;
        if (dieVal > 0) {
          wCost = workersNeeded(dieVal, hexDie, p.knowledge_mask, placeFreePm1(p.knowledge_mask, placingCol));
        }
      }
      if (isLegal && wCost > 0) {
        const bgBadge = document.createElementNS(SVG_NS, 'rect');
        bgBadge.setAttribute('x', (x + 2).toFixed(1));
        bgBadge.setAttribute('y', (y - 22).toFixed(1));
        bgBadge.setAttribute('width', '22');
        bgBadge.setAttribute('height', '14');
        bgBadge.setAttribute('rx', '6');
        bgBadge.setAttribute('fill', '#0f172a');
        bgBadge.setAttribute('stroke', '#f59e0b');
        bgBadge.setAttribute('stroke-width', '1');
        g.appendChild(bgBadge);

        const wt = document.createElementNS(SVG_NS, 'text');
        wt.setAttribute('x', (x + 13).toFixed(1));
        wt.setAttribute('y', (y - 14.5).toFixed(1));
        wt.setAttribute('text-anchor', 'middle');
        wt.setAttribute('dominant-baseline', 'central');
        wt.setAttribute('font-size', '9');
        wt.setAttribute('font-weight', '800');
        wt.setAttribute('fill', '#fde047');
        wt.textContent = `-${wCost}👷`;
        g.appendChild(wt);
      }
    }

    // BGA Region Hover Highlight + 0ms Rich Tooltip
    const buildHexHover = () => {
      const cName = en ? COL_NAME_EN[reqCol] : COL_NAME_ZH[reqCol];
      const remBonus = cbc[reqCol] === 0 ? '5/2' : (cbc[reqCol] === 1 ? '2' : '0');
      const lines = [];
      lines.push(en
        ? `Region: ${regFilled}/${regSize} filled · Complete = +${regVp} + ${phVp} (Phase ${PHASE_NAMES[ph]}) = +${regVp + phVp} VP`
        : `同色区域：已填 ${regFilled}/${regSize} 格 · 填满得 +${regVp}区域分 + ${phVp}阶段奖 = +${regVp + phVp}分`);
      lines.push(en
        ? `Duchy ${cName}: ${colFilled[reqCol]}/${COLOR_TOTAL_HEXES[reqCol]} · Color bonus left: ${remBonus} VP`
        : `庄园${cName}进度：${colFilled[reqCol]}/${COLOR_TOTAL_HEXES[reqCol]} · 颜色奖剩余 ${remBonus}分`);

      // If pasture, show existing animals in this region
      if (reqCol === 1) {
        const animTotals = [0, 0, 0, 0];
        for (const rh of reg.hexes) {
          const rtid = p.duchy[rh];
          if (rtid >= 8 && rtid < 20) {
            const a = Math.floor((rtid - 8) / 3);
            animTotals[a] += 2 + ((rtid - 8) % 3);
          }
        }
        const animStr = animTotals
          .map((cnt, a) => cnt > 0 ? `${ANIMAL_INFO[a].icon}${en ? ANIMAL_INFO[a].en : ANIMAL_INFO[a].zh}×${cnt}` : '')
          .filter(Boolean).join(' ');
        if (animStr) {
          lines.push((en ? 'Pasture animals: ' : '牧场现有牲畜：') + animStr);
        }
      }
      if (isLegal && wCost > 0) {
        lines.push(en ? `Placement cost: -${wCost} worker(s)` : `放置需消耗：-${wCost} 工人`);
      }
      if (placedTid >= 0) {
        return tileHoverHtml(placedTid, lines);
      }
      return `<div class="bg-hc-hdr col-${reqCol}"><span>🎲${hexDie} · ${cName} (#${h})</span><span class="bg-hc-tag">${en ? 'Empty' : '空位'}</span></div>` +
        `<div class="bg-hc-body">${lines.map((l) => `<div class="bg-hc-extra">${l}</div>`).join('')}</div>`;
    };

    attachBgHover(g, buildHexHover);
    g.addEventListener('mouseenter', () => {
      for (const rh of reg.hexes) hexGroups[rh]?.classList.add('region-hover');
    });
    g.addEventListener('mouseleave', () => {
      for (const rh of reg.hexes) hexGroups[rh]?.classList.remove('region-hover');
    });

    if (isLegal) {
      g.addEventListener('click', () => {
        hideBgHover();
        ctx.submitAction(aid);
      });
    }
    hexGroups[h] = g;
    svg.appendChild(g);
  }

  return svg;
}

// ── Main Board Renderer ──────────────────────────────────────────────────
function renderBoard(container, gs, ctx) {
  container.innerHTML = '';
  if (!gs || !gs.state) return;

  const st = gs.state;
  const legalSet = new Set(gs.legal_actions || []);
  const canInteract = ctx.canPlay && !gs.is_terminal;
  const humanPlayer = ctx.state.humanPlayer;
  const cp = st.current_player;
  const pendingKind = st.pending_kind || 0;
  const en = isEn();

  syncSelectedDie(st, legalSet);

  const activePlayer = st.players[cp] || st.players[0];
  const d0 = activePlayer.dice[0] || 0;
  const d1 = activePlayer.dice[1] || 0;
  const isFree = (st.free_actions || 0) > 0;
  const activeDieVal = isFree ? 0 : (uiState.selectedDie === 1 ? d1 : d0);

  const root = document.createElement('div');
  root.className = 'bg-root';

  // ── 1. Top status bar ────────────────────────────────────────────────
  const topbar = document.createElement('div');
  topbar.className = 'bg-topbar';

  const phaseGrp = document.createElement('div');
  phaseGrp.className = 'bg-phase-group';
  const ph = Math.max(0, Math.min(4, st.phase || 0));
  const rd = Math.max(0, Math.min(4, st.round || 0));
  phaseGrp.innerHTML =
    `<span class="bg-badge phase">${t('bg.phase_round', { phase: PHASE_NAMES[ph], round: rd + 1 })}</span>` +
    `<span class="bg-badge">${t('bg.phase_bonus', { vp: PHASE_BONUS[ph] })}</span>` +
    `<span class="bg-badge white-die">🎲 ${t('bg.white_die', { d: st.white_die || 1 })}</span>`;
  topbar.appendChild(phaseGrp);

  const ordGrp = document.createElement('div');
  ordGrp.className = 'bg-order-group';
  const ro = st.round_order || [0, 1];
  const seatLbl = (s) => (s === humanPlayer ? t('bg.you') : t('bg.player_' + s));
  ordGrp.innerHTML = `<span class="bg-badge">⛵ ${t('bg.order')}: ${seatLbl(ro[0])} → ${seatLbl(ro[1])}</span>`;
  topbar.appendChild(ordGrp);

  // Upcoming round goods
  const upGrp = document.createElement('div');
  upGrp.className = 'bg-upcoming-group';
  const upLbl = document.createElement('span');
  upLbl.style.cssText = 'font-weight:700; color:#6b5b3e;';
  upLbl.textContent = t('bg.upcoming') + ':';
  upGrp.appendChild(upLbl);
  const prg = st.phase_round_goods || [];
  for (let i = 0; i < prg.length; i++) {
    const gc = prg[i];
    if (gc >= 0 && gc < 6) {
      const chip = document.createElement('span');
      chip.className = 'bg-good good-' + gc;
      chip.textContent = String(gc + 1);
      upGrp.appendChild(chip);
    }
  }
  topbar.appendChild(upGrp);

  // Color completion bonuses
  const bonGrp = document.createElement('div');
  bonGrp.className = 'bg-bonus-group';
  const cbc = st.color_bonus_claimed || [0, 0, 0, 0, 0, 0];
  for (let c = 0; c < 6; c++) {
    const chip = document.createElement('span');
    chip.className = 'bg-bonus-chip col-' + c + (cbc[c] >= 2 ? ' claimed-all' : '');
    const rem = cbc[c] === 0 ? '5/2' : (cbc[c] === 1 ? '2' : '0');
    chip.textContent = `${(en ? COL_NAME_EN[c] : COL_NAME_ZH[c]).slice(0, en ? 3 : 2)} ${rem}`;
    chip.title = (en ? COL_NAME_EN[c] : COL_NAME_ZH[c]) + ': ' + rem + ' VP';
    bonGrp.appendChild(chip);
  }
  topbar.appendChild(bonGrp);
  root.appendChild(topbar);

  // ── 1b. BGA Area & Phase Scoring Reference Strip ─────────────────────
  const refBar = document.createElement('div');
  refBar.className = 'bg-ref-strip';
  refBar.innerHTML = en
    ? `<span><strong>Area VP:</strong> 1→1 · 2→3 · 3→6 · 4→10 · 5→15 · 6→21 · 7→28 · 8→36</span>` +
      `<span><strong>Phase:</strong> A:+10 B:+8 C:+6 D:+4 E:+2</span>` +
      `<span><strong>Sell:</strong> +2VP/tile +1🪙</span>`
    : `<span><strong>区域得分：</strong>1格→1 · 2格→3 · 3格→6 · 4格→10 · 5格→15 · 6格→21 · 7格→28 · 8格→36</span>` +
      `<span><strong>阶段奖：</strong>A:+10 B:+8 C:+6 D:+4 E:+2</span>` +
      `<span><strong>卖货：</strong>每块+2分 +1🪙</span>`;
  root.appendChild(refBar);

  // ── 2. Market: 6 numbered depots + Black Market ──────────────────────
  const market = document.createElement('div');
  market.className = 'bg-market';
  const depotTiles = st.depot_tiles || [];
  const depotGoods = st.depot_goods || [];
  const blackTiles = st.black_tiles || [];

  for (let dep = 0; dep < 6; dep++) {
    const depEl = document.createElement('div');
    depEl.className = 'bg-depot';
    depEl.setAttribute('data-depot', String(dep));

    const shipAid = ACT_SHIP_DEPOT + dep;
    const isShipPick = canInteract && pendingKind === 6 && legalSet.has(shipAid);
    if (isShipPick) {
      depEl.classList.add('ship-selectable');
      depEl.addEventListener('click', () => ctx.submitAction(shipAid));
    }

    const hdr = document.createElement('div');
    hdr.className = 'bg-depot-hdr';
    hdr.innerHTML = `<span class="bg-die-pip">${dep + 1}</span><span>${en ? 'Depot ' + (dep + 1) : (dep + 1) + '号仓'}</span>`;
    depEl.appendChild(hdr);

    const slotsEl = document.createElement('div');
    slotsEl.className = 'bg-depot-slots';
    for (let s = 0; s < 2; s++) {
      const idx = dep * 2 + s;
      const tid = depotTiles[idx] != null ? depotTiles[idx] : -1;

      let aid = -1;
      let costText = '';
      let costClass = '';

      if (canInteract && tid >= 0) {
        if (pendingKind === 5) {
          // Building free take uses ACT_TAKE_D0 + idx
          if (legalSet.has(ACT_TAKE_D0 + idx)) aid = ACT_TAKE_D0 + idx;
        } else if (pendingKind === 0) {
          if (uiState.buyMode === 'silver' && legalSet.has(ACT_BUY_DEPOT + idx)) {
            aid = ACT_BUY_DEPOT + idx;
            costText = '2🪙';
            costClass = 'silver';
          } else if (uiState.buyMode === 'workers' && legalSet.has(ACT_BUY_WORKERS + idx)) {
            aid = ACT_BUY_WORKERS + idx;
            costText = '2👷';
          } else {
            const base = uiState.selectedDie === 1 ? ACT_TAKE_D1 : ACT_TAKE_D0;
            if (legalSet.has(base + idx)) {
              aid = base + idx;
              if (!isFree && activeDieVal > 0) {
                const w = workersNeeded(activeDieVal, dep + 1, activePlayer.knowledge_mask, hasK(activePlayer.knowledge_mask, 12));
                if (w > 0) costText = `-${w}👷`;
              }
            }
          }
        }
      }

      const extraLines = [];
      if (canInteract && pendingKind === 0 && tid >= 0 && !isFree) {
        const freeTake = hasK(activePlayer.knowledge_mask, 12);
        const parts = [];
        if (d0 > 0) {
          const w0 = workersNeeded(d0, dep + 1, activePlayer.knowledge_mask, freeTake);
          parts.push(`🎲${d0} → ${w0 === 0 ? (en ? 'Free' : '0工') : `-${w0}👷`}`);
        }
        if (d1 > 0 && d1 !== d0) {
          const w1 = workersNeeded(d1, dep + 1, activePlayer.knowledge_mask, freeTake);
          parts.push(`🎲${d1} → ${w1 === 0 ? (en ? 'Free' : '0工') : `-${w1}👷`}`);
        }
        if (parts.length) {
          extraLines.push((en ? `Depot #${dep + 1} cost: ` : `${dep + 1}号仓拿取成本：`) + parts.join(' | '));
        }
      }

      slotsEl.appendChild(makeTileNode(tid, {
        clickable: aid >= 0,
        costText,
        costClass,
        extraLines,
        dataAttr: { 'data-depot-slot': idx },
        onClick: aid >= 0 ? () => ctx.submitAction(aid) : null,
      }));
    }
    depEl.appendChild(slotsEl);

    const goodsEl = document.createElement('div');
    goodsEl.className = 'bg-depot-goods';
    goodsEl.setAttribute('data-depot-goods', String(dep));
    const gRow = depotGoods[dep] || [0, 0, 0, 0, 0, 0];
    let anyG = false;
    for (let c = 0; c < 6; c++) {
      const n = gRow[c] || 0;
      if (n <= 0) continue;
      anyG = true;
      const gc = document.createElement('span');
      gc.className = 'bg-good good-' + c;
      gc.textContent = n > 1 ? `${c + 1}×${n}` : String(c + 1);
      goodsEl.appendChild(gc);
    }
    if (!anyG) {
      const emptyG = document.createElement('span');
      emptyG.style.cssText = 'font-size:10px; color:#94a3b8;';
      emptyG.textContent = '—';
      goodsEl.appendChild(emptyG);
    }
    depEl.appendChild(goodsEl);
    market.appendChild(depEl);
  }

  // Black market depot
  const blackEl = document.createElement('div');
  blackEl.className = 'bg-depot black';
  const bHdr = document.createElement('div');
  bHdr.className = 'bg-depot-hdr';
  bHdr.innerHTML = `<span>🏴 ${t('bg.black_market')}</span>` +
    (st.bought_this_turn ? `<span style="color:#a1a1aa;font-size:10px;">${t('bg.bought_done')}</span>` : '');
  blackEl.appendChild(bHdr);

  const bSlots = document.createElement('div');
  bSlots.className = 'bg-depot-slots';
  for (let s = 0; s < 4; s++) {
    const tid = blackTiles[s] != null ? blackTiles[s] : -1;
    let aid = -1;
    let costText = '';
    let costClass = '';
    if (canInteract && pendingKind === 0 && tid >= 0) {
      if (uiState.buyMode === 'workers' && legalSet.has(ACT_BUY_WORKERS + 12 + s)) {
        aid = ACT_BUY_WORKERS + 12 + s;
        costText = '2👷';
      } else if (legalSet.has(ACT_BUY_BLACK + s)) {
        aid = ACT_BUY_BLACK + s;
        costText = '2🪙';
        costClass = 'silver';
      }
    }
    bSlots.appendChild(makeTileNode(tid, {
      clickable: aid >= 0,
      costText,
      costClass,
      dataAttr: { 'data-black-slot': s },
      onClick: aid >= 0 ? () => ctx.submitAction(aid) : null,
    }));
  }
  blackEl.appendChild(bSlots);
  market.appendChild(blackEl);
  root.appendChild(market);

  // ── 3. Interactive Prompt & Action Bar ───────────────────────────────
  const promptBar = document.createElement('div');
  promptBar.className = 'bg-prompt-bar' + (canInteract ? ' my-turn' : '');

  const promptText = document.createElement('div');
  promptText.className = 'bg-prompt-text';

  if (gs.is_terminal) {
    promptText.textContent = t('bg.prompt_terminal');
  } else if (!canInteract) {
    promptText.textContent = t('bg.prompt_opp_turn');
  } else {
    switch (pendingKind) {
      case 8: promptText.textContent = t('bg.prompt_choose_castle'); break;
      case 1: {
        const sIdx = st.pending_param0;
        const tid = (sIdx >= 0 && sIdx < 3) ? activePlayer.storage[sIdx] : -1;
        const tm = tileMeta(tid);
        promptText.textContent = t('bg.prompt_place_hex', { tile: (tm.icon + tm.short) || '?' });
        break;
      }
      case 2: {
        const incoming = st.pending_param0;
        const tm = tileMeta(incoming);
        promptText.textContent = t('bg.prompt_discard', { tile: (tm.icon + tm.short) || '?' });
        break;
      }
      case 3: promptText.textContent = t('bg.prompt_townhall'); break;
      case 4: promptText.textContent = t('bg.prompt_warehouse'); break;
      case 5: promptText.textContent = t('bg.prompt_bld_take'); break;
      case 6: promptText.textContent = t('bg.prompt_ship_depot'); break;
      case 7: promptText.textContent = t('bg.prompt_ship_keep'); break;
      default: promptText.textContent = t('bg.prompt_your_turn'); break;
    }
  }
  promptBar.appendChild(promptText);

  const actRow = document.createElement('div');
  actRow.className = 'bg-prompt-actions';

  if (canInteract) {
    // Die selector when normal turn & not free action
    if (pendingKind === 0) {
      if (isFree) {
        const badge = document.createElement('span');
        badge.className = 'bg-badge phase';
        badge.textContent = '🏰 ' + t('bg.free_act', { n: st.free_actions });
        actRow.appendChild(badge);
      } else {
        const hasD0 = d0 > 0;
        const hasD1 = d1 > 0 && d1 !== d0;
        if (hasD0) {
          const b0 = document.createElement('button');
          b0.type = 'button';
          b0.className = 'bg-act-btn' + (uiState.selectedDie === 0 ? ' active' : '');
          b0.textContent = '🎲 ' + t('bg.die_n', { n: 1, v: d0 });
          b0.addEventListener('click', () => { uiState.selectedDie = 0; ctx.rerender(); });
          actRow.appendChild(b0);
        }
        if (hasD1) {
          const b1 = document.createElement('button');
          b1.type = 'button';
          b1.className = 'bg-act-btn' + (uiState.selectedDie === 1 ? ' active' : '');
          b1.textContent = '🎲 ' + t('bg.die_n', { n: 2, v: d1 });
          b1.addEventListener('click', () => { uiState.selectedDie = 1; ctx.rerender(); });
          actRow.appendChild(b1);
        }
      }

      // Take workers button for active die
      const wAid = uiState.selectedDie === 1 ? ACT_WORKERS_D1 : ACT_WORKERS_D0;
      if (legalSet.has(wAid)) {
        const wBtn = document.createElement('button');
        wBtn.type = 'button';
        wBtn.className = 'bg-act-btn primary';
        const gainW = hasK(activePlayer.knowledge_mask, 14) ? 4 : 2;
        const gainS = hasK(activePlayer.knowledge_mask, 13) ? ' +1🪙' : '';
        wBtn.textContent = t('bg.take_workers', { w: gainW, s: gainS });
        wBtn.addEventListener('click', () => ctx.submitAction(wAid));
        actRow.appendChild(wBtn);
      }

      // Knowledge #6 buy mode switch (only shown when #6 buy actions are legal!)
      let hasDepotSilver = false;
      for (let i = ACT_BUY_DEPOT; i < ACT_BUY_DEPOT + 12; i++) if (legalSet.has(i)) { hasDepotSilver = true; break; }
      let hasAnyWorkers = false;
      for (let i = ACT_BUY_WORKERS; i < ACT_BUY_WORKERS + 16; i++) if (legalSet.has(i)) { hasAnyWorkers = true; break; }
      if (hasDepotSilver || hasAnyWorkers) {
        const modes = [['normal', t('bg.buy_mode_normal')]];
        if (hasDepotSilver) modes.push(['silver', t('bg.buy_mode_silver')]);
        if (hasAnyWorkers) modes.push(['workers', t('bg.buy_mode_workers')]);
        for (const [mKey, mLbl] of modes) {
          const mb = document.createElement('button');
          mb.type = 'button';
          mb.className = 'bg-act-btn' + (uiState.buyMode === mKey ? ' active' : '');
          mb.textContent = mLbl;
          mb.addEventListener('click', () => { uiState.buyMode = mKey; ctx.rerender(); });
          actRow.appendChild(mb);
        }
      }
    }

    // Knowledge #5 adjacent depot pair buttons during ShipDepot
    if (pendingKind === 6) {
      let anyPair = false;
      for (let dep = 0; dep < 6; dep++) if (legalSet.has(ACT_SHIP_PAIR + dep)) { anyPair = true; break; }
      if (anyPair) {
        const lbl = document.createElement('span');
        lbl.style.cssText = 'font-size:12px; font-weight:700; color:#0369a1;';
        lbl.textContent = t('bg.prompt_ship_pair');
        actRow.appendChild(lbl);
        for (let dep = 0; dep < 6; dep++) {
          const paid = ACT_SHIP_PAIR + dep;
          if (!legalSet.has(paid)) continue;
          const b = document.createElement('button');
          b.type = 'button';
          b.className = 'bg-act-btn primary';
          b.textContent = `${dep + 1}+${(dep + 1) % 6 + 1}`;
          b.addEventListener('click', () => ctx.submitAction(paid));
          actRow.appendChild(b);
        }
      }
    }

    // ShipKeepColor buttons
    if (pendingKind === 7) {
      for (let c = 0; c < 6; c++) {
        const kaid = ACT_SHIP_KEEP + c;
        if (!legalSet.has(kaid)) continue;
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'bg-act-btn good-' + c;
        b.textContent = (en ? `Keep #${c + 1}` : `保留 ${c + 1}号货`);
        b.addEventListener('click', () => ctx.submitAction(kaid));
        actRow.appendChild(b);
      }
    }

    // Skip / End Turn button
    if (legalSet.has(ACT_SKIP)) {
      const sBtn = document.createElement('button');
      sBtn.type = 'button';
      sBtn.className = 'bg-act-btn skip';
      sBtn.textContent = t('bg.skip_end');
      sBtn.addEventListener('click', () => ctx.submitAction(ACT_SKIP));
      actRow.appendChild(sBtn);
    }
  }

  promptBar.appendChild(actRow);
  root.appendChild(promptBar);

  // ── 4. Two Player Duchies Side-by-Side ───────────────────────────────
  const playersRow = document.createElement('div');
  playersRow.className = 'bg-players-row';
  // Put human on the left, opponent on the right
  const seatOrder = humanPlayer === 1 ? [1, 0] : [0, 1];
  const boardIds = st.player_board_id || [st.board_id || 0, st.board_id || 0];

  for (const seat of seatOrder) {
    const p = st.players[seat];
    const isHuman = seat === humanPlayer;
    const isAct = seat === cp && !gs.is_terminal;
    const boardId = boardIds[seat] != null ? boardIds[seat] : (st.board_id || 0);

    const card = document.createElement('div');
    card.className = 'bg-player-card' + (isAct ? ' active-turn' : '') + (isHuman ? ' is-human' : '');
    card.setAttribute('data-player', String(seat));

    // Header
    const hdr = document.createElement('div');
    hdr.className = 'bg-player-hdr';

    const title = document.createElement('div');
    title.className = 'bg-player-title';
    title.innerHTML =
      `<span class="bg-seat-dot p${seat}"></span>` +
      `<span>${t('bg.player_' + seat)}${isHuman ? ' (' + t('bg.you') + ')' : ''}</span>` +
      `<span class="bg-badge">${t('bg.board_n', { n: boardId + 1 })}</span>`;
    hdr.appendChild(title);

    const vpPill = document.createElement('div');
    vpPill.className = 'bg-vp-pill';
    vpPill.setAttribute('data-vp', String(seat));
    vpPill.textContent = `${p.vp} VP`;
    hdr.appendChild(vpPill);
    card.appendChild(hdr);

    // Stats & Dice strip (own active dice are directly clickable!)
    const stats = document.createElement('div');
    stats.className = 'bg-stats-strip';
    const pd0 = p.dice[0] || 0;
    const pd1 = p.dice[1] || 0;
    const canSwitchD0 = isAct && canInteract && pendingKind === 0 && !isFree && pd0 > 0;
    const canSwitchD1 = isAct && canInteract && pendingKind === 0 && !isFree && pd1 > 0 && pd1 !== pd0;
    stats.innerHTML =
      `<span class="bg-stat" data-silver="${seat}">🪙 ${p.silver}</span>` +
      `<span class="bg-stat" data-workers="${seat}">👷 ${p.workers}</span>` +
      `<span class="bg-stat">⛵ ${p.bridge_pos}</span>` +
      `<span class="bg-stat">⛏️ ${p.mines_count}</span>`;
    const dieEl0 = document.createElement('span');
    dieEl0.className = `bg-die-pip p${seat}${pd0 === 0 ? ' spent' : ''}${isAct && uiState.selectedDie === 0 && !isFree && pd0 > 0 ? ' active-die' : ''}${canSwitchD0 ? ' clickable-die' : ''}`;
    dieEl0.textContent = String(pd0 || '·');
    if (canSwitchD0) {
      dieEl0.addEventListener('click', () => { uiState.selectedDie = 0; ctx.rerender(); });
    }
    stats.appendChild(dieEl0);
    const dieEl1 = document.createElement('span');
    dieEl1.className = `bg-die-pip p${seat}${pd1 === 0 ? ' spent' : ''}${isAct && uiState.selectedDie === 1 && !isFree && pd1 > 0 ? ' active-die' : ''}${canSwitchD1 ? ' clickable-die' : ''}`;
    dieEl1.textContent = String(pd1 || '·');
    if (canSwitchD1) {
      dieEl1.addEventListener('click', () => { uiState.selectedDie = 1; ctx.rerender(); });
    }
    stats.appendChild(dieEl1);
    card.appendChild(stats);

    // Per-player 6-color completion progress micro-bar
    const bColsP = BOARD_COLORS[Math.max(0, Math.min(9, boardId))];
    const colDone = [0, 0, 0, 0, 0, 0];
    for (let h = 0; h < 37; h++) if (p.duchy[h] >= 0) colDone[bColsP[h]]++;
    const progRow = document.createElement('div');
    progRow.className = 'bg-color-prog-row';
    for (let c = 0; c < 6; c++) {
      const done = colDone[c] >= COLOR_TOTAL_HEXES[c];
      const pill = document.createElement('span');
      pill.className = `bg-cprog-pill col-${c}` + (done ? ' is-full' : '');
      const lbl = (en ? COL_NAME_EN[c].slice(0, 3) : COL_NAME_ZH[c].slice(0, 1));
      pill.textContent = `${lbl} ${colDone[c]}/${COLOR_TOTAL_HEXES[c]}${done ? '✓' : ''}`;
      progRow.appendChild(pill);
    }
    card.appendChild(progRow);

    // 37-Hex SVG Duchy Board
    const duchyWrap = document.createElement('div');
    duchyWrap.className = 'bg-duchy-wrap';
    const duchySvg = buildDuchySvg(
      st, seat, boardId, legalSet, canInteract, activeDieVal, pendingKind, st.pending_param0, ctx
    );
    duchyWrap.appendChild(duchySvg);
    card.appendChild(duchyWrap);

    // Personal Storage (3 slots) & Goods
    const pGrid = document.createElement('div');
    pGrid.className = 'bg-personal-grid';

    // Storage box
    const storBox = document.createElement('div');
    storBox.className = 'bg-subbox bg-storage';
    storBox.innerHTML = `<div class="bg-subbox-title">${t('bg.storage')}</div>`;
    const storRow = document.createElement('div');
    storRow.className = 'bg-storage-row';
    for (let s = 0; s < 3; s++) {
      const tid = p.storage[s] != null ? p.storage[s] : -1;
      let aid = -1;
      let selected = false;
      if (isAct && canInteract) {
        if (pendingKind === 2 && legalSet.has(ACT_DISCARD + s)) {
          aid = ACT_DISCARD + s;
        } else if (pendingKind === 3 && legalSet.has(ACT_PLACE_D0 + s)) {
          aid = ACT_PLACE_D0 + s;
        } else if (pendingKind === 0) {
          const base = uiState.selectedDie === 1 ? ACT_PLACE_D1 : ACT_PLACE_D0;
          if (legalSet.has(base + s)) aid = base + s;
        } else if (pendingKind === 1 && st.pending_param0 === s) {
          selected = true;
        }
      }
      const sNode = makeTileNode(tid, {
        clickable: aid >= 0,
        selected,
        dataAttr: { 'data-storage': `${seat}-${s}` },
        onClick: aid >= 0 ? () => ctx.submitAction(aid) : null,
      });
      // Hover storage tile -> preview valid adjacent empty matching hexes on this duchy!
      if (tid >= 0) {
        const tCol = tileColor(tid);
        sNode.addEventListener('mouseenter', () => {
          for (let h = 0; h < 37; h++) {
            if (p.duchy[h] >= 0 || bColsP[h] !== tCol) continue;
            if (!HEX_ADJ[h].some((nb) => p.duchy[nb] >= 0)) continue;
            duchySvg.querySelector(`[data-hex="${h}"]`)?.classList.add('storage-preview');
          }
        });
        sNode.addEventListener('mouseleave', () => {
          duchySvg.querySelectorAll('.storage-preview').forEach((el) => el.classList.remove('storage-preview'));
        });
      }
      storRow.appendChild(sNode);
    }
    storBox.appendChild(storRow);
    pGrid.appendChild(storBox);

    // Goods box
    const goodsBox = document.createElement('div');
    goodsBox.className = 'bg-subbox bg-goods';
    let soldTotal = 0;
    let soldTypes = 0;
    for (let c = 0; c < 6; c++) {
      const sc = p.sold_goods[c] || 0;
      soldTotal += sc;
      if (sc > 0) soldTypes++;
    }
    goodsBox.innerHTML = `<div class="bg-subbox-title">${t('bg.goods')} · <span class="bg-sold-goods">${t('bg.sold')} ${soldTotal}${en ? ` (${soldTypes} types)` : `（${soldTypes}种）`}</span></div>`;
    const gRow = document.createElement('div');
    gRow.className = 'bg-goods-row';
    let anyG = false;
    for (let c = 0; c < 6; c++) {
      const cnt = p.goods[c] || 0;
      if (cnt <= 0) continue;
      anyG = true;
      let aid = -1;
      let wCost = 0;
      if (isAct && canInteract) {
        if (pendingKind === 4 && legalSet.has(ACT_SELL_D0 + c)) {
          aid = ACT_SELL_D0 + c;
        } else if (pendingKind === 0) {
          const base = uiState.selectedDie === 1 ? ACT_SELL_D1 : ACT_SELL_D0;
          if (legalSet.has(base + c)) {
            aid = base + c;
            if (!isFree && activeDieVal > 0) {
              wCost = workersNeeded(activeDieVal, c + 1, p.knowledge_mask, false);
            }
          }
        }
      }
      const gEl = document.createElement('span');
      gEl.className = 'bg-good good-' + c + (aid >= 0 ? ' clickable' : '');
      gEl.setAttribute('data-goods', `${seat}-${c}`);
      gEl.textContent = `🎲${c + 1} ×${cnt}` + (wCost > 0 ? ` (-${wCost}👷)` : '');
      const gainSilver = hasK(p.knowledge_mask, 3) ? 2 : 1;
      const gainWork = hasK(p.knowledge_mask, 4) ? 1 : 0;
      attachBgHover(gEl, () =>
        `<div class="bg-hc-hdr good-${c}"><span>📦 ${en ? `Goods #${c + 1}` : `${c + 1}号货物`} ×${cnt}</span><span class="bg-hc-tag">🎲${c + 1}</span></div>` +
        `<div class="bg-hc-body">${en
          ? `Sell all ${cnt} for <strong>+${cnt * 2} VP</strong> & <strong>+${gainSilver}🪙</strong>${gainWork ? ' & <strong>+1👷</strong> (#4)' : ''}`
          : `出售全部 ${cnt} 块：得 <strong>+${cnt * 2} 分</strong> & <strong>+${gainSilver} 银币</strong>${gainWork ? ' & <strong>+1 工人</strong> (#4)' : ''}`}</div>`
      );
      if (aid >= 0) gEl.addEventListener('click', () => { hideBgHover(); ctx.submitAction(aid); });
      gRow.appendChild(gEl);
    }
    if (!anyG) {
      const none = document.createElement('span');
      none.style.cssText = 'font-size:11px; color:#94a3b8;';
      none.textContent = t('bg.no_goods');
      gRow.appendChild(none);
    }
    goodsBox.appendChild(gRow);
    pGrid.appendChild(goodsBox);
    card.appendChild(pGrid);

    // Active knowledge chips (show #k + short effect + 0ms rich hover card!)
    const kList = [];
    for (let k = 1; k <= 26; k++) {
      if (hasK(p.knowledge_mask, k)) kList.push(k);
    }
    if (kList.length) {
      const kRow = document.createElement('div');
      kRow.className = 'bg-knowledge-row';
      const kl = document.createElement('span');
      kl.style.cssText = 'font-size:10px; font-weight:800; color:#6b5b3e;';
      kl.textContent = t('bg.knowledge') + ':';
      kRow.appendChild(kl);
      for (const k of kList) {
        const chip = document.createElement('span');
        chip.className = 'bg-k-chip';
        chip.textContent = `#${k} ${en ? KNOWLEDGE_SHORT_EN[k] : KNOWLEDGE_SHORT_ZH[k]}`;
        attachBgHover(chip, () => tileHoverHtml(20 + k - 1));
        kRow.appendChild(chip);
      }
      card.appendChild(kRow);
    }

    // Score breakdown
    const sc = p.score_cat || [0, 0, 0, 0, 0, 0];
    const scRow = document.createElement('div');
    scRow.className = 'bg-score-cats';
    scRow.textContent =
      `${t('bg.cat_area')}:${sc[0]} · ${t('bg.cat_bonus')}:${sc[1]} · ${t('bg.cat_livestock')}:${sc[2]} · ` +
      `${t('bg.cat_goods')}:${sc[3]} · ${t('bg.cat_res')}:${sc[4]} · ${t('bg.cat_know')}:${sc[5]}`;
    card.appendChild(scRow);

    playersRow.appendChild(card);
  }

  root.appendChild(playersRow);
  container.appendChild(root);
}

// ── Transitions / Animations ─────────────────────────────────────────────
function makeFlyingTileEl(tid) {
  const meta = tileMeta(tid);
  const el = document.createElement('div');
  el.className = 'bg-flying-tile col-' + (meta.color >= 0 ? meta.color : 0);
  el.innerHTML = `<div style="font-size:15px;line-height:1;">${meta.icon || '⬡'}</div><div style="font-size:9px;">${meta.short || ''}</div>`;
  return el;
}

function describeTransition(prevState, newState, actionInfo, actionId) {
  if (!actionInfo || !prevState || !prevState.state || !newState || !newState.state) return null;
  const prev = prevState.state;
  const next = newState.state;
  const actor = prevState.current_player;
  const tp = actionInfo.type || '';
  const steps = [];

  if (tp === 'take_tile_d0' || tp === 'take_tile_d1') {
    const idx = ((actionInfo.depot || 1) - 1) * 2 + (actionInfo.slot || 0);
    const tid = (prev.depot_tiles || [])[idx];
    steps.push({
      type: 'fly',
      from: `[data-depot-slot="${idx}"]`,
      to: `[data-player="${actor}"] .bg-storage`,
      createElement: () => makeFlyingTileEl(tid),
      width: 54,
      height: 48,
      duration: 380,
      hideFrom: true,
    });
  } else if (tp === 'buy_black_silver') {
    const s = actionInfo.black_slot || 0;
    const tid = (prev.black_tiles || [])[s];
    steps.push({
      type: 'fly',
      from: `[data-black-slot="${s}"]`,
      to: `[data-player="${actor}"] .bg-storage`,
      createElement: () => makeFlyingTileEl(tid),
      width: 54,
      height: 48,
      duration: 380,
      hideFrom: true,
    });
  } else if (tp === 'buy_depot_silver') {
    const s = actionInfo.depot_slot || 0;
    const tid = (prev.depot_tiles || [])[s];
    steps.push({
      type: 'fly',
      from: `[data-depot-slot="${s}"]`,
      to: `[data-player="${actor}"] .bg-storage`,
      createElement: () => makeFlyingTileEl(tid),
      width: 54,
      height: 48,
      duration: 380,
      hideFrom: true,
    });
  } else if (tp === 'buy_any_workers') {
    const s = actionInfo.slot || 0;
    const isBlack = s >= 12;
    const tid = isBlack ? (prev.black_tiles || [])[s - 12] : (prev.depot_tiles || [])[s];
    steps.push({
      type: 'fly',
      from: isBlack ? `[data-black-slot="${s - 12}"]` : `[data-depot-slot="${s}"]`,
      to: `[data-player="${actor}"] .bg-storage`,
      createElement: () => makeFlyingTileEl(tid),
      width: 54,
      height: 48,
      duration: 380,
      hideFrom: true,
    });
  } else if (tp === 'place_hex') {
    const h = actionInfo.hex;
    const slot = prev.pending_kind === 1 ? prev.pending_param0 : -1;
    const tid = (next.players && next.players[actor]) ? next.players[actor].duchy[h] : 46;
    const fromSel = slot >= 0 ? `[data-storage="${actor}-${slot}"]` : `[data-player="${actor}"] .bg-player-hdr`;
    steps.push({
      type: 'fly',
      from: fromSel,
      to: `[data-player="${actor}"] [data-hex="${h}"]`,
      createElement: () => makeFlyingTileEl(tid),
      width: 54,
      height: 48,
      duration: 380,
      hideFrom: slot >= 0,
    });
  } else if (tp === 'sell_goods_d0' || tp === 'sell_goods_d1') {
    const c = (actionInfo.goods_color || 1) - 1;
    steps.push({
      type: 'fly',
      from: `[data-goods="${actor}-${c}"]`,
      to: `[data-player="${actor}"] .bg-sold-goods`,
      createElement: () => {
        const el = document.createElement('div');
        el.className = 'bg-good good-' + c;
        el.textContent = '🎲' + (c + 1);
        return el;
      },
      width: 44,
      height: 24,
      duration: 340,
    });
  } else if (tp === 'ship_depot' || tp === 'ship_depot_pair') {
    const dep = (actionInfo.depot || 1) - 1;
    steps.push({
      type: 'fly',
      from: `[data-depot-goods="${dep}"]`,
      to: `[data-player="${actor}"] .bg-goods`,
      createElement: () => {
        const el = document.createElement('div');
        el.className = 'bg-badge phase';
        el.textContent = '⛵📦';
        return el;
      },
      width: 48,
      height: 24,
      duration: 360,
    });
  } else if (tp === 'take_workers_d0' || tp === 'take_workers_d1') {
    const prevW = (prev.players && prev.players[actor]) ? prev.players[actor].workers : 0;
    const nextW = (next.players && next.players[actor]) ? next.players[actor].workers : prevW;
    const dw = Math.max(2, nextW - prevW);
    steps.push({
      type: 'popup',
      target: `[data-workers="${actor}"]`,
      content: `+${dw}👷`,
      duration: 750,
    });
  }

  // Score gain popup
  const prevVp = (prev.players && prev.players[actor]) ? prev.players[actor].vp : 0;
  const nextVp = (next.players && next.players[actor]) ? next.players[actor].vp : prevVp;
  if (nextVp > prevVp) {
    steps.push({
      type: 'popup',
      target: `[data-vp="${actor}"]`,
      content: `+${nextVp - prevVp} VP`,
      className: 'popup-bonus',
      duration: 900,
    });
  }

  return steps.length ? steps : null;
}

// ── Action Formatting ────────────────────────────────────────────────────
function formatMove(info, aid) {
  if (!info) return t('replay.action_unknown', { id: aid });
  const tp = info.type || '';
  switch (tp) {
    case 'take_tile_d0': return t('bg.move_take', { d: 1, dep: info.depot, slot: info.slot + 1 });
    case 'take_tile_d1': return t('bg.move_take', { d: 2, dep: info.depot, slot: info.slot + 1 });
    case 'sell_goods_d0': return t('bg.move_sell', { d: 1, c: info.goods_color });
    case 'sell_goods_d1': return t('bg.move_sell', { d: 2, c: info.goods_color });
    case 'take_workers_d0': return t('bg.move_workers', { d: 1 });
    case 'take_workers_d1': return t('bg.move_workers', { d: 2 });
    case 'place_slot_d0': return t('bg.move_place_slot', { d: 1, s: info.storage_slot + 1 });
    case 'place_slot_d1': return t('bg.move_place_slot', { d: 2, s: info.storage_slot + 1 });
    case 'place_hex': return t('bg.move_place_hex', { h: info.hex, die: info.die });
    case 'buy_black_silver': return t('bg.move_buy_black', { s: info.black_slot + 1 });
    case 'buy_depot_silver': return t('bg.move_buy_depot', { dep: Math.floor(info.depot_slot / 2) + 1 });
    case 'buy_any_workers': return t('bg.move_buy_workers', { s: info.slot + 1 });
    case 'discard_storage': return t('bg.move_discard', { s: info.storage_slot + 1 });
    case 'ship_depot': return t('bg.move_ship', { dep: info.depot });
    case 'ship_depot_pair': return t('bg.move_ship_pair', { d1: info.depot, d2: (info.depot % 6) + 1 });
    case 'ship_keep_color': return t('bg.move_ship_keep', { c: info.goods_color });
    case 'skip_or_end': return t('bg.move_skip');
    default: return info.label || t('replay.action_unknown', { id: aid });
  }
}

createApp({
  gameId: 'burgundy',
  gameTitle: t('bg.title'),
  gameIntro: t('bg.intro'),
  players: { min: 2, max: 2 },
  renderBoard,
  describeTransition,
  formatOpponentMove: formatMove,
  formatSuggestedMove: formatMove,
  getPlayerSymbol: (idx) => t('bg.player_' + idx),
  defaultSeat: '0',
  showWinrateDefault: true,
  onGameStart: resetUi,
  onUndo: resetUi,
});
