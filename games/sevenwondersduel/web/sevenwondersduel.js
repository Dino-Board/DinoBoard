import { createApp } from '/static/general/app.js';
import { t, getLang, register } from '/static/general/i18n.js';
import {
  ATOM, MK, toMaterialIndex, toMaterialRef, NK, RES_META, SCI_META,
  PANTHEON_TYPES, BT_META, WONDERS, BUILDINGS, PROGRESS, DIVINITIES,
  CONSPIRACIES, DECREES,
} from './data.js';

register({
  zh: {
    'swd.title': '七大奇迹：对决',
    'swd.intro': '支持全部 4 种官方模式（基础版 / 万神殿 / 议会 / 万神殿+议会）：悬停任意卡牌/奇迹/神祇/法令即刻弹出详情，完整展示双方建造成本、资源买价、连锁、科技符号与弃牌堆。',
    'swd.mode_0': '基础版',
    'swd.mode_1': '基础+万神殿',
    'swd.mode_2': '基础+议会',
    'swd.mode_3': '万神殿+议会',
    'swd.mode_mix': '随机四模式',
    'swd.nk_6_0': '主回合：建牌 / 弃牌 / 造奇迹',
    'swd.nk_6_1': '主回合：建牌 / 弃牌 / 造奇迹 / 激活神祇',
    'swd.nk_6_2': '主回合：建牌 / 弃牌 / 造奇迹 / 准备或发动阴谋',
    'swd.p0': '蓝方 (P0)',
    'swd.p1': '红方 (P1)',
    'swd.you': '你',
    'swd.age0': '选奇迹',
    'swd.age1': '时代 I',
    'swd.age2': '时代 II',
    'swd.age3': '时代 III',
    'swd.wonder_cap': '已建奇迹 {n}/7',
    'swd.extra_turn': '↻ 额外回合',
    'swd.view_discard': '🗑️ 弃牌堆 ({n})',
    'swd.discard_title': '弃牌堆（共 {n} 张）',
    'swd.discard_empty': '当前弃牌堆为空。',
    'swd.close': '关闭',
    'swd.mil_title': '军事冲突轨道 (-9 .. +9)',
    'swd.mil_win_l': '👑 {who} 军事胜 ←',
    'swd.mil_win_r': '→ {who} 军事胜 👑',
    'swd.mil_tok_place': '+1影',
    'swd.mil_tok_rm': '除+移',
    'swd.prog_title': '进展标记',
    'swd.pantheon_title': '万神殿（6 神龛）',
    'swd.pantheon_sub': '蓝方左→右 3..8🪙 · 红方右→左 3..8🪙',
    'swd.shrine_empty': '空神龛',
    'swd.shrine_age2': '时代二翻开',
    'swd.senate_title': '议会厅（6 议室 · 控满6间直接政治胜）',
    'swd.senate_ctrl': '蓝 {a}/6 · 红 {b}/6',
    'swd.zone_l': '左区 (#1-#2)',
    'swd.zone_c': '中区 (#3-#4)',
    'swd.zone_r': '右区 (#5-#6)',
    'swd.decree_hidden': '📜 暗置法令',
    'swd.draft_wonders': '奇迹轮抽：请点击选择 1 座奇迹加入你的城市',
    'swd.sel_panel': '当前待选目标（点击选择）',
    'swd.action_tray': '当前可选行动：',
    'swd.btn_build': '建',
    'swd.btn_discard': '弃+{c}🪙',
    'swd.btn_wonder': '奇',
    'swd.btn_consp': '谋',
    'swd.free': '免费',
    'swd.chain': '🔗连锁',
    'swd.cant_afford': '币不足',
    'swd.opp_prefix': '敌',
    'swd.me_prefix': '你',
    'swd.built': '✓ 已建',
    'swd.unbuilt': '未建',
    'swd.cap_locked': '🚫 已满7座',
    'swd.hidden_card': '暗牌',
    'swd.hidden_consp': '暗置阴谋',
    'swd.prepared': '已准备',
    'swd.triggered': '已发动',
    'swd.buy_lbl': '买{c}',
    'swd.disc_gain': '弃+{c}🪙',
    'swd.chain_from': '🔗←{name}',
    'swd.chain_to': '🔗→{name}',
    'swd.hc_cost': '原费',
    'swd.hc_my_cost': '你的买价',
    'swd.hc_opp_cost': '对手买价',
    'swd.hc_chain_from': '🔗 前置免费连锁：{name}',
    'swd.hc_chain_to': '🔗 可免费连锁后续：{names}',
    'swd.confirm': '✓ 确认 / 完成 / 跳过',
    'swd.consp_place': '🏛️ 放置 1 枚影响力',
    'swd.consp_draw': '🗡️ 密谋（摸牌选阴谋）',
    'swd.remnant_top': '放回阴谋牌堆顶',
    'swd.remnant_bot': '放回阴谋牌堆底',
    'swd.start_p': '指定 {who} 先手',
    'swd.mil_tok': '军事标记 #{n}',
    'swd.pay_plan': '支付方案 #{n}',
    'swd.prefix_hint': '分步操作进行中：{p}（请继续点击下一步目标）',
    'swd.term_win': '对局结束：{who} 获胜！（{reason}）',
    'swd.term_draw': '对局结束：平局！',
    'swd.tr_0': '和平终局算分',
    'swd.tr_1': '⚔️ 军事压制胜利',
    'swd.tr_2': '🧪 科技压制胜利',
    'swd.tr_3': '🏛️ 政治压制胜利',
    'swd.nk_2': '奇迹轮抽：选择 1 座奇迹加入你的城市',
    'swd.nk_4': '科技成对：选择 1 枚进展标记',
    'swd.nk_5': '选择新世代先手玩家',
    'swd.nk_6': '主回合：建牌 / 弃牌 / 造奇迹 / 准备阴谋 / 激活神祇 / 发动已准备阴谋',
    'swd.nk_7': '从弃牌堆选择 1 张建筑免费建造',
    'swd.nk_8': '从盒中进展标记选择 1 枚',
    'swd.nk_9': '神话标记：选择 1 位神祇并指定放入万神殿神龛位置',
    'swd.nk_10': '选择摧毁对手的 1 张建筑',
    'swd.nk_11': '密谋：从摸出的阴谋卡中选择保留 1 张',
    'swd.nk_12': '将未选中的阴谋卡放回牌堆顶或牌堆底',
    'swd.nk_13': '可发动 1 张已准备的阴谋卡（或点击跳过）',
    'swd.nk_14': '议事堂：可立即发动 1 张未准备的阴谋卡（或点击跳过）',
    'swd.nk_15': '阴谋家：选择放置 1 影响力 或 密谋摸阴谋卡',
    'swd.nk_16': '政客（左区）：在左区议室 #1-#2 放/移影响力或查看法令',
    'swd.nk_17': '政客（中区）：在中区议室 #3-#4 放/移影响力或查看法令',
    'swd.nk_18': '政客（右区）：在右区议室 #5-#6 放/移影响力或查看法令',
    'swd.nk_19': '在议室放置 1 枚影响力',
    'swd.nk_20': '必须放置 1 枚影响力到任意议室',
    'swd.nk_21': '移动 1 枚己方影响力（先点起点议室再点目标议室）',
    'swd.nk_22': '选择 1 个神祇牌堆',
    'swd.nk_23': '从神祇牌堆中选择 1 位神祇免费激活',
    'swd.nk_24': '恩奇：从 2 枚进展标记中选择 1 枚',
    'swd.nk_25': '尼萨巴：点击对手 1 张绿色科技建筑放上蛇标记复制符号',
    'swd.nk_26': '夺取对手 1 张棕色/灰色资源建筑',
    'swd.nk_27': '宙斯：点击弃置金字塔中任意 1 张牌',
    'swd.nk_28': '阿努比斯：点击拆除场上 1 座已建奇迹',
    'swd.nk_29': '伊西斯：选弃牌堆 1 张牌免费建造你的 1 座奇迹',
    'swd.nk_30': '偷取对手 1 座未建奇迹',
    'swd.nk_31': '密涅瓦：点击军事轨道放置阻挡标记',
    'swd.nk_32': '涅普顿：选择弃置 1 枚军事标记',
    'swd.nk_33': '涅普顿：选择立即生效 1 枚军事标记',
    'swd.nk_34': '万神殿之门：选择免费激活 1 位神祇牌堆顶神祇',
    'swd.nk_35': '移除对手 1 枚议会影响力',
    'swd.nk_36': '叛国：从本时代移出盒中免费建造 1 张建筑',
    'swd.nk_37': '产权欺诈：免费建造金字塔最顶行 1 张建筑',
    'swd.nk_38': '弃置 1 张当前可选金字塔牌',
    'swd.nk_39': '可再弃置 1 张可选金字塔牌（或点击确认结束）',
    'swd.nk_40': '蒙昧主义：选择 1 枚进展标记移出本局',
    'swd.nk_41': '内幕交易：移动 1 张法令到另一议室',
    'swd.nk_42': '胁迫：与对手交换 1 张同色建筑',
    'swd.nk_43': '破坏：摧毁对手 1 座已建奇迹',
    'swd.nk_49': '选择支付方式（如使用阿施塔特金币或供奉标记组合）',
  },
  en: {
    'swd.title': '7 Wonders Duel',
    'swd.intro': 'Supports all 4 official modes (Base / Base+Pantheon / Base+Agora / Pantheon+Agora): hover any card/Wonder/Divinity/Decree for rich details, exact costs for both players, trade prices, chains, and Discard viewer.',
    'swd.mode_0': 'Base',
    'swd.mode_1': 'Base + Pantheon',
    'swd.mode_2': 'Base + Agora',
    'swd.mode_3': 'Pantheon + Agora',
    'swd.mode_mix': '4-Mode Mix',
    'swd.nk_6_0': 'Main Turn: Build / Discard / Construct Wonder',
    'swd.nk_6_1': 'Main Turn: Build / Discard / Wonder / Activate Divinity',
    'swd.nk_6_2': 'Main Turn: Build / Discard / Wonder / Prepare or Trigger Conspiracy',
    'swd.p0': 'Blue (P0)',
    'swd.p1': 'Red (P1)',
    'swd.you': 'You',
    'swd.age0': 'Wonder Draft',
    'swd.age1': 'Age I',
    'swd.age2': 'Age II',
    'swd.age3': 'Age III',
    'swd.wonder_cap': 'Wonders {n}/7',
    'swd.extra_turn': '↻ Extra Turn',
    'swd.view_discard': '🗑️ Discard ({n})',
    'swd.discard_title': 'Discard Pile ({n} cards)',
    'swd.discard_empty': 'Discard pile is currently empty.',
    'swd.close': 'Close',
    'swd.mil_title': 'Military Conflict Track (-9 .. +9)',
    'swd.mil_win_l': '👑 {who} Military Win ←',
    'swd.mil_win_r': '→ {who} Military Win 👑',
    'swd.mil_tok_place': '+1 Inf',
    'swd.mil_tok_rm': 'Rm+Mv',
    'swd.prog_title': 'Progress',
    'swd.pantheon_title': 'Pantheon (6 Shrines)',
    'swd.pantheon_sub': 'P0 L→R 3..8🪙 · P1 R→L 3..8🪙',
    'swd.shrine_empty': 'Empty',
    'swd.shrine_age2': 'Reveals Age II',
    'swd.senate_title': 'Agora Senate (6 Chambers · Control all 6 to Win)',
    'swd.senate_ctrl': 'Blue {a}/6 · Red {b}/6',
    'swd.zone_l': 'Left (#1-#2)',
    'swd.zone_c': 'Center (#3-#4)',
    'swd.zone_r': 'Right (#5-#6)',
    'swd.decree_hidden': '📜 Hidden',
    'swd.draft_wonders': 'Wonder Draft: click 1 Wonder to add to your city',
    'swd.sel_panel': 'Selection — click your choice',
    'swd.action_tray': 'Available Actions:',
    'swd.btn_build': 'Build',
    'swd.btn_discard': '+{c}🪙',
    'swd.btn_wonder': 'Wnd',
    'swd.btn_consp': 'Consp',
    'swd.free': 'Free',
    'swd.chain': '🔗Chain',
    'swd.cant_afford': 'Short',
    'swd.opp_prefix': 'Opp',
    'swd.me_prefix': 'You',
    'swd.built': '✓ Built',
    'swd.unbuilt': 'Unbuilt',
    'swd.cap_locked': '🚫 7/7 Cap',
    'swd.hidden_card': 'Face-down',
    'swd.hidden_consp': 'Hidden Conspiracy',
    'swd.prepared': 'Prepared',
    'swd.triggered': 'Triggered',
    'swd.buy_lbl': 'Buy {c}',
    'swd.disc_gain': 'Disc +{c}🪙',
    'swd.chain_from': '🔗←{name}',
    'swd.chain_to': '🔗→{name}',
    'swd.hc_cost': 'Base Cost',
    'swd.hc_my_cost': 'Your Cost',
    'swd.hc_opp_cost': 'Opp Cost',
    'swd.hc_chain_from': '🔗 Chains free from: {name}',
    'swd.hc_chain_to': '🔗 Unlocks free chain: {names}',
    'swd.confirm': '✓ Confirm / Done / Skip',
    'swd.consp_place': '🏛️ Place 1 Influence',
    'swd.consp_draw': '🗡️ Conspire (Draw)',
    'swd.remnant_top': 'Put remnant on Top',
    'swd.remnant_bot': 'Put remnant on Bottom',
    'swd.start_p': '{who} starts Age',
    'swd.mil_tok': 'Military Token #{n}',
    'swd.pay_plan': 'Payment Plan #{n}',
    'swd.prefix_hint': 'Multi-step in progress: {p} (click next target)',
    'swd.term_win': 'Game Over: {who} wins! ({reason})',
    'swd.term_draw': 'Game Over: Draw!',
    'swd.tr_0': 'Civilian Victory',
    'swd.tr_1': '⚔️ Military Supremacy',
    'swd.tr_2': '🧪 Scientific Supremacy',
    'swd.tr_3': '🏛️ Political Supremacy',
    'swd.nk_2': 'Wonder Draft: pick 1 Wonder',
    'swd.nk_4': 'Science Pair: pick 1 Progress Token',
    'swd.nk_5': 'Choose starting player for next Age',
    'swd.nk_6': 'Main Turn: Build / Discard / Wonder / Prepare Conspiracy / Activate Divinity',
    'swd.nk_7': 'Build 1 discarded building for free',
    'swd.nk_8': 'Pick 1 boxed Progress Token',
    'swd.nk_9': 'Mythology: pick Divinity & Pantheon shrine slot',
    'swd.nk_10': 'Destroy 1 opponent building',
    'swd.nk_11': 'Conspire: choose 1 Conspiracy card to keep',
    'swd.nk_12': 'Place remaining Conspiracy on top or bottom of deck',
    'swd.nk_13': 'May trigger a prepared Conspiracy (or Skip)',
    'swd.nk_14': 'Curia Julia: may trigger an unprepared Conspiracy (or Skip)',
    'swd.nk_15': 'Conspirator: Place 1 Influence or Conspire',
    'swd.nk_16': 'Politician (Left): Senate actions in #1-#2',
    'swd.nk_17': 'Politician (Center): Senate actions in #3-#4',
    'swd.nk_18': 'Politician (Right): Senate actions in #5-#6',
    'swd.nk_19': 'Place 1 Influence in a Senate chamber',
    'swd.nk_20': 'Must place 1 Influence in a Senate chamber',
    'swd.nk_21': 'Move 1 of your Influence cubes',
    'swd.nk_22': 'Choose a Divinity deck',
    'swd.nk_23': 'Activate 1 Divinity from deck free',
    'swd.nk_24': 'Enki: choose 1 of 2 Progress Tokens',
    'swd.nk_25': 'Nisaba: place Snake token on opponent Green card',
    'swd.nk_26': 'Steal 1 opponent Brown/Grey building',
    'swd.nk_27': 'Zeus: discard any 1 pyramid card',
    'swd.nk_28': 'Anubis: deconstruct 1 built Wonder',
    'swd.nk_29': 'Isis: build 1 Wonder free using a discarded card',
    'swd.nk_30': 'Steal 1 unbuilt opponent Wonder',
    'swd.nk_31': 'Minerva: place token on Military track',
    'swd.nk_32': 'Neptune: discard 1 Military token',
    'swd.nk_33': 'Neptune: apply 1 Military token immediately',
    'swd.nk_34': 'The Gate: activate 1 top Divinity card free',
    'swd.nk_35': 'Remove 1 opponent Influence cube',
    'swd.nk_36': 'Treason: build 1 boxed building of this Age free',
    'swd.nk_37': 'Property Fraud: build 1 top-row pyramid card free',
    'swd.nk_38': 'Discard 1 available pyramid card',
    'swd.nk_39': 'Optionally discard 1 more available card (or Confirm)',
    'swd.nk_40': 'Obscurantism: lock 1 Progress Token out',
    'swd.nk_41': 'Insider Trading: move 1 Decree to another chamber',
    'swd.nk_42': 'Coercion: swap 1 same-color building with opponent',
    'swd.nk_43': 'Sabotage: destroy 1 opponent constructed Wonder',
    'swd.nk_49': 'Choose payment plan (Astarte coins / Offerings)',
  },
});

const CHAMBER_VP = [1, 2, 3, 3, 2, 1];
const SCORE_CAT_ZH = ['蓝', '绿', '黄', '紫', '神', '奇', '进', '币', '军', '议'];
const SCORE_CAT_EN = ['Blu', 'Grn', 'Yel', 'Pur', 'Div', 'Wnd', 'Prg', 'Coin', 'Mil', 'Sen'];

// Concise labels for Progress tokens & Divinities so they are readable directly on board
const PROG_SHORT = {
  1:  ['+6🪙/4分', '+6🪙/4VP'],
  2:  ['奇-2资', 'Wnd -2R'],
  3:  ['赚交易费', 'Trade 🪙'],
  4:  ['⚖️科技', '⚖️Sci'],
  5:  ['蓝-2资', 'Blu -2R'],
  6:  ['每进+3分', '+3VP/Prg'],
  7:  ['7分', '7 VP'],
  8:  ['红+1⚔️', 'Red +1⚔️'],
  9:  ['奇+回合', 'Wnd ↻'],
  10: ['+6🪙/链+4', '+6🪙/Ch+4'],
  11: ['参议免费', 'Sen Free'],
  12: ['密谋全留2', 'Keep Both'],
  13: ['神话+2分', '+2VP/Tok'],
  14: ['军进敌-1🪙', 'Mil Opp-1🪙'],
  15: ['连锁牌1🪙建', 'Chain=1🪙'],
};

const DIV_SHORT = {
  1:  ['2选1进展', 'Pick 1/2 Prg'],
  2:  ['⚖️科技符号', '⚖️ Science'],
  3:  ['复制对手绿', 'Copy Opp Sci'],
  4:  ['7币(1币1分)', '7🪙 (1VP ea)'],
  5:  ['夺棕/灰牌', 'Steal Brn/Gry'],
  6:  ['+12金币', '+12 Coins'],
  7:  ['9分', '9 VP'],
  8:  ['弃牌免费建', 'Build Discard'],
  9:  ['弃塔任意牌', 'Discard Pyr'],
  10: ['拆1已建奇', 'Decon Wonder'],
  11: ['弃牌免建奇', 'Free Wonder'],
  12: ['偷未建奇迹', 'Steal Wonder'],
  13: ['+2⚔️军事', '+2 Military'],
  14: ['放密涅瓦阻挡', 'Place Minerva'],
  15: ['弃1并触发1军', 'Disc+App Mil'],
  16: ['免激堆顶神祇', 'Top Divinity'],
};

// Precompute forward chains: CHAINS_TO[buildingId] = [childBuildingId, ...]
const CHAINS_TO = {};
for (const [idStr, bd] of Object.entries(BUILDINGS)) {
  if (bd.link > 0) {
    if (!CHAINS_TO[bd.link]) CHAINS_TO[bd.link] = [];
    CHAINS_TO[bd.link].push(Number(idStr));
  }
}

function isZh() { return getLang() === 'zh'; }
function itemName(obj) { return obj ? (isZh() ? obj.zh : obj.en) : '?'; }
function itemDesc(obj) { return obj ? (isZh() ? (obj.descZh || '') : (obj.descEn || '')) : ''; }
function seatLabel(p, human) {
  const base = t('swd.p' + p);
  return p === human ? `${base} · ${t('swd.you')}` : base;
}

function getModeFlags(st) {
  const rawMask = typeof st?.expansion_mask === 'number'
    ? st.expansion_mask
    : ((st?.has_pantheon !== false ? 1 : 0) | (st?.has_agora !== false ? 2 : 0));
  const hasPantheon = typeof st?.has_pantheon === 'boolean' ? st.has_pantheon : ((rawMask & 1) !== 0);
  const hasAgora = typeof st?.has_agora === 'boolean' ? st.has_agora : ((rawMask & 2) !== 0);
  return { mask: (hasPantheon ? 1 : 0) | (hasAgora ? 2 : 0), hasPantheon, hasAgora };
}

function buildingTypeLabel(bd) {
  if (!bd) return '';
  if (bd.type === 7) {
    if (bd.age === 6) return isZh() ? '大神庙' : 'Grand Temple';
    if (bd.age === 4) return isZh() ? '行会' : 'Guild';
  }
  return itemName(BT_META[bd.type] || BT_META[3]);
}

function formatCostIcons(cost) {
  if (!Array.isArray(cost)) return '';
  const parts = [];
  for (let i = 0; i < 6; i++) {
    const c = cost[i] || 0;
    if (c > 0) parts.push(`${RES_META[i].icon}${c > 1 ? c : ''}`);
  }
  return parts.length ? parts.join('') : t('swd.free');
}

function buildingShortEffect(b) {
  if (!b) return '';
  const parts = [];
  if (Array.isArray(b.res)) {
    for (let i = 1; i <= 5; i++) {
      if (b.res[i] > 0) parts.push(RES_META[i].icon.repeat(b.res[i]));
    }
  }
  if (b.choice === 14) parts.push('🧱/🪵/🪨');
  if (b.choice === 48) parts.push('🧪/📜');
  if (Array.isArray(b.fixed)) {
    const fx = [];
    for (let i = 1; i <= 5; i++) if (b.fixed[i]) fx.push(RES_META[i].icon);
    if (fx.length) parts.push(`1🪙:${fx.join('/')}`);
  }
  if (b.mil > 0) parts.push(`⚔️${b.mil}`);
  if (b.vp > 0) parts.push(`⭐${b.vp}`);
  if (b.coins > 0) parts.push(`+${b.coins}🪙`);
  if (b.sci > 0 && SCI_META[b.sci]) parts.push(`${SCI_META[b.sci].icon}${isZh() ? SCI_META[b.sci].zh : ''}`);
  if (b.cpt > 0 && b.cpa > 0) {
    const bt = BT_META[b.cpt];
    parts.push(`+${b.cpa}🪙/${bt ? itemName(bt) : ''}`);
  }
  if (b.cpw > 0) parts.push(`+${b.cpw}🪙/${isZh() ? '奇' : 'Wnd'}`);
  if (b.gw) parts.push(isZh() ? '2分/奇(多)' : '2VP/Wnd');
  if (b.gc) parts.push(isZh() ? '1分/3币(多)' : '1VP/3🪙');
  if (b.gm > 0) {
    const shortZh = { 1: '棕', 2: '灰', 3: '蓝', 4: '绿', 5: '黄', 6: '红' };
    const shortEn = { 1: 'Brn', 2: 'Gry', 3: 'Blu', 4: 'Grn', 5: 'Yel', 6: 'Red' };
    const cols = [];
    for (let tIdx = 1; tIdx <= 6; tIdx++) {
      if ((b.gm & (1 << tIdx)) !== 0) cols.push(isZh() ? shortZh[tIdx] : shortEn[tIdx]);
    }
    parts.push(isZh() ? `+1🪙&1分/${cols.join('')}(多)` : `+1🪙&1VP/${cols.join('+')}`);
  }
  if (b.type === 8) {
    if (b.sub === 1) {
      const s = b.sec === 1 ? (isZh() ? '左#1-2' : 'L#1-2') : (b.sec === 2 ? (isZh() ? '中#3-4' : 'C#3-4') : (isZh() ? '右#5-6' : 'R#5-6'));
      parts.push(`🏛️${s}`);
    } else {
      parts.push(isZh() ? '🗡️影或密谋' : '🗡️Inf/Consp');
    }
  }
  if (b.age === 6 && b.link < 0) {
    const pt = PANTHEON_TYPES[-b.link];
    parts.push(`${pt ? pt.icon : '⛩️'}${isZh() ? '神庙5/12/21分' : 'Temple 5/12/21'}`);
  }
  return parts.join(' ');
}

function buildingDetailedDesc(b) {
  if (!b) return '';
  if (b.type === 8) {
    if (b.sub === 1) {
      const secTxt = b.sec === 1 ? (isZh() ? '左区议室 #1-#2' : 'Left Chambers #1-#2')
        : (b.sec === 2 ? (isZh() ? '中区议室 #3-#4' : 'Center Chambers #3-#4')
          : (isZh() ? '右区议室 #5-#6' : 'Right Chambers #5-#6'));
      return isZh()
        ? `政客（${secTxt}）：根据己方蓝牌数量执行议会行动（0-1张=1次，2-3张=2次，4+张=3次），可在该区放/移影响力或翻看暗置法令。`
        : `Politician (${secTxt}): Perform 1/2/3 Senate actions (0-1/2-3/4+ Blue cards) in this zone.`;
    }
    return isZh()
      ? '阴谋家：选择在任意议室放 1 枚影响力，或「密谋」（摸 2 张阴谋卡选留 1 张，有集团犯罪则 2 张全留）。'
      : 'Conspirator: Place 1 Influence anywhere, OR Conspire (draw 2 Conspiracies, keep 1; keep both with Organized Crime).';
  }
  if (b.age === 6 && b.link < 0) {
    const pt = PANTHEON_TYPES[-b.link];
    return isZh()
      ? `大神庙（${itemName(pt)}）：拥有对应神系神话标记可免费建造；终局拥有 1/2/3 座大神庙得 5/12/21 分。`
      : `Grand Temple (${itemName(pt)}): Free if you hold matching Mythology token; 1/2/3 Temples = 5/12/21 VP.`;
  }
  if (b.gm > 0) {
    const types = [];
    for (let tIdx = 1; tIdx <= 7; tIdx++) {
      if ((b.gm & (1 << tIdx)) !== 0 && BT_META[tIdx]) types.push(itemName(BT_META[tIdx]));
    }
    return isZh()
      ? `建造时及终局时，按场上【${types.join('+')}】建筑较多一方的数量，每张得 +1🪙 与 +1分。`
      : `Gain +1🪙 now and +1 VP at end per [${types.join('+')}] card of whichever player has most.`;
  }
  if (b.gw) return isZh() ? '终局按已建奇迹较多一方的数量，每座得 +2分。' : 'End game: +2 VP per built Wonder of player with most.';
  if (b.gc) return isZh() ? '终局按金币较多一方的数量，每 3 枚金币得 +1分。' : 'End game: +1 VP per 3 Coins of player with most.';
  return buildingShortEffect(b) || itemName(b);
}

// ── Economy & Rules Derivation Helpers ────────────────────────────────────
function controlsDecree(st, decreeId, p) {
  if (!getModeFlags(st).hasAgora) return false;
  const inf0 = st.senate_influence_p0 || [0, 0, 0, 0, 0, 0];
  const inf1 = st.senate_influence_p1 || [0, 0, 0, 0, 0, 0];
  for (const dec of (st.senate_decrees || [])) {
    if (dec.face_up && dec.id === decreeId && dec.chamber >= 1 && dec.chamber <= 6) {
      const c = dec.chamber - 1;
      const my = p === 0 ? inf0[c] : inf1[c];
      const op = p === 0 ? inf1[c] : inf0[c];
      if (my > op) return true;
    }
  }
  return false;
}

function computeTradePrices(st, p) {
  const me = st.players?.[p] || {};
  const opp = st.players?.[1 - p] || {};
  const oppProd = opp.produced || [0, 0, 0, 0, 0, 0];
  const fixed = [false, false, false, false, false, false];
  for (const bm of (me.buildings || [])) {
    const bd = BUILDINGS[bm.id];
    if (bd && Array.isArray(bd.fixed)) {
      for (let r = 1; r <= 5; r++) if (bd.fixed[r]) fixed[r] = true;
    }
  }
  const rawDisc = controlsDecree(st, 10, p);
  const gdsDisc = controlsDecree(st, 11, p);
  const prices = [0, 2, 2, 2, 2, 2];
  for (let r = 1; r <= 5; r++) {
    let price = fixed[r] ? 1 : (2 + (oppProd[r - 1] || 0));
    if (r <= 3 && rawDisc) price = Math.max(1, price - 1);
    if (r >= 4 && gdsDisc) price = Math.max(1, price - 1);
    prices[r] = price;
  }
  return prices;
}

function computeDiscardGain(st, p) {
  const me = st.players?.[p] || {};
  let yellow = 0;
  for (const bm of (me.buildings || [])) {
    const bd = BUILDINGS[bm.id];
    if (bd && bd.type === 5) yellow++;
  }
  return 2 + yellow + (controlsDecree(st, 13, p) ? 2 : 0);
}

function computeScienceCounts(st, p) {
  const me = st.players?.[p] || {};
  const opp = st.players?.[1 - p] || {};
  const counts = {};
  const add = (s) => { if (s > 0) counts[s] = (counts[s] || 0) + 1; };
  for (const bm of (me.buildings || [])) {
    const bd = BUILDINGS[bm.id];
    if (bd && bd.sci > 0) add(bd.sci);
  }
  for (const pr of (me.progress || [])) {
    const pm = PROGRESS[pr.id];
    if (pm && pm.sci > 0) add(pm.sci);
  }
  for (const did of (me.divinities || [])) {
    const dm = DIVINITIES[did];
    if (dm && dm.sci > 0) add(dm.sci);
  }
  // Nisaba (id=3) copies snake-marked opponent Green card
  if ((me.divinities || []).includes(3)) {
    for (const bm of (opp.buildings || [])) {
      if (bm.snake_marked) {
        const bd = BUILDINGS[bm.id];
        if (bd && bd.sci > 0) add(bd.sci);
      }
    }
  }
  return counts;
}

function computeChoiceResources(pd) {
  let rawChoice = 0;
  let gdsChoice = 0;
  for (const bm of (pd.buildings || [])) {
    const bd = BUILDINGS[bm.id];
    if (bd?.choice === 14) rawChoice++;
    if (bd?.choice === 48) gdsChoice++;
  }
  for (const wm of (pd.wonders || [])) {
    if (!wm.constructed) continue;
    const w = WONDERS[wm.id];
    if (w?.choice === 14) rawChoice++;
    if (w?.choice === 48) gdsChoice++;
  }
  return { rawChoice, gdsChoice };
}

// ── Instant 0ms BGA Rich Hover Card ───────────────────────────────────────
let hoverEl = null;
function ensureHoverCard() {
  if (!hoverEl) {
    hoverEl = document.createElement('div');
    hoverEl.id = 'swd-hover-card';
    document.body.appendChild(hoverEl);
  }
  return hoverEl;
}

function hideHoverCard() {
  if (hoverEl) hoverEl.classList.remove('visible');
}

function positionHoverCard(e) {
  if (!hoverEl || !hoverEl.classList.contains('visible')) return;
  const pad = 14;
  const w = hoverEl.offsetWidth || 268;
  const h = hoverEl.offsetHeight || 140;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  if (x + w > window.innerWidth - 8) x = Math.max(8, e.clientX - w - pad);
  if (y + h > window.innerHeight - 8) y = Math.max(8, window.innerHeight - h - 8);
  hoverEl.style.left = `${x}px`;
  hoverEl.style.top = `${y}px`;
}

function attachHover(el, buildHtml) {
  el.addEventListener('mouseenter', (e) => {
    const html = typeof buildHtml === 'function' ? buildHtml() : buildHtml;
    if (!html) return;
    const box = ensureHoverCard();
    box.innerHTML = html;
    box.classList.add('visible');
    positionHoverCard(e);
  });
  el.addEventListener('mousemove', positionHoverCard);
  el.addEventListener('mouseleave', hideHoverCard);
}

function buildingHoverHtml(bd, extra = {}) {
  if (!bd) return '';
  const bt = BT_META[bd.type] || BT_META[3];
  const rows = [];
  rows.push(`<div class="swd-hc-row"><span>${t('swd.hc_cost')}</span><span>${formatCostIcons(bd.cost)}</span></div>`);
  if (extra.myCost !== undefined && extra.myCost >= 0) {
    const myTxt = extra.myChain ? t('swd.chain') : (extra.myCost === 0 ? t('swd.free') : `🪙${extra.myCost}`);
    const opTxt = extra.oppChain ? t('swd.chain') : (extra.oppCost === 0 ? t('swd.free') : `🪙${extra.oppCost}`);
    rows.push(`<div class="swd-hc-row"><span>${t('swd.hc_my_cost')}</span><span style="color:#1d4ed8">${myTxt}</span></div>`);
    rows.push(`<div class="swd-hc-row"><span>${t('swd.hc_opp_cost')}</span><span style="color:#b91c1c">${opTxt}</span></div>`);
  }
  const chains = [];
  if (bd.link > 0 && BUILDINGS[bd.link]) {
    chains.push(`<div class="swd-hc-chain">${t('swd.hc_chain_from', { name: itemName(BUILDINGS[bd.link]) })}</div>`);
  }
  if (CHAINS_TO[bd.id]?.length) {
    const names = CHAINS_TO[bd.id].map((cid) => itemName(BUILDINGS[cid])).join(' / ');
    chains.push(`<div class="swd-hc-chain">${t('swd.hc_chain_to', { names })}</div>`);
  }
  return (
    `<div class="swd-hc-head ${bt.cls}"><span>${itemName(bd)}</span><span>${buildingTypeLabel(bd)}</span></div>` +
    `<div class="swd-hc-body">${rows.join('')}<div>${buildingDetailedDesc(bd)}</div>${chains.join('')}</div>`
  );
}

function simpleHoverHtml(title, tag, desc, hdrBg = '#1e293b', metaLine = '') {
  return (
    `<div class="swd-hc-head" style="background:${hdrBg}"><span>${title}</span><span style="font-size:11px;opacity:.9">${tag}</span></div>` +
    `<div class="swd-hc-body">${metaLine ? `<div class="swd-hc-row">${metaLine}</div>` : ''}<div>${desc}</div></div>`
  );
}

// ── Discard Pile Viewer Modal ─────────────────────────────────────────────
function openDiscardModal(st) {
  hideHoverCard();
  const prev = document.getElementById('swd-discard-modal');
  if (prev) prev.remove();

  const ids = st.discard_buildings || [];
  const backdrop = document.createElement('div');
  backdrop.id = 'swd-discard-modal';
  backdrop.className = 'swd-modal-backdrop';
  backdrop.addEventListener('click', (e) => { if (e.target === backdrop) backdrop.remove(); });

  const box = document.createElement('div');
  box.className = 'swd-modal-box';
  const head = document.createElement('div');
  head.className = 'swd-modal-head';
  head.innerHTML = `<span>🗑️ ${t('swd.discard_title', { n: ids.length })}</span>`;
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'swd-modal-close';
  closeBtn.textContent = t('swd.close');
  closeBtn.addEventListener('click', () => backdrop.remove());
  head.appendChild(closeBtn);
  box.appendChild(head);

  if (ids.length === 0) {
    const empty = document.createElement('div');
    empty.style.color = '#64748b';
    empty.style.fontSize = '13px';
    empty.textContent = t('swd.discard_empty');
    box.appendChild(empty);
  } else {
    const grid = document.createElement('div');
    grid.className = 'swd-sel-grid';
    for (const bid of ids) {
      const bd = BUILDINGS[bid];
      const bt = BT_META[bd?.type] || BT_META[3];
      const card = document.createElement('div');
      card.className = 'swd-sel-card';
      card.style.padding = '0';
      card.style.overflow = 'hidden';
      card.innerHTML =
        `<div class="swd-card-head ${bt.cls}"><span>${itemName(bd)}</span><span>Age ${bd?.age || '?'}</span></div>` +
        `<div style="padding:6px 8px;display:flex;flex-direction:column;gap:3px">` +
        `<div class="swd-sel-meta">${t('swd.hc_cost')}: ${formatCostIcons(bd?.cost)}</div>` +
        `<div class="swd-sel-desc">${buildingDetailedDesc(bd)}</div>` +
        `</div>`;
      grid.appendChild(card);
    }
    box.appendChild(grid);
  }
  backdrop.appendChild(box);
  document.body.appendChild(backdrop);
}

// ── Human-Readable Label for Any of the 542 Atomic Actions ────────────────
function describeAtom(aid, human, nodeKind = -1) {
  if (aid >= 0 && aid < ATOM.DISCARD_BASE) {
    const { kind, id } = toMaterialRef(aid);
    if (kind === MK.WONDER) return `🏛️ ${itemName(WONDERS[id])}`;
    if (kind === MK.BUILDING) return `${itemName(BUILDINGS[id])}`;
    if (kind === MK.PROGRESS) return `${PROGRESS[id]?.icon || '🔬'} ${itemName(PROGRESS[id])}`;
    if (kind === MK.DIVINITY) return `✨ ${itemName(DIVINITIES[id])}`;
    if (kind === MK.CONSPIRACY) return `🗡️ ${itemName(CONSPIRACIES[id])}`;
    if (kind === MK.DECREE) return `📜 ${itemName(DECREES[id])}`;
    return `#${aid}`;
  }
  if (aid >= ATOM.DISCARD_BASE && aid < ATOM.WONDER_MAT_BASE) {
    const bid = aid - ATOM.DISCARD_BASE + 1;
    return `${isZh() ? '弃牌' : 'Discard'}: ${itemName(BUILDINGS[bid])}`;
  }
  if (aid >= ATOM.WONDER_MAT_BASE && aid < ATOM.CONSP_MAT_BASE) {
    const bid = aid - ATOM.WONDER_MAT_BASE + 1;
    return `${isZh() ? '造奇迹' : 'Wonder'}: ${itemName(BUILDINGS[bid])}`;
  }
  if (aid >= ATOM.CONSP_MAT_BASE && aid < ATOM.START_PLAYER_BASE) {
    const bid = aid - ATOM.CONSP_MAT_BASE + 1;
    return `${isZh() ? '准备阴谋' : 'Conspire'}: ${itemName(BUILDINGS[bid])}`;
  }
  if (aid >= ATOM.START_PLAYER_BASE && aid < ATOM.CHAMBER_BASE) {
    return t('swd.start_p', { who: seatLabel(aid - ATOM.START_PLAYER_BASE, human) });
  }
  if (aid >= ATOM.CHAMBER_BASE && aid < ATOM.CHAMBER_ALT_BASE) {
    const ch = aid - ATOM.CHAMBER_BASE + 1;
    if (nodeKind === NK.REMOVE_INFLUENCE) return `${isZh() ? '移除议室' : 'Remove from'} #${ch}`;
    if (nodeKind === NK.MOVE_DECREE) return `${isZh() ? '选法令所在议室' : 'Decree in'} #${ch}`;
    return `${isZh() ? '放入议室' : 'Place in'} #${ch}`;
  }
  if (aid >= ATOM.CHAMBER_ALT_BASE && aid < ATOM.PANTHEON_SLOT_BASE) {
    const ch = aid - ATOM.CHAMBER_ALT_BASE + 1;
    if (nodeKind === NK.MOVE_DECREE) return `${isZh() ? '移至议室' : 'Move to'} #${ch}`;
    return `${isZh() ? '移出议室' : 'Move from'} #${ch}`;
  }
  if (aid >= ATOM.PANTHEON_SLOT_BASE && aid < ATOM.MINERVA_BASE) {
    return `${isZh() ? '神龛' : 'Shrine'} #${aid - ATOM.PANTHEON_SLOT_BASE + 1}`;
  }
  if (aid >= ATOM.MINERVA_BASE && aid < ATOM.AGE_POS_BASE) {
    const pos = aid - ATOM.MINERVA_BASE - 9;
    return `🦉 ${pos > 0 ? '+' + pos : pos}`;
  }
  if (aid >= ATOM.AGE_POS_BASE && aid < ATOM.MIL_TOKEN_BASE) {
    return `${isZh() ? '金字塔位' : 'Pyramid'} #${aid - ATOM.AGE_POS_BASE + 1}`;
  }
  if (aid >= ATOM.MIL_TOKEN_BASE && aid < ATOM.DIV_DECK_BASE) {
    return t('swd.mil_tok', { n: aid - ATOM.MIL_TOKEN_BASE + 1 });
  }
  if (aid >= ATOM.DIV_DECK_BASE && aid < ATOM.REMNANT_BASE) {
    const pt = PANTHEON_TYPES[aid - ATOM.DIV_DECK_BASE + 1];
    return `${pt?.icon || '🏛️'} ${itemName(pt)}`;
  }
  if (aid === ATOM.REMNANT_BASE) return t('swd.remnant_bot');
  if (aid === ATOM.REMNANT_BASE + 1) return t('swd.remnant_top');
  if (aid >= ATOM.PAYMENT_BASE && aid < ATOM.CONFIRM) {
    const rm = RES_META[aid - ATOM.PAYMENT_BASE];
    return rm ? `${isZh() ? '万能产出抵扣' : 'Wildcard covers'}: ${rm.icon}${isZh() ? rm.zh : rm.en}` : t('swd.pay_plan', { n: aid - ATOM.PAYMENT_BASE + 1 });
  }
  if (aid === ATOM.CONFIRM) return t('swd.confirm');
  if (aid === ATOM.CONSPIRATOR_PLACE) return t('swd.consp_place');
  if (aid === ATOM.CONSPIRE) return t('swd.consp_draw');
  if (aid === ATOM.HIDDEN) return isZh() ? '秘密行动' : 'Hidden action';
  return `Action ${aid}`;
}

function nodePrompt(st, human, gs) {
  if (gs.is_terminal || st.is_terminal) {
    if (gs.winner >= 0) {
      const rKey = `swd.tr_${st.terminal_reason ?? 0}`;
      return t('swd.term_win', { who: seatLabel(gs.winner, human), reason: t(rKey) });
    }
    return t('swd.term_draw');
  }
  if (st.prefix) {
    return t('swd.prefix_hint', { p: st.prefix });
  }
  const { mask } = getModeFlags(st);
  if (st.node_kind === NK.PLAYER_TURN && mask < 3) {
    return t(`swd.nk_6_${mask}`);
  }
  const key = `swd.nk_${st.node_kind}`;
  const msg = t(key);
  return msg === key ? `Node #${st.node_kind}` : msg;
}

// ── Main Board Rendering ──────────────────────────────────────────────────
function renderBoard(container, gs, ctx) {
  hideHoverCard();
  container.innerHTML = '';
  if (!gs) return;
  const st = gs.state || gs;
  if (typeof st.age !== 'number' && !Array.isArray(st.players)) return;

  const human = ctx.state.humanPlayer;
  const opp = 1 - human;
  const canPlay = ctx.canPlay;
  const legalArr = canPlay && Array.isArray(gs.legal_actions) ? gs.legal_actions : [];
  const legal = new Set(legalArr);
  const renderedActions = new Set();
  const isTerm = !!(gs.is_terminal || st.is_terminal);
  const curP = gs.current_player;
  const hasPrefix = !!(st.prefix && st.prefix.length > 0);
  const myCoins = (st.players?.[human]?.coins ?? 0) + (st.players?.[human]?.astarte_coins ?? 0);
  const myDiscGain = computeDiscardGain(st, human);
  const { mask: modeMask, hasPantheon, hasAgora } = getModeFlags(st);
  const modeLbl = t(`swd.mode_${modeMask}`);
  document.title = `DinoBoard - ${t('swd.title')} · ${modeLbl}`;

  const root = document.createElement('div');
  root.className = 'swd-board-root';
  container.appendChild(root);

  // ── 1. Top Banner + Mode Badge + Wonder Cap + Discard Viewer ────────────
  const banner = document.createElement('div');
  let bCls = 'swd-banner';
  if (isTerm) bCls += ' is-done';
  else if (st.age === 0 || hasPrefix) bCls += ' is-setup';
  else if (curP === 0) bCls += ' turn-p0';
  else if (curP === 1) bCls += ' turn-p1';
  banner.className = bCls;

  const bLeft = document.createElement('div');
  bLeft.className = 'swd-banner-left';
  const ageLbl = t(`swd.age${Math.max(0, Math.min(3, st.age || 0))}`);
  const builtWnd = st.built_wonder_count ?? 0;
  bLeft.innerHTML =
    `<span class="swd-age-badge">${ageLbl}</span>` +
    `<span class="swd-mode-badge mode-${modeMask}">${modeLbl}</span>` +
    `<span class="swd-wonder-cap-badge${builtWnd >= 6 ? ' cap-warn' : ''}">🏛️ ${t('swd.wonder_cap', { n: builtWnd })}</span>` +
    (st.pending_turn_extra ? `<span class="swd-extra-badge">${t('swd.extra_turn')}</span>` : '') +
    `<span>${nodePrompt(st, human, gs)}</span>`;
  banner.appendChild(bLeft);

  const bRight = document.createElement('div');
  bRight.className = 'swd-banner-right';
  const discBtn = document.createElement('button');
  discBtn.type = 'button';
  discBtn.className = 'swd-banner-btn';
  discBtn.textContent = t('swd.view_discard', { n: (st.discard_buildings || []).length });
  discBtn.addEventListener('click', () => openDiscardModal(st));
  bRight.appendChild(discBtn);

  if (!isTerm && (curP === 0 || curP === 1)) {
    const pill = document.createElement('span');
    pill.className = `swd-seat-pill p${curP}`;
    pill.textContent = seatLabel(curP, human);
    bRight.appendChild(pill);
  }
  banner.appendChild(bRight);
  root.appendChild(banner);

  // ── 2. BGA Military Conflict Track + Progress Tokens + Divinity Decks ───
  const milPanel = document.createElement('div');
  milPanel.className = 'swd-panel';
  const startP = st.game_start_player ?? 0; // positive conflict_position favors startP
  const otherP = 1 - startP;

  const milEnds = document.createElement('div');
  milEnds.className = 'swd-mil-header-ends';
  milEnds.innerHTML =
    `<span class="swd-mil-end-left${otherP === 0 ? ' is-p0' : ''}">${t('swd.mil_win_l', { who: seatLabel(otherP, human) })}</span>` +
    `<span style="color:#475569;font-size:11px">⚔️ ${t('swd.mil_title')} (pos=${st.conflict_position ?? 0})</span>` +
    `<span class="swd-mil-end-right${startP === 1 ? ' is-p1' : ''}">${t('swd.mil_win_r', { who: seatLabel(startP, human) })}</span>`;
  milPanel.appendChild(milEnds);

  const milTrack = document.createElement('div');
  milTrack.className = 'swd-mil-track';
  const cPos = st.conflict_position ?? 0;
  const mPos = st.minerva_position ?? -99;
  const mToks = st.military_tokens || [0, 0, 0, 0]; // 0=avail, 1=discarded, 2=applied

  for (let pos = -9; pos <= 9; pos++) {
    const cell = document.createElement('div');
    const aid = ATOM.MINERVA_BASE + (pos + 9);
    const isLeg = canPlay && legal.has(aid);
    if (isLeg) renderedActions.add(aid);

    let zoneCls = 'zone-zero';
    if (Math.abs(pos) === 9) zoneCls = 'zone-cap';
    else if (pos < 0) zoneCls = otherP === 0 ? 'zone-left is-p0' : 'zone-left';
    else if (pos > 0) zoneCls = startP === 1 ? 'zone-right is-p1' : 'zone-right';

    cell.className = `swd-mil-cell ${zoneCls}` +
      (pos === cPos ? ' has-pawn' : '') +
      (pos === mPos ? ' has-minerva' : '') +
      (isLeg ? ' is-legal' : '');

    // Top text: pawn / minerva / crown / number
    let topStr = pos > 0 ? `+${pos}` : String(pos);
    if (pos === cPos) topStr = '⚔️';
    else if (pos === mPos) topStr = '🦉';
    else if (Math.abs(pos) === 9) topStr = '👑';

    // VP bracket label on key cells
    const dist = Math.abs(pos);
    let subHtml = '';
    if (pos === -7 || pos === 7) {
      const idx = pos < 0 ? 0 : 3;
      const avail = mToks[idx] === 0;
      const lootLbl = hasAgora ? t('swd.mil_tok_rm') : '-5🪙';
      subHtml = `<span class="swd-mil-loot${avail ? '' : ' spent'}">${lootLbl}</span>`;
    } else if (pos === -4 || pos === 4) {
      const idx = pos < 0 ? 1 : 2;
      const avail = mToks[idx] === 0;
      const lootLbl = hasAgora ? t('swd.mil_tok_place') : '-2🪙';
      subHtml = `<span class="swd-mil-loot${avail ? '' : ' spent'}">${lootLbl}</span>`;
    } else if (dist === 1 || dist === 2) {
      subHtml = `<span class="swd-mil-vp-tag">2VP</span>`;
    } else if (dist === 3 || dist === 5) {
      subHtml = `<span class="swd-mil-vp-tag">5VP</span>`;
    } else if (dist === 6 || dist === 8) {
      subHtml = `<span class="swd-mil-vp-tag">10VP</span>`;
    }

    cell.innerHTML = `<span>${topStr}</span>${subHtml}`;
    if (isLeg) cell.addEventListener('click', () => ctx.submitAction(aid));
    milTrack.appendChild(cell);
  }
  milPanel.appendChild(milTrack);

  // Progress Tokens + Colored Divinity Decks + Discard pill
  const progRow = document.createElement('div');
  progRow.className = 'swd-prog-strip';
  const progLbl = document.createElement('span');
  progLbl.style.fontSize = '11px';
  progLbl.style.fontWeight = '800';
  progLbl.style.color = '#065f46';
  progLbl.textContent = `🔬 ${t('swd.prog_title')}:`;
  progRow.appendChild(progLbl);

  for (const pt of (st.progress_board || [])) {
    const meta = PROGRESS[pt.id];
    const aid = toMaterialIndex(MK.PROGRESS, pt.id);
    const isLeg = canPlay && legal.has(aid);
    if (isLeg) renderedActions.add(aid);

    const chip = document.createElement('span');
    chip.className = 'swd-prog-chip' + (pt.locked ? ' locked' : '') + (isLeg ? ' is-legal' : '');
    const shTxt = PROG_SHORT[pt.id] ? (isZh() ? PROG_SHORT[pt.id][0] : PROG_SHORT[pt.id][1]) : '';
    chip.innerHTML =
      `<span>${meta ? `${meta.icon} ${itemName(meta)}` : `#${pt.id}`}${pt.locked ? ' 🔒' : ''}</span>` +
      (shTxt ? `<span class="swd-prog-short">${shTxt}</span>` : '');
    if (meta) {
      attachHover(chip, () => simpleHoverHtml(`${meta.icon} ${itemName(meta)}`, t('swd.prog_title'), itemDesc(meta), '#065f46'));
    }
    if (isLeg) chip.addEventListener('click', () => ctx.submitAction(aid));
    progRow.appendChild(chip);
  }

  // Right-aligned Divinity Deck Counters & Conspiracy Deck
  const dc = st.deck_counts || {};
  const decksBar = document.createElement('div');
  decksBar.className = 'swd-decks-bar';
  if (hasPantheon) {
    const divCounts = dc.divinity_decks || [0, 0, 0, 0, 0];
    for (let dIdx = 1; dIdx <= 5; dIdx++) {
      const pMeta = PANTHEON_TYPES[dIdx];
      const pill = document.createElement('span');
      pill.className = 'swd-deck-pill';
      pill.style.background = pMeta.bg;
      pill.style.borderColor = pMeta.color;
      pill.style.color = pMeta.color;
      pill.textContent = `${pMeta.icon}${divCounts[dIdx - 1] ?? 0}`;
      attachHover(pill, () => simpleHoverHtml(
        `${pMeta.icon} ${itemName(pMeta)}`,
        `${divCounts[dIdx - 1] ?? 0}`,
        isZh() ? `该神系神祇牌堆剩余 ${divCounts[dIdx - 1] ?? 0} 张。` : `${divCounts[dIdx - 1] ?? 0} Divinity cards left in this deck.`,
        pMeta.color,
      ));
      decksBar.appendChild(pill);
    }
  }
  if (hasAgora) {
    const cPill = document.createElement('span');
    cPill.className = 'swd-deck-pill';
    cPill.textContent = `🗡️${dc.conspiracy_deck ?? 0}`;
    decksBar.appendChild(cPill);
  }

  const dPill = document.createElement('span');
  dPill.className = 'swd-deck-pill clickable';
  dPill.textContent = `🗑️${dc.discard_count ?? 0}`;
  dPill.addEventListener('click', () => openDiscardModal(st));
  decksBar.appendChild(dPill);

  progRow.appendChild(decksBar);
  milPanel.appendChild(progRow);
  root.appendChild(milPanel);

  // ── 3. Pantheon (6 Shrines) + Agora Senate (3 Zones × 2 Chambers) ───────
  const tracksGrid = document.createElement('div');
  tracksGrid.className = 'swd-tracks-grid';
  if (!(hasPantheon && hasAgora)) tracksGrid.style.gridTemplateColumns = '1fr';
  if (hasPantheon || hasAgora) root.appendChild(tracksGrid);

  // Pantheon Panel
  if (hasPantheon) {
  const panPanel = document.createElement('div');
  panPanel.className = 'swd-panel';
  panPanel.innerHTML =
    `<div class="swd-panel-head"><span>🏛️ ${t('swd.pantheon_title')}</span>` +
    `<span class="swd-panel-sub">${t('swd.pantheon_sub')}</span></div>`;

  const panRow = document.createElement('div');
  panRow.className = 'swd-pantheon-row';
  for (const sh of (st.pantheon || [])) {
    const slotAid = ATOM.PANTHEON_SLOT_BASE + (sh.space - 1);
    const divAid = sh.present && sh.id > 0 ? toMaterialIndex(MK.DIVINITY, sh.id) : -1;
    const slotLegal = canPlay && legal.has(slotAid);
    const divLegal = canPlay && divAid >= 0 && legal.has(divAid);
    const clickAid = divLegal ? divAid : (slotLegal ? slotAid : -1);
    if (clickAid >= 0) renderedActions.add(clickAid);

    const pt = PANTHEON_TYPES[sh.div_type] || null;
    const divMeta = sh.id > 0 ? DIVINITIES[sh.id] : null;
    const el = document.createElement('div');
    el.className = 'swd-shrine' + (clickAid >= 0 ? ' is-legal' : '');
    if (pt) {
      el.style.borderColor = clickAid >= 0 ? '#f59e0b' : pt.color;
      el.style.background = pt.bg;
    }

    const myShCost = human === 0 ? sh.cost_p0 : sh.cost_p1;
    const oppShCost = human === 0 ? sh.cost_p1 : sh.cost_p0;
    const nameStr = divMeta && sh.face_up
      ? itemName(divMeta)
      : (sh.present && pt ? itemName(pt) : t('swd.shrine_empty'));
    const effStr = divMeta && sh.face_up
      ? (DIV_SHORT[divMeta.id] ? (isZh() ? DIV_SHORT[divMeta.id][0] : DIV_SHORT[divMeta.id][1]) : itemDesc(divMeta))
      : (sh.present ? t('swd.shrine_age2') : '');

    el.innerHTML =
      `<div class="swd-shrine-top"><span>#${sh.space}</span><span>${pt ? pt.icon : ''}</span></div>` +
      `<div><div class="swd-shrine-name">${nameStr}</div>` +
      (effStr ? `<div class="swd-shrine-eff">${effStr}</div>` : '') +
      `</div>` +
      `<div class="swd-shrine-costs">` +
      `<span class="swd-shrine-cost-me">${t('swd.me_prefix')}🪙${myShCost}</span>` +
      `<span class="swd-shrine-cost-opp">${t('swd.opp_prefix')}🪙${oppShCost}</span>` +
      `</div>`;

    if (divMeta && sh.face_up) {
      attachHover(el, () => simpleHoverHtml(
        `${pt ? pt.icon : '✨'} ${itemName(divMeta)}`,
        pt ? itemName(pt) : '',
        itemDesc(divMeta),
        pt ? pt.color : '#6b21a8',
        `<span>${t('swd.hc_my_cost')}: 🪙${myShCost}</span><span>${t('swd.hc_opp_cost')}: 🪙${oppShCost}</span>`,
      ));
    }
    if (clickAid >= 0) el.addEventListener('click', () => ctx.submitAction(clickAid));
    panRow.appendChild(el);
  }
  panPanel.appendChild(panRow);
  tracksGrid.appendChild(panPanel);
  }

  // Agora Senate Panel — Explicitly Grouped into Left / Center / Right Zones!
  if (hasAgora) {
  const senPanel = document.createElement('div');
  senPanel.className = 'swd-panel';
  const inf0 = st.senate_influence_p0 || [0, 0, 0, 0, 0, 0];
  const inf1 = st.senate_influence_p1 || [0, 0, 0, 0, 0, 0];
  let ctrl0 = 0, ctrl1 = 0;
  for (let c = 0; c < 6; c++) {
    if (inf0[c] > inf1[c]) ctrl0++;
    else if (inf1[c] > inf0[c]) ctrl1++;
  }
  senPanel.innerHTML =
    `<div class="swd-panel-head"><span>⚖️ ${t('swd.senate_title')}</span>` +
    `<span class="swd-panel-sub">${t('swd.senate_ctrl', { a: ctrl0, b: ctrl1 })}</span></div>`;

  const decByCh = [[], [], [], [], [], []];
  for (const dec of (st.senate_decrees || [])) {
    if (dec.chamber >= 1 && dec.chamber <= 6) decByCh[dec.chamber - 1].push(dec);
  }

  const zonesWrap = document.createElement('div');
  zonesWrap.className = 'swd-senate-zones';
  const zoneDefs = [
    { lbl: t('swd.zone_l'), chs: [0, 1] },
    { lbl: t('swd.zone_c'), chs: [2, 3] },
    { lbl: t('swd.zone_r'), chs: [4, 5] },
  ];

  for (const zd of zoneDefs) {
    const zBox = document.createElement('div');
    zBox.className = 'swd-senate-zone';
    zBox.innerHTML = `<div class="swd-senate-zone-lbl">${zd.lbl}</div>`;
    const pair = document.createElement('div');
    pair.className = 'swd-senate-pair';

    for (const c of zd.chs) {
      const chAid = ATOM.CHAMBER_BASE + c;
      const altAid = ATOM.CHAMBER_ALT_BASE + c;
      const chLegal = canPlay && legal.has(chAid);
      const altLegal = canPlay && legal.has(altAid);
      const bothLegal = chLegal && altLegal;
      const clickAid = !bothLegal ? (chLegal ? chAid : (altLegal ? altAid : -1)) : -1;
      if (chLegal) renderedActions.add(chAid);
      if (altLegal) renderedActions.add(altAid);

      const ctrl = inf0[c] > inf1[c] ? 0 : (inf1[c] > inf0[c] ? 1 : -1);
      const el = document.createElement('div');
      el.className = 'swd-chamber' +
        (ctrl === 0 ? ' ctrl-p0' : (ctrl === 1 ? ' ctrl-p1' : '')) +
        ((chLegal || altLegal) ? ' is-legal' : '');

      const crown = ctrl === 0 ? '🔵👑' : (ctrl === 1 ? '🔴👑' : '');
      const pips0 = Array.from({ length: Math.min(inf0[c], 5) }, () => '<span class="swd-cube-pip p0"></span>').join('');
      const pips1 = Array.from({ length: Math.min(inf1[c], 5) }, () => '<span class="swd-cube-pip p1"></span>').join('');

      el.innerHTML =
        `<div class="swd-chamber-head"><span>#${c + 1} ${crown}</span><span>${CHAMBER_VP[c]}VP</span></div>` +
        `<div class="swd-chamber-cubes-viz">` +
        `<div class="swd-cube-row"><span class="swd-cube-num p0">${isZh() ? '蓝' : 'B'}${inf0[c]}</span>${pips0}</div>` +
        `<div class="swd-cube-row"><span class="swd-cube-num p1">${isZh() ? '红' : 'R'}${inf1[c]}</span>${pips1}</div>` +
        `</div>`;

      for (const dec of decByCh[c]) {
        const dm = dec.id > 0 ? DECREES[dec.id] : null;
        const dAid = dec.id > 0 ? toMaterialIndex(MK.DECREE, dec.id) : -1;
        const dLeg = canPlay && dAid >= 0 && legal.has(dAid);
        if (dLeg) renderedActions.add(dAid);
        const tag = document.createElement('div');
        tag.className = 'swd-decree-tag' + (dec.face_up ? ' face-up' : '') + (dLeg ? ' is-legal' : '');
        tag.textContent = dm && dec.face_up
          ? (isZh() ? dm.shortZh : dm.shortEn)
          : t('swd.decree_hidden');
        if (dm && dec.face_up) {
          attachHover(tag, () => simpleHoverHtml(
            `📜 ${itemName(dm)}`,
            `#${c + 1}`,
            itemDesc(dm),
            '#b45309',
          ));
        }
        if (dLeg) {
          tag.addEventListener('click', (e) => {
            e.stopPropagation();
            ctx.submitAction(dAid);
          });
        }
        el.appendChild(tag);
      }

      if (bothLegal) {
        const acts = document.createElement('div');
        acts.className = 'swd-chamber-acts';
        const bPlace = document.createElement('button');
        bPlace.type = 'button';
        bPlace.className = 'swd-chamber-btn place';
        bPlace.textContent = isZh() ? '+放' : '+Place';
        bPlace.addEventListener('click', (e) => { e.stopPropagation(); ctx.submitAction(chAid); });
        const bMove = document.createElement('button');
        bMove.type = 'button';
        bMove.className = 'swd-chamber-btn move';
        bMove.textContent = isZh() ? '⇄移' : '⇄Move';
        bMove.addEventListener('click', (e) => { e.stopPropagation(); ctx.submitAction(altAid); });
        acts.appendChild(bPlace);
        acts.appendChild(bMove);
        el.appendChild(acts);
      } else if (clickAid >= 0) {
        el.addEventListener('click', () => ctx.submitAction(clickAid));
      }
      pair.appendChild(el);
    }
    zBox.appendChild(pair);
    zonesWrap.appendChild(zBox);
  }
  senPanel.appendChild(zonesWrap);
  tracksGrid.appendChild(senPanel);
  }

  // ── 4. Wonder Draft Panel OR Active Selection Panel ─────────────────────
  if (st.node_kind === NK.SELECT_WONDER && Array.isArray(st.wonders_draft) && st.wonders_draft.length > 0) {
    const panel = document.createElement('div');
    panel.className = 'swd-selection-panel';
    panel.innerHTML = `<div class="swd-sel-title">🏛️ ${t('swd.draft_wonders')}</div>`;
    const grid = document.createElement('div');
    grid.className = 'swd-sel-grid';
    for (const wid of st.wonders_draft) {
      const w = WONDERS[wid];
      const aid = toMaterialIndex(MK.WONDER, wid);
      const isLeg = canPlay && legal.has(aid);
      if (isLeg) renderedActions.add(aid);
      const card = document.createElement('div');
      card.className = 'swd-sel-card' + (isLeg ? ' is-legal' : '');
      card.innerHTML =
        `<div class="swd-sel-name">🏛️ ${itemName(w)}</div>` +
        `<div class="swd-sel-meta">${t('swd.hc_cost')}: ${formatCostIcons(w?.cost)}</div>` +
        `<div class="swd-sel-desc">${itemDesc(w)}</div>`;
      if (isLeg) card.addEventListener('click', () => ctx.submitAction(aid));
      grid.appendChild(card);
    }
    panel.appendChild(grid);
    root.appendChild(panel);
  }

  const selVisible = (st.selection || []).filter((s) => s.visible && s.id > 0);
  const legalDiscardOrBox = [];
  for (const bid of (st.discard_buildings || [])) {
    const aid = toMaterialIndex(MK.BUILDING, bid);
    if (canPlay && legal.has(aid)) legalDiscardOrBox.push({ kind: MK.BUILDING, id: bid, aid });
  }
  for (const bid of (st.box_known_buildings || [])) {
    const aid = toMaterialIndex(MK.BUILDING, bid);
    if (canPlay && legal.has(aid) && !legalDiscardOrBox.some((x) => x.aid === aid)) {
      legalDiscardOrBox.push({ kind: MK.BUILDING, id: bid, aid });
    }
  }

  if (selVisible.length > 0 || legalDiscardOrBox.length > 0) {
    const panel = document.createElement('div');
    panel.className = 'swd-selection-panel';
    panel.innerHTML = `<div class="swd-sel-title">✨ ${t('swd.sel_panel')}</div>`;
    const grid = document.createElement('div');
    grid.className = 'swd-sel-grid';

    const items = [
      ...selVisible.map((s) => ({ kind: s.kind, id: s.id, aid: toMaterialIndex(s.kind, s.id) })),
      ...legalDiscardOrBox,
    ];
    for (const it of items) {
      const isLeg = canPlay && legal.has(it.aid);
      if (isLeg) renderedActions.add(it.aid);
      let title = `#${it.id}`;
      let meta = '';
      let desc = '';
      if (it.kind === MK.DIVINITY) {
        const d = DIVINITIES[it.id];
        const pt = PANTHEON_TYPES[d?.ptype];
        title = `${pt ? pt.icon : '✨'} ${itemName(d)}`;
        meta = itemName(pt);
        desc = itemDesc(d);
      } else if (it.kind === MK.PROGRESS) {
        const p = PROGRESS[it.id];
        title = `${p?.icon || '🔬'} ${itemName(p)}`;
        desc = itemDesc(p);
      } else if (it.kind === MK.CONSPIRACY) {
        const c = CONSPIRACIES[it.id];
        title = `🗡️ ${itemName(c)}`;
        desc = itemDesc(c);
      } else if (it.kind === MK.BUILDING) {
        const b = BUILDINGS[it.id];
        title = itemName(b);
        meta = `${buildingTypeLabel(b)} · ${formatCostIcons(b?.cost)}`;
        desc = buildingDetailedDesc(b);
      } else if (it.kind === MK.WONDER) {
        const w = WONDERS[it.id];
        title = `🏛️ ${itemName(w)}`;
        meta = formatCostIcons(w?.cost);
        desc = itemDesc(w);
      }
      const card = document.createElement('div');
      card.className = 'swd-sel-card' + (isLeg ? ' is-legal' : '');
      card.innerHTML =
        `<div class="swd-sel-name">${title}</div>` +
        (meta ? `<div class="swd-sel-meta">${meta}</div>` : '') +
        (desc ? `<div class="swd-sel-desc">${desc}</div>` : '');
      if (isLeg) card.addEventListener('click', () => ctx.submitAction(it.aid));
      grid.appendChild(card);
    }
    panel.appendChild(grid);
    root.appendChild(panel);
  }

  // ── 5. BGA-Grade Age Pyramid (Wide Cards, Full Readable Info, Chains, Both Costs) ──
  const pyrCards = st.pyramid || [];
  if (pyrCards.length > 0) {
    const pyrWrap = document.createElement('div');
    pyrWrap.className = 'swd-pyramid-wrap';
    const stage = document.createElement('div');
    stage.className = 'swd-pyramid-stage';

    const displayAge = st.age === 0 ? 1 : (st.age || 1);
    const maxRow = pyrCards.reduce((m, c) => Math.max(m, c.row || 1), displayAge === 3 ? 7 : 5);
    const rowStep = maxRow >= 6 ? 58 : 68;
    const cardW = 138;
    const cardH = 92;
    const colStep = hasAgora ? 76 : 80;
    const centerCol = hasAgora ? 7 : 6;
    stage.style.height = `${(maxRow - 1) * rowStep + cardH + 6}px`;

    for (const pc of pyrCards) {
      const left = Math.round(536 - cardW / 2 + ((pc.col || 1) - centerCol) * colStep);
      const top = Math.round(((pc.row || 1) - 1) * rowStep);

      const cardEl = document.createElement('div');
      cardEl.style.left = `${left}px`;
      cardEl.style.top = `${top}px`;
      cardEl.style.zIndex = String(10 + (pc.row || 1));

      const slotAid = pc.slot_idx >= 0 ? ATOM.AGE_POS_BASE + pc.slot_idx : -1;
      const slotLegal = canPlay && slotAid >= 0 && legal.has(slotAid);

      if (!pc.face_up || pc.id <= 0) {
        cardEl.className = `swd-card is-facedown age-${pc.back_age || st.age}` + (slotLegal ? ' is-direct-legal' : '');
        const backLbl = pc.back_age === 5 ? (isZh() ? '🏛️ 参议员' : '🏛️ Senator')
          : (pc.back_age === 4 ? (isZh() ? '👑 行会' : '👑 Guild')
            : (pc.back_age === 6 ? (isZh() ? '⛩️ 神庙' : '⛩️ Temple') : `Age ${pc.back_age || st.age}`));
        cardEl.innerHTML = `<div style="font-size:12px;font-weight:800">${backLbl}</div><div style="font-size:10px;opacity:.78">${t('swd.hidden_card')}</div>`;
        if (slotLegal) {
          renderedActions.add(slotAid);
          cardEl.addEventListener('click', () => ctx.submitAction(slotAid));
        }
      } else {
        const bd = BUILDINGS[pc.id];
        const bt = BT_META[bd?.type] || BT_META[3];
        const buildAid = toMaterialIndex(MK.BUILDING, pc.id);
        const discAid = ATOM.DISCARD_BASE + (pc.id - 1);
        const wndAid = ATOM.WONDER_MAT_BASE + (pc.id - 1);
        const conspAid = ATOM.CONSP_MAT_BASE + (pc.id - 1);

        const canBuild = canPlay && legal.has(buildAid);
        const canDisc = canPlay && legal.has(discAid);
        const canWnd = canPlay && legal.has(wndAid);
        const canConsp = canPlay && legal.has(conspAid);
        const anyBtn = canBuild || canDisc || canWnd || canConsp;

        cardEl.className = 'swd-card' +
          (pc.exposed ? ' is-exposed' : ' is-covered') +
          (slotLegal && !anyBtn ? ' is-direct-legal' : '');

        const myCost = human === 0 ? pc.cost_p0 : pc.cost_p1;
        const myChain = human === 0 ? pc.chain_p0 : pc.chain_p1;
        const oppCost = human === 0 ? pc.cost_p1 : pc.cost_p0;
        const oppChain = human === 0 ? pc.chain_p1 : pc.chain_p0;

        attachHover(cardEl, () => buildingHoverHtml(bd, { myCost, myChain, oppCost, oppChain }));

        // Your actual cost badge
        let costCls = 'swd-cost-pill';
        let costTxt = '';
        if (myChain) { costCls += ' chain'; costTxt = t('swd.chain'); }
        else if (myCost === 0) { costCls += ' free'; costTxt = t('swd.free'); }
        else if (myCost > 0) {
          if (myCost > myCoins) costCls += ' cant';
          costTxt = `🪙${myCost}`;
        }

        const head = document.createElement('div');
        head.className = `swd-card-head ${bt.cls}`;
        head.innerHTML = `<span class="swd-card-name">${itemName(bd)}</span><span class="${costCls}">${costTxt}</span>`;
        cardEl.appendChild(head);

        // Card Body: Big Effect + Raw Cost + Chain tag + Opponent Cost
        const body = document.createElement('div');
        body.className = 'swd-card-body';

        let chainTagHtml = '';
        if (bd?.link > 0 && BUILDINGS[bd.link]) {
          chainTagHtml = `<span class="swd-chain-tag">${t('swd.chain_from', { name: itemName(BUILDINGS[bd.link]) })}</span>`;
        } else if (CHAINS_TO[bd?.id]?.length) {
          chainTagHtml = `<span class="swd-chain-tag">${t('swd.chain_to', { name: itemName(BUILDINGS[CHAINS_TO[bd.id][0]]) })}</span>`;
        } else {
          chainTagHtml = '<span></span>';
        }
        const oppCostTxt = oppChain ? `${t('swd.opp_prefix')}🔗`
          : (oppCost === 0 ? `${t('swd.opp_prefix')}免` : (oppCost > 0 ? `${t('swd.opp_prefix')}🪙${oppCost}` : ''));

        body.innerHTML =
          `<div class="swd-card-eff-row">` +
          `<span class="swd-card-eff">${buildingShortEffect(bd)}</span>` +
          `<span class="swd-card-rawcost">${formatCostIcons(bd?.cost)}</span>` +
          `</div>` +
          `<div class="swd-card-sub-row">` +
          `${chainTagHtml}` +
          (oppCostTxt ? `<span class="swd-opp-cost">${oppCostTxt}</span>` : '') +
          `</div>`;
        cardEl.appendChild(body);

        if (anyBtn) {
          const actBar = document.createElement('div');
          actBar.className = 'swd-card-actions';
          const addBtn = (lbl, cls, aid) => {
            renderedActions.add(aid);
            const b = document.createElement('button');
            b.type = 'button';
            b.className = `swd-mini-btn ${cls}`;
            b.textContent = lbl;
            b.addEventListener('click', (e) => {
              e.stopPropagation();
              hideHoverCard();
              ctx.submitAction(aid);
            });
            actBar.appendChild(b);
          };
          if (canBuild) addBtn(t('swd.btn_build'), 'build', buildAid);
          if (canDisc) addBtn(t('swd.btn_discard', { c: myDiscGain }), 'discard', discAid);
          if (canWnd) addBtn(t('swd.btn_wonder'), 'wonder', wndAid);
          if (canConsp) addBtn(t('swd.btn_consp'), 'consp', conspAid);
          cardEl.appendChild(actBar);
        } else if (slotLegal) {
          renderedActions.add(slotAid);
          cardEl.addEventListener('click', () => ctx.submitAction(slotAid));
        }
      }

      // Pin Mythology / Offering tokens visibly on top-right
      if (pc.myth_type > 0 && PANTHEON_TYPES[pc.myth_type]) {
        const pt = PANTHEON_TYPES[pc.myth_type];
        const pin = document.createElement('span');
        pin.className = 'swd-token-pin';
        pin.style.background = pt.bg;
        pin.style.borderColor = pt.color;
        pin.style.color = pt.color;
        pin.textContent = `${pt.icon}${isZh() ? pt.zh.slice(0, 2) : pt.en.slice(0, 3)}`;
        cardEl.appendChild(pin);
      } else if (pc.has_offering) {
        const pin = document.createElement('span');
        pin.className = 'swd-token-pin';
        pin.textContent = pc.offering_discount > 0 ? `🎁-${pc.offering_discount}🪙` : '🎁';
        cardEl.appendChild(pin);
      }

      stage.appendChild(cardEl);
    }

    pyrWrap.appendChild(stage);
    root.appendChild(pyrWrap);
  }

  // ── 6. Contextual Action Tray (All special / multi-step sub-choices) ────
  const trayActions = legalArr.filter((aid) => {
    if (renderedActions.has(aid)) return false;
    if (aid >= ATOM.START_PLAYER_BASE) return true;
    return st.node_kind !== NK.PLAYER_TURN || hasPrefix || st.may_trigger_prepared_conspiracy;
  });

  if (canPlay && trayActions.length > 0) {
    const tray = document.createElement('div');
    tray.className = 'swd-action-tray';
    const lbl = document.createElement('span');
    lbl.className = 'swd-tray-label';
    lbl.textContent = t('swd.action_tray');
    tray.appendChild(lbl);

    for (const aid of trayActions) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'swd-act-btn' +
        (aid === ATOM.CONFIRM ? ' primary' : (aid === ATOM.CONSPIRE || aid === ATOM.CONSPIRATOR_PLACE ? ' accent' : ''));
      btn.textContent = describeAtom(aid, human, st.node_kind);
      btn.addEventListener('click', () => ctx.submitAction(aid));
      tray.appendChild(btn);
    }
    root.insertBefore(tray, root.children[1] || null);
  }
}

// ── Player Area: BGA Dual Empires with Trade Prices, 7-Column City & Full Wonders ──
function renderPlayerArea(container, gs, ctx) {
  container.innerHTML = '';
  if (!gs) return;
  const st = gs.state || gs;
  if (!Array.isArray(st.players)) return;

  const human = ctx.state.humanPlayer;
  const opp = 1 - human;
  const canPlay = ctx.canPlay;
  const legal = new Set(canPlay && Array.isArray(gs.legal_actions) ? gs.legal_actions : []);
  const isTerm = !!(gs.is_terminal || st.is_terminal);
  const revealOpp = isTerm || ctx.revealHidden;
  const builtWndTotal = st.built_wonder_count ?? 0;
  const { hasPantheon, hasAgora } = getModeFlags(st);

  const root = document.createElement('div');
  root.className = 'swd-player-root';
  container.appendChild(root);

  const grid = document.createElement('div');
  grid.className = 'swd-empires-grid';
  root.appendChild(grid);

  for (const p of [human, opp]) {
    const pd = st.players[p] || {};
    const emp = document.createElement('div');
    emp.className = `swd-empire is-p${p}` + (!isTerm && gs.current_player === p ? ' is-active' : '');
    emp.dataset.player = String(p);

    const pCoinsTotal = (pd.coins ?? 0) + (pd.astarte_coins ?? 0);
    const discGain = computeDiscardGain(st, p);
    const chCtrl = (pd.senate_influence || []).reduce((acc, v, i) => {
      const ov = (st.players[1 - p]?.senate_influence || [])[i] || 0;
      return acc + (v > ov ? 1 : 0);
    }, 0);

    // 1. Header + Key Stats
    const head = document.createElement('div');
    head.className = 'swd-emp-head';
    const title = document.createElement('div');
    title.className = 'swd-emp-title';
    title.textContent = seatLabel(p, human);
    head.appendChild(title);

    const stats = document.createElement('div');
    stats.className = 'swd-emp-stats';
    const astStr = (pd.astarte_coins || 0) > 0 ? ` (+${pd.astarte_coins})` : '';
    stats.innerHTML =
      `<span class="swd-stat-chip vp" data-vp="${p}">⭐ ${pd.score ?? 0}</span>` +
      `<span class="swd-stat-chip coin">🪙 ${pd.coins ?? 0}${astStr}</span>` +
      `<span class="swd-stat-chip sci">🧪 ${pd.distinct_science ?? 0}/6</span>` +
      (hasAgora ? `<span class="swd-stat-chip">🏛️ ${chCtrl}/6 (${pd.senate_reserve ?? 0})</span>` : '') +
      `<span class="swd-stat-chip disc">${t('swd.disc_gain', { c: discGain })}</span>`;
    head.appendChild(stats);
    emp.appendChild(head);

    // 2. Resource Production + Bank Trade Prices + Science Symbols Visual Bar
    const econRow = document.createElement('div');
    econRow.className = 'swd-economy-row';

    const resGrid = document.createElement('div');
    resGrid.className = 'swd-res-grid';
    const prod = pd.produced || [0, 0, 0, 0, 0];
    const buyPrices = computeTradePrices(st, p);
    for (let r = 1; r <= 5; r++) {
      const bp = buyPrices[r];
      const bpCls = bp === 1 ? ' cheap' : (bp >= 4 ? ' pricey' : '');
      const pill = document.createElement('span');
      pill.className = 'swd-res-pill';
      pill.innerHTML =
        `<span>${RES_META[r].icon}${prod[r - 1] || 0}</span>` +
        `<span class="swd-res-buy${bpCls}">${t('swd.buy_lbl', { c: bp })}</span>`;
      resGrid.appendChild(pill);
    }
    const chRes = computeChoiceResources(pd);
    if (chRes.rawChoice > 0) {
      const sp = document.createElement('span');
      sp.className = 'swd-res-pill';
      sp.textContent = `🧱/🪵/🪨×${chRes.rawChoice}`;
      resGrid.appendChild(sp);
    }
    if (chRes.gdsChoice > 0) {
      const sp = document.createElement('span');
      sp.className = 'swd-res-pill';
      sp.textContent = `🧪/📜×${chRes.gdsChoice}`;
      resGrid.appendChild(sp);
    }
    econRow.appendChild(resGrid);

    // Science symbol badges
    const sciCounts = computeScienceCounts(st, p);
    const sciEntries = Object.entries(sciCounts);
    if (sciEntries.length > 0) {
      const sciBar = document.createElement('div');
      sciBar.className = 'swd-sci-row';
      for (const [sidStr, cnt] of sciEntries) {
        const sm = SCI_META[Number(sidStr)];
        if (!sm) continue;
        const sb = document.createElement('span');
        sb.className = 'swd-sci-badge' + (cnt >= 2 ? ' pair' : '');
        sb.textContent = `${sm.icon}${cnt > 1 ? '×' + cnt : ''}`;
        attachHover(sb, () => simpleHoverHtml(`${sm.icon} ${isZh() ? sm.zh : sm.en}`, `×${cnt}`, isZh() ? '集齐 6 种不同科技符号即获科技胜利；集齐 1 对可任选 1 枚进展标记。' : '6 distinct symbols = Scientific Victory; pair = choose 1 Progress token.', '#15803d'));
        sciBar.appendChild(sb);
      }
      econRow.appendChild(sciBar);
    }
    emp.appendChild(econRow);

    // 3. 4 Wonders (Full visible Cost + Status + Effect!)
    const wRow = document.createElement('div');
    wRow.className = 'swd-wonders-row';
    for (const wm of (pd.wonders || [])) {
      const w = WONDERS[wm.id];
      const aid = toMaterialIndex(MK.WONDER, wm.id);
      const isLeg = canPlay && legal.has(aid);
      const capLocked = !wm.constructed && builtWndTotal >= 7;

      const wEl = document.createElement('div');
      wEl.className = 'swd-wonder-mini' +
        (wm.constructed ? ' built' : '') +
        (capLocked ? ' locked-cap' : '') +
        (isLeg ? ' is-legal' : '');

      let stCls = 'swd-wonder-status';
      let stTxt = t('swd.built');
      if (!wm.constructed) {
        if (capLocked) {
          stTxt = t('swd.cap_locked');
        } else {
          const wc = wm.cost ?? -1;
          stTxt = wc === 0 ? t('swd.free') : (wc > 0 ? `🪙${wc}` : t('swd.unbuilt'));
          if (wc >= 0) stCls += wc <= pCoinsTotal ? ' affordable' : ' cant';
        }
      }

      wEl.innerHTML =
        `<div class="swd-wonder-top">` +
        `<span class="swd-wonder-mini-name">🏛️ ${itemName(w)}</span>` +
        `<span class="${stCls}">${stTxt}</span>` +
        `</div>` +
        `<div class="swd-wonder-mini-desc"><strong>${formatCostIcons(w?.cost)}</strong> · ${itemDesc(w)}</div>`;

      attachHover(wEl, () => simpleHoverHtml(
        `🏛️ ${itemName(w)}`,
        stTxt,
        itemDesc(w),
        wm.constructed ? '#ca8a04' : '#334155',
        `<span>${t('swd.hc_cost')}: ${formatCostIcons(w?.cost)}</span><span>${wm.constructed ? t('swd.built') : `🪙${wm.cost ?? '?'}`}</span>`,
      ));
      if (isLeg) wEl.addEventListener('click', () => ctx.submitAction(aid));
      wRow.appendChild(wEl);
    }
    emp.appendChild(wRow);

    // 4. BGA 7-Column Color-Grouped Built City
    if ((pd.buildings || []).length > 0) {
      const colGroups = [
        [1],    // Brown
        [2],    // Grey
        [5],    // Yellow
        [4],    // Green
        [6],    // Red
        [3],    // Blue
        [7, 8], // Purple + Senators
      ];
      const cityCols = document.createElement('div');
      cityCols.className = 'swd-city-cols';

      for (const types of colGroups) {
        const list = pd.buildings.filter((bm) => types.includes(BUILDINGS[bm.id]?.type));
        if (list.length === 0) continue;
        const col = document.createElement('div');
        col.className = 'swd-city-col';
        for (const bm of list) {
          const bd = BUILDINGS[bm.id];
          const bt = BT_META[bd?.type] || BT_META[3];
          const aid = toMaterialIndex(MK.BUILDING, bm.id);
          const isLeg = canPlay && legal.has(aid);
          const card = document.createElement('div');
          card.className = `swd-city-card ${bt.cls}` + (isLeg ? ' is-legal' : '');
          card.innerHTML =
            `<span class="swd-city-card-name">${itemName(bd)}${bm.snake_marked ? ' 🐍' : ''}</span>` +
            `<span class="swd-city-card-eff">${buildingShortEffect(bd)}</span>`;
          attachHover(card, () => buildingHoverHtml(bd));
          if (isLeg) card.addEventListener('click', () => ctx.submitAction(aid));
          col.appendChild(card);
        }
        cityCols.appendChild(col);
      }
      emp.appendChild(cityCols);
    }

    // 5. Progress + Divinities + Mythology + Offerings + Conspiracies
    const extras = document.createElement('div');
    extras.className = 'swd-chips-wrap';

    for (const pr of (pd.progress || [])) {
      const pm = PROGRESS[pr.id];
      const shTxt = PROG_SHORT[pr.id] ? (isZh() ? PROG_SHORT[pr.id][0] : PROG_SHORT[pr.id][1]) : '';
      const chip = document.createElement('span');
      chip.className = 'swd-extra-chip prog';
      chip.textContent = `${pm?.icon || '🔬'} ${itemName(pm)}${shTxt ? ` (${shTxt})` : ''}`;
      if (pm) attachHover(chip, () => simpleHoverHtml(`${pm.icon} ${itemName(pm)}`, t('swd.prog_title'), itemDesc(pm), '#065f46'));
      extras.appendChild(chip);
    }
    for (const did of (pd.divinities || [])) {
      const dm = DIVINITIES[did];
      const pt = PANTHEON_TYPES[dm?.ptype];
      const extraAst = (did === 4 && (pd.astarte_coins || 0) > 0) ? ` [🪙${pd.astarte_coins}]` : '';
      const chip = document.createElement('span');
      chip.className = 'swd-extra-chip div';
      chip.textContent = `${pt ? pt.icon : '✨'} ${itemName(dm)}${extraAst}`;
      if (dm) attachHover(chip, () => simpleHoverHtml(`${pt ? pt.icon : '✨'} ${itemName(dm)}`, itemName(pt), itemDesc(dm), pt ? pt.color : '#6b21a8'));
      extras.appendChild(chip);
    }
    for (const myth of (pd.mythology || [])) {
      const pt = PANTHEON_TYPES[myth.type];
      if (!pt) continue;
      const chip = document.createElement('span');
      chip.className = 'swd-extra-chip myth';
      chip.style.background = pt.bg;
      chip.style.borderColor = pt.color;
      chip.style.color = pt.color;
      chip.textContent = `${pt.icon} ${itemName(pt)}`;
      attachHover(chip, () => simpleHoverHtml(`${pt.icon} ${itemName(pt)}`, isZh() ? '神话标记' : 'Mythology', isZh() ? '可用于时代三对应神系「大神庙」免费连锁建造；若有「神秘主义」每枚+2分。' : 'Chains free into matching Grand Temple in Age III; +2 VP each with Mysticism.', pt.color));
      extras.appendChild(chip);
    }
    for (const off of (pd.offerings || [])) {
      const chip = document.createElement('span');
      chip.className = 'swd-extra-chip';
      chip.textContent = off.discount > 0 ? `🎁 -${off.discount}🪙` : '🎁';
      attachHover(chip, () => simpleHoverHtml('🎁 供奉标记', off.discount > 0 ? `-${off.discount}🪙` : '', isZh() ? '激活神祇时可消耗以减免对应金币费用；若有「神秘主义」终局+2分。' : 'Spend to discount Divinity activation; +2 VP each with Mysticism.', '#b45309'));
      extras.appendChild(chip);
    }
    for (const cm of (pd.conspiracies || [])) {
      const show = (cm.visible || p === human || revealOpp) && cm.id > 0;
      const meta = show ? CONSPIRACIES[cm.id] : null;
      const aid = show ? toMaterialIndex(MK.CONSPIRACY, cm.id) : -1;
      const isLeg = canPlay && aid >= 0 && legal.has(aid);
      const chip = document.createElement('span');
      chip.className = 'swd-extra-chip consp' + (cm.prepared ? ' prepared' : '') + (isLeg ? ' is-legal' : '');
      const stTxt = cm.triggered ? t('swd.triggered') : (cm.prepared ? t('swd.prepared') : (isZh() ? '未准备' : 'Unprep'));
      chip.textContent = `🗡️ ${meta ? itemName(meta) : t('swd.hidden_consp')} · ${stTxt}`;
      if (meta) {
        attachHover(chip, () => simpleHoverHtml(`🗡️ ${itemName(meta)}`, stTxt, itemDesc(meta), '#1e293b'));
      }
      if (isLeg) chip.addEventListener('click', () => ctx.submitAction(aid));
      extras.appendChild(chip);
    }
    if (extras.children.length > 0) emp.appendChild(extras);

    // 6. 10-Category Live Score Breakdown Pills
    const sc = pd.score_cats || [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const labels = isZh() ? SCORE_CAT_ZH : SCORE_CAT_EN;
    const bdLine = document.createElement('div');
    bdLine.className = 'swd-score-bd';
    for (let i = 0; i < 10; i++) {
      const v = sc[i] ?? 0;
      if (i === 4 && !hasPantheon && v === 0) continue;
      if (i === 9 && !hasAgora && v === 0) continue;
      const pill = document.createElement('span');
      pill.className = 'swd-bd-pill' + (v > 0 ? ' nonzero' : '');
      pill.textContent = `${labels[i]} ${v}`;
      bdLine.appendChild(pill);
    }
    emp.appendChild(bdLine);

    grid.appendChild(emp);
  }
}

// ── Animations & Move Formatting ──────────────────────────────────────────
function describeTransition(prev, next) {
  const pSt = prev && (prev.state || prev);
  const nSt = next && (next.state || next);
  if (!pSt || !nSt || !Array.isArray(pSt.scores) || !Array.isArray(nSt.scores)) return null;
  const actor = prev.current_player;
  const diff = (nSt.scores[actor] ?? 0) - (pSt.scores[actor] ?? 0);
  if (diff > 0) {
    return [{
      type: 'popup',
      target: `[data-vp="${actor}"]`,
      content: `+${diff} VP`,
      className: 'popup-bonus',
      duration: 800,
    }];
  }
  return null;
}

function formatMove(info, aid) {
  if (typeof aid === 'number') return describeAtom(aid, 0);
  if (info && typeof info.action_id === 'number') return describeAtom(info.action_id, 0);
  return info?.name || t('replay.action_unknown', { id: aid });
}

createApp({
  gameId: 'sevenwondersduel',
  gameTitle: t('swd.title'),
  gameIntro: t('swd.intro'),
  players: { min: 2, max: 2 },
  variants: [
    { id: 'sevenwondersduel', label: t('swd.mode_3') },
    { id: 'sevenwondersduel_base', label: t('swd.mode_0') },
    { id: 'sevenwondersduel_pantheon', label: t('swd.mode_1') },
    { id: 'sevenwondersduel_agora', label: t('swd.mode_2') },
    { id: 'sevenwondersduel_mix', label: t('swd.mode_mix') },
  ],
  defaultVariant: 'sevenwondersduel',
  renderBoard,
  renderPlayerArea,
  describeTransition,
  formatOpponentMove: formatMove,
  formatSuggestedMove: formatMove,
  getPlayerSymbol: (idx) => t('swd.p' + idx),
  defaultSeat: '0',
  showWinrateDefault: true,
});
