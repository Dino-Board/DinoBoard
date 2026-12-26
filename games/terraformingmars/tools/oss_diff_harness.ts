import * as fs from 'fs';
import * as path from 'path';
import {spawn, ChildProcessWithoutNullStreams} from 'child_process';
import {setTestDatabase, setTestGameLoader} from '/tmp/tm_oss_ref/terraforming-mars/tests/testing/setup';
import {InMemoryDatabase} from '/tmp/tm_oss_ref/terraforming-mars/tests/testing/InMemoryDatabase';
import {Game} from '/tmp/tm_oss_ref/terraforming-mars/src/server/Game';
import {Player} from '/tmp/tm_oss_ref/terraforming-mars/src/server/Player';
import {BoardName} from '/tmp/tm_oss_ref/terraforming-mars/src/common/boards/BoardName';
import {DEFAULT_EXPANSIONS} from '/tmp/tm_oss_ref/terraforming-mars/src/common/cards/GameModule';
import {Phase} from '/tmp/tm_oss_ref/terraforming-mars/src/common/Phase';
import {SeededRandom} from '/tmp/tm_oss_ref/terraforming-mars/src/common/utils/Random';
import {Payment} from '/tmp/tm_oss_ref/terraforming-mars/src/common/inputs/Payment';
import {PlayerInput} from '/tmp/tm_oss_ref/terraforming-mars/src/server/PlayerInput';
import {InputResponse} from '/tmp/tm_oss_ref/terraforming-mars/src/common/inputs/InputResponse';
import {SelectInitialCards} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectInitialCards';
import {SelectCard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectCard';
import {SelectProjectCardToPlay} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectProjectCardToPlay';
import {SelectStandardProjectToPlay} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectStandardProjectToPlay';
import {SelectSpace} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectSpace';
import {SelectPlayer} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectPlayer';
import {SelectAmount} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectAmount';
import {SelectPayment} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectPayment';
import {SelectProductionToLose} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectProductionToLose';
import {SelectResource} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectResource';
import {OrOptions} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/OrOptions';
import {AndOptions} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/AndOptions';
import {SelectOption} from '/tmp/tm_oss_ref/terraforming-mars/src/server/inputs/SelectOption';
import {TileType} from '/tmp/tm_oss_ref/terraforming-mars/src/common/TileType';
import {CardName} from '/tmp/tm_oss_ref/terraforming-mars/src/common/cards/CardName';
import {CardType} from '/tmp/tm_oss_ref/terraforming-mars/src/common/cards/CardType';
import {Tag} from '/tmp/tm_oss_ref/terraforming-mars/src/common/cards/Tag';
import {SpaceBonus} from '/tmp/tm_oss_ref/terraforming-mars/src/common/boards/SpaceBonus';
import {IPlayer} from '/tmp/tm_oss_ref/terraforming-mars/src/server/IPlayer';
import {IProjectCard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/IProjectCard';

// Action ID constants matching tm_state.h (kNumActions = 1360)
const ACT = {
  PASS: 0,
  SKIP_SECOND: 1,
  DONE: 2,
  DECLINE: 3,
  HEAT_TO_TEMP: 4,
  PLANT_TO_GREENERY: 5,
  STAN_BASE: 6,
  STAN_SELL_PATENTS: 6,
  STAN_POWER_PLANT: 7,
  STAN_ASTEROID: 8,
  STAN_AQUIFER: 9,
  STAN_GREENERY: 10,
  STAN_CITY: 11,
  PAY_STEEL: 14,
  PAY_TITANIUM: 15,
  PAY_HEAT: 16,
  PAY_MICROBE: 17,
  PAY_CONFIRM_MC: 18,
  MILESTONE_BASE: 21,
  AWARD_BASE: 26,
  BRANCH_BASE: 31,
  TARGET_PLAYER_BASE: 37,
  SELECT_AMOUNT_BASE: 42,
  HEX_BASE: 73,
  CORP_BASE: 137,
  PRELUDE_BASE: 155,
  ACQUIRE_CARD_BASE: 190,
  PLAY_CARD_BASE: 405,
  DISCARD_CARD_BASE: 620,
  TARGET_CARD_BASE: 835,
  ACTIVATE_CARD_BASE: 1050,
  ACTIVATE_CORP_BASE: 1265,
};

const PHASE = {
  SETUP_CORP: 0,
  SETUP_PRELUDE: 1,
  SETUP_KEEP: 2,
  PLAY_PRELUDE: 3,
  DRAFT_PICK: 4,
  BUY_CARDS: 5,
  MAIN: 6,
  PAY: 7,
  CHOOSE_BRANCH: 8,
  SELECT_HEX: 9,
  SELECT_PLAYER: 10,
  SELECT_CARD_RES: 11,
  DISCARD_HAND: 12,
  SELL_PATENTS: 13,
  SELECT_AMOUNT: 14,
  SELECT_LOWEST_PROD: 15,
  LAST_FOREST: 16,
  GAME_OVER: 17,
};

const MAP_BOARDS: BoardName[] = [
  BoardName.THARSIS,
  BoardName.ELYSIUM,
  BoardName.HELLAS,
  BoardName.VASTITAS_BOREALIS,
];

const STAN_NAMES: Record<number, string> = {
  0: CardName.SELL_PATENTS_STANDARD_PROJECT,
  1: CardName.POWER_PLANT_STANDARD_PROJECT,
  2: CardName.ASTEROID_STANDARD_PROJECT,
  3: CardName.AQUIFER_STANDARD_PROJECT,
  4: CardName.GREENERY_STANDARD_PROJECT,
  5: CardName.CITY_STANDARD_PROJECT,
};
const NAME_TO_STAN: Record<string, number> = Object.fromEntries(
  Object.entries(STAN_NAMES).map(([k, v]) => [v, Number(k)]),
);

// OSS TileType -> C++ TMTileType
const OSS_TILE_TO_CPP: Record<number, number> = {
  [TileType.GREENERY]: 2,
  [TileType.OCEAN]: 1,
  [TileType.CITY]: 3,
  [TileType.CAPITAL]: 4,
  [TileType.COMMERCIAL_DISTRICT]: 5,
  [TileType.ECOLOGICAL_ZONE]: 6,
  [TileType.INDUSTRIAL_CENTER]: 7,
  [TileType.LAVA_FLOWS]: 8,
  [TileType.MINING_AREA]: 9,
  [TileType.MINING_RIGHTS]: 10,
  [TileType.MOHOLE_AREA]: 11,
  [TileType.NATURAL_PRESERVE]: 12,
  [TileType.NUCLEAR_ZONE]: 13,
  [TileType.RESTRICTED_AREA]: 14,
};

const MANIFEST_PATH = '/home/administrator/DinoBoard/games/terraformingmars/tools/card_map_manifest.json';
const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));

const MAP_MILESTONES: string[][] = manifest.maps.map((mp: any) => mp.milestones.map((x: any) => x.name));
const MAP_AWARDS: string[][] = manifest.maps.map((mp: any) => mp.awards.map((x: any) => x.name));

function matchMilestoneIdx(mapId: number, title: string): number {
  const names = MAP_MILESTONES[mapId] ?? MAP_MILESTONES[0];
  return names.findIndex((n) => n === title || (n === 'Spacefarer' && title === 'V. Spacefarer'));
}

function matchAwardIdx(mapId: number, title: string): number {
  const names = MAP_AWARDS[mapId] ?? MAP_AWARDS[0];
  return names.findIndex((n) => title.includes(n) || (n === 'Eccentric' && title.includes('Excentric')));
}

const nameToCardId = new Map<string, number>();
const cardIdToName: string[] = [];
for (const c of manifest.project_cards) {
  nameToCardId.set(c.name, c.card_id);
  cardIdToName[c.card_id] = c.name;
}

const nameToPreludeId = new Map<string, number>();
const preludeIdToName: string[] = [];
for (const p of manifest.prelude_cards) {
  nameToPreludeId.set(p.name, p.prelude_id);
  preludeIdToName[p.prelude_id] = p.name;
}

const nameToCorpId = new Map<string, number>();
const corpIdToName: string[] = [];
for (const c of manifest.corporations) {
  nameToCorpId.set(c.name, c.corp_id);
  corpIdToName[c.corp_id] = c.name;
}

const spaceIdToHexId = new Map<string, number>();
const hexIdToSpaceId: string[] = [];
for (const h of manifest.tharsis_hexes) {
  if (h.oss_space_id) {
    spaceIdToHexId.set(h.oss_space_id, h.hex_id);
  }
  hexIdToSpaceId[h.hex_id] = h.oss_space_id || '';
}

function getCardId(name: string): number {
  const id = nameToCardId.get(name);
  if (id === undefined) throw new Error(`Unknown project card: ${name}`);
  return id;
}

function getPreludeId(name: string): number {
  const id = nameToPreludeId.get(name);
  if (id === undefined) throw new Error(`Unknown prelude card: ${name}`);
  return id;
}

function getCorpId(name: string): number {
  const id = nameToCorpId.get(name);
  if (id === undefined) throw new Error(`Unknown corp: ${name}`);
  return id;
}

function getHexId(spaceId: string): number {
  const id = spaceIdToHexId.get(spaceId);
  if (id === undefined) throw new Error(`Unknown spaceId: ${spaceId}`);
  return id;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randInt(rng: () => number, n: number): number {
  return Math.floor(rng() * n);
}

function pickRandom<T>(rng: () => number, arr: T[]): T {
  return arr[randInt(rng, arr.length)];
}
interface CppPlayer {
  corp: number;
  tr: number;
  passed: boolean;
  res: number[];
  prod: number[];
  tags: number[];
  event_count: number;
  hand: number[];
  played: number[];
  played_preludes: number[];
  prelude_hand: number[];
  prelude_peek: number[];
  draft_pool: number[];
  draft_kept: number[];
  draw_peek: number[];
  card_res: Record<string, number>;
}

interface CppQuery {
  ok: boolean;
  error?: string;
  map_id: number;
  phase: number;
  phase_name: string;
  gen: number;
  current_player: number;
  first_player: number;
  action_step: number;
  game_over: boolean;
  temp: number;
  oxy: number;
  oceans: number;
  deck_size: number;
  discard_size: number;
  prelude_deck_size: number;
  top_op: {kind: number; player: number; card_id: number; param0: number; param1: number; flags: number} | null;
  pay?: {rem: number; allow_steel: number; allow_titanium: number; allow_heat: number; allow_microbe: number};
  legal: {
    raw: number[];
    pass: boolean;
    skip_second: boolean;
    done: boolean;
    decline: boolean;
    heat_to_temp: boolean;
    plant_to_greenery: boolean;
    stan_proj: number[];
    milestones: number[];
    awards: number[];
    play_cards: number[];
    activate_cards: number[];
    activate_corps: number[];
    hexes: number[];
    target_players: number[];
    target_cards: number[];
    discard_cards: number[];
    acquire_cards: number[];
    branches: number[];
    amounts: number[];
    corps: number[];
    preludes: number[];
  };
  players: CppPlayer[];
  milestones: number[];
  awards: number[];
  hex_tile: number[];
  hex_owner: number[];
  land_claim: number[];
  vp?: Array<{
    tr: number;
    milestones: number;
    awards: number;
    greeneries: number;
    cities: number;
    static_cards: number;
    dynamic_cards: number;
    total: number;
    tiebreak_mc: number;
  }>;
  winners?: number[];
}

class WorkerClient {
  private proc: ChildProcessWithoutNullStreams;
  private buf = '';
  private waiters: Array<(line: string) => void> = [];
  private lines: string[] = [];

  constructor() {
    this.proc = spawn('/tmp/tm_diff_worker', [], {stdio: ['pipe', 'pipe', 'inherit']});
    this.proc.stdout.setEncoding('utf8');
    this.proc.stdout.on('data', (chunk: string) => {
      this.buf += chunk;
      let idx: number;
      while ((idx = this.buf.indexOf('\n')) >= 0) {
        const line = this.buf.slice(0, idx).trim();
        this.buf = this.buf.slice(idx + 1);
        if (!line) continue;
        const w = this.waiters.shift();
        if (w) w(line);
        else this.lines.push(line);
      }
    });
  }

  private nextLine(): Promise<string> {
    if (this.lines.length > 0) return Promise.resolve(this.lines.shift()!);
    return new Promise((resolve) => this.waiters.push(resolve));
  }

  async rpc(req: Record<string, unknown>): Promise<CppQuery> {
    this.proc.stdin.write(JSON.stringify(req) + '\n');
    const line = await this.nextLine();
    const res = JSON.parse(line) as CppQuery;
    if (!res.ok) throw new Error(`Worker error on ${req.cmd}: ${res.error}`);
    return res;
  }

  async close(): Promise<void> {
    try { await this.rpc({cmd: 'quit'}); } catch {}
    this.proc.kill();
  }
}

function setDiff(a: number[], b: number[]): {onlyA: number[]; onlyB: number[]} {
  const sa = new Set(a);
  const sb = new Set(b);
  return {
    onlyA: a.filter((x) => !sb.has(x)).sort((x, y) => x - y),
    onlyB: b.filter((x) => !sa.has(x)).sort((x, y) => x - y),
  };
}

const CPP_TAGS: Tag[] = [
  Tag.BUILDING, Tag.SPACE, Tag.SCIENCE, Tag.POWER, Tag.EARTH, Tag.JOVIAN,
  Tag.PLANT, Tag.MICROBE, Tag.ANIMAL, Tag.CITY, Tag.EVENT, Tag.WILD,
];

function compareFullState(game: Game, players: Player[], cpp: CppQuery, ctx: string): string[] {
  const diffs: string[] = [];
  if (game.getTemperature() !== cpp.temp) diffs.push(`${ctx} temp oss=${game.getTemperature()} cpp=${cpp.temp}`);
  if (game.getOxygenLevel() !== cpp.oxy) diffs.push(`${ctx} oxy oss=${game.getOxygenLevel()} cpp=${cpp.oxy}`);
  const oceans = game.board.getOceanSpaces().length;
  if (oceans !== cpp.oceans) diffs.push(`${ctx} oceans oss=${oceans} cpp=${cpp.oceans}`);

  for (let pi = 0; pi < 2; pi++) {
    const p = players[pi];
    const cp = cpp.players[pi];
    if (p.terraformRating !== cp.tr) diffs.push(`${ctx} P${pi} tr oss=${p.terraformRating} cpp=${cp.tr}`);
    const ossRes = [p.megaCredits, p.steel, p.titanium, p.plants, p.energy, p.heat];
    const ossProd = [p.production.megacredits, p.production.steel, p.production.titanium, p.production.plants, p.production.energy, p.production.heat];
    for (let r = 0; r < 6; r++) {
      if (ossRes[r] !== cp.res[r]) diffs.push(`${ctx} P${pi} res[${r}] oss=${ossRes[r]} cpp=${cp.res[r]}`);
      if (ossProd[r] !== cp.prod[r]) diffs.push(`${ctx} P${pi} prod[${r}] oss=${ossProd[r]} cpp=${cp.prod[r]}`);
    }
    for (let t = 0; t < 12; t++) {
      if (t === 10) continue; // Event tags tracked via event_count
      const ossTag = p.tags.count(CPP_TAGS[t], 'raw');
      if (ossTag !== cp.tags[t]) diffs.push(`${ctx} P${pi} tags[${CPP_TAGS[t]}] oss=${ossTag} cpp=${cp.tags[t]}`);
    }
    const ossHand = p.cardsInHand.map((c) => getCardId(c.name));
    const hd = setDiff(ossHand, cp.hand);
    if (hd.onlyA.length || hd.onlyB.length) {
      diffs.push(`${ctx} P${pi} hand onlyOSS=${hd.onlyA.map((c) => cardIdToName[c])} onlyCPP=${hd.onlyB.map((c) => cardIdToName[c])}`);
    }
    const ossPlayed = p.playedCards.projects().map((c) => getCardId(c.name));
    const pd = setDiff(ossPlayed, cp.played);
    if (pd.onlyA.length || pd.onlyB.length) {
      diffs.push(`${ctx} P${pi} played onlyOSS=${pd.onlyA.map((c) => cardIdToName[c])} onlyCPP=${pd.onlyB.map((c) => cardIdToName[c])}`);
    }
    const ossPreludes = p.playedCards.preludes().map((c) => getPreludeId(c.name));
    const prd = setDiff(ossPreludes, cp.played_preludes);
    if (prd.onlyA.length || prd.onlyB.length) {
      diffs.push(`${ctx} P${pi} played_preludes onlyOSS=${prd.onlyA.map((c) => preludeIdToName[c])} onlyCPP=${prd.onlyB.map((c) => preludeIdToName[c])}`);
    }
    for (const c of p.playedCards.projects()) {
      if (c.resourceType !== undefined || c.resourceCount > 0) {
        const cid = getCardId(c.name);
        const cppCnt = cp.card_res[String(cid)] ?? 0;
        if (c.resourceCount !== cppCnt) {
          diffs.push(`${ctx} P${pi} card_res[${c.name}] oss=${c.resourceCount} cpp=${cppCnt}`);
        }
      }
    }
    const ossEvents = p.playedCards.projects().filter((c) => c.type === CardType.EVENT).length;
    if (ossEvents !== cp.event_count) diffs.push(`${ctx} P${pi} events oss=${ossEvents} cpp=${cp.event_count}`);
  }

  for (let m = 0; m < 5; m++) {
    const cm = game.claimedMilestones.find((x) => matchMilestoneIdx(cpp.map_id, x.milestone.name) === m);
    const ossOwner = cm ? (cm.player === players[0] ? 0 : 1) : -1;
    if (ossOwner !== cpp.milestones[m]) diffs.push(`${ctx} milestone[${m}] oss=${ossOwner} cpp=${cpp.milestones[m]}`);
  }
  for (let a = 0; a < 5; a++) {
    const fa = game.fundedAwards.find((x) => matchAwardIdx(cpp.map_id, x.award.name) === a);
    const ossOwner = fa ? (fa.player === players[0] ? 0 : 1) : -1;
    if (ossOwner !== cpp.awards[a]) diffs.push(`${ctx} award[${a}] oss=${ossOwner} cpp=${cpp.awards[a]}`);
  }

  // Board 64 hexes
  for (let h = 0; h < 64; h++) {
    const sid = hexIdToSpaceId[h];
    if (!sid) continue;
    const sp = game.board.getSpaceOrThrow(sid);
    const ossTile = sp.tile ? (OSS_TILE_TO_CPP[sp.tile.tileType] ?? -1) : 0;
    const ossOwner = sp.player ? (sp.player === players[0] ? 0 : 1) : -1;
    if (sp.tile) {
      if (ossTile !== cpp.hex_tile[h]) diffs.push(`${ctx} hex[${h}/${sid}] tile oss=${ossTile} cpp=${cpp.hex_tile[h]}`);
      const expectedOwner = ossTile === 1 ? -1 : ossOwner; // Oceans have no owner in C++
      if (expectedOwner !== cpp.hex_owner[h]) diffs.push(`${ctx} hex[${h}/${sid}] owner oss=${expectedOwner} cpp=${cpp.hex_owner[h]}`);
    } else {
      if (cpp.hex_tile[h] !== 0) diffs.push(`${ctx} hex[${h}/${sid}] tile oss=0 cpp=${cpp.hex_tile[h]}`);
      if (ossOwner !== cpp.land_claim[h]) diffs.push(`${ctx} hex[${h}/${sid}] land_claim oss=${ossOwner} cpp=${cpp.land_claim[h]}`);
    }
  }
  return diffs;
}

function compareEndVP(game: Game, players: Player[], cpp: CppQuery, seed: number): string[] {
  const diffs: string[] = [];
  if (!cpp.vp || !cpp.winners) return [`seed=${seed} cpp missing end vp`];
  const ossTotals: number[] = [];
  const ossMCs: number[] = [];
  for (let pi = 0; pi < 2; pi++) {
    const vp = players[pi].getVictoryPoints();
    const cvp = cpp.vp[pi];
    ossTotals.push(vp.total);
    ossMCs.push(players[pi].megaCredits);
    const cardsVp = cvp.static_cards + cvp.dynamic_cards;
    if (vp.terraformRating !== cvp.tr) diffs.push(`seed=${seed} P${pi} VP.tr oss=${vp.terraformRating} cpp=${cvp.tr}`);
    if (vp.milestones !== cvp.milestones) diffs.push(`seed=${seed} P${pi} VP.milestones oss=${vp.milestones} cpp=${cvp.milestones}`);
    if (vp.awards !== cvp.awards) diffs.push(`seed=${seed} P${pi} VP.awards oss=${vp.awards} cpp=${cvp.awards}`);
    if (vp.greenery !== cvp.greeneries) diffs.push(`seed=${seed} P${pi} VP.greenery oss=${vp.greenery} cpp=${cvp.greeneries}`);
    if (vp.city !== cvp.cities) diffs.push(`seed=${seed} P${pi} VP.city oss=${vp.city} cpp=${cvp.cities}`);
    if (vp.victoryPoints !== cardsVp) diffs.push(`seed=${seed} P${pi} VP.cards oss=${vp.victoryPoints} cpp=${cardsVp}`);
    if (vp.total !== cvp.total) diffs.push(`seed=${seed} P${pi} VP.total oss=${vp.total} cpp=${cvp.total}`);
  }
  // Winners / Tiebreak (total VP, then remaining MC)
  let ossWin: number[];
  if (ossTotals[0] > ossTotals[1] || (ossTotals[0] === ossTotals[1] && ossMCs[0] > ossMCs[1])) ossWin = [0];
  else if (ossTotals[1] > ossTotals[0] || (ossTotals[0] === ossTotals[1] && ossMCs[1] > ossMCs[0])) ossWin = [1];
  else ossWin = [0, 1];
  if (JSON.stringify(ossWin) !== JSON.stringify(cpp.winners)) {
    diffs.push(`seed=${seed} winners oss=${JSON.stringify(ossWin)} cpp=${JSON.stringify(cpp.winners)}`);
  }
  return diffs;
}
function titleStr(inp: {title: string | {message: string; data?: Array<{value?: unknown}>}}): string {
  if (typeof inp.title === 'string') return inp.title;
  let msg = inp.title.message;
  if (inp.title.data) {
    for (let i = 0; i < inp.title.data.length; i++) {
      msg = msg.replace(`\${${i}}`, String(inp.title.data[i]?.value ?? ''));
    }
  }
  return msg;
}

interface OssMainLegal {
  pass: boolean;
  skip_second: boolean;
  heat_to_temp: boolean;
  plant_to_greenery: boolean;
  stan_proj: number[];
  milestones: number[];
  awards: number[];
  play_cards: number[];
  activate_cards: number[];
  activate_corps: number[];
  // Direct pointers into the OrOptions tree for executing a chosen action
  optIndex: {
    pass?: number;
    skip_second?: number;
    heat_to_temp?: number;
    plant_to_greenery?: {idx: number; input: PlayerInput};
    stan_proj?: Map<number, {idx: number; card?: IProjectCard; isSelectCard?: boolean; input: PlayerInput}>;
    milestones?: Map<number, {idx: number; subIdx: number}>;
    awards?: Map<number, {idx: number; subIdx: number}>;
    play_cards?: Map<number, {idx: number; card: IProjectCard; input: SelectProjectCardToPlay}>;
    activate_cards?: Map<number, {idx: number; card: IProjectCard}>;
    activate_corps?: Map<number, {idx: number; corpCard?: IProjectCard; isInitial?: boolean}>;
  };
}

function extractOssMainLegal(player: Player, root: PlayerInput, mapId: number): OssMainLegal {
  const res: OssMainLegal = {
    pass: false,
    skip_second: false,
    heat_to_temp: false,
    plant_to_greenery: false,
    stan_proj: [],
    milestones: [],
    awards: [],
    play_cards: [],
    activate_cards: [],
    activate_corps: [],
    optIndex: {},
  };
  if (!(root instanceof OrOptions)) return res;

  res.optIndex.stan_proj = new Map();
  res.optIndex.milestones = new Map();
  res.optIndex.awards = new Map();
  res.optIndex.play_cards = new Map();
  res.optIndex.activate_cards = new Map();
  res.optIndex.activate_corps = new Map();

  for (let i = 0; i < root.options.length; i++) {
    const opt = root.options[i];
    const t = titleStr(opt);

    if (opt instanceof SelectProjectCardToPlay) {
      for (let j = 0; j < opt.cards.length; j++) {
        if (!opt.config?.enabled || opt.config.enabled[j] !== false) {
          const cid = getCardId(opt.cards[j].name);
          res.play_cards.push(cid);
          res.optIndex.play_cards.set(cid, {idx: i, card: opt.cards[j], input: opt});
        }
      }
    } else if (opt instanceof SelectStandardProjectToPlay) {
      for (let j = 0; j < opt.cards.length; j++) {
        if (!opt.config?.enabled || opt.config.enabled[j] !== false) {
          const spId = NAME_TO_STAN[opt.cards[j].name];
          if (spId !== undefined) {
            if (!res.stan_proj.includes(spId)) res.stan_proj.push(spId);
            res.optIndex.stan_proj.set(spId, {idx: i, card: opt.cards[j] as unknown as IProjectCard, input: opt});
          }
        }
      }
    } else if (opt instanceof SelectCard) {
      if (t.includes('Perform an action from a played card')) {
        for (let j = 0; j < opt.cards.length; j++) {
          if (!opt.config?.enabled || opt.config.enabled[j] !== false) {
            const c = opt.cards[j];
            if (nameToCorpId.has(c.name)) {
              const corpId = getCorpId(c.name);
              res.activate_corps.push(corpId);
              res.optIndex.activate_corps.set(corpId, {idx: i, corpCard: c});
            } else {
              const cid = getCardId(c.name);
              res.activate_cards.push(cid);
              res.optIndex.activate_cards.set(cid, {idx: i, card: c});
            }
          }
        }
      } else if (t.includes('Sell patents')) {
        if (!res.stan_proj.includes(0)) res.stan_proj.push(0);
        res.optIndex.stan_proj.set(0, {idx: i, isSelectCard: true, input: opt});
      }
    } else if (opt instanceof OrOptions) {
      if (t.includes('Claim a milestone')) {
        for (let j = 0; j < opt.options.length; j++) {
          const mt = titleStr(opt.options[j]);
          const mid = matchMilestoneIdx(mapId, mt);
          if (mid >= 0) {
            res.milestones.push(mid);
            res.optIndex.milestones.set(mid, {idx: i, subIdx: j});
          }
        }
      } else if (t.includes('Fund an award')) {
        for (let j = 0; j < opt.options.length; j++) {
          const at = titleStr(opt.options[j]);
          const aid = matchAwardIdx(mapId, at);
          if (aid >= 0) {
            res.awards.push(aid);
            res.optIndex.awards.set(aid, {idx: i, subIdx: j});
          }
        }
      }
    } else if (opt instanceof SelectSpace) {
      if (t.includes('greenery')) {
        res.plant_to_greenery = true;
        res.optIndex.plant_to_greenery = {idx: i, input: opt};
      }
    } else if (opt instanceof SelectOption) {
      if (t.startsWith('Pass')) {
        res.pass = true;
        res.optIndex.pass = i;
      } else if (t === 'End Turn') {
        res.skip_second = true;
        res.optIndex.skip_second = i;
      } else if (t.includes('Convert 8 heat')) {
        res.heat_to_temp = true;
        res.optIndex.heat_to_temp = i;
      } else if (t.includes('Take first action of')) {
        const corp = player.playedCards.corporations()[0];
        if (corp) {
          const corpId = getCorpId(corp.name);
          res.activate_corps.push(corpId);
          res.optIndex.activate_corps.set(corpId, {idx: i, isInitial: true});
        }
      }
    }
  }
  return res;
}

function compareMainLegal(oss: OssMainLegal, cpp: CppQuery['legal'], mapId: number, ctx: string): string[] {
  const diffs: string[] = [];
  if (oss.pass !== cpp.pass) diffs.push(`${ctx} legal.pass oss=${oss.pass} cpp=${cpp.pass}`);
  if (oss.skip_second !== cpp.skip_second) diffs.push(`${ctx} legal.skip_second oss=${oss.skip_second} cpp=${cpp.skip_second}`);
  if (oss.heat_to_temp !== cpp.heat_to_temp) diffs.push(`${ctx} legal.heat_to_temp oss=${oss.heat_to_temp} cpp=${cpp.heat_to_temp}`);
  if (oss.plant_to_greenery !== cpp.plant_to_greenery) diffs.push(`${ctx} legal.plant_to_greenery oss=${oss.plant_to_greenery} cpp=${cpp.plant_to_greenery}`);

  const msNames = MAP_MILESTONES[mapId] ?? MAP_MILESTONES[0];
  const awNames = MAP_AWARDS[mapId] ?? MAP_AWARDS[0];
  const checks: Array<[string, number[], number[], (id: number) => string]> = [
    ['stan_proj', oss.stan_proj, cpp.stan_proj, (x) => STAN_NAMES[x] ?? String(x)],
    ['milestones', oss.milestones, cpp.milestones, (x) => msNames[x] ?? String(x)],
    ['awards', oss.awards, cpp.awards, (x) => awNames[x] ?? String(x)],
    ['play_cards', oss.play_cards, cpp.play_cards, (x) => cardIdToName[x] ?? String(x)],
    ['activate_cards', oss.activate_cards, cpp.activate_cards, (x) => cardIdToName[x] ?? String(x)],
    ['activate_corps', oss.activate_corps, cpp.activate_corps, (x) => corpIdToName[x] ?? String(x)],
  ];
  for (const [label, a, b, fmt] of checks) {
    const d = setDiff(a, b);
    if (d.onlyA.length || d.onlyB.length) {
      diffs.push(`${ctx} legal.${label} onlyOSS=[${d.onlyA.map(fmt)}] onlyCPP=[${d.onlyB.map(fmt)}]`);
    }
  }
  return diffs;
}

function buildRandomPayment(
  player: IPlayer,
  cost: number,
  opts: {steel?: boolean; titanium?: boolean; heat?: boolean; microbes?: boolean},
  rng: () => number,
  reserveHeat: number = 0,
): {payment: Payment; steel: number; titanium: number; heat: number; microbes: number} {
  const sv = player.getSteelValue();
  const tv = player.getTitaniumValue();
  const allowS = !!opts.steel;
  const allowT = !!opts.titanium;
  const allowH = !!opts.heat || player.canUseHeatAsMegaCredits;
  const allowM = !!opts.microbes;

  const maxS = allowS ? player.steel : 0;
  const maxT = allowT ? player.titanium : 0;
  const maxH = allowH ? Math.max(0, player.heat - reserveHeat) : 0;
  const maxM = allowM ? player.getSpendable('microbes') : 0;

  let rem = cost;
  let steel = 0;
  let titanium = 0;
  let heat = 0;
  let microbes = 0;

  // Randomized valid payment respecting C++ kPhasePay constraints (never add resource when rem <= 0)
  if (allowS && maxS > 0 && rem > 0) {
    const minNeeded = Math.max(0, Math.ceil((rem - player.megaCredits - maxT * tv - maxH - maxM * 2) / sv));
    const maxUseful = Math.min(maxS, Math.ceil(rem / sv));
    if (minNeeded <= maxUseful) {
      steel = minNeeded + randInt(rng, maxUseful - minNeeded + 1);
      rem = Math.max(0, rem - steel * sv);
    }
  }
  if (allowT && maxT > 0 && rem > 0) {
    const minNeeded = Math.max(0, Math.ceil((rem - player.megaCredits - maxH - maxM * 2) / tv));
    const maxUseful = Math.min(maxT, Math.ceil(rem / tv));
    if (minNeeded <= maxUseful) {
      titanium = minNeeded + randInt(rng, maxUseful - minNeeded + 1);
      rem = Math.max(0, rem - titanium * tv);
    }
  }
  if (allowH && maxH > 0 && rem > 0) {
    const minNeeded = Math.max(0, rem - player.megaCredits - maxM * 2);
    const maxUseful = Math.min(maxH, rem);
    if (minNeeded <= maxUseful) {
      heat = minNeeded + randInt(rng, maxUseful - minNeeded + 1);
      rem = Math.max(0, rem - heat);
    }
  }
  if (allowM && maxM > 0 && rem > 0) {
    const minNeeded = Math.max(0, Math.ceil((rem - player.megaCredits) / 2));
    const maxUseful = Math.min(maxM, Math.ceil(rem / 2));
    if (minNeeded <= maxUseful) {
      microbes = minNeeded + randInt(rng, maxUseful - minNeeded + 1);
      rem = Math.max(0, rem - microbes * 2);
    }
  }
  if (rem > player.megaCredits) {
    throw new Error(`Cannot afford cost=${cost} mc=${player.megaCredits} s=${maxS} t=${maxT} h=${maxH} m=${maxM}`);
  }
  return {payment: Payment.of({megacredits: rem, steel, titanium, heat, microbes}), steel, titanium, heat, microbes};
}
function flushReshuffles(
  worker: WorkerClient,
  reshuffleQueue: number[][],
): Promise<void> {
  if (reshuffleQueue.length === 0) return Promise.resolve();
  const batch = reshuffleQueue.splice(0, reshuffleQueue.length);
  return worker.rpc({cmd: 'sync_deck', reshuffles: batch}).then(() => {});
}

function getWaitingPlayer(game: Game, players: Player[], expectedIdx: number): {p: Player; wf: PlayerInput} | null {
  const p = players[expectedIdx];
  const wf = p?.getWaitingFor();
  if (wf) return {p, wf};
  for (const cand of players) {
    const cwf = cand.getWaitingFor();
    if (cwf) return {p: cand, wf: cwf};
  }
  return null;
}

function matchBranchAction(
  opt: PlayerInput,
  cpp: CppQuery,
  players: Player[],
): {action: number; followCard?: boolean; buildResp: (rng: () => number) => InputResponse} | null {
  const t = titleStr(opt).toLowerCase();
  const kind = cpp.top_op?.kind ?? -1;
  const cid = cpp.top_op?.card_id ?? -1;
  const branchOpt = (action: number) =>
    opt instanceof SelectCard
      ? {action, followCard: true, buildResp: (r: () => number) => ({type: 'card' as const, cards: [pickRandom(r, opt.cards).name]})}
      : {action, buildResp: () => ({type: 'option' as const})};

  if (t.includes('do nothing') || t.includes('skip') || t.includes('pass') || t.includes('decline') ||
      t.includes("don't") || t.includes('do not')) {
    if (cpp.legal.decline) return {action: ACT.DECLINE, buildResp: () => ({type: 'option'})};
  }

  // OppDeltaRes (kind 10) / FloodingPenalty (kind 12)
  if ((kind === 10 || kind === 12) && cpp.legal.target_players.length > 0) {
    if (opt instanceof SelectPlayer) {
      const q = cpp.legal.target_players.find((idx) => opt.players.includes(players[idx]));
      if (q !== undefined) {
        return {action: ACT.TARGET_PLAYER_BASE + q, buildResp: () => ({type: 'player', player: players[q].color})};
      }
      return null;
    }
    const q = cpp.legal.target_players.find((idx) =>
      t.includes(players[idx].color.toLowerCase()) || t.includes(players[idx].name.toLowerCase()),
    );
    if (q !== undefined) {
      return {action: ACT.TARGET_PLAYER_BASE + q, buildResp: () => ({type: 'option'})};
    }
    return null;
  }

  // StealRes (#124 Hired Raiders: 0=steel, 1=MC)
  if (kind === 11) {
    if (t.includes('steel') && cpp.legal.branches.includes(0)) {
      return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
    }
    if ((t.includes('m€') || t.includes('megacredit')) && cpp.legal.branches.includes(1)) {
      return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
    }
  }

  // ChooseBranch (#19, #50, #115, #121, #143, #190, #33, #34, #157, #69, #134)
  if (kind === 18) {
    if (cid === 49) { // #050 Virus: branch 0 = remove animals, target_player = remove plants
      if (t.includes('animal') && cpp.legal.branches.includes(0)) {
        return branchOpt(ACT.BRANCH_BASE + 0);
      }
      if (t.includes('plant') && cpp.legal.target_players.length > 0) {
        if (opt instanceof SelectPlayer) {
          const q = cpp.legal.target_players.find((idx) => opt.players.includes(players[idx]));
          if (q !== undefined) {
            return {action: ACT.TARGET_PLAYER_BASE + q, buildResp: () => ({type: 'player', player: players[q].color})};
          }
          return null;
        }
        const q = cpp.legal.target_players.find((idx) =>
          t.includes(players[idx].color.toLowerCase()) || t.includes(players[idx].name.toLowerCase()),
        );
        if (q !== undefined) {
          return {action: ACT.TARGET_PLAYER_BASE + q, buildResp: () => ({type: 'option'})};
        }
        return null;
      }
    } else if (cid === 120) { // #121 Sabotage: 0=ti, 1=steel, 2=mc
      if (t.includes('titanium') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      if (t.includes('steel') && cpp.legal.branches.includes(1)) return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
      if ((t.includes('m€') || t.includes('megacredit')) && cpp.legal.branches.includes(2)) return {action: ACT.BRANCH_BASE + 2, buildResp: () => ({type: 'option'})};
    } else if (cid === 18) { // #019 Imported Hydrogen: 0=plants, 1=microbes, 2=animals
      if (t.includes('plant') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      if (t.includes('microbe') && cpp.legal.branches.includes(1)) return branchOpt(ACT.BRANCH_BASE + 1);
      if (t.includes('animal') && cpp.legal.branches.includes(2)) return branchOpt(ACT.BRANCH_BASE + 2);
    } else if (cid === 114) { // #115 Artificial Photosynthesis: 0=plant prod, 1=energy prod
      if (t.includes('plant') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      if (t.includes('energy') && cpp.legal.branches.includes(1)) return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
    } else if (cid === 142 || cid === 189) { // #143 Large Convoy / #190 Local Heat Trapping: 0=plants, 1=animals
      if (t.includes('plant') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      if (t.includes('animal') && cpp.legal.branches.includes(1)) return branchOpt(ACT.BRANCH_BASE + 1);
    } else if (cid === 32 || cid === 33 || cid === 156) { // Microbe converters: 0=spend for global/TR, 1=add microbe
      if ((t.includes('remove') || t.includes('spend') || t.includes('raise') || t.includes('increase') || t.includes('oxygen') || t.includes('temperature') || t.includes('terraform')) && cpp.legal.branches.includes(0)) {
        return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      }
      if (t.includes('add') && cpp.legal.branches.includes(1)) return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
    } else if (cid === 68) { // #069 Electro Catapult: 0=plant, 1=steel
      if (t.includes('plant') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      if (t.includes('steel') && cpp.legal.branches.includes(1)) return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
    } else if (cid === 133) { // #134 Extreme-Cold Fungus: 0=plant, 1=2 microbes
      if (t.includes('plant') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
      if (t.includes('microbe') && cpp.legal.branches.includes(1)) return branchOpt(ACT.BRANCH_BASE + 1);
    }
  }

  // ViralEnhancersTrigger (kind 23: 0=plant, 1=resource)
  if (kind === 23) {
    if (t.includes('plant') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
    if (!t.includes('plant') && cpp.legal.branches.includes(1)) return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
  }
  // OlympusConfTrigger (kind 24: 0=add science, 1=remove science & draw)
  if (kind === 24) {
    if (t.includes('add') && cpp.legal.branches.includes(0)) return {action: ACT.BRANCH_BASE + 0, buildResp: () => ({type: 'option'})};
    if ((t.includes('remove') || t.includes('draw')) && cpp.legal.branches.includes(1)) return {action: ACT.BRANCH_BASE + 1, buildResp: () => ({type: 'option'})};
  }
  // BuyOrKeepPeek (kind 17: Inventors' Guild / Business Network)
  if (kind === 17) {
    if (opt instanceof SelectCard && cpp.legal.acquire_cards.length > 0) {
      return {action: ACT.ACQUIRE_CARD_BASE + cpp.legal.acquire_cards[0], buildResp: () => ({type: 'card', cards: [cardIdToName[cpp.legal.acquire_cards[0]]]})};
    }
    if ((t.includes('discard') || t.includes('do not') || t.includes('sell')) && cpp.legal.decline) {
      return {action: ACT.DECLINE, buildResp: () => ({type: 'option'})};
    }
    if (t.includes('buy') && cpp.legal.acquire_cards.length > 0) {
      return {action: ACT.ACQUIRE_CARD_BASE + cpp.legal.acquire_cards[0], buildResp: () => ({type: 'option'})};
    }
  }
  return null;
}

async function resolvePendingChain(
  game: Game,
  players: Player[],
  worker: WorkerClient,
  rng: () => number,
  ctx: string,
  diffs: string[],
  reshuffleQueue: number[][],
  initialPay: {steel: number; titanium: number; heat: number; microbes: number} | null,
  cov?: CoverageTracker,
): Promise<CppQuery> {
  let cpp = await worker.rpc({cmd: 'query'});
  let pendingPay = initialPay;

  for (let guard = 0; guard < 50; guard++) {
    if (TRACE_SEED && TRACE_SEED === Number(game.id.replace('diff-', ''))) {
      const wDbg = getWaitingPlayer(game, players, cpp.current_player);
      console.log(`[PENDING ${ctx}] guard=${guard} cppPhase=${cpp.phase_name} top_op=${JSON.stringify(cpp.top_op)} ossWf=${wDbg?.wf?.type} ossTitle=${wDbg ? titleStr(wDbg.wf) : ''}`);
    }
    if (cpp.phase === PHASE.PLAY_PRELUDE || cpp.phase === PHASE.MAIN || cpp.phase === PHASE.LAST_FOREST || cpp.phase === PHASE.GAME_OVER) {
      // Handle Robinson Industries when C++ auto-selected the unique lowest production
      const wCheck = getWaitingPlayer(game, players, cpp.current_player);
      if (wCheck && wCheck.wf instanceof OrOptions && wCheck.wf.options.length === 1 &&
          titleStr(wCheck.wf.options[0]).includes('production 1 step')) {
        wCheck.p.process({type: 'or', index: 0, response: {type: 'option'}});
        await flushReshuffles(worker, reshuffleQueue);
      }
      return cpp;
    }

    if (cpp.phase === PHASE.PAY) {
      if (pendingPay) {
        const pay = pendingPay;
        pendingPay = null;
        cpp = await worker.rpc({cmd: 'step_pay', steel: pay.steel, titanium: pay.titanium, heat: pay.heat, microbes: pay.microbes});
        continue;
      }
      const w = getWaitingPlayer(game, players, cpp.current_player);
      if (!w || !(w.wf instanceof SelectPayment)) {
        throw new Error(`${ctx} C++ in kPhasePay but OSS wf=${w?.wf?.type}`);
      }
      const pay = buildRandomPayment(w.p, w.wf.amount, w.wf.paymentOptions, rng);
      w.p.process({type: 'payment', payment: pay.payment});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step_pay', steel: pay.steel, titanium: pay.titanium, heat: pay.heat, microbes: pay.microbes});
      continue;
    }

    const w = getWaitingPlayer(game, players, cpp.current_player);
    if (!w) throw new Error(`${ctx} C++ in phase ${cpp.phase_name} but OSS has no waitingFor`);
    const {p, wf} = w;

    if (cpp.phase === PHASE.SELECT_HEX && wf instanceof SelectSpace) {
      const ossHexes = wf.spaces.map((s) => getHexId(s.id));
      const hd = setDiff(ossHexes, cpp.legal.hexes);
      if (hd.onlyA.length || hd.onlyB.length) {
        diffs.push(`${ctx} hexes onlyOSS=[${hd.onlyA.map((h) => hexIdToSpaceId[h])}] onlyCPP=[${hd.onlyB.map((h) => hexIdToSpaceId[h])}]`);
      }
      const common = ossHexes.filter((h) => cpp.legal.hexes.includes(h));
      if (common.length === 0) throw new Error(`${ctx} no common legal hexes`);
      const chosen = pickRandom(rng, common);
      p.process({type: 'space', spaceId: hexIdToSpaceId[chosen]});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.HEX_BASE + chosen});
      continue;
    }

    if (cpp.phase === PHASE.SELECT_PLAYER && wf instanceof SelectPlayer) {
      const ossPs = wf.players.map((pl) => (pl === players[0] ? 0 : 1));
      const pd = setDiff(ossPs, cpp.legal.target_players);
      if (pd.onlyA.length || pd.onlyB.length) {
        diffs.push(`${ctx} target_players onlyOSS=${pd.onlyA} onlyCPP=${pd.onlyB}`);
      }
      const common = ossPs.filter((x) => cpp.legal.target_players.includes(x));
      if (common.length === 0) throw new Error(`${ctx} no common target players`);
      const chosen = pickRandom(rng, common);
      p.process({type: 'player', player: players[chosen].color});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.TARGET_PLAYER_BASE + chosen});
      continue;
    }

    if (cpp.phase === PHASE.SELECT_AMOUNT && wf instanceof SelectAmount) {
      const lo = Math.max(wf.min, cpp.legal.amounts[0] ?? 1);
      const hi = Math.min(wf.max, cpp.legal.amounts[cpp.legal.amounts.length - 1] ?? 30);
      const amt = lo + randInt(rng, Math.max(1, hi - lo + 1));
      p.process({type: 'amount', amount: amt});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.SELECT_AMOUNT_BASE + amt});
      continue;
    }

    if (cpp.phase === PHASE.SELL_PATENTS && wf instanceof SelectCard) {
      const avail = wf.cards.map((c) => getCardId(c.name)).filter((c) => cpp.legal.discard_cards.includes(c));
      const count = 1 + randInt(rng, avail.length);
      const picked = avail.slice(0, count);
      p.process({type: 'card', cards: picked.map((c) => cardIdToName[c])});
      await flushReshuffles(worker, reshuffleQueue);
      const actions = picked.map((c) => ACT.DISCARD_CARD_BASE + c);
      if (picked.length < avail.length) actions.push(ACT.DONE);
      cpp = await worker.rpc({cmd: 'step_seq', actions});
      continue;
    }

    if (cpp.phase === PHASE.SELECT_CARD_RES && cpp.top_op?.kind === 26 && wf instanceof SelectCard) { // kValleyTrustPick
      const ossPres = wf.cards.map((c) => getPreludeId(c.name));
      const pd = setDiff(ossPres, cpp.legal.preludes);
      if (pd.onlyA.length || pd.onlyB.length) {
        diffs.push(`${ctx} valleyTrust preludes onlyOSS=[${pd.onlyA.map((x) => preludeIdToName[x])}] onlyCPP=[${pd.onlyB.map((x) => preludeIdToName[x])}]`);
      }
      const common = ossPres.filter((x) => cpp.legal.preludes.includes(x));
      const unseen = cov?.biasUnseen ? common.filter((x) => !cov.playedPreludes.has(x)) : [];
      const chosen = unseen.length > 0 ? pickRandom(rng, unseen) : pickRandom(rng, common);
      if (cov) cov.playedPreludes.add(chosen);
      p.process({type: 'card', cards: [preludeIdToName[chosen]]});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.PRELUDE_BASE + chosen});
      continue;
    }

    if (cpp.phase === PHASE.SELECT_CARD_RES && cpp.top_op?.kind === 25 && cpp.top_op?.param0 === 2 && wf instanceof SelectProjectCardToPlay) { // P10/P11 play card from hand
      const ossCards: Array<{cid: number; card: IProjectCard}> = [];
      for (let j = 0; j < wf.cards.length; j++) {
        if (!wf.config?.enabled || wf.config.enabled[j] !== false) {
          ossCards.push({cid: getCardId(wf.cards[j].name), card: wf.cards[j]});
        }
      }
      const cd = setDiff(ossCards.map((x) => x.cid), cpp.legal.play_cards);
      if (cd.onlyA.length || cd.onlyB.length) {
        diffs.push(`${ctx} preludePlayCard onlyOSS=[${cd.onlyA.map((c) => cardIdToName[c])}] onlyCPP=[${cd.onlyB.map((c) => cardIdToName[c])}]`);
      }
      const common = ossCards.filter((x) => cpp.legal.play_cards.includes(x.cid));
      const chosen = pickRandom(rng, common);
      if (cov) cov.playedCards.add(chosen.cid);
      const pay = buildRandomPayment(p, p.getCardCost(chosen.card), p.paymentOptionsForCard(chosen.card), rng, chosen.card.reserveUnits?.heat ?? 0);
      p.process({type: 'projectCard', card: chosen.card.name, payment: pay.payment});
      await flushReshuffles(worker, reshuffleQueue);
      pendingPay = pay;
      cpp = await worker.rpc({cmd: 'step', action: ACT.PLAY_CARD_BASE + chosen.cid});
      continue;
    }

    if ((cpp.phase === PHASE.SELECT_PLAYER || cpp.phase === PHASE.SELECT_CARD_RES) && wf instanceof SelectCard) { // kPhaseSelectCardRes, kCopyBuildingProd, or BuyOrKeepPeek
      if (cpp.top_op?.kind === 17) { // BuyOrKeepPeek
        const avail = wf.cards.map((c) => getCardId(c.name));
        const common = avail.filter((c) => cpp.legal.acquire_cards.includes(c));
        if (wf.config.min === 0) { // Inventors' Guild / Business Network: min=0, max=1 (or max=0 if broke)
          if (wf.config.max > 0 && common.length > 0 && rng() < 0.6) {
            const c = common[0];
            p.process({type: 'card', cards: [cardIdToName[c]]});
            await flushReshuffles(worker, reshuffleQueue);
            cpp = await worker.rpc({cmd: 'step', action: ACT.ACQUIRE_CARD_BASE + c});
          } else {
            p.process({type: 'card', cards: []});
            await flushReshuffles(worker, reshuffleQueue);
            cpp = await worker.rpc({cmd: 'step', action: ACT.DECLINE});
          }
          continue;
        }
        const need = Math.min(wf.config.min, common.length);
        const picked: number[] = [];
        const pool = [...common];
        for (let k = 0; k < need; k++) {
          const idx = randInt(rng, pool.length);
          picked.push(pool.splice(idx, 1)[0]);
        }
        p.process({type: 'card', cards: picked.map((c) => cardIdToName[c])});
        await flushReshuffles(worker, reshuffleQueue);
        cpp = await worker.rpc({cmd: 'step_seq', actions: picked.map((c) => ACT.ACQUIRE_CARD_BASE + c)});
        continue;
      }
      if (cpp.top_op?.kind === 20) { // kCopyBuildingProd (Robotic Workforce: project cards, preludes, or corp)
        const ossEntries: Array<{name: string; act: number; inCpp: boolean}> = wf.cards.map((c) => {
          const cid = nameToCardId.get(c.name);
          if (cid !== undefined) {
            return {name: c.name, act: ACT.TARGET_CARD_BASE + cid, inCpp: cpp.legal.target_cards.includes(cid)};
          }
          const pid = nameToPreludeId.get(c.name);
          if (pid !== undefined) {
            return {name: c.name, act: ACT.PRELUDE_BASE + pid, inCpp: cpp.legal.preludes.includes(pid)};
          }
          const corpId = nameToCorpId.get(c.name);
          if (corpId !== undefined) {
            return {name: c.name, act: ACT.CORP_BASE + corpId, inCpp: cpp.legal.corps.includes(corpId)};
          }
          throw new Error(`${ctx} CopyBuildingProd unknown card: ${c.name}`);
        });
        const common = ossEntries.filter((e) => e.inCpp);
        if (common.length === 0) {
          throw new Error(`${ctx} CopyBuildingProd no common targets oss=[${wf.cards.map((c) => c.name)}]`);
        }
        const chosen = pickRandom(rng, common);
        p.process({type: 'card', cards: [chosen.name]});
        await flushReshuffles(worker, reshuffleQueue);
        cpp = await worker.rpc({cmd: 'step', action: chosen.act});
        continue;
      }
      // AddCardRes / RemoveCardRes
      const avail = wf.cards.map((c) => getCardId(c.name));
      const td = setDiff(avail, cpp.legal.target_cards);
      if (td.onlyA.length || td.onlyB.length) {
        diffs.push(`${ctx} target_cards onlyOSS=[${td.onlyA.map((c) => cardIdToName[c])}] onlyCPP=[${td.onlyB.map((c) => cardIdToName[c])}]`);
      }
      const common = avail.filter((c) => cpp.legal.target_cards.includes(c));
      if (common.length === 0 && cpp.legal.decline) {
        p.process({type: 'card', cards: []});
        await flushReshuffles(worker, reshuffleQueue);
        cpp = await worker.rpc({cmd: 'step', action: ACT.DECLINE});
        continue;
      }
      const chosen = pickRandom(rng, common);
      p.process({type: 'card', cards: [cardIdToName[chosen]]});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.TARGET_CARD_BASE + chosen});
      continue;
    }

    if (cpp.phase === PHASE.DISCARD_HAND && wf instanceof SelectCard) { // kPhaseDiscardHand (Mars University)
      const avail = wf.cards.map((c) => getCardId(c.name));
      const common = avail.filter((c) => cpp.legal.discard_cards.includes(c));
      if (cpp.legal.decline && (common.length === 0 || rng() < 0.35)) {
        p.process({type: 'card', cards: []});
        await flushReshuffles(worker, reshuffleQueue);
        cpp = await worker.rpc({cmd: 'step', action: ACT.DECLINE});
      } else {
        const chosen = pickRandom(rng, common);
        p.process({type: 'card', cards: [cardIdToName[chosen]]});
        await flushReshuffles(worker, reshuffleQueue);
        cpp = await worker.rpc({cmd: 'step', action: ACT.DISCARD_CARD_BASE + chosen});
      }
      continue;
    }

    if (cpp.phase === PHASE.SELECT_LOWEST_PROD && wf instanceof OrOptions) {
      const PROD_KEYS = ['megacredit', 'steel', 'titanium', 'plant', 'energy', 'heat'];
      const cands: Array<{idx: number; b: number}> = [];
      for (let i = 0; i < wf.options.length; i++) {
        const lt = titleStr(wf.options[i]).toLowerCase();
        const b = PROD_KEYS.findIndex((k) => lt.includes(k));
        if (b >= 0 && cpp.legal.branches.includes(b)) cands.push({idx: i, b});
      }
      if (cands.length === 0) throw new Error(`${ctx} SelectLowestProd mismatch`);
      const pick = pickRandom(rng, cands);
      p.process({type: 'or', index: pick.idx, response: {type: 'option'}});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.BRANCH_BASE + pick.b});
      continue;
    }

    if (cpp.phase === PHASE.CHOOSE_BRANCH && cpp.top_op?.kind === 18 && cpp.top_op?.card_id === -1 && cpp.top_op?.param0 === 17 && wf instanceof OrOptions) {
      const cands: Array<{idx: number; aid: number}> = [];
      for (let i = 0; i < wf.options.length; i++) {
        const aid = matchAwardIdx(cpp.map_id, titleStr(wf.options[i]));
        if (aid >= 0 && cpp.legal.awards.includes(aid)) cands.push({idx: i, aid});
      }
      if (cands.length === 0) throw new Error(`${ctx} Vitor free award mismatch`);
      const pick = pickRandom(rng, cands);
      if (cov) cov.fundedAwards.add(`${cpp.map_id}:${pick.aid}`);
      p.process({type: 'or', index: pick.idx, response: {type: 'option'}});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.AWARD_BASE + pick.aid});
      continue;
    }

    if (wf instanceof OrOptions) {
      const cands: Array<{idx: number; action: number; followCard?: boolean; buildResp: (r: () => number) => InputResponse}> = [];
      for (let i = 0; i < wf.options.length; i++) {
        const m = matchBranchAction(wf.options[i], cpp, players);
        if (m) cands.push({idx: i, ...m});
      }
      if (cands.length === 0) {
        throw new Error(`${ctx} OrOptions mismatch phase=${cpp.phase_name} top_op=${JSON.stringify(cpp.top_op)} titles=${JSON.stringify(wf.options.map(titleStr))} cpp_legal=${JSON.stringify(cpp.legal.raw)}`);
      }
      const pick = pickRandom(rng, cands);
      const resp = pick.buildResp(rng);
      p.process({type: 'or', index: pick.idx, response: resp});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: pick.action});
      if (pick.followCard && (cpp.phase === PHASE.SELECT_PLAYER || cpp.phase === PHASE.SELECT_CARD_RES)) {
        const cardName = (resp as {type: 'card'; cards: string[]}).cards[0];
        const cardId = getCardId(cardName);
        if (cpp.legal.target_cards.includes(cardId)) {
          cpp = await worker.rpc({cmd: 'step', action: ACT.TARGET_CARD_BASE + cardId});
        }
      }
      continue;
    }

    throw new Error(`${ctx} Unhandled pending state cpp=${cpp.phase_name} top_op=${JSON.stringify(cpp.top_op)} oss=${wf.type} title=${titleStr(wf)}`);
  }
  throw new Error(`${ctx} Pending chain exceeded 50 sub-steps`);
}
let TRACE_SEED = 0;

interface CoverageTracker {
  playedCards: Set<number>;
  activatedCards: Set<number>;
  playedPreludes: Set<number>;
  corps: Set<number>;
  claimedMilestones: Set<string>;
  fundedAwards: Set<string>;
  biasUnseen: boolean;
}

async function stepMainAction(
  game: Game,
  players: Player[],
  worker: WorkerClient,
  rng: () => number,
  cpp: CppQuery,
  diffs: string[],
  reshuffleQueue: number[][],
  cov?: CoverageTracker,
): Promise<CppQuery> {
  const pIdx = cpp.current_player;
  const p = players[pIdx];
  const wf = p.getWaitingFor();
  const ctx = `gen=${cpp.gen} P${pIdx} step=${cpp.action_step}`;
  if (!wf) throw new Error(`${ctx} OSS has no waitingFor in Phase.ACTION`);

  const ossLegal = extractOssMainLegal(p, wf, cpp.map_id);
  diffs.push(...compareMainLegal(ossLegal, cpp.legal, cpp.map_id, ctx));

  // Build candidate pool from intersection of OSS and C++ legal actions
  type Cand = {prio: boolean; unseenCard?: boolean; desc?: string; run: () => Promise<CppQuery>};
  const cands: Cand[] = [];

  for (const cid of ossLegal.play_cards) {
    if (!cpp.legal.play_cards.includes(cid)) continue;
    const entry = ossLegal.optIndex.play_cards!.get(cid)!;
    cands.push({
      prio: true,
      unseenCard: Boolean(cov && !cov.playedCards.has(cid)),
      run: async () => {
        if (cov) cov.playedCards.add(cid);
        const pay = buildRandomPayment(p, p.getCardCost(entry.card), p.paymentOptionsForCard(entry.card), rng, entry.card.reserveUnits?.heat ?? 0);
        p.process({type: 'or', index: entry.idx, response: {type: 'projectCard', card: entry.card.name, payment: pay.payment}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.PLAY_CARD_BASE + cid, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} play(${entry.card.name})`, diffs, reshuffleQueue, pay, cov);
      },
      desc: `play(${entry.card.name})`,
    });
  }

  for (const cid of ossLegal.activate_cards) {
    if (!cpp.legal.activate_cards.includes(cid)) continue;
    const entry = ossLegal.optIndex.activate_cards!.get(cid)!;
    cands.push({
      prio: true,
      unseenCard: Boolean(cov && !cov.activatedCards.has(cid)),
      run: async () => {
        if (cov) cov.activatedCards.add(cid);
        p.process({type: 'or', index: entry.idx, response: {type: 'card', cards: [entry.card.name]}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.ACTIVATE_CARD_BASE + cid, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} act(${entry.card.name})`, diffs, reshuffleQueue, null, cov);
      },
      desc: `act(${entry.card.name})`,
    });
  }

  for (const corpId of ossLegal.activate_corps) {
    if (!cpp.legal.activate_corps.includes(corpId)) continue;
    const entry = ossLegal.optIndex.activate_corps!.get(corpId)!;
    cands.push({
      prio: true,
      run: async () => {
        const resp: InputResponse = entry.isInitial
          ? {type: 'or', index: entry.idx, response: {type: 'option'}}
          : {type: 'or', index: entry.idx, response: {type: 'card', cards: [entry.corpCard!.name]}};
        p.process(resp);
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.ACTIVATE_CORP_BASE + corpId, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} corpAct(${corpId})`, diffs, reshuffleQueue, null, cov);
      },
    });
  }

  for (const mid of ossLegal.milestones) {
    if (!cpp.legal.milestones.includes(mid)) continue;
    const entry = ossLegal.optIndex.milestones!.get(mid)!;
    cands.push({
      prio: true,
      unseenCard: Boolean(cov && !cov.claimedMilestones.has(`${cpp.map_id}:${mid}`)),
      run: async () => {
        if (cov) cov.claimedMilestones.add(`${cpp.map_id}:${mid}`);
        p.process({type: 'or', index: entry.idx, response: {type: 'or', index: entry.subIdx, response: {type: 'option'}}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.MILESTONE_BASE + mid, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} milestone(${mid})`, diffs, reshuffleQueue, null, cov);
      },
    });
  }

  if (ossLegal.plant_to_greenery && cpp.legal.plant_to_greenery) {
    const entry = ossLegal.optIndex.plant_to_greenery!;
    cands.push({
      prio: true,
      run: async () => {
        const spInput = entry.input as SelectSpace;
        const ossHexes = spInput.spaces.map((s) => getHexId(s.id));
        const chosen = pickRandom(rng, ossHexes);
        p.process({type: 'or', index: entry.idx, response: {type: 'space', spaceId: hexIdToSpaceId[chosen]}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.PLANT_TO_GREENERY, query: false});
        await worker.rpc({cmd: 'step', action: ACT.HEX_BASE + chosen, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} plantGreenery`, diffs, reshuffleQueue, null, cov);
      },
    });
  }

  if (ossLegal.heat_to_temp && cpp.legal.heat_to_temp) {
    const idx = ossLegal.optIndex.heat_to_temp!;
    cands.push({
      prio: true,
      run: async () => {
        p.process({type: 'or', index: idx, response: {type: 'option'}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.HEAT_TO_TEMP, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} heatTemp`, diffs, reshuffleQueue, null, cov);
      },
    });
  }

  for (const spId of ossLegal.stan_proj) {
    if (!cpp.legal.stan_proj.includes(spId)) continue;
    const entry = ossLegal.optIndex.stan_proj!.get(spId)!;
    cands.push({
      prio: false,
      run: async () => {
        if (entry.isSelectCard) {
          const sc = entry.input as SelectCard<IProjectCard>;
          const origLen = sc.cards.length;
          const cnt = 1 + randInt(rng, origLen);
          const picked = sc.cards.slice(0, cnt).map((c) => getCardId(c.name));
          p.process({type: 'or', index: entry.idx, response: {type: 'card', cards: picked.map((c) => cardIdToName[c])}});
          await flushReshuffles(worker, reshuffleQueue);
          await worker.rpc({cmd: 'step', action: ACT.STAN_SELL_PATENTS, query: false});
          const actions = picked.map((c) => ACT.DISCARD_CARD_BASE + c);
          if (picked.length < origLen) actions.push(ACT.DONE);
          return worker.rpc({cmd: 'step_seq', actions});
        }
        const spInput = entry.input as SelectStandardProjectToPlay;
        const cardObj = entry.card as unknown as any;
        const cost = cardObj.getAdjustedCost ? cardObj.getAdjustedCost(p) : cardObj.cost;
        const pay = buildRandomPayment(p, cost, {heat: p.canUseHeatAsMegaCredits}, rng);
        p.process({type: 'or', index: entry.idx, response: {type: 'projectCard', card: cardObj.name, payment: pay.payment}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.STAN_BASE + spId, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} stan(${spId})`, diffs, reshuffleQueue, pay, cov);
      },
    });
  }

  for (const aid of ossLegal.awards) {
    if (!cpp.legal.awards.includes(aid)) continue;
    const entry = ossLegal.optIndex.awards!.get(aid)!;
    cands.push({
      prio: false,
      unseenCard: Boolean(cov && !cov.fundedAwards.has(`${cpp.map_id}:${aid}`)),
      run: async () => {
        if (cov) cov.fundedAwards.add(`${cpp.map_id}:${aid}`);
        p.process({type: 'or', index: entry.idx, response: {type: 'or', index: entry.subIdx, response: {type: 'option'}}});
        await flushReshuffles(worker, reshuffleQueue);
        await worker.rpc({cmd: 'step', action: ACT.AWARD_BASE + aid, query: false});
        return resolvePendingChain(game, players, worker, rng, `${ctx} award(${aid})`, diffs, reshuffleQueue, null, cov);
      },
    });
  }

  if (ossLegal.skip_second && cpp.legal.skip_second) {
    const idx = ossLegal.optIndex.skip_second!;
    cands.push({
      prio: false,
      run: async () => {
        p.process({type: 'or', index: idx, response: {type: 'option'}});
        await flushReshuffles(worker, reshuffleQueue);
        return worker.rpc({cmd: 'step', action: ACT.SKIP_SECOND});
      },
    });
  }

  if (ossLegal.pass && cpp.legal.pass) {
    const idx = ossLegal.optIndex.pass!;
    cands.push({
      prio: false,
      run: async () => {
        const bothPassed = cpp.players[1 - pIdx].passed;
        p.process({type: 'or', index: idx, response: {type: 'option'}});
        if (bothPassed && (game.phase === Phase.DRAFTING || game.phase === Phase.RESEARCH)) {
          reshuffleQueue.length = 0; // We are doing full deck+discard sync
          const p0Dealt = (game.phase === Phase.DRAFTING ? players[0].draftHand : (players[0].getWaitingFor() as SelectCard<IProjectCard>).cards).map((c) => getCardId(c.name));
          const p1Dealt = (game.phase === Phase.DRAFTING ? players[1].draftHand : (players[1].getWaitingFor() as SelectCard<IProjectCard>).cards).map((c) => getCardId(c.name));
          const ossDeck = game.projectDeck.drawPile.map((c) => getCardId(c.name));
          const ossDiscard = game.projectDeck.discardPile.map((c) => getCardId(c.name));
          const forcedDeck = [...ossDeck, ...p1Dealt.slice().reverse(), ...p0Dealt.slice().reverse()];
          await worker.rpc({cmd: 'sync_deck', deck: forcedDeck, discard: ossDiscard});
        } else {
          await flushReshuffles(worker, reshuffleQueue);
        }
        return worker.rpc({cmd: 'step', action: ACT.PASS});
      },
    });
  }

  const unseenCands = cov?.biasUnseen ? cands.filter((c) => c.unseenCard) : [];
  const prios = cands.filter((c) => c.prio);
  const others = cands.filter((c) => !c.prio);
  let chosen: Cand;
  if (unseenCands.length > 0 && rng() < 0.9) {
    chosen = pickRandom(rng, unseenCands);
  } else if (prios.length > 0 && (others.length === 0 || rng() < 0.75)) {
    chosen = pickRandom(rng, prios);
  } else if (others.length > 0) {
    chosen = pickRandom(rng, others);
  } else {
    throw new Error(`${ctx} No common legal actions between OSS and C++`);
  }
  if (TRACE_SEED && TRACE_SEED === Number(game.id.replace('diff-', ''))) {
    console.log(`[TRACE ${game.id}] gen=${cpp.gen} P${pIdx} action=${chosen.desc ?? 'other'} deckOSS=${game.projectDeck.drawPile.length} deckCPP=${cpp.deck_size}`);
  }
  return chosen.run();
}
async function driveDraftPhase(
  players: Player[],
  worker: WorkerClient,
  rng: () => number,
  cppInit: CppQuery,
  diffs: string[],
  cov?: CoverageTracker,
): Promise<CppQuery> {
  let cpp = cppInit;
  while (cpp.phase === PHASE.DRAFT_PICK) {
    const pIdx = cpp.current_player;
    const p = players[pIdx];
    const wf = p.getWaitingFor();
    if (!(wf instanceof SelectCard) || wf.optional) {
      throw new Error(`gen=${cpp.gen} Draft: expected non-optional SelectCard for P${pIdx}, got ${wf?.type}`);
    }
    const ossCards = wf.cards.map((c) => getCardId(c.name));
    const dd = setDiff(ossCards, cpp.legal.acquire_cards);
    if (dd.onlyA.length || dd.onlyB.length) {
      diffs.push(`gen=${cpp.gen} P${pIdx} draft onlyOSS=[${dd.onlyA.map((c) => cardIdToName[c])}] onlyCPP=[${dd.onlyB.map((c) => cardIdToName[c])}]`);
    }
    const common = ossCards.filter((c) => cpp.legal.acquire_cards.includes(c));
    const unseen = cov?.biasUnseen ? common.filter((c) => !cov.playedCards.has(c)) : [];
    const chosen = unseen.length > 0 ? pickRandom(rng, unseen) : pickRandom(rng, common);
    p.process({type: 'card', cards: [cardIdToName[chosen]]});
    cpp = await worker.rpc({cmd: 'step', action: ACT.ACQUIRE_CARD_BASE + chosen});
  }
  return cpp;
}

async function driveBuyCardsPhase(
  players: Player[],
  worker: WorkerClient,
  rng: () => number,
  cppInit: CppQuery,
  diffs: string[],
  reshuffleQueue: number[][],
  cov?: CoverageTracker,
): Promise<CppQuery> {
  let cpp = cppInit;
  while (cpp.phase === PHASE.BUY_CARDS) {
    const pIdx = cpp.current_player;
    const p = players[pIdx];
    const wf = p.getWaitingFor();
    if (!(wf instanceof SelectCard)) {
      throw new Error(`gen=${cpp.gen} BuyCards: expected SelectCard for P${pIdx}, got ${wf?.type}`);
    }
    const ossCards = wf.cards.map((c) => getCardId(c.name));
    const bd = setDiff(ossCards, cpp.legal.acquire_cards);
    if (bd.onlyA.length || bd.onlyB.length) {
      diffs.push(`gen=${cpp.gen} P${pIdx} buyCards onlyOSS=[${bd.onlyA.map((c) => cardIdToName[c])}] onlyCPP=[${bd.onlyB.map((c) => cardIdToName[c])}]`);
    }
    const common = ossCards.filter((c) => cpp.legal.acquire_cards.includes(c));
    const maxBuy = Math.min(wf.config.max, common.length);
    const unseen = cov?.biasUnseen ? common.filter((c) => !cov.playedCards.has(c)) : [];
    const seen = cov?.biasUnseen ? common.filter((c) => cov.playedCards.has(c)) : common;
    const picked: number[] = [];
    if (cov?.biasUnseen && unseen.length > 0) {
      const targetCnt = Math.min(maxBuy, unseen.length + randInt(rng, Math.max(1, maxBuy - unseen.length + 1)));
      const uPool = [...unseen];
      while (picked.length < targetCnt && uPool.length > 0) {
        picked.push(uPool.splice(randInt(rng, uPool.length), 1)[0]);
      }
      const sPool = [...seen];
      while (picked.length < targetCnt && sPool.length > 0) {
        picked.push(sPool.splice(randInt(rng, sPool.length), 1)[0]);
      }
    } else {
      const cnt = randInt(rng, maxBuy + 1);
      const pool = [...common];
      for (let i = 0; i < cnt; i++) {
        picked.push(pool.splice(randInt(rng, pool.length), 1)[0]);
      }
    }
    picked.sort((a, b) => a - b); // C++ requires ascending cid order
    p.process({type: 'card', cards: picked.map((c) => cardIdToName[c])});
    cpp = await worker.rpc({cmd: 'step_seq', actions: [...picked.map((c) => ACT.ACQUIRE_CARD_BASE + c), ACT.DONE]});
    if (cpp.phase === PHASE.PAY) { // Helion SelectPayment
      const pwf = p.getWaitingFor();
      if (!(pwf instanceof SelectPayment)) throw new Error(`gen=${cpp.gen} BuyCards: expected SelectPayment for P${pIdx}`);
      const pay = buildRandomPayment(p, pwf.amount, pwf.paymentOptions, rng);
      p.process({type: 'payment', payment: pay.payment});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step_pay', steel: pay.steel, titanium: pay.titanium, heat: pay.heat, microbes: pay.microbes});
    } else if (p.getWaitingFor() instanceof SelectPayment) {
      const pwf = p.getWaitingFor() as SelectPayment;
      const pay = buildRandomPayment(p, pwf.amount, pwf.paymentOptions, rng);
      p.process({type: 'payment', payment: pay.payment});
      await flushReshuffles(worker, reshuffleQueue);
    }
  }
  return cpp;
}

async function drivePreludePhase(
  game: Game,
  players: Player[],
  worker: WorkerClient,
  rng: () => number,
  cppInit: CppQuery,
  diffs: string[],
  reshuffleQueue: number[][],
  cov?: CoverageTracker,
): Promise<CppQuery> {
  let cpp = cppInit;
  while (cpp.phase === PHASE.PLAY_PRELUDE) {
    const pIdx = cpp.current_player;
    const p = players[pIdx];
    const wf = p.getWaitingFor();
    if (!(wf instanceof SelectCard)) {
      throw new Error(`Prelude: expected SelectCard for P${pIdx}, got ${wf?.type}`);
    }
    const ossPres = wf.cards.map((c) => getPreludeId(c.name));
    const pd = setDiff(ossPres, cpp.legal.preludes);
    if (pd.onlyA.length || pd.onlyB.length) {
      diffs.push(`Prelude P${pIdx} onlyOSS=[${pd.onlyA.map((x) => preludeIdToName[x])}] onlyCPP=[${pd.onlyB.map((x) => preludeIdToName[x])}]`);
    }
    const common = ossPres.filter((x) => cpp.legal.preludes.includes(x));
    const unseen = cov?.biasUnseen ? common.filter((x) => !cov.playedPreludes.has(x)) : [];
    const chosen = unseen.length > 0 ? pickRandom(rng, unseen) : pickRandom(rng, common);
    if (cov) cov.playedPreludes.add(chosen);
    p.process({type: 'card', cards: [preludeIdToName[chosen]]});
    await flushReshuffles(worker, reshuffleQueue);
    await worker.rpc({cmd: 'step', action: ACT.PRELUDE_BASE + chosen, query: false});
    if (TRACE_SEED && TRACE_SEED === Number(game.id.replace('diff-', ''))) {
      const qdbg = await worker.rpc({cmd: 'query'});
      const wdbg = getWaitingPlayer(game, players, qdbg.current_player);
      console.log(`[PRELUDE_TRACE P${pIdx}] played=${preludeIdToName[chosen]} cppPhase=${qdbg.phase_name} handCPP=${JSON.stringify(qdbg.players[pIdx].hand)} handOSS=${JSON.stringify(players[pIdx].cardsInHand.map((c:any)=>c.name))} wf=${wdbg?.wf?.type} wfCards=${JSON.stringify((wdbg?.wf as any)?.cards?.map((c:any)=>c.name))} wfEnabled=${JSON.stringify((wdbg?.wf as any)?.config?.enabled)} mcOSS=${players[pIdx].megaCredits} mcCPP=${qdbg.players[pIdx].res[0]}`);
    }
    cpp = await resolvePendingChain(game, players, worker, rng, `Prelude P${pIdx}(${preludeIdToName[chosen]})`, diffs, reshuffleQueue, null, cov);
  }
  return cpp;
}

async function driveLastForest(
  game: Game,
  players: Player[],
  worker: WorkerClient,
  rng: () => number,
  cppInit: CppQuery,
  diffs: string[],
  reshuffleQueue: number[][],
): Promise<CppQuery> {
  let cpp = cppInit;
  while (cpp.phase === PHASE.LAST_FOREST) {
    const pIdx = cpp.current_player;
    const p = players[pIdx];
    const wf = p.getWaitingFor();
    if (!(wf instanceof OrOptions)) {
      throw new Error(`LastForest: expected OrOptions for P${pIdx}, got ${wf?.type}`);
    }
    if (cpp.legal.plant_to_greenery && wf.options[0] instanceof SelectSpace) {
      const spOpt = wf.options[0] as SelectSpace;
      const ossHexes = spOpt.spaces.map((s) => getHexId(s.id));
      cpp = await worker.rpc({cmd: 'step', action: ACT.PLANT_TO_GREENERY});
      const hd = setDiff(ossHexes, cpp.legal.hexes);
      if (hd.onlyA.length || hd.onlyB.length) {
        diffs.push(`LastForest P${pIdx} hexes onlyOSS=${hd.onlyA} onlyCPP=${hd.onlyB}`);
      }
      const common = ossHexes.filter((h) => cpp.legal.hexes.includes(h));
      const chosen = pickRandom(rng, common);
      p.process({type: 'or', index: 0, response: {type: 'space', spaceId: hexIdToSpaceId[chosen]}});
      await flushReshuffles(worker, reshuffleQueue);
      cpp = await worker.rpc({cmd: 'step', action: ACT.HEX_BASE + chosen});
      cpp = await resolvePendingChain(game, players, worker, rng, `LastForest P${pIdx}`, diffs, reshuffleQueue, null);
    } else {
      const passIdx = wf.options.findIndex((o) => titleStr(o).includes("Don't"));
      p.process({type: 'or', index: passIdx >= 0 ? passIdx : wf.options.length - 1, response: {type: 'option'}});
      cpp = await worker.rpc({cmd: 'step', action: ACT.PASS});
    }
  }
  return cpp;
}

interface GameOpts {
  mapId: number;
  corporateEra: boolean;
  draftVariant: boolean;
  beginnerCorp: boolean;
  prelude: boolean;
  boostCoverage?: boolean;
}

function defaultGameOpts(seed: number): GameOpts {
  return {
    mapId: seed % 4,
    corporateEra: seed % 10 !== 1,
    draftVariant: seed % 10 !== 2,
    beginnerCorp: false,
    prelude: true,
  };
}

async function runSingleGame(
  seed: number,
  worker: WorkerClient,
  db: InMemoryDatabase,
  opts: GameOpts = defaultGameOpts(seed),
  cov?: CoverageTracker,
): Promise<{ok: boolean; diffs: string[]; error?: string; gens: number; steps: number}> {
  const rng = mulberry32(seed * 9973 + 17);
  const {mapId, corporateEra, draftVariant, beginnerCorp, prelude} = opts;

  const p0 = new Player('P0', 'blue', beginnerCorp, 0, 'p0');
  const p1 = new Player('P1', 'red', beginnerCorp, 0, 'p1');
  const firstPlayer = seed % 2 === 0 ? p0 : p1;
  const players = [p0, p1];

  const game = Game.newInstance(`diff-${seed}`, players, firstPlayer.id, 'spec', {
    boardName: MAP_BOARDS[mapId] ?? BoardName.THARSIS,
    expansions: {...DEFAULT_EXPANSIONS, corpera: corporateEra, prelude},
    draftVariant,
  }, new SeededRandom(rng()));

  // Sync Vastitas Borealis OSS board bonuses to BGA map_material.csv ground truth (4 oss_bonus_diff hexes)
  if (mapId === 3) {
    for (const h of manifest.maps[3].hexes) {
      if (h.oss_bonus_diff || h.oss_delegate_bonus) {
        const sp = game.board.getSpaceOrThrow(h.oss_space_id);
        const nb: SpaceBonus[] = [];
        for (let i = 0; i < (h.bonus.titanium ?? 0); i++) nb.push(SpaceBonus.TITANIUM);
        for (let i = 0; i < (h.bonus.steel ?? 0); i++) nb.push(SpaceBonus.STEEL);
        for (let i = 0; i < (h.bonus.plant ?? 0); i++) nb.push(SpaceBonus.PLANT);
        for (let i = 0; i < (h.bonus.card ?? 0); i++) nb.push(SpaceBonus.DRAW_CARD);
        for (let i = 0; i < (h.bonus.heat ?? 0); i++) nb.push(SpaceBonus.HEAT);
        for (let i = 0; i < (h.bonus.ocean ?? 0); i++) nb.push(SpaceBonus.OCEAN);
        for (let i = 0; i < (h.bonus.temp ?? 0); i++) nb.push(SpaceBonus.TEMPERATURE);
        sp.bonus = nb;
      }
    }
  }

  if (opts.boostCoverage && cov && !beginnerCorp) {
    const unseenIds = new Set<number>();
    for (let c = 0; c < cardIdToName.length; c++) {
      if (!cov.playedCards.has(c)) unseenIds.add(c);
    }
    if (unseenIds.size > 0) {
      const pile = game.projectDeck.drawPile;
      const unseenPile = pile.filter((c) => unseenIds.has(getCardId(c.name)));
      const seenPile = pile.filter((c) => !unseenIds.has(getCardId(c.name)));
      // drawPile pops from the end in OSS projectDeck.drawN, so put unseen at the END
      game.projectDeck.drawPile.splice(0, pile.length, ...seenPile, ...unseenPile);
    }
    if (prelude) {
      const unseenPre = new Set<number>();
      for (let pr = 0; pr < preludeIdToName.length; pr++) {
        if (!cov.playedPreludes.has(pr)) unseenPre.add(pr);
      }
      if (unseenPre.size > 0) {
        const ppile = game.preludeDeck.drawPile;
        const unseenP = ppile.filter((c) => unseenPre.has(getPreludeId(c.name)));
        const seenP = ppile.filter((c) => !unseenPre.has(getPreludeId(c.name)));
        game.preludeDeck.drawPile.splice(0, ppile.length, ...seenP, ...unseenP);
      }
    }
  }

  const reshuffleQueue: number[][] = [];
  const origShuffle = game.projectDeck.shuffle.bind(game.projectDeck);
  game.projectDeck.shuffle = () => {
    origShuffle();
    reshuffleQueue.push(game.projectDeck.drawPile.map((c) => getCardId(c.name)));
  };

  const diffs: string[] = [];
  let steps = 0;
  try {
    let cpp = await worker.rpc({
      cmd: 'init',
      map_id: mapId,
      corporate_era: corporateEra,
      draft: draftVariant,
      beginner_corp: beginnerCorp,
      prelude,
      first_player: firstPlayer === p0 ? 0 : 1,
      setup_corps: beginnerCorp ? [[], []] : players.map((p) => p.dealtCorporationCards.map((c) => getCorpId(c.name))),
      setup_deal: beginnerCorp
        ? players.map((p) => p.cardsInHand.map((c) => getCardId(c.name)))
        : players.map((p) => p.dealtProjectCards.map((c) => getCardId(c.name))),
      prelude_deal: (prelude && !beginnerCorp) ? players.map((p) => p.dealtPreludeCards.map((c) => getPreludeId(c.name))) : [[], []],
      prelude_deck: prelude ? game.preludeDeck.drawPile.map((c) => getPreludeId(c.name)) : [],
      deck: game.projectDeck.drawPile.map((c) => getCardId(c.name)),
      discard: game.projectDeck.discardPile.map((c) => getCardId(c.name)),
    });

    if (beginnerCorp) {
      // OSS Game.newInstance with all beginner=true leaves Phase.RESEARCH with no waitingFor; advance to ACTION.
      for (const p of players) game.playerIsFinishedWithResearchPhase(p);
      await flushReshuffles(worker, reshuffleQueue);
      if (cov) cov.corps.add(0);
    } else {
      // Setup phase
      for (let pi = 0; pi < 2; pi++) {
        const wf = players[pi].getWaitingFor();
        if (!(wf instanceof SelectInitialCards)) throw new Error(`Setup: expected SelectInitialCards for P${pi}`);
        const corpIn = wf.inputs.corp as SelectCard<any>;
        const projIn = wf.inputs.project as SelectCard<IProjectCard>;
        const ossCorps = corpIn.cards.map((c) => getCorpId(c.name));
        const cd = setDiff(ossCorps, cpp.legal.corps);
        if (cd.onlyA.length || cd.onlyB.length) diffs.push(`setup P${pi} corps diff`);

        const unseenCorps = cov ? corpIn.cards.filter((c) => !cov.corps.has(getCorpId(c.name))) : [];
        const corpCard = unseenCorps.length > 0 ? pickRandom(rng, unseenCorps) : pickRandom(rng, corpIn.cards);
        const corpId = getCorpId(corpCard.name);
        if (cov) cov.corps.add(corpId);
        cpp = await worker.rpc({cmd: 'step', action: ACT.CORP_BASE + corpId});

        const maxBuy = Math.min(Math.floor(corpCard.startingMegaCredits / 3), projIn.cards.length);
        const pool = projIn.cards.map((c) => getCardId(c.name));
        const kept: number[] = [];
        if (cov?.biasUnseen) {
          const unseenPool = pool.filter((c) => !cov.playedCards.has(c));
          const seenPool = pool.filter((c) => cov.playedCards.has(c));
          const targetCnt = Math.min(maxBuy, unseenPool.length + randInt(rng, Math.max(1, maxBuy - unseenPool.length + 1)));
          while (kept.length < targetCnt && unseenPool.length > 0) {
            kept.push(unseenPool.splice(randInt(rng, unseenPool.length), 1)[0]);
          }
          while (kept.length < targetCnt && seenPool.length > 0) {
            kept.push(seenPool.splice(randInt(rng, seenPool.length), 1)[0]);
          }
        } else {
          const keepCnt = randInt(rng, maxBuy + 1);
          for (let k = 0; k < keepCnt; k++) {
            kept.push(pool.splice(randInt(rng, pool.length), 1)[0]);
          }
        }
        kept.sort((a, b) => a - b);

        if (prelude && wf.inputs.prelude) {
          const preIn = wf.inputs.prelude as SelectCard<any>;
          const prePool = preIn.cards.map((c) => getPreludeId(c.name));
          const unseenPre = cov?.biasUnseen ? prePool.filter((x) => !cov.playedPreludes.has(x)) : [];
          const seenPre = prePool.filter((x) => !unseenPre.includes(x));
          const pickedPres: number[] = [];
          while (pickedPres.length < 2 && unseenPre.length > 0) {
            pickedPres.push(unseenPre.splice(randInt(rng, unseenPre.length), 1)[0]);
          }
          while (pickedPres.length < 2 && seenPre.length > 0) {
            pickedPres.push(seenPre.splice(randInt(rng, seenPre.length), 1)[0]);
          }
          pickedPres.sort((a, b) => a - b);
          players[pi].process({
            type: 'initialCards',
            responses: [
              {type: 'card', cards: [corpCard.name]},
              {type: 'card', cards: pickedPres.map((x) => preludeIdToName[x])},
              {type: 'card', cards: kept.map((c) => cardIdToName[c])},
            ],
          });
          await flushReshuffles(worker, reshuffleQueue);
          cpp = await worker.rpc({
            cmd: 'step_seq',
            actions: [...kept.map((c) => ACT.ACQUIRE_CARD_BASE + c), ACT.DONE, ...pickedPres.map((x) => ACT.PRELUDE_BASE + x)],
          });
        } else {
          players[pi].process({
            type: 'initialCards',
            responses: [
              {type: 'card', cards: [corpCard.name]},
              {type: 'card', cards: kept.map((c) => cardIdToName[c])},
            ],
          });
          await flushReshuffles(worker, reshuffleQueue);
          cpp = await worker.rpc({cmd: 'step_seq', actions: [...kept.map((c) => ACT.ACQUIRE_CARD_BASE + c), ACT.DONE]});
        }
        steps++;
      }
    }

    diffs.push(...compareFullState(game, players, cpp, `seed=${seed} postSetup`));

    while (!cpp.game_over && steps < 4000) {
      if (cpp.phase === PHASE.PLAY_PRELUDE) {
        cpp = await drivePreludePhase(game, players, worker, rng, cpp, diffs, reshuffleQueue, cov);
        diffs.push(...compareFullState(game, players, cpp, `seed=${seed} postPrelude`));
      } else if (cpp.phase === PHASE.DRAFT_PICK) {
        cpp = await driveDraftPhase(players, worker, rng, cpp, diffs, cov);
      } else if (cpp.phase === PHASE.BUY_CARDS) {
        cpp = await driveBuyCardsPhase(players, worker, rng, cpp, diffs, reshuffleQueue, cov);
        diffs.push(...compareFullState(game, players, cpp, `seed=${seed} gen=${cpp.gen} postBuy`));
      } else if (cpp.phase === PHASE.MAIN) {
        cpp = await stepMainAction(game, players, worker, rng, cpp, diffs, reshuffleQueue, cov);
        if (cpp.phase === PHASE.MAIN || cpp.phase === PHASE.GAME_OVER) {
          diffs.push(...compareFullState(game, players, cpp, `seed=${seed} gen=${cpp.gen} step=${steps}`));
        }
      } else if (cpp.phase === PHASE.LAST_FOREST) {
        cpp = await driveLastForest(game, players, worker, rng, cpp, diffs, reshuffleQueue);
      } else {
        throw new Error(`Unexpected C++ phase ${cpp.phase_name} at step ${steps}`);
      }
      steps++;
    }

    if (!cpp.game_over || game.phase !== Phase.END) {
      throw new Error(`Did not reach END: cpp.over=${cpp.game_over} oss.phase=${game.phase} steps=${steps}`);
    }
    diffs.push(...compareFullState(game, players, cpp, `seed=${seed} END`));
    diffs.push(...compareEndVP(game, players, cpp, seed));
    db.games.clear();
    return {ok: diffs.length === 0, diffs, gens: cpp.gen, steps};
  } catch (err: any) {
    db.games.clear();
    return {ok: false, diffs, error: err?.message ?? String(err), gens: 0, steps};
  }
}

async function main() {
  const args = process.argv.slice(2);
  let suite = 'legacy';
  let numGames = 50;
  let seedOffset = 0;
  let reportPath = '';
  let mapFilter = -1;
  let forcePrelude: boolean | undefined;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--suite40') suite = 'suite40';
    else if (a === '--suite200') suite = 'suite200';
    else if (a === '--suite300') suite = 'suite300';
    else if (a === '--suite1100') suite = 'suite1100';
    else if (a === '--suite1200') suite = 'suite1200';
    else if (a === '--mode' && args[i + 1]) suite = args[++i];
    else if (a === '--games' && args[i + 1]) numGames = Number(args[++i]);
    else if (a === '--seed-offset' && args[i + 1]) seedOffset = Number(args[++i]);
    else if (a === '--map' && args[i + 1]) mapFilter = Number(args[++i]);
    else if (a === '--prelude') forcePrelude = true;
    else if (a === '--no-prelude') forcePrelude = false;
    else if (a === '--report' && args[i + 1]) reportPath = args[++i];
    else if (a === '--trace-seed' && args[i + 1]) TRACE_SEED = Number(args[++i]);
    else if (/^\d+$/.test(a)) numGames = Number(a);
  }

  const db = new InMemoryDatabase();
  db.saveGameResults = () => {};
  setTestDatabase(db);
  setTestGameLoader({
    add: async () => {}, getLoadedGameIds: async () => [], getByParticipantId: async () => undefined,
    getGameById: async () => undefined, saveGame: async () => {}, completeGame: () => {},
    markFinished: async () => {}, restoreGameAt: async () => undefined,
  } as any);

  const worker = new WorkerClient();
  const cov: CoverageTracker = {
    playedCards: new Set<number>(),
    activatedCards: new Set<number>(),
    playedPreludes: new Set<number>(),
    corps: new Set<number>(),
    claimedMilestones: new Set<string>(),
    fundedAwards: new Set<string>(),
    biasUnseen: suite === 'suite1200' || suite === 'suite1100' || suite === 'coverage',
  };

  interface Task { label: string; seed: number; opts: GameOpts; bias: boolean; }
  const tasks: Task[] = [];
  const pickMap = (i: number) => (mapFilter >= 0 && mapFilter < 4 ? mapFilter : i % 4);
  if (suite === 'suite40') {
    let s = 1 + seedOffset;
    for (let m = 0; m < 4; m++) {
      for (let i = 0; i < 10; i++) {
        tasks.push({label: `Arena_M${m}`, seed: s++, opts: {mapId: m, corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: true}, bias: false});
      }
    }
  } else if (suite === 'suite200') {
    let s = 1 + seedOffset;
    for (let m = 0; m < 4; m++) {
      for (let i = 0; i < 40; i++) {
        tasks.push({label: `Arena_M${m}`, seed: s++, opts: {mapId: m, corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: true}, bias: false});
      }
    }
    for (let i = 0; i < 15; i++) tasks.push({label: 'Base+CE_NoDraft', seed: s++, opts: {mapId: i % 4, corporateEra: true, draftVariant: false, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 15; i++) tasks.push({label: 'Base-only', seed: s++, opts: {mapId: i % 4, corporateEra: false, draftVariant: true, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 10; i++) tasks.push({label: 'BeginnerCorp', seed: s++, opts: {mapId: i % 4, corporateEra: true, draftVariant: true, beginnerCorp: true, prelude: false}, bias: false});
  } else if (suite === 'suite1200') {
    let s = 1 + seedOffset;
    for (let m = 0; m < 4; m++) {
      for (let i = 0; i < 240; i++) {
        tasks.push({label: `Arena_M${m}`, seed: s++, opts: {mapId: m, corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: true}, bias: false});
      }
    }
    for (let i = 0; i < 40; i++) tasks.push({label: 'Base+CE_NoDraft', seed: s++, opts: {mapId: i % 4, corporateEra: true, draftVariant: false, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 40; i++) tasks.push({label: 'Base-only', seed: s++, opts: {mapId: i % 4, corporateEra: false, draftVariant: true, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 40; i++) tasks.push({label: 'BeginnerCorp', seed: s++, opts: {mapId: i % 4, corporateEra: true, draftVariant: true, beginnerCorp: true, prelude: false}, bias: false});
    for (let i = 0; i < 120; i++) tasks.push({label: 'CoverageBias', seed: s++, opts: {mapId: i % 4, corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: true, boostCoverage: true}, bias: true});
  } else if (suite === 'suite300') {
    let s = 1 + seedOffset;
    for (let i = 0; i < 180; i++) tasks.push({label: 'Base+CE+Draft', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: forcePrelude ?? false}, bias: false});
    for (let i = 0; i < 40; i++) tasks.push({label: 'Base+CE_NoDraft', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: false, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 40; i++) tasks.push({label: 'Base-only', seed: s++, opts: {mapId: pickMap(i), corporateEra: false, draftVariant: true, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 40; i++) tasks.push({label: 'BeginnerCorp', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: true, prelude: false}, bias: false});
  } else if (suite === 'suite1100') {
    let s = 1 + seedOffset;
    for (let i = 0; i < 800; i++) tasks.push({label: 'Base+CE+Draft', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: forcePrelude ?? false}, bias: false});
    for (let i = 0; i < 100; i++) tasks.push({label: 'Base+CE_NoDraft', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: false, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 100; i++) tasks.push({label: 'Base-only', seed: s++, opts: {mapId: pickMap(i), corporateEra: false, draftVariant: true, beginnerCorp: false, prelude: false}, bias: false});
    for (let i = 0; i < 50; i++) tasks.push({label: 'BeginnerCorp', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: true, prelude: false}, bias: false});
    for (let i = 0; i < 60; i++) tasks.push({label: 'CoverageBias', seed: s++, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: forcePrelude ?? false, boostCoverage: true}, bias: true});
  } else if (suite === 'beginner') {
    for (let i = 1; i <= numGames; i++) tasks.push({label: 'BeginnerCorp', seed: i + seedOffset, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: true, prelude: false}, bias: false});
  } else if (suite === 'base_only') {
    for (let i = 1; i <= numGames; i++) tasks.push({label: 'Base-only', seed: i + seedOffset, opts: {mapId: pickMap(i), corporateEra: false, draftVariant: true, beginnerCorp: false, prelude: false}, bias: false});
  } else if (suite === 'base_ce_nodraft') {
    for (let i = 1; i <= numGames; i++) tasks.push({label: 'Base+CE_NoDraft', seed: i + seedOffset, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: false, beginnerCorp: false, prelude: false}, bias: false});
  } else if (suite === 'coverage') {
    for (let i = 1; i <= numGames; i++) tasks.push({label: 'CoverageBias', seed: i + seedOffset, opts: {mapId: pickMap(i), corporateEra: true, draftVariant: true, beginnerCorp: false, prelude: forcePrelude ?? true, boostCoverage: true}, bias: true});
  } else {
    for (let i = 1; i <= numGames; i++) {
      const o = defaultGameOpts(i + seedOffset);
      o.mapId = pickMap(i);
      if (forcePrelude !== undefined) o.prelude = forcePrelude;
      tasks.push({label: 'LegacyMixed', seed: i + seedOffset, opts: o, bias: false});
    }
  }

  let passed = 0;
  const statsByLabel = new Map<string, {total: number; passed: number; failed: number}>();
  const logLines: string[] = [];
  const t0 = Date.now();

  for (const t of tasks) {
    cov.biasUnseen = t.bias;
    const res = await runSingleGame(t.seed, worker, db, t.opts, cov);
    const st = statsByLabel.get(t.label) ?? {total: 0, passed: 0, failed: 0};
    st.total++;
    if (res.ok) {
      passed++;
      st.passed++;
      logLines.push(`seed=${t.seed} [${t.label}] PASS gens=${res.gens} steps=${res.steps}`);
    } else {
      st.failed++;
      logLines.push(`seed=${t.seed} [${t.label}] FAIL gens=${res.gens} steps=${res.steps} error=${res.error ?? 'none'} diffs=${res.diffs.length}`);
      for (const d of res.diffs.slice(0, 15)) {
        logLines.push(`  DIFF: ${d}`);
      }
    }
    statsByLabel.set(t.label, st);
  }
  await worker.close();
  const dt = Date.now() - t0;
  const total = tasks.length;
  const missingCards: string[] = [];
  for (let c = 0; c < cardIdToName.length; c++) {
    if (!cov.playedCards.has(c)) missingCards.push(`${c}:${cardIdToName[c]}`);
  }
  const missingCorps: string[] = [];
  for (let c = 0; c < corpIdToName.length; c++) {
    if (!cov.corps.has(c)) missingCorps.push(`${c}:${corpIdToName[c]}`);
  }
  const missingPreludes: string[] = [];
  for (let p = 0; p < preludeIdToName.length; p++) {
    if (!cov.playedPreludes.has(p)) missingPreludes.push(`${p}:${preludeIdToName[p]}`);
  }

  const breakdown = Array.from(statsByLabel.entries())
    .map(([k, v]) => `  ${k}: ${v.passed}/${v.total} (Failed=${v.failed})`)
    .join('\n');
  const covLine = `Coverage: PlayedCards=${cov.playedCards.size}/${cardIdToName.length} Preludes=${cov.playedPreludes.size}/${preludeIdToName.length} ActivatedCards=${cov.activatedCards.size} Corps=${cov.corps.size}/${corpIdToName.length} Milestones=${cov.claimedMilestones.size}/20 Awards=${cov.fundedAwards.size}/20`;
  const summary = `Total=${total} Passed=${passed} Failed=${total - passed} PassRate=${((passed * 100) / total).toFixed(1)}% ElapsedMs=${dt}\n${covLine}\n${breakdown}`;
  const failLines = logLines.filter((l) => !l.includes(' PASS ')).slice(0, 60).join('\n');
  const missingText = `MissingCards(${missingCards.length}): ${missingCards.slice(0, 40).join(', ')}\nMissingPreludes(${missingPreludes.length}): ${missingPreludes.join(', ')}\nMissingCorps(${missingCorps.length}): ${missingCorps.join(', ')}`;

  fs.writeFileSync('/tmp/tm_diff.log', logLines.join('\n') + '\n');
  fs.writeFileSync('/tmp/tm_diff_summary.txt', summary + '\n' + missingText + '\n' + failLines + '\n');
  if (reportPath) {
    fs.writeFileSync(reportPath, summary + '\n' + missingText + '\n' + failLines + '\n');
  }
  console.log(summary);
  if (missingCards.length > 0 || missingCorps.length > 0 || missingPreludes.length > 0) {
    console.log(missingText);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
