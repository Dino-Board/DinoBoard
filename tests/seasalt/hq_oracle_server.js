const fs = require("fs");
const readline = require("readline");

const rawDeps = JSON.parse(
  fs.readFileSync("/tmp/ssp_ref/hullqin_hyzz/dep_modules.json", "utf8")
);
const factories = {};
for (const [k, src] of Object.entries(rawDeps)) {
  factories[k] = eval("(" + src + ")");
}
const cache = {};
function req(id) {
  if (cache[id]) return cache[id].exports;
  const mod = { exports: {} };
  cache[id] = mod;
  factories[String(id)](mod, mod.exports, req);
  return mod.exports;
}
req.d = (exp, def) => {
  for (const k of Object.keys(def)) {
    if (!Object.prototype.hasOwnProperty.call(exp, k)) {
      Object.defineProperty(exp, k, { enumerable: true, get: def[k] });
    }
  }
};
req.r = (exp) => {
  Object.defineProperty(exp, "__esModule", { value: true });
};
req.n = (mod) => {
  const getter = mod && mod.__esModule ? () => mod.default : () => mod;
  req.d(getter, { a: getter });
  return getter;
};

let rngState = 1;
function nextRand() {
  let t = (rngState += 0x6d2b79f5);
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
Math.random = nextRand;
factories["66359"] = function (module) {
  module.exports = function () {
    return nextRand;
  };
};

const cardsMod = req(7624);
const hq = req(48563);
const gv = cardsMod.gv;

// Build exact 54 archetypes and 101 duos matching seasalt_data.cpp.
const archKeyToId = new Map();
const cardToArch = [];
const archCopies = [];
const archInfo = [];
for (const c of gv) {
  const key = `${c.kind}:${c.color}`;
  if (!archKeyToId.has(key)) {
    const aid = archInfo.length;
    archKeyToId.set(key, aid);
    archInfo.push({ kind: c.kind, color: c.color });
    archCopies.push(0);
  }
  const aid = archKeyToId.get(key);
  cardToArch.push(aid);
  archCopies[aid]++;
}

const validPairs = new Set([
  "21,21", "22,22", "23,23", "24,25", "24,26", "21,27", "24,24", "25,25"
]);
const duoKeyToId = new Map();
const duos = [];
for (let i = 0; i < archInfo.length; i++) {
  for (let j = i; j < archInfo.length; j++) {
    if (i === j && archCopies[i] < 2) continue;
    const ks = [archInfo[i].kind, archInfo[j].kind].sort((a, b) => a - b).join(",");
    if (!validPairs.has(ks)) continue;
    const did = duos.length;
    duos.push([i, j]);
    duoKeyToId.set(`${i},${j}`, did);
    duoKeyToId.set(`${j},${i}`, did);
  }
}

let S = null;
let sub = null;

function autoAdvance(meta) {
  while (!S.isFinish) {
    if (S.state === "OPPONENT") {
      const opp = 1 - S.turn;
      const beforeHand = S.players[opp].hand.slice();
      S = hq.ND(S, opp);
      if (beforeHand.length > S.players[opp].hand.length) {
        const afterSet = new Set(S.players[opp].hand);
        const stolenCid = beforeHand.find((c) => !afterSet.has(c));
        meta.stoleArch = cardToArch[stolenCid];
        meta.stoleActor = S.turn;
        meta.stoleOpp = opp;
      }
      continue;
    }
    if (S.state === "ROUND_END") {
      const prevRound = S.round;
      S = hq.ZO(S);
      if (S.round > prevRound) meta.deckReshuffled = true;
      continue;
    }
    break;
  }
}

function getLegalActions() {
  if (S.isFinish) return [];
  const p = S.waitFor;
  const set = new Set();
  if (sub) {
    if (sub.kind === "draw_discard") {
      for (const pile of [0, 1]) {
        if (hq.oJ(S, p, sub.keepCid, pile)) set.add(57 + pile);
      }
    } else if (sub.kind === "trio_duo") {
      for (const g of hq.KO(S, p)) {
        if (g.length === 3 && g[2] === sub.sfCid) {
          set.add(173 + duoKeyToId.get(`${cardToArch[g[0]]},${cardToArch[g[1]]}`));
        }
      }
    } else if (sub.kind === "swap_give") {
      for (const mc of S.players[p].hand) {
        if (hq.Ev(S, p, mc, sub.oppCid)) set.add(385 + cardToArch[mc]);
      }
    }
    return Array.from(set).sort((a, b) => a - b);
  }
  switch (S.state) {
    case "DRAW":
      if (hq.Eg(S, p)) set.add(0);
      if (hq.UA(S, p, 0)) set.add(1);
      if (hq.UA(S, p, 1)) set.add(2);
      break;
    case "PICK":
      for (const c of S.pending.cards) set.add(3 + cardToArch[c]);
      break;
    case "PLAY": {
      for (const g of hq.KO(S, p)) {
        if (g.length === 2) {
          set.add(59 + duoKeyToId.get(`${cardToArch[g[0]]},${cardToArch[g[1]]}`));
        } else if (g.length === 3) {
          set.add(160 + (cardToArch[g[2]] - 50));
        }
      }
      for (const c of S.players[p].hand) {
        if (hq.Fd(S, p, c)) set.add(163 + (cardToArch[c] - 26));
      }
      if (hq.Tn(S, p)) set.add(169);
      if (hq.cG(S, p, "stop")) set.add(170);
      if (hq.cG(S, p, "lastChance")) set.add(171);
      if (hq.hP(S, p)) set.add(172);
      break;
    }
    case "CRAB_PILE":
      for (const pile of [0, 1]) if (hq.Gz(S, p, pile)) set.add(274 + pile);
      break;
    case "CRAB_CARD":
      for (const c of S.discards[S.pending.pile]) {
        if (hq.MC(S, p, c)) set.add(276 + cardToArch[c]);
      }
      break;
    case "SWAP":
      if (hq.Cs(S, p)) set.add(330);
      if (S.players[p].hand.length > 0) {
        const mc0 = S.players[p].hand[0];
        for (const oc of S.players[S.pending.target].hand) {
          if (hq.Ev(S, p, mc0, oc)) set.add(331 + cardToArch[oc]);
        }
      }
      break;
    case "STEAL_PAIR":
      S.players[S.pending.target].groups.forEach((g, idx) => {
        if (hq.Ud(S, p, idx)) {
          set.add(439 + duoKeyToId.get(`${cardToArch[g[0]]},${cardToArch[g[1]]}`));
        }
      });
      break;
    case "ANGEL":
      for (const pile of [0, 1]) if (hq.Or(S, p, pile)) set.add(540 + pile);
      break;
    case "MERMAIDS":
      if (hq.hP(S, p)) set.add(172);
      break;
    case "EVENT":
      for (let ev = 1; ev <= 12; ev++) if (hq.QI(S, p, ev)) set.add(542 + ev - 1);
      break;
  }
  return Array.from(set).sort((a, b) => a - b);
}

function stepAction(action) {
  const meta = { deckReshuffled: false, stoleArch: -1, stoleActor: -1, stoleOpp: -1 };
  const p = S.waitFor;
  if (sub) {
    if (sub.kind === "draw_discard") {
      const pile = action - 57;
      const keepCid = sub.keepCid;
      sub = null;
      S = hq.j7(S, keepCid, pile);
    } else if (sub.kind === "trio_duo") {
      const did = action - 173;
      const [a1, a2] = duos[did];
      const sfCid = sub.sfCid;
      sub = null;
      const g = hq.KO(S, p).find(
        (x) =>
          x.length === 3 &&
          x[2] === sfCid &&
          ((cardToArch[x[0]] === a1 && cardToArch[x[1]] === a2) ||
            (cardToArch[x[0]] === a2 && cardToArch[x[1]] === a1))
      );
      S = hq.rG(S, g);
    } else if (sub.kind === "swap_give") {
      const giveArch = action - 385;
      const oppCid = sub.oppCid;
      sub = null;
      const myCid = S.players[p].hand.find((c) => cardToArch[c] === giveArch);
      S = hq.$K(S, myCid, oppCid);
    }
    autoAdvance(meta);
    return meta;
  }

  if (action === 0) {
    S = hq.te(S);
  } else if (action === 1 || action === 2) {
    S = hq.M9(S, action - 1);
  } else if (action >= 3 && action < 57) {
    const keepArch = action - 3;
    const keepCid = S.pending.cards.find((c) => cardToArch[c] === keepArch);
    if (S.pending.effect === "lobster") {
      S = hq.j7(S, keepCid, -1);
      meta.deckReshuffled = true;
    } else {
      sub = { kind: "draw_discard", keepCid };
      return meta;
    }
  } else if (action >= 59 && action < 160) {
    const did = action - 59;
    const [a1, a2] = duos[did];
    const g = hq.KO(S, p).find(
      (x) =>
        x.length === 2 &&
        ((cardToArch[x[0]] === a1 && cardToArch[x[1]] === a2) ||
          (cardToArch[x[0]] === a2 && cardToArch[x[1]] === a1))
    );
    S = hq.rG(S, g);
  } else if (action >= 160 && action < 163) {
    const sfArch = 50 + (action - 160);
    const sfCid = S.players[p].hand.find((c) => cardToArch[c] === sfArch);
    sub = { kind: "trio_duo", sfCid };
    return meta;
  } else if (action >= 163 && action < 169) {
    const shArch = 26 + (action - 163);
    const shCid = S.players[p].hand.find((c) => cardToArch[c] === shArch);
    S = hq.xC(S, shCid);
  } else if (action === 169) {
    S = hq.d7(S);
  } else if (action === 170) {
    S = hq.n0(S, "stop");
  } else if (action === 171) {
    S = hq.n0(S, "lastChance");
  } else if (action === 172) {
    S = hq.P$(S);
  } else if (action === 274 || action === 275) {
    S = hq.N7(S, action - 274);
  } else if (action >= 276 && action < 330) {
    const arch = action - 276;
    const cid = S.discards[S.pending.pile].find((c) => cardToArch[c] === arch);
    S = hq.wY(S, cid);
  } else if (action === 330) {
    S = hq.JG(S);
  } else if (action >= 331 && action < 385) {
    const takeArch = action - 331;
    const oppCid = S.players[S.pending.target].hand.find((c) => cardToArch[c] === takeArch);
    sub = { kind: "swap_give", oppCid };
    return meta;
  } else if (action >= 439 && action < 540) {
    const did = action - 439;
    const [a1, a2] = duos[did];
    const idx = S.players[S.pending.target].groups.findIndex(
      (g) =>
        g.length === 2 &&
        ((cardToArch[g[0]] === a1 && cardToArch[g[1]] === a2) ||
          (cardToArch[g[0]] === a2 && cardToArch[g[1]] === a1))
    );
    S = hq.r1(S, idx);
  } else if (action === 540 || action === 541) {
    S = hq.lh(S, action - 540);
  } else if (action >= 542 && action < 554) {
    const prevRound = S.round;
    S = hq.ti(S, action - 542 + 1);
    if (S.round > prevRound) meta.deckReshuffled = true;
  }
  autoAdvance(meta);
  return meta;
}

function buildSnapshot(meta = {}) {
  const bd0 = hq.K4(S, 0);
  const bd1 = hq.K4(S, 1);
  const handCounts = [Array(54).fill(0), Array(54).fill(0)];
  for (let p = 0; p < 2; p++) {
    for (const c of S.players[p].hand) handCounts[p][cardToArch[c]]++;
  }
  const winner = !S.isFinish ? -1 : S.winners.length === 1 ? S.winners[0] : -1;
  return {
    inSubAtom: sub !== null,
    extraSalt: S.rule.extraSalt ? 1 : 0,
    extraPepper: S.rule.extraPepper ? 1 : 0,
    isFinish: S.isFinish,
    winner,
    waitFor: S.isFinish ? S.turn : S.waitFor,
    round: S.round,
    scores: S.scores,
    roundScores: S.roundScores,
    cardPoints: S.cardPoints,
    colorBonuses: S.colorBonuses,
    breakdowns: [bd0, bd1],
    tableEvent: S.tableEvent,
    playerEvents: [S.players[0].event, S.players[1].event],
    deckArchs: S.deck.map((c) => cardToArch[c]),
    eventDeck: S.eventDeck.slice(),
    discardSizes: [S.discards[0].length, S.discards[1].length],
    discardTops: [
      S.discards[0].length ? cardToArch[S.discards[0][S.discards[0].length - 1]] : -1,
      S.discards[1].length ? cardToArch[S.discards[1][S.discards[1].length - 1]] : -1,
    ],
    handCounts,
    handSizes: [S.players[0].hand.length, S.players[1].hand.length],
    hasShield: [S.players[0].shield >= 0 ? 1 : 0, S.players[1].shield >= 0 ? 1 : 0],
    stunned: [S.players[0].stunned ? 1 : 0, S.players[1].stunned ? 1 : 0],
    revealed: [S.players[0].revealed ? 1 : 0, S.players[1].revealed ? 1 : 0],
    legalActions: getLegalActions(),
    meta,
  };
}

const rl = readline.createInterface({ input: process.stdin, terminal: false });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.cmd === "quit") {
    process.stdout.write('{"ok":true}\n');
    process.exit(0);
  } else if (msg.cmd === "init") {
    rngState = msg.seed >>> 0;
    sub = null;
    const rule = (msg.rule !== undefined ? msg.rule : 3) & 3;
    S = hq.GL(2, hq.jr(rule));
    const firstP = msg.firstPlayer || 0;
    if (firstP !== 0) {
      S.turn = firstP;
      S.waitFor = firstP;
    }
    const fullDeckArchs = [
      cardToArch[S.discards[0][0]],
      cardToArch[S.discards[1][0]],
      ...S.deck.map((c) => cardToArch[c]),
    ];
    const fullEventDeck = S.tableEvent > 0 ? [S.tableEvent, ...S.eventDeck] : [];
    process.stdout.write(
      JSON.stringify({ setupDeck: fullDeckArchs, setupEvents: fullEventDeck, snap: buildSnapshot() }) + "\n"
    );
  } else if (msg.cmd === "step") {
    const meta = stepAction(msg.action);
    process.stdout.write(JSON.stringify({ snap: buildSnapshot(meta) }) + "\n");
  }
});
