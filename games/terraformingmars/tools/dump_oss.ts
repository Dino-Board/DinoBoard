import {BASE_CARD_MANIFEST, CORP_ERA_CARD_MANIFEST} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/StandardCardManifests';
import {PRELUDE_CARD_MANIFEST} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/prelude/PreludeCardManifest';
import {CardManifest} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/ModuleManifest';
import {Card} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/Card';
import {ActionCard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/ActionCard';
import {PreludeCard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/prelude/PreludeCard';
import {CorporationCard, ActiveCorporationCard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/cards/corporation/CorporationCard';
import {TharsisBoard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/boards/TharsisBoard';
import {ElysiumBoard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/boards/ElysiumBoard';
import {HellasBoard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/boards/HellasBoard';
import {VastitasBorealisBoard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/boards/VastitasBorealisBoard';
import {MarsBoard} from '/tmp/tm_oss_ref/terraforming-mars/src/server/boards/MarsBoard';
import {BoardName} from '/tmp/tm_oss_ref/terraforming-mars/src/common/boards/BoardName';
import {milestoneManifest} from '/tmp/tm_oss_ref/terraforming-mars/src/server/milestones/Milestones';
import {awardManifest} from '/tmp/tm_oss_ref/terraforming-mars/src/server/awards/Awards';
import {DEFAULT_GAME_OPTIONS} from '/tmp/tm_oss_ref/terraforming-mars/src/server/game/GameOptions';
import {SeededRandom} from '/tmp/tm_oss_ref/terraforming-mars/src/common/utils/Random';

const BASE_PROTOS = new Set([
  Card.prototype,
  ActionCard.prototype,
  PreludeCard.prototype,
  CorporationCard.prototype,
  ActiveCorporationCard.prototype,
  Object.prototype,
]);

function getCustomMethods(card: any): string[] {
  const methods = new Set<string>();
  let p = Object.getPrototypeOf(card);
  while (p && !BASE_PROTOS.has(p)) {
    for (const m of Object.getOwnPropertyNames(p)) {
      if (m !== 'constructor') methods.add(m);
    }
    p = Object.getPrototypeOf(p);
  }
  return Array.from(methods);
}

function extractCard(Factory: any, moduleName: string) {
  const card = new Factory();
  const props = card.properties ?? {};
  return {
    name: card.name,
    cardNumber: card.metadata?.cardNumber ?? null,
    module: moduleName,
    type: card.type,
    cost: card.cost ?? 0,
    startingMegaCredits: props.startingMegaCredits ?? card.startingMegaCredits ?? null,
    tags: card.tags ?? [],
    requirements: card.requirements ?? [],
    resourceType: card.resourceType ?? null,
    protectedResources: !!card.protectedResources,
    victoryPoints: card.victoryPoints ?? 0,
    behavior: props.behavior ?? card.behavior ?? null,
    action: props.action ?? (typeof card.action === 'function' ? null : card.action) ?? null,
    firstAction: props.firstAction ?? card.firstAction ?? null,
    reserveUnits: props.reserveUnits ?? null,
    initialActionText: card.initialActionText ?? null,
    cardDiscount: props.cardDiscount ?? card.cardDiscount ?? null,
    cardCost: props.cardCost ?? card.cardCost ?? null,
    globalParameterRequirementBonus: props.globalParameterRequirementBonus ?? null,
    tilesBuilt: card.tilesBuilt ?? [],
    methods: getCustomMethods(card),
  };
}

function extractBoard(board: MarsBoard, boardName: BoardName) {
  const spaces = board.spaces.map((s) => ({
    id: s.id,
    spaceType: s.spaceType,
    x: s.x,
    y: s.y,
    bonus: s.bonus,
    volcanic: !!s.volcanic,
    edge: !!s.edge,
    a9: board.A9[s.id] ?? null,
    adjacentIds: board.getAdjacentSpaces(s).map((n) => n.id),
    spaceCosts: board.spaceCosts(s),
  }));
  const milestones = milestoneManifest.boards[boardName].map((name) => {
    const m = milestoneManifest.createOrThrow(name);
    return {name: m.name, description: m.description};
  });
  const awards = awardManifest.boards[boardName].map((name) => {
    const a = awardManifest.createOrThrow(name);
    return {name: a.name, description: a.description};
  });
  return {
    boardName,
    noctisCitySpaceId: board.noctisCitySpaceId ?? null,
    volcanicSpaceIds: board.volcanicSpaceIds,
    spaces,
    milestones,
    awards,
  };
}

const projectCards: any[] = [];
for (const [, spec] of CardManifest.entries(BASE_CARD_MANIFEST.projectCards)) {
  projectCards.push(extractCard(spec.Factory, 'base'));
}
for (const [, spec] of CardManifest.entries(CORP_ERA_CARD_MANIFEST.projectCards)) {
  projectCards.push(extractCard(spec.Factory, 'corpera'));
}
for (const [, spec] of CardManifest.entries(PRELUDE_CARD_MANIFEST.projectCards)) {
  projectCards.push(extractCard(spec.Factory, 'prelude'));
}

const preludeCards: any[] = [];
for (const [, spec] of CardManifest.entries(PRELUDE_CARD_MANIFEST.preludeCards)) {
  preludeCards.push(extractCard(spec.Factory, 'prelude'));
}

const corpCards: any[] = [];
for (const [, spec] of CardManifest.entries(BASE_CARD_MANIFEST.corporationCards)) {
  corpCards.push(extractCard(spec.Factory, 'base'));
}
for (const [, spec] of CardManifest.entries(CORP_ERA_CARD_MANIFEST.corporationCards)) {
  corpCards.push(extractCard(spec.Factory, 'corpera'));
}
for (const [, spec] of CardManifest.entries(PRELUDE_CARD_MANIFEST.corporationCards)) {
  corpCards.push(extractCard(spec.Factory, 'prelude'));
}

const tharsisBoard = extractBoard(
  TharsisBoard.newInstance(DEFAULT_GAME_OPTIONS, new SeededRandom(1)),
  BoardName.THARSIS,
);
const elysiumBoard = extractBoard(
  ElysiumBoard.newInstance(DEFAULT_GAME_OPTIONS, new SeededRandom(1)),
  BoardName.ELYSIUM,
);
const hellasBoard = extractBoard(
  HellasBoard.newInstance(DEFAULT_GAME_OPTIONS, new SeededRandom(1)),
  BoardName.HELLAS,
);
const vastitasBoard = extractBoard(
  VastitasBorealisBoard.newInstance(DEFAULT_GAME_OPTIONS, new SeededRandom(1)),
  BoardName.VASTITAS_BOREALIS,
);

console.log(JSON.stringify({
  projectCards,
  preludeCards,
  corpCards,
  tharsis: tharsisBoard,
  boards: {
    tharsis: tharsisBoard,
    elysium: elysiumBoard,
    hellas: hellasBoard,
    vastitas_borealis: vastitasBoard,
  },
}, null, 2));
