#include "burgundy_state.h"

#include <algorithm>
#include <stdexcept>

#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::burgundy {

namespace {

inline size_t at(int i) { return static_cast<size_t>(i); }

enum : viz::FieldId {
  kFBoardId = 0,
  kFCurrentPlayer,
  kFGameFirstPlayer,
  kFWinner,
  kFTerminal,
  kFPhase,
  kFRound,
  kFTurnInRound,
  kFWhiteDie,
  kFRoundOrder,
  kFDice,
  kFFreeActions,
  kFBoughtThisTurn,
  kFPendingLen,
  kFPendingKind,
  kFPendingParam0,
  kFPendingParam1,
  kFDepotTiles,
  kFBlackTiles,
  kFDepotGoods,
  kFPhaseRoundGoods,
  kFColorBonusClaimed,
  kFColorBonusFirstSeat,
  kFColorBonusSecondSeat,
  kFRegularBag,
  kFBlackBag,
  kFGoodsBag,
  kFNextBridgePrio,
  kFPlayerDuchy,
  kFPlayerStorage,
  kFPlayerGoods,
  kFPlayerSoldGoods,
  kFPlayerKnowledgeMask,
  kFPlayerVp,
  kFPlayerSilver,
  kFPlayerWorkers,
  kFPlayerBridgePos,
  kFPlayerBridgePrio,
  kFPlayerBonusCount,
  kFPlayerMinesCount,
  kFPlayerScoreCat,
  kFPlayerBoardId,
  kFIs1stEdition,
};

inline bool sample_mixed_1st_edition(std::uint64_t seed) {
  std::uint64_t z = (seed ^ 0xB096D1ED17104ULL) + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) != 0;
}

}  // namespace

BurgundyState::BurgundyState(EditionMode mode) : edition_mode_(mode) {
  reset_with_seed(1);
}

const viz::VisibilitySchema& BurgundyState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;
    auto pub = [&](const char* name, std::vector<int> shape) {
      viz::declare_field(sc, name, viz::all_public(std::move(shape), kNumPlayers));
    };

    pub("board_id", {});
    pub("current_player", {});
    pub("game_first_player", {});
    pub("winner", {});
    pub("terminal", {});
    pub("phase", {});
    pub("round", {});
    pub("turn_in_round", {});
    pub("white_die", {});
    pub("round_order", {kNumPlayers});
    pub("dice", {kNumPlayers, 2});
    pub("free_actions", {});
    pub("bought_this_turn", {});
    pub("pending_len", {});
    pub("pending_kind", {kPendingCap});
    pub("pending_param0", {kPendingCap});
    pub("pending_param1", {kPendingCap});
    pub("depot_tiles", {kTotalDepotSlots});
    pub("black_tiles", {kBlackSlots2P});
    pub("depot_goods", {kNumDepots, kNumGoodsColors});
    pub("phase_round_goods", {kNumRounds});
    pub("color_bonus_claimed", {kNumColors});
    pub("color_bonus_first_seat", {kNumColors});
    pub("color_bonus_second_seat", {kNumColors});
    pub("regular_bag", {kNumTileKinds});
    pub("black_bag", {kNumTileKinds});
    pub("goods_bag", {kNumGoodsColors});
    pub("next_bridge_prio", {});
    pub("player_duchy", {kNumPlayers, kNumHexes});
    pub("player_storage", {kNumPlayers, kStorageCap});
    pub("player_goods", {kNumPlayers, kNumGoodsColors});
    pub("player_sold_goods", {kNumPlayers, kNumGoodsColors});
    pub("player_knowledge_mask", {kNumPlayers});
    pub("player_vp", {kNumPlayers});
    pub("player_silver", {kNumPlayers});
    pub("player_workers", {kNumPlayers});
    pub("player_bridge_pos", {kNumPlayers});
    pub("player_bridge_prio", {kNumPlayers});
    pub("player_bonus_count", {kNumPlayers});
    pub("player_mines_count", {kNumPlayers});
    pub("player_score_cat", {kNumPlayers, 6});
    pub("player_board_id", {kNumPlayers});
    pub("is_1st_edition", {});
    return sc;
  }();
  return s;
}

int BurgundyState::draw_from_regular_bag(BurgundyData& d, int color, std::mt19937_64& rng) {
  int lo = 0, hi = 0;
  switch (color) {
    case kColBuilding:  lo = kTileBuildingBase;  hi = kTileLivestockBase; break;
    case kColLivestock: lo = kTileLivestockBase; hi = kTileKnowledgeBase; break;
    case kColKnowledge: lo = kTileKnowledgeBase; hi = kTileCastle;        break;
    case kColCastle:    lo = kTileCastle;        hi = kTileCastle + 1;    break;
    case kColMine:      lo = kTileMine;          hi = kTileMine + 1;      break;
    case kColShip:      lo = kTileShip;          hi = kTileShip + 1;      break;
    default: return -1;
  }
  int total = 0;
  for (int tid = lo; tid < hi; ++tid) total += d.regular_bag[at(tid)];
  if (total <= 0) return -1;
  std::uniform_int_distribution<int> dist(0, total - 1);
  int pick = dist(rng);
  for (int tid = lo; tid < hi; ++tid) {
    int c = d.regular_bag[at(tid)];
    if (pick < c) {
      d.regular_bag[at(tid)] = static_cast<uint8_t>(c - 1);
      return tid;
    }
    pick -= c;
  }
  return -1;
}

int BurgundyState::draw_from_black_bag(BurgundyData& d, std::mt19937_64& rng) {
  int total = 0;
  for (int tid = 0; tid < kNumTileKinds; ++tid) total += d.black_bag[at(tid)];
  if (total <= 0) return -1;
  std::uniform_int_distribution<int> dist(0, total - 1);
  int pick = dist(rng);
  for (int tid = 0; tid < kNumTileKinds; ++tid) {
    int c = d.black_bag[at(tid)];
    if (pick < c) {
      d.black_bag[at(tid)] = static_cast<uint8_t>(c - 1);
      return tid;
    }
    pick -= c;
  }
  return -1;
}

int BurgundyState::draw_from_goods_bag(BurgundyData& d, std::mt19937_64& rng) {
  int total = 0;
  for (int c = 0; c < kNumGoodsColors; ++c) total += d.goods_bag[at(c)];
  if (total <= 0) return -1;
  std::uniform_int_distribution<int> dist(0, total - 1);
  int pick = dist(rng);
  for (int c = 0; c < kNumGoodsColors; ++c) {
    int cnt = d.goods_bag[at(c)];
    if (pick < cnt) {
      d.goods_bag[at(c)] = static_cast<uint8_t>(cnt - 1);
      return c;
    }
    pick -= cnt;
  }
  return -1;
}

void BurgundyState::setup_phase(BurgundyData& d, std::mt19937_64& rng) {
  // 2019 official rules: remove all remaining hex tiles from board (keep goods on depots!).
  d.depot_tiles.fill(-1);
  d.black_tiles.fill(-1);

  for (int dep = 0; dep < kNumDepots; ++dep) {
    for (int s = 0; s < kDepotSlots2P; ++s) {
      int col = kDepot2PColors[at(dep)][at(s)];
      d.depot_tiles[at(dep * kDepotSlots2P + s)] =
          static_cast<int8_t>(draw_from_regular_bag(d, col, rng));
    }
  }
  for (int s = 0; s < kBlackSlots2P; ++s) {
    d.black_tiles[at(s)] = static_cast<int8_t>(draw_from_black_bag(d, rng));
  }
  for (int r = 0; r < kNumRounds; ++r) {
    d.phase_round_goods[at(r)] = static_cast<int8_t>(draw_from_goods_bag(d, rng));
  }
}

void BurgundyState::setup_round(BurgundyData& d, std::mt19937_64& rng) {
  // Determine round turn order from bridge position (higher pos first; tie -> higher prio first).
  const auto& p0 = d.players[0];
  const auto& p1 = d.players[1];
  bool p0_first = (p0.bridge_pos > p1.bridge_pos) ||
                  (p0.bridge_pos == p1.bridge_pos && p0.bridge_prio >= p1.bridge_prio);
  d.round_order[0] = p0_first ? 0 : 1;
  d.round_order[1] = p0_first ? 1 : 0;

  // Roll white die and place current round's goods tile on that depot.
  std::uniform_int_distribution<int> d6(1, 6);
  d.white_die = static_cast<int8_t>(d6(rng));
  int g = d.phase_round_goods[at(d.round)];
  if (g >= 0 && g < kNumGoodsColors) {
    d.depot_goods[at(d.white_die - 1)][at(g)] += 1;
    d.phase_round_goods[at(d.round)] = -1;
  }

  // Roll both players' 2 dice simultaneously (all visible).
  for (int p = 0; p < kNumPlayers; ++p) {
    int a = d6(rng);
    int b = d6(rng);
    if (a > b) std::swap(a, b);  // canonical sorted order eliminates die permutation symmetry!
    d.dice[at(p)][0] = static_cast<int8_t>(a);
    d.dice[at(p)][1] = static_cast<int8_t>(b);
  }

  d.turn_in_round = 0;
  d.current_player = d.round_order[0];
  d.free_actions = 0;
  d.bought_this_turn = 0;
  d.pending_len = 0;
}

void BurgundyState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  undo_stack.clear();
  data = BurgundyData{};
  if (edition_mode_ == EditionMode::kFirst) {
    data.is_1st_edition = true;
  } else if (edition_mode_ == EditionMode::kMixed50) {
    data.is_1st_edition = sample_mixed_1st_edition(seed);
  } else {
    data.is_1st_edition = false;
  }

  std::mt19937_64 rng(seed);
  // Independently sample each player's duchy across BGA official boards #1..#10 (0..9); boards may differ.
  std::uniform_int_distribution<int> board_dist(0, kNumBoards - 1);
  data.player_board_id[0] = static_cast<int8_t>(board_dist(rng));
  data.player_board_id[1] = static_cast<int8_t>(board_dist(rng));
  data.board_id = data.player_board_id[0];
  // First player fixed to seat 0 (standard DinoBoard convention; eval swaps seats symmetrically).
  data.game_first_player = 0;
  data.current_player = 0;
  data.winner = -1;
  data.terminal = false;
  data.phase = 0;
  data.round = 0;
  data.turn_in_round = 0;
  data.color_bonus_claimed.fill(0);
  data.color_bonus_first_seat.fill(-1);
  data.color_bonus_second_seat.fill(-1);

  // Initialize exact 2019 164-tile supply bags:
  data.regular_bag.fill(0);
  data.black_bag.fill(0);
  // 8 buildings: 5 regular + 2 black each (40 + 16 = 56)
  for (int b = 0; b < kNumBuildings; ++b) {
    data.regular_bag[at(kTileBuildingBase + b)] = 5;
    data.black_bag[at(kTileBuildingBase + b)] = 2;
  }
  // 4 animals: regular (2,2,3,3,4) = 5 each (20); black (3,4) = 2 each (8) -> 28 total
  for (int a = 0; a < kNumAnimals; ++a) {
    data.regular_bag[at(make_livestock_tile(a, 2))] = 2;
    data.regular_bag[at(make_livestock_tile(a, 3))] = 2;
    data.regular_bag[at(make_livestock_tile(a, 4))] = 1;
    data.black_bag[at(make_livestock_tile(a, 3))] = 1;
    data.black_bag[at(make_livestock_tile(a, 4))] = 1;
  }
  // 26 knowledge tiles: 6 black (#7, #12, #15, #24, #25, #26), 20 regular
  for (int k = 1; k <= kNumKnowledge; ++k) {
    int tid = make_knowledge_tile(k);
    if (is_black_knowledge(k)) {
      data.black_bag[at(tid)] = 1;
    } else {
      data.regular_bag[at(tid)] = 1;
    }
  }
  // Castles: 14 regular minus 2 starting castles = 12 regular, 2 black
  data.regular_bag[at(kTileCastle)] = 12;
  data.black_bag[at(kTileCastle)] = 2;
  // Mines: 10 regular, 2 black
  data.regular_bag[at(kTileMine)] = 10;
  data.black_bag[at(kTileMine)] = 2;
  // Ships: 20 regular, 6 black
  data.regular_bag[at(kTileShip)] = 20;
  data.black_bag[at(kTileShip)] = 6;

  // 42 goods tiles: 7 of each of 6 colors
  data.goods_bag.fill(kGoodsPerColor);

  // Initialize players
  for (int p = 0; p < kNumPlayers; ++p) {
    auto& ps = data.players[at(p)];
    ps = PlayerState{};
    ps.duchy.fill(-1);
    ps.filled_mask = 0;
    ps.storage.fill(-1);
    ps.goods.fill(0);
    ps.sold_goods.fill(0);
    ps.knowledge_mask = 0;
    ps.vp = 0;
    ps.silver = 1;
    ps.workers = (p == 0) ? 1 : 2;  // 1st player starts with 1 worker, 2nd with 2 workers
    ps.bridge_pos = 0;
    ps.bridge_prio = (p == 0) ? 1 : 0;
    ps.bonus_tiles_count = 0;
    ps.mines_count = 0;
    ps.score_cat.fill(0);
    // Deal 3 random starting goods
    for (int i = 0; i < 3; ++i) {
      int g = draw_from_goods_bag(data, rng);
      if (g >= 0) ps.goods[at(g)] += 1;
    }
  }
  data.next_bridge_prio = 2;

  setup_phase(data, rng);
  // BGA Identical (random) setup: Phase A tiles & starting goods are visible before choosing starting castles.
  // Round 1 dice & white die goods are rolled right after both players place their starting castles.
  data.round_order = {0, 1};
  data.dice[0] = {0, 0};
  data.dice[1] = {0, 0};
  data.white_die = 0;
  data.current_player = 0;
  data.pending_len = 0;
  data.push_pending(kPendChooseStartCastle, 0, -1);
  viz::init_viz(*this, schema());
}

StateHash64 BurgundyState::state_hash() const {
  std::size_t h = 0;
  auto mix = [&](std::size_t v) { hash_combine(h, v); };
  mix(static_cast<std::size_t>(data.player_board_id[0]));
  mix(static_cast<std::size_t>(data.player_board_id[1]));
  mix(static_cast<std::size_t>(data.current_player));
  mix(static_cast<std::size_t>(data.winner + 1));
  mix(static_cast<std::size_t>(data.terminal ? 1 : 0));
  mix(static_cast<std::size_t>(data.phase));
  mix(static_cast<std::size_t>(data.round));
  mix(static_cast<std::size_t>(data.turn_in_round));
  mix(static_cast<std::size_t>(data.white_die));
  mix(static_cast<std::size_t>(data.round_order[0]));
  mix(static_cast<std::size_t>(data.round_order[1]));
  for (int p = 0; p < kNumPlayers; ++p) {
    mix(static_cast<std::size_t>(data.dice[at(p)][0]));
    mix(static_cast<std::size_t>(data.dice[at(p)][1]));
  }
  mix(static_cast<std::size_t>(data.free_actions));
  mix(static_cast<std::size_t>(data.bought_this_turn));
  mix(static_cast<std::size_t>(data.pending_len));
  for (int i = 0; i < data.pending_len; ++i) {
    mix(static_cast<std::size_t>(data.pending[at(i)].kind));
    mix(static_cast<std::size_t>(data.pending[at(i)].param0 + 16));
    mix(static_cast<std::size_t>(data.pending[at(i)].param1 + 16));
  }
  for (int8_t t : data.depot_tiles) mix(static_cast<std::size_t>(t + 1));
  for (int8_t t : data.black_tiles) mix(static_cast<std::size_t>(t + 1));
  for (int dep = 0; dep < kNumDepots; ++dep) {
    for (uint8_t c : data.depot_goods[at(dep)]) mix(c);
  }
  for (int8_t g : data.phase_round_goods) mix(static_cast<std::size_t>(g + 1));
  for (int c = 0; c < kNumColors; ++c) {
    mix(static_cast<std::size_t>(data.color_bonus_claimed[at(c)]));
    mix(static_cast<std::size_t>(data.color_bonus_first_seat[at(c)] + 1));
    mix(static_cast<std::size_t>(data.color_bonus_second_seat[at(c)] + 1));
  }
  for (uint8_t c : data.regular_bag) mix(c);
  for (uint8_t c : data.black_bag) mix(c);
  for (uint8_t c : data.goods_bag) mix(c);
  for (int p = 0; p < kNumPlayers; ++p) {
    const auto& ps = data.players[at(p)];
    for (int8_t t : ps.duchy) mix(static_cast<std::size_t>(t + 1));
    for (int8_t t : ps.storage) mix(static_cast<std::size_t>(t + 1));
    for (uint8_t g : ps.goods) mix(g);
    for (uint8_t g : ps.sold_goods) mix(g);
    mix(static_cast<std::size_t>(ps.knowledge_mask));
    mix(static_cast<std::size_t>(ps.vp + 1000));
    mix(static_cast<std::size_t>(ps.silver));
    mix(static_cast<std::size_t>(ps.workers));
    mix(static_cast<std::size_t>(ps.bridge_pos));
    mix(static_cast<std::size_t>(ps.bridge_prio));
    mix(static_cast<std::size_t>(ps.bonus_tiles_count));
  }
  mix(static_cast<std::size_t>(data.is_1st_edition ? 1 : 0));
  return static_cast<StateHash64>(h);
}

std::any BurgundyState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  switch (fid) {
    case kFBoardId: return static_cast<int>(data.board_id);
    case kFCurrentPlayer: return static_cast<int>(data.current_player);
    case kFGameFirstPlayer: return static_cast<int>(data.game_first_player);
    case kFWinner: return static_cast<int>(data.winner);
    case kFTerminal: return static_cast<int>(data.terminal ? 1 : 0);
    case kFPhase: return static_cast<int>(data.phase);
    case kFRound: return static_cast<int>(data.round);
    case kFTurnInRound: return static_cast<int>(data.turn_in_round);
    case kFWhiteDie: return static_cast<int>(data.white_die);
    case kFRoundOrder: return static_cast<int>(data.round_order[at(idx[0])]);
    case kFDice: return static_cast<int>(data.dice[at(idx[0])][at(idx[1])]);
    case kFFreeActions: return static_cast<int>(data.free_actions);
    case kFBoughtThisTurn: return static_cast<int>(data.bought_this_turn);
    case kFPendingLen: return static_cast<int>(data.pending_len);
    case kFPendingKind: return static_cast<int>(data.pending[at(idx[0])].kind);
    case kFPendingParam0: return static_cast<int>(data.pending[at(idx[0])].param0);
    case kFPendingParam1: return static_cast<int>(data.pending[at(idx[0])].param1);
    case kFDepotTiles: return static_cast<int>(data.depot_tiles[at(idx[0])]);
    case kFBlackTiles: return static_cast<int>(data.black_tiles[at(idx[0])]);
    case kFDepotGoods: return static_cast<int>(data.depot_goods[at(idx[0])][at(idx[1])]);
    case kFPhaseRoundGoods: return static_cast<int>(data.phase_round_goods[at(idx[0])]);
    case kFColorBonusClaimed: return static_cast<int>(data.color_bonus_claimed[at(idx[0])]);
    case kFColorBonusFirstSeat: return static_cast<int>(data.color_bonus_first_seat[at(idx[0])]);
    case kFColorBonusSecondSeat: return static_cast<int>(data.color_bonus_second_seat[at(idx[0])]);
    case kFRegularBag: return static_cast<int>(data.regular_bag[at(idx[0])]);
    case kFBlackBag: return static_cast<int>(data.black_bag[at(idx[0])]);
    case kFGoodsBag: return static_cast<int>(data.goods_bag[at(idx[0])]);
    case kFNextBridgePrio: return static_cast<int>(data.next_bridge_prio);
    case kFPlayerDuchy: return static_cast<int>(data.players[at(idx[0])].duchy[at(idx[1])]);
    case kFPlayerStorage: return static_cast<int>(data.players[at(idx[0])].storage[at(idx[1])]);
    case kFPlayerGoods: return static_cast<int>(data.players[at(idx[0])].goods[at(idx[1])]);
    case kFPlayerSoldGoods: return static_cast<int>(data.players[at(idx[0])].sold_goods[at(idx[1])]);
    case kFPlayerKnowledgeMask: return static_cast<int>(data.players[at(idx[0])].knowledge_mask);
    case kFPlayerVp: return static_cast<int>(data.players[at(idx[0])].vp);
    case kFPlayerSilver: return static_cast<int>(data.players[at(idx[0])].silver);
    case kFPlayerWorkers: return static_cast<int>(data.players[at(idx[0])].workers);
    case kFPlayerBridgePos: return static_cast<int>(data.players[at(idx[0])].bridge_pos);
    case kFPlayerBridgePrio: return static_cast<int>(data.players[at(idx[0])].bridge_prio);
    case kFPlayerBonusCount: return static_cast<int>(data.players[at(idx[0])].bonus_tiles_count);
    case kFPlayerMinesCount: return static_cast<int>(data.players[at(idx[0])].mines_count);
    case kFPlayerScoreCat: return static_cast<int>(data.players[at(idx[0])].score_cat[at(idx[1])]);
    case kFPlayerBoardId: return static_cast<int>(data.player_board_id[at(idx[0])]);
    case kFIs1stEdition: return static_cast<int>(data.is_1st_edition ? 1 : 0);
    default: throw std::out_of_range("BurgundyState::read_field_slot unknown fid");
  }
}

void BurgundyState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  const int v = std::any_cast<int>(value);
  switch (fid) {
    case kFBoardId: data.board_id = static_cast<int8_t>(v); return;
    case kFCurrentPlayer: data.current_player = static_cast<int8_t>(v); return;
    case kFGameFirstPlayer: data.game_first_player = static_cast<int8_t>(v); return;
    case kFWinner: data.winner = static_cast<int8_t>(v); return;
    case kFTerminal: data.terminal = (v != 0); return;
    case kFPhase: data.phase = static_cast<int8_t>(v); return;
    case kFRound: data.round = static_cast<int8_t>(v); return;
    case kFTurnInRound: data.turn_in_round = static_cast<int8_t>(v); return;
    case kFWhiteDie: data.white_die = static_cast<int8_t>(v); return;
    case kFRoundOrder: data.round_order[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFDice: data.dice[at(idx[0])][at(idx[1])] = static_cast<int8_t>(v); return;
    case kFFreeActions: data.free_actions = static_cast<int8_t>(v); return;
    case kFBoughtThisTurn: data.bought_this_turn = static_cast<int8_t>(v); return;
    case kFPendingLen: data.pending_len = static_cast<int8_t>(v); return;
    case kFPendingKind: data.pending[at(idx[0])].kind = static_cast<int8_t>(v); return;
    case kFPendingParam0: data.pending[at(idx[0])].param0 = static_cast<int8_t>(v); return;
    case kFPendingParam1: data.pending[at(idx[0])].param1 = static_cast<int8_t>(v); return;
    case kFDepotTiles: data.depot_tiles[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFBlackTiles: data.black_tiles[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFDepotGoods: data.depot_goods[at(idx[0])][at(idx[1])] = static_cast<uint8_t>(v); return;
    case kFPhaseRoundGoods: data.phase_round_goods[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFColorBonusClaimed: data.color_bonus_claimed[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFColorBonusFirstSeat: data.color_bonus_first_seat[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFColorBonusSecondSeat: data.color_bonus_second_seat[at(idx[0])] = static_cast<int8_t>(v); return;
    case kFRegularBag: data.regular_bag[at(idx[0])] = static_cast<uint8_t>(v); return;
    case kFBlackBag: data.black_bag[at(idx[0])] = static_cast<uint8_t>(v); return;
    case kFGoodsBag: data.goods_bag[at(idx[0])] = static_cast<uint8_t>(v); return;
    case kFNextBridgePrio: data.next_bridge_prio = static_cast<int16_t>(v); return;
    case kFPlayerDuchy: {
      auto& ps = data.players[at(idx[0])];
      ps.duchy[at(idx[1])] = static_cast<int8_t>(v);
      if (v >= 0) ps.filled_mask |= (uint64_t{1} << idx[1]);
      else ps.filled_mask &= ~(uint64_t{1} << idx[1]);
      return;
    }
    case kFPlayerStorage: data.players[at(idx[0])].storage[at(idx[1])] = static_cast<int8_t>(v); return;
    case kFPlayerGoods: data.players[at(idx[0])].goods[at(idx[1])] = static_cast<uint8_t>(v); return;
    case kFPlayerSoldGoods: data.players[at(idx[0])].sold_goods[at(idx[1])] = static_cast<uint8_t>(v); return;
    case kFPlayerKnowledgeMask: data.players[at(idx[0])].knowledge_mask = static_cast<uint32_t>(v); return;
    case kFPlayerVp: data.players[at(idx[0])].vp = static_cast<int16_t>(v); return;
    case kFPlayerSilver: data.players[at(idx[0])].silver = static_cast<int16_t>(v); return;
    case kFPlayerWorkers: data.players[at(idx[0])].workers = static_cast<int16_t>(v); return;
    case kFPlayerBridgePos: data.players[at(idx[0])].bridge_pos = static_cast<int8_t>(v); return;
    case kFPlayerBridgePrio: data.players[at(idx[0])].bridge_prio = static_cast<int8_t>(v); return;
    case kFPlayerBonusCount: data.players[at(idx[0])].bonus_tiles_count = static_cast<int8_t>(v); return;
    case kFPlayerMinesCount: data.players[at(idx[0])].mines_count = static_cast<int8_t>(v); return;
    case kFPlayerScoreCat: data.players[at(idx[0])].score_cat[at(idx[1])] = static_cast<int16_t>(v); return;
    case kFPlayerBoardId:
      data.player_board_id[at(idx[0])] = static_cast<int8_t>(std::max(0, std::min(kNumBoards - 1, v)));
      if (idx[0] == 0) data.board_id = data.player_board_id[0];
      return;
    case kFIs1stEdition:
      data.is_1st_edition = (v != 0);
      return;
    default: throw std::out_of_range("BurgundyState::write_field_slot unknown fid");
  }
}

void BurgundyState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  h.add(static_cast<std::size_t>(fid));
  for (int i : idx) h.add(i);
  h.add(std::any_cast<int>(read_field_slot(fid, idx)));
}

void BurgundyState::hash_field_bulk(Hasher& h, viz::FieldId fid,
                                    const viz::VizTensor& v, int perspective) const {
  const std::size_t np = static_cast<std::size_t>(v.viewer_count());
  const std::size_t p_off = static_cast<std::size_t>(perspective);
  const auto fid_s = static_cast<std::size_t>(fid);
  auto hash_scalar = [&](int val) {
    h.add(fid_s);
    if (v.data[p_off]) h.add(val);
    else h.combine(kHiddenHashSentinel);
  };
  auto hash_1d = [&](int n, auto&& getter) {
    for (int i = 0; i < n; ++i) {
      h.add(fid_s);
      h.add(i);
      if (v.data[static_cast<std::size_t>(i) * np + p_off]) h.add(getter(i));
      else h.combine(kHiddenHashSentinel);
    }
  };
  auto hash_2d = [&](int d0, int d1, auto&& getter) {
    std::size_t row_base = 0;
    const std::size_t row_stride = static_cast<std::size_t>(d1) * np;
    for (int i = 0; i < d0; ++i, row_base += row_stride) {
      std::size_t off = row_base + p_off;
      for (int j = 0; j < d1; ++j, off += np) {
        h.add(fid_s);
        h.add(i);
        h.add(j);
        if (v.data[off]) h.add(getter(i, j));
        else h.combine(kHiddenHashSentinel);
      }
    }
  };
  switch (fid) {
    case kFBoardId: hash_scalar(static_cast<int>(data.board_id)); return;
    case kFCurrentPlayer: hash_scalar(static_cast<int>(data.current_player)); return;
    case kFGameFirstPlayer: hash_scalar(static_cast<int>(data.game_first_player)); return;
    case kFWinner: hash_scalar(static_cast<int>(data.winner)); return;
    case kFTerminal: hash_scalar(data.terminal ? 1 : 0); return;
    case kFPhase: hash_scalar(static_cast<int>(data.phase)); return;
    case kFRound: hash_scalar(static_cast<int>(data.round)); return;
    case kFTurnInRound: hash_scalar(static_cast<int>(data.turn_in_round)); return;
    case kFWhiteDie: hash_scalar(static_cast<int>(data.white_die)); return;
    case kFRoundOrder: hash_1d(kNumPlayers, [&](int i) { return static_cast<int>(data.round_order[at(i)]); }); return;
    case kFDice: hash_2d(kNumPlayers, 2, [&](int p, int d) { return static_cast<int>(data.dice[at(p)][at(d)]); }); return;
    case kFFreeActions: hash_scalar(static_cast<int>(data.free_actions)); return;
    case kFBoughtThisTurn: hash_scalar(static_cast<int>(data.bought_this_turn)); return;
    case kFPendingLen: hash_scalar(static_cast<int>(data.pending_len)); return;
    case kFPendingKind: hash_1d(kPendingCap, [&](int i) { return static_cast<int>(data.pending[at(i)].kind); }); return;
    case kFPendingParam0: hash_1d(kPendingCap, [&](int i) { return static_cast<int>(data.pending[at(i)].param0); }); return;
    case kFPendingParam1: hash_1d(kPendingCap, [&](int i) { return static_cast<int>(data.pending[at(i)].param1); }); return;
    case kFDepotTiles: hash_1d(kTotalDepotSlots, [&](int i) { return static_cast<int>(data.depot_tiles[at(i)]); }); return;
    case kFBlackTiles: hash_1d(kBlackSlots2P, [&](int i) { return static_cast<int>(data.black_tiles[at(i)]); }); return;
    case kFDepotGoods: hash_2d(kNumDepots, kNumGoodsColors, [&](int dep, int c) { return static_cast<int>(data.depot_goods[at(dep)][at(c)]); }); return;
    case kFPhaseRoundGoods: hash_1d(kNumRounds, [&](int i) { return static_cast<int>(data.phase_round_goods[at(i)]); }); return;
    case kFColorBonusClaimed: hash_1d(kNumColors, [&](int i) { return static_cast<int>(data.color_bonus_claimed[at(i)]); }); return;
    case kFColorBonusFirstSeat: hash_1d(kNumColors, [&](int i) { return static_cast<int>(data.color_bonus_first_seat[at(i)]); }); return;
    case kFColorBonusSecondSeat: hash_1d(kNumColors, [&](int i) { return static_cast<int>(data.color_bonus_second_seat[at(i)]); }); return;
    case kFRegularBag: hash_1d(kNumTileKinds, [&](int i) { return static_cast<int>(data.regular_bag[at(i)]); }); return;
    case kFBlackBag: hash_1d(kNumTileKinds, [&](int i) { return static_cast<int>(data.black_bag[at(i)]); }); return;
    case kFGoodsBag: hash_1d(kNumGoodsColors, [&](int i) { return static_cast<int>(data.goods_bag[at(i)]); }); return;
    case kFNextBridgePrio: hash_scalar(static_cast<int>(data.next_bridge_prio)); return;
    case kFPlayerDuchy: hash_2d(kNumPlayers, kNumHexes, [&](int p, int i) { return static_cast<int>(data.players[at(p)].duchy[at(i)]); }); return;
    case kFPlayerStorage: hash_2d(kNumPlayers, kStorageCap, [&](int p, int i) { return static_cast<int>(data.players[at(p)].storage[at(i)]); }); return;
    case kFPlayerGoods: hash_2d(kNumPlayers, kNumGoodsColors, [&](int p, int i) { return static_cast<int>(data.players[at(p)].goods[at(i)]); }); return;
    case kFPlayerSoldGoods: hash_2d(kNumPlayers, kNumGoodsColors, [&](int p, int i) { return static_cast<int>(data.players[at(p)].sold_goods[at(i)]); }); return;
    case kFPlayerKnowledgeMask: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].knowledge_mask); }); return;
    case kFPlayerVp: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].vp); }); return;
    case kFPlayerSilver: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].silver); }); return;
    case kFPlayerWorkers: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].workers); }); return;
    case kFPlayerBridgePos: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].bridge_pos); }); return;
    case kFPlayerBridgePrio: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].bridge_prio); }); return;
    case kFPlayerBonusCount: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].bonus_tiles_count); }); return;
    case kFPlayerMinesCount: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.players[at(p)].mines_count); }); return;
    case kFPlayerScoreCat: hash_2d(kNumPlayers, 6, [&](int p, int i) { return static_cast<int>(data.players[at(p)].score_cat[at(i)]); }); return;
    case kFPlayerBoardId: hash_1d(kNumPlayers, [&](int p) { return static_cast<int>(data.player_board_id[at(p)]); }); return;
    case kFIs1stEdition: hash_scalar(data.is_1st_edition ? 1 : 0); return;
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

}  // namespace board_ai::burgundy
