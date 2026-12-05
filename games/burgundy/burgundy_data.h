#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace board_ai::burgundy {

inline constexpr int kNumPlayers = 2;
inline constexpr int kNumPhases = 5;   // A..E -> 0..4
inline constexpr int kNumRounds = 5;   // 1..5 -> 0..4
inline constexpr int kNumDepots = 6;   // 1..6 -> 0..5
inline constexpr int kDepotSlots2P = 2;
inline constexpr int kTotalDepotSlots = kNumDepots * kDepotSlots2P;  // 12
inline constexpr int kBlackSlots2P = 4;
inline constexpr int kStorageCap = 3;
inline constexpr int kGoodsStorageCap = 3;
inline constexpr int kNumGoodsColors = 6;  // goods kind 0..5 -> die 1..6
inline constexpr int kGoodsPerColor = 7;   // 42 total goods tiles
inline constexpr int kNumHexes = 37;
inline constexpr int kNumBoards = 10;      // BGA official base duchies #1..#10 (0-based 0..9)
inline constexpr int kMaxRegions = 24;     // max contiguous areas across all 10 boards (#8 has 21)
inline constexpr int kStartCastleHex = 18; // center hex (0,0) used by beginner setup on #1/#2
inline constexpr int kPendingCap = 8;      // nested effect stack capacity (castle -> townhall -> ship -> keep)

// 6 hex tile colors
enum Color : int {
  kColBuilding = 0,   // beige
  kColLivestock = 1,  // light green
  kColKnowledge = 2,  // yellow (monastery)
  kColCastle = 3,     // dark green
  kColMine = 4,       // gray
  kColShip = 5,       // blue
  kNumColors = 6,
};

// 8 beige buildings (exact 2019 edition)
enum Building : int {
  kBldMarket = 0,         // take ship or livestock from numbered depot
  kBldCarpenter = 1,      // take building from numbered depot
  kBldChurch = 2,         // take mine, knowledge, or castle from numbered depot
  kBldWarehouse = 3,      // sell one goods type without die
  kBldBoardingHouse = 4,  // +4 workers
  kBldBank = 5,           // +2 silver
  kBldTownHall = 6,       // place second tile from storage (any color/number)
  kBldWatchtower = 7,     // +4 VP immediately
  kNumBuildings = 8,
};

// 4 livestock types
enum Animal : int {
  kAnimSheep = 0,
  kAnimCattle = 1,
  kAnimPig = 2,
  kAnimChicken = 3,  // 2019: dark brown horned animal
  kNumAnimals = 4,
};

// 26 base-game knowledge / monastery tiles (0-based 0..25 -> #1..#26)
inline constexpr int kNumKnowledge = 26;

// Canonical TileId space (0..48; -1 = empty):
//   0..7   : Building (b = id)
//   8..19  : Livestock (animal = (id-8)/3, count = 2 + (id-8)%3)
//   20..45 : Knowledge (k = id - 20, i.e. 1-based #k+1)
//   46     : Castle
//   47     : Mine
//   48     : Ship
inline constexpr int kTileBuildingBase = 0;
inline constexpr int kTileLivestockBase = 8;
inline constexpr int kTileKnowledgeBase = 20;
inline constexpr int kTileCastle = 46;
inline constexpr int kTileMine = 47;
inline constexpr int kTileShip = 48;
inline constexpr int kNumTileKinds = 49;

inline constexpr int tile_color(int tid) {
  if (tid < 0) return -1;
  if (tid < kTileLivestockBase) return kColBuilding;
  if (tid < kTileKnowledgeBase) return kColLivestock;
  if (tid < kTileCastle) return kColKnowledge;
  if (tid == kTileCastle) return kColCastle;
  if (tid == kTileMine) return kColMine;
  if (tid == kTileShip) return kColShip;
  return -1;
}

inline constexpr int tile_building(int tid) {
  return (tid >= kTileBuildingBase && tid < kTileLivestockBase) ? (tid - kTileBuildingBase) : -1;
}

inline constexpr int tile_animal(int tid) {
  return (tid >= kTileLivestockBase && tid < kTileKnowledgeBase) ? ((tid - kTileLivestockBase) / 3) : -1;
}

inline constexpr int tile_animal_count(int tid) {
  return (tid >= kTileLivestockBase && tid < kTileKnowledgeBase) ? (2 + ((tid - kTileLivestockBase) % 3)) : 0;
}

inline constexpr int tile_knowledge(int tid) {
  // Returns 1..26 for knowledge tiles, 0 otherwise
  return (tid >= kTileKnowledgeBase && tid < kTileCastle) ? (tid - kTileKnowledgeBase + 1) : 0;
}

inline constexpr int make_livestock_tile(int animal, int count) {
  return kTileLivestockBase + animal * 3 + (count - 2);
}

inline constexpr int make_knowledge_tile(int k_1based) {
  return kTileKnowledgeBase + (k_1based - 1);
}

// Official 2019 mapping of knowledge tiles #16..#23 to the 8 buildings
inline constexpr std::array<int, 8> kKnowledge16To23Building = {
    kBldWarehouse,      // #16
    kBldWatchtower,     // #17
    kBldCarpenter,      // #18
    kBldChurch,         // #19
    kBldMarket,         // #20
    kBldBoardingHouse,  // #21
    kBldBank,           // #22
    kBldTownHall,       // #23
};

// Official 2019 6 black-backed knowledge tiles: #7, #12, #15, #24, #25, #26
inline constexpr bool is_black_knowledge(int k_1based) {
  return k_1based == 7 || k_1based == 12 || k_1based == 15 ||
         k_1based == 24 || k_1based == 25 || k_1based == 26;
}

// Official 2-player depot layout:
inline constexpr std::array<std::array<int, kDepotSlots2P>, kNumDepots> kDepot2PColors = {{
    {{kColBuilding, kColShip}},       // Depot 1
    {{kColKnowledge, kColCastle}},    // Depot 2
    {{kColLivestock, kColBuilding}},  // Depot 3
    {{kColShip, kColBuilding}},       // Depot 4
    {{kColMine, kColKnowledge}},      // Depot 5
    {{kColBuilding, kColLivestock}},  // Depot 6
}};

// Scoring tables (2019 official 2-player rules)
inline constexpr std::array<int, 9> kAreaPoints = {0, 1, 3, 6, 10, 15, 21, 28, 36};
inline constexpr std::array<int, kNumPhases> kPhaseBonus = {10, 8, 6, 4, 2};
inline constexpr int kBonusLarge2P = 5;
inline constexpr int kBonusSmall2P = 2;
inline constexpr int kGoodsSellVP2P = 2;

inline constexpr std::array<int, kNumColors> kColorTotalHexes = {
    12, 6, 6, 4, 3, 6,  // Building, Livestock, Knowledge, Castle (incl. start), Mine, Ship
};

struct HexDef {
  int8_t q;
  int8_t r;
  int8_t color;
  int8_t region;
  int8_t die;  // 1..6
};

// Universal 37-hex axial grid (q, r) and universal die numbers shared identically by ALL 10 official boards!
inline constexpr std::array<int8_t, kNumHexes> kUniversalHexQ = {
     0,  1,  2,  3,
    -1,  0,  1,  2,  3,
    -2, -1,  0,  1,  2,  3,
    -3, -2, -1,  0,  1,  2,  3,
    -3, -2, -1,  0,  1,  2,
    -3, -2, -1,  0,  1,
    -3, -2, -1,  0,
};

inline constexpr std::array<int8_t, kNumHexes> kUniversalHexR = {
    -3, -3, -3, -3,
    -2, -2, -2, -2, -2,
    -1, -1, -1, -1, -1, -1,
     0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  1,  1,
     2,  2,  2,  2,  2,
     3,  3,  3,  3,
};

inline constexpr std::array<int8_t, kNumHexes> kUniversalHexDie = {
    6, 5, 4, 3,
    2, 1, 6, 5, 4,
    5, 4, 3, 1, 2, 3,
    6, 1, 2, 6, 5, 4, 1,
    2, 5, 4, 3, 1, 2,
    6, 1, 2, 5, 6,
    3, 4, 1, 3,
};

// All 10 official BGA duchy boards (#1..#10), verified 100% pixel-by-pixel against official diagrams & BGA.
// Note: 2019/BGA Board #2 is the new symmetrical board; 2011 original Board #2 ("Big City") is BGA Board #10.
inline constexpr std::array<std::array<int8_t, kNumHexes>, kNumBoards> kBoardColors = {{
    // Board 0 (BGA #1)
    {{
        kColLivestock, kColCastle, kColCastle, kColKnowledge,
        kColLivestock, kColLivestock, kColCastle, kColKnowledge, kColBuilding,
        kColLivestock, kColLivestock, kColBuilding, kColKnowledge, kColBuilding, kColBuilding,
        kColShip, kColShip, kColShip, kColCastle, kColShip, kColShip, kColShip,
        kColBuilding, kColBuilding, kColMine, kColBuilding, kColBuilding, kColLivestock,
        kColBuilding, kColMine, kColKnowledge, kColBuilding, kColBuilding,
        kColMine, kColKnowledge, kColKnowledge, kColBuilding,
    }},
    // Board 1 (BGA #2)
    {{
        kColKnowledge, kColKnowledge, kColKnowledge, kColCastle,
        kColBuilding, kColBuilding, kColShip, kColLivestock, kColMine,
        kColMine, kColBuilding, kColBuilding, kColShip, kColLivestock, kColShip,
        kColCastle, kColBuilding, kColShip, kColCastle, kColKnowledge, kColBuilding, kColShip,
        kColKnowledge, kColShip, kColBuilding, kColLivestock, kColKnowledge, kColBuilding,
        kColBuilding, kColBuilding, kColLivestock, kColBuilding, kColMine,
        kColLivestock, kColLivestock, kColBuilding, kColCastle,
    }},
    // Board 2 (BGA #3)
    {{
        kColLivestock, kColLivestock, kColLivestock, kColLivestock,
        kColShip, kColShip, kColCastle, kColShip, kColShip,
        kColBuilding, kColMine, kColKnowledge, kColKnowledge, kColShip, kColBuilding,
        kColBuilding, kColBuilding, kColKnowledge, kColCastle, kColKnowledge, kColBuilding, kColBuilding,
        kColBuilding, kColBuilding, kColKnowledge, kColKnowledge, kColBuilding, kColBuilding,
        kColCastle, kColLivestock, kColMine, kColMine, kColCastle,
        kColBuilding, kColLivestock, kColShip, kColBuilding,
    }},
    // Board 3 (BGA #4)
    {{
        kColCastle, kColLivestock, kColBuilding, kColShip,
        kColLivestock, kColLivestock, kColBuilding, kColShip, kColShip,
        kColBuilding, kColBuilding, kColBuilding, kColShip, kColCastle, kColMine,
        kColLivestock, kColLivestock, kColLivestock, kColKnowledge, kColKnowledge, kColMine, kColShip,
        kColBuilding, kColCastle, kColKnowledge, kColBuilding, kColBuilding, kColBuilding,
        kColBuilding, kColMine, kColBuilding, kColKnowledge, kColKnowledge,
        kColShip, kColBuilding, kColKnowledge, kColCastle,
    }},
    // Board 4 (BGA #5)
    {{
        kColLivestock, kColBuilding, kColBuilding, kColShip,
        kColLivestock, kColLivestock, kColBuilding, kColMine, kColMine,
        kColBuilding, kColCastle, kColKnowledge, kColShip, kColShip, kColShip,
        kColBuilding, kColBuilding, kColLivestock, kColKnowledge, kColCastle, kColBuilding, kColBuilding,
        kColKnowledge, kColCastle, kColLivestock, kColKnowledge, kColShip, kColBuilding,
        kColBuilding, kColLivestock, kColBuilding, kColCastle, kColShip,
        kColKnowledge, kColKnowledge, kColBuilding, kColMine,
    }},
    // Board 5 (BGA #6)
    {{
        kColKnowledge, kColKnowledge, kColCastle, kColShip,
        kColKnowledge, kColBuilding, kColBuilding, kColShip, kColBuilding,
        kColLivestock, kColLivestock, kColMine, kColShip, kColBuilding, kColBuilding,
        kColKnowledge, kColBuilding, kColBuilding, kColCastle, kColShip, kColBuilding, kColBuilding,
        kColKnowledge, kColBuilding, kColBuilding, kColMine, kColShip, kColBuilding,
        kColKnowledge, kColMine, kColLivestock, kColLivestock, kColShip,
        kColCastle, kColLivestock, kColLivestock, kColCastle,
    }},
    // Board 6 (BGA #7)
    {{
        kColKnowledge, kColCastle, kColCastle, kColShip,
        kColKnowledge, kColLivestock, kColLivestock, kColLivestock, kColShip,
        kColShip, kColMine, kColBuilding, kColBuilding, kColMine, kColLivestock,
        kColShip, kColKnowledge, kColBuilding, kColBuilding, kColBuilding, kColLivestock, kColBuilding,
        kColBuilding, kColKnowledge, kColBuilding, kColBuilding, kColLivestock, kColBuilding,
        kColBuilding, kColShip, kColMine, kColKnowledge, kColBuilding,
        kColShip, kColCastle, kColCastle, kColKnowledge,
    }},
    // Board 7 (BGA #8)
    {{
        kColBuilding, kColBuilding, kColShip, kColBuilding,
        kColShip, kColCastle, kColKnowledge, kColCastle, kColBuilding,
        kColBuilding, kColKnowledge, kColMine, kColKnowledge, kColKnowledge, kColShip,
        kColBuilding, kColLivestock, kColKnowledge, kColMine, kColLivestock, kColKnowledge, kColBuilding,
        kColShip, kColLivestock, kColLivestock, kColLivestock, kColMine, kColBuilding,
        kColBuilding, kColCastle, kColLivestock, kColCastle, kColShip,
        kColBuilding, kColShip, kColBuilding, kColBuilding,
    }},
    // Board 8 (BGA #9)
    {{
        kColBuilding, kColBuilding, kColCastle, kColKnowledge,
        kColBuilding, kColBuilding, kColLivestock, kColLivestock, kColShip,
        kColBuilding, kColBuilding, kColLivestock, kColLivestock, kColShip, kColShip,
        kColCastle, kColKnowledge, kColKnowledge, kColMine, kColShip, kColCastle, kColKnowledge,
        kColShip, kColShip, kColKnowledge, kColMine, kColBuilding, kColLivestock,
        kColKnowledge, kColBuilding, kColBuilding, kColBuilding, kColLivestock,
        kColMine, kColCastle, kColBuilding, kColBuilding,
    }},
    // Board 9 (BGA #10)
    {{
        kColShip, kColBuilding, kColLivestock, kColCastle,
        kColLivestock, kColShip, kColBuilding, kColLivestock, kColBuilding,
        kColLivestock, kColLivestock, kColLivestock, kColBuilding, kColKnowledge, kColBuilding,
        kColBuilding, kColBuilding, kColBuilding, kColBuilding, kColBuilding, kColKnowledge, kColCastle,
        kColKnowledge, kColKnowledge, kColMine, kColKnowledge, kColMine, kColShip,
        kColBuilding, kColBuilding, kColMine, kColKnowledge, kColShip,
        kColCastle, kColShip, kColShip, kColCastle,
    }},
}};

struct BoardTopology {
  std::array<HexDef, kNumHexes> hexes{};
  std::array<std::array<int8_t, 6>, kNumHexes> neighbors{};
  std::array<uint8_t, kNumHexes> neighbor_count{};
  std::array<uint64_t, kNumHexes> neighbor_mask{};
  std::array<uint64_t, kMaxRegions> region_mask{};
  std::array<uint8_t, kMaxRegions> region_size{};
  std::array<int8_t, kMaxRegions> region_color{};
  int num_regions = 0;
  std::array<uint64_t, kNumColors> color_mask{};
  std::array<int8_t, 4> castle_hexes{-1, -1, -1, -1};
  // Region size histogram for board-agnostic structural summary:
  //   [0]: size 1, [1]: size 2, [2]: size 3, [3]: size 4-5, [4]: size 6-8
  std::array<uint8_t, 5> size_hist{};

  void init(int board_id) {
    static constexpr int dq[6] = {1, -1, 0, 0, 1, -1};
    static constexpr int dr[6] = {0, 0, 1, -1, -1, 1};
    region_mask.fill(0);
    region_size.fill(0);
    region_color.fill(-1);
    color_mask.fill(0);
    size_hist.fill(0);
    num_regions = 0;

    int castle_idx = 0;
    for (int i = 0; i < kNumHexes; ++i) {
      const size_t ui = static_cast<size_t>(i);
      neighbors[ui].fill(-1);
      neighbor_mask[ui] = 0;
      int8_t col = kBoardColors[static_cast<size_t>(board_id)][ui];
      hexes[ui] = HexDef{kUniversalHexQ[ui], kUniversalHexR[ui], col, -1, kUniversalHexDie[ui]};
      color_mask[static_cast<size_t>(col)] |= (uint64_t{1} << i);
      if (col == kColCastle && castle_idx < 4) {
        castle_hexes[static_cast<size_t>(castle_idx++)] = static_cast<int8_t>(i);
      }
    }

    for (int i = 0; i < kNumHexes; ++i) {
      const size_t ui = static_cast<size_t>(i);
      uint8_t cnt = 0;
      for (int d = 0; d < 6; ++d) {
        int nq = hexes[ui].q + dq[d];
        int nr = hexes[ui].r + dr[d];
        for (int j = 0; j < kNumHexes; ++j) {
          const size_t uj = static_cast<size_t>(j);
          if (hexes[uj].q == nq && hexes[uj].r == nr) {
            neighbors[ui][cnt++] = static_cast<int8_t>(j);
            neighbor_mask[ui] |= (uint64_t{1} << j);
            break;
          }
        }
      }
      neighbor_count[ui] = cnt;
    }

    // Automatic BFS connected components for contiguous same-color regions
    std::array<int8_t, kNumHexes> bfs_q{};
    for (int i = 0; i < kNumHexes; ++i) {
      if (hexes[static_cast<size_t>(i)].region >= 0) continue;
      int rid = num_regions++;
      int8_t col = hexes[static_cast<size_t>(i)].color;
      region_color[static_cast<size_t>(rid)] = col;
      int head = 0, tail = 0;
      bfs_q[static_cast<size_t>(tail++)] = static_cast<int8_t>(i);
      hexes[static_cast<size_t>(i)].region = static_cast<int8_t>(rid);
      uint8_t sz = 0;
      while (head < tail) {
        int u = bfs_q[static_cast<size_t>(head++)];
        region_mask[static_cast<size_t>(rid)] |= (uint64_t{1} << u);
        ++sz;
        for (int k = 0; k < neighbor_count[static_cast<size_t>(u)]; ++k) {
          int v = neighbors[static_cast<size_t>(u)][static_cast<size_t>(k)];
          if (hexes[static_cast<size_t>(v)].region < 0 && hexes[static_cast<size_t>(v)].color == col) {
            hexes[static_cast<size_t>(v)].region = static_cast<int8_t>(rid);
            bfs_q[static_cast<size_t>(tail++)] = static_cast<int8_t>(v);
          }
        }
      }
      region_size[static_cast<size_t>(rid)] = sz;
      if (sz == 1) ++size_hist[0];
      else if (sz == 2) ++size_hist[1];
      else if (sz == 3) ++size_hist[2];
      else if (sz <= 5) ++size_hist[3];
      else ++size_hist[4];
    }
  }
};

inline const BoardTopology& board_topology(int board_id) {
  static const std::array<BoardTopology, kNumBoards> kAllTopos = []() {
    std::array<BoardTopology, kNumBoards> arr{};
    for (int b = 0; b < kNumBoards; ++b) arr[static_cast<size_t>(b)].init(b);
    return arr;
  }();
  int idx = std::max(0, std::min(kNumBoards - 1, board_id));
  return kAllTopos[static_cast<size_t>(idx)];
}

// Circular die distance on {1..6} where 1 wraps around to 6.
inline constexpr int die_distance(int from_die, int to_die) {
  int d = (to_die - from_die + 6) % 6;
  return d <= 3 ? d : (6 - d);
}

// Exact minimum workers needed to adjust `from_die` to `to_die` given #8 (worker +/-2)
// and whether a free +/-1 knowledge tile (#9/#10/#11/#12) applies.
inline constexpr int min_workers_needed(int from_die, int to_die, bool has_k8, bool has_free_pm1) {
  int d = die_distance(from_die, to_die);
  if (has_free_pm1 && d > 0) d -= 1;
  if (d <= 0) return 0;
  return has_k8 ? ((d + 1) / 2) : d;
}

// Compact 135-action space (all bound 1-to-1 to semantic token pointer heads):
//    0..11  : TakeDepotTile with Die0 / Free / BuildingFreeTake (depot*2 + slot)
//   12..23  : TakeDepotTile with Die1 (only when die0 != die1 && both avail && free==0)
//   24..29  : SellGoods(color 0..5) with Die0 / Free / WarehouseFreeSell
//   30..35  : SellGoods(color 0..5) with Die1
//   36..37  : TakeWorkers (36 = Die0/Free, 37 = Die1)
//   38..40  : SelectStorageToPlace(slot 0..2) with Die0 / Free / TownHallFreePlace
//   41..43  : SelectStorageToPlace(slot 0..2) with Die1
//   44..80  : PlaceAtHex(hex 0..36) [also used for ChooseStartCastle during setup!]
//   81..84  : BuyBlackSilver(black_slot 0..3)
//   85..96  : BuyDepotSilver(depot_slot 0..11) [requires #6]
//   97..112 : BuyAnyWorkers(0..11 depot_slot, 12..15 black_slot) [requires #6]
//  113..115 : DiscardStorage(slot 0..2) [when taking/buying into full 3-slot storage]
//  116..121 : ShipPickDepot(depot 0..5)
//  122..127 : ShipPickDepotPair(depot 0..5 -> depot & (depot+1)%6) [requires #5]
//  128..133 : ShipKeepGoodsColor(color 0..5) [when ship depot has > remaining goods slots]
//  134      : SkipOrEndTurn
inline constexpr int kActTakeD0Base = 0;         // 12
inline constexpr int kActTakeD1Base = 12;        // 12
inline constexpr int kActSellD0Base = 24;        // 6
inline constexpr int kActSellD1Base = 30;        // 6
inline constexpr int kActWorkersD0 = 36;         // 1
inline constexpr int kActWorkersD1 = 37;         // 1
inline constexpr int kActPlaceSlotD0Base = 38;   // 3
inline constexpr int kActPlaceSlotD1Base = 41;   // 3
inline constexpr int kActPlaceHexBase = 44;      // 37
inline constexpr int kActBuyBlackSilverBase = 81;// 4
inline constexpr int kActBuyDepotSilverBase = 85;// 12
inline constexpr int kActBuyAnyWorkersBase = 97; // 16
inline constexpr int kActDiscardStorageBase = 113;// 3
inline constexpr int kActShipDepotBase = 116;    // 6
inline constexpr int kActShipPairBase = 122;     // 6
inline constexpr int kActShipKeepColorBase = 128;// 6
inline constexpr int kActSkipOrEnd = 134;        // 1
inline constexpr int kActionSpace = 135;

// Pending state-machine frames (nested stack supports Castle -> TownHall -> Ship -> KeepGoods, etc.)
enum PendingKind : int8_t {
  kPendNone = 0,
  kPendPlaceHex = 1,          // param0: storage_slot (0..2), param1: die_mode (0=d0, 1=d1, 2=free/townhall)
  kPendDiscardForTile = 2,    // param0: tile_id waiting to enter full 3-slot storage
  kPendTownHall = 3,          // choose storage slot (or Skip) to place for free
  kPendWarehouse = 4,         // choose goods color (or Skip) to sell for free
  kPendBldTake = 5,           // param0: allowed color bitmask (Market/Carpenter/Church), choose depot tile or Skip
  kPendShipDepot = 6,         // choose depot (or adjacent pair if #5) to take goods
  kPendShipKeepColor = 7,     // param0: depot0, param1: depot1 (-1 if single) — pick 1 color to take into empty goods slot
  kPendChooseStartCastle = 8, // param0: 0 = P0 picking start castle, 1 = P1 picking start castle
};

struct PendingFrame {
  int8_t kind = kPendNone;
  int8_t param0 = -1;
  int8_t param1 = -1;
};

}  // namespace board_ai::burgundy
