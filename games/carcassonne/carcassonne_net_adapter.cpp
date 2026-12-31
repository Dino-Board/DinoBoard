#include "carcassonne_net_adapter.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "carcassonne_rules.h"

namespace board_ai::carcassonne {

namespace {

float norm_coord(int coord, int max_coord) {
  if (coord < 0) return 0.0f;
  return (static_cast<float>(coord) - static_cast<float>(max_coord) * 0.5f) /
         (static_cast<float>(max_coord) * 0.5f);
}

float norm_score(int score) {
  return static_cast<float>(score) / 120.0f;
}

}  // namespace

void CarcassonneFeatureEncoder::encode_features(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* /*tracker*/, std::vector<float>* out) const {
  const auto& s = checked_cast<CarcassonneState>(masked_state);
  if (perspective_player < 0 || perspective_player >= kPlayers) {
    throw std::invalid_argument("carcassonne encoder perspective out of range");
  }
  if (out == nullptr) {
    throw std::invalid_argument("carcassonne encoder output is null");
  }

  const int opp = 1 - perspective_player;

  for (int i = 0; i < kHistorySlots; ++i) {
    const int tile = s.history_tile[static_cast<size_t>(i)];
    for (int t = 0; t < kTileTypes; ++t) {
      out->push_back(tile == t ? 1.0f : 0.0f);
    }

    const int rotation = s.history_rotation[static_cast<size_t>(i)];
    for (int r = 0; r < 4; ++r) {
      out->push_back(tile >= 0 && rotation == r ? 1.0f : 0.0f);
    }

    const int row = s.history_row[static_cast<size_t>(i)];
    const int col = s.history_col[static_cast<size_t>(i)];
    out->push_back(tile >= 0 ? norm_coord(row, kBoardRows - 1) : 0.0f);
    out->push_back(tile >= 0 ? norm_coord(col, kBoardCols - 1) : 0.0f);

    float meeple_value = 0.0f;
    int meeple_pos = kMeepleNoPos;
    if (tile >= 0 && row >= 0 && col >= 0) {
      const int cell = s.index(row, col);
      const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
      meeple_pos = s.board_meeple_pos[static_cast<size_t>(cell)];
      if (owner == perspective_player) {
        meeple_value = 1.0f;
      } else if (owner == opp) {
        meeple_value = -1.0f;
      }
    }
    for (int p = 0; p < kMeeplePositions; ++p) {
      out->push_back(meeple_pos == p ? meeple_value : 0.0f);
    }
  }

  out->push_back(norm_score(s.scores[static_cast<size_t>(perspective_player)]));
  out->push_back(norm_score(s.scores[static_cast<size_t>(opp)]));
  out->push_back(static_cast<float>(
                     s.meeples_remaining[static_cast<size_t>(perspective_player)]) /
                 static_cast<float>(kMeeplesPerPlayer));
  out->push_back(static_cast<float>(s.meeples_remaining[static_cast<size_t>(opp)]) /
                 static_cast<float>(kMeeplesPerPlayer));

  for (int t = 0; t < kTileTypes; ++t) {
    out->push_back(s.current_tile == t ? 1.0f : 0.0f);
  }

  if (static_cast<int>(out->size()) != kFeatureDim) {
    throw std::runtime_error("carcassonne encoder feature_dim mismatch");
  }
}

namespace {

using Enc = CarcassonneTokenEncoder;

constexpr std::array<int, kSides> kDr{{-1, 0, 1, 0}};
constexpr std::array<int, kSides> kDc{{0, 1, 0, -1}};

// A tile type's geometry with one rotation applied, in board sides / halves.
struct RotTile {
  std::array<std::int8_t, kSides> edge{};
  std::array<std::int8_t, kSides> city_of_side{};
  std::array<std::int8_t, kSides> road_of_side{};
  std::array<std::int8_t, kFarmSides> farm_of_half{};
  std::array<std::uint8_t, kSides> city_sides{};
  std::array<std::uint8_t, kSides> road_sides{};
  std::array<std::uint8_t, kSides> farm_halves{};
  std::array<std::uint8_t, kSides> farm_city_sides{};
  int city_groups = 0;
  int road_groups = 0;
  int farm_groups = 0;
};

const RotTile& rot_tile(int tile, int rot) {
  static const auto table = [] {
    std::array<std::array<RotTile, 4>, kTileTypes> t{};
    for (int type = 0; type < kTileTypes; ++type) {
      const TileDef& d = tile_def(type);
      for (int rot = 0; rot < 4; ++rot) {
        RotTile& r = t[static_cast<size_t>(type)][static_cast<size_t>(rot)];
        r.city_of_side.fill(-1);
        r.road_of_side.fill(-1);
        r.farm_of_half.fill(-1);
        for (int side = 0; side < kSides; ++side) {
          r.edge[static_cast<size_t>(side)] = static_cast<std::int8_t>(edge_terrain_at(type, rot, side));
        }
        r.city_groups = d.city_group_count;
        for (int g = 0; g < d.city_group_count; ++g) {
          for (int s : rotated_group_sides(d.city_groups[static_cast<size_t>(g)], rot)) {
            r.city_of_side[static_cast<size_t>(s)] = static_cast<std::int8_t>(g);
            r.city_sides[static_cast<size_t>(g)] |= static_cast<std::uint8_t>(1u << s);
          }
        }
        r.road_groups = d.road_group_count;
        for (int g = 0; g < d.road_group_count; ++g) {
          for (int s : rotated_group_sides(d.road_groups[static_cast<size_t>(g)], rot)) {
            r.road_of_side[static_cast<size_t>(s)] = static_cast<std::int8_t>(g);
            r.road_sides[static_cast<size_t>(g)] |= static_cast<std::uint8_t>(1u << s);
          }
        }
        r.farm_groups = d.farm_group_count;
        for (int g = 0; g < d.farm_group_count; ++g) {
          const FarmGroup& fg = d.farm_groups[static_cast<size_t>(g)];
          for (int h : rotated_farm_connections(fg, rot)) {
            r.farm_of_half[static_cast<size_t>(h)] = static_cast<std::int8_t>(g);
            r.farm_halves[static_cast<size_t>(g)] |= static_cast<std::uint8_t>(1u << h);
          }
          for (int s : rotated_farm_city_sides(fg, rot)) {
            r.farm_city_sides[static_cast<size_t>(g)] |= static_cast<std::uint8_t>(1u << s);
          }
        }
      }
    }
    return t;
  }();
  return table[static_cast<size_t>(tile)][static_cast<size_t>(rot)];
}

int lowest_bit(unsigned mask) {
  for (int i = 0; i < 8; ++i) {
    if (mask & (1u << i)) return i;
  }
  throw std::runtime_error("carcassonne token encoder: empty group mask");
}

// A connected city or road. open_cells: the empty cells its open edges face
// (sorted, without repeats).
struct Feature {
  int tiles = 0;
  int open = 0;
  int shields = 0;
  bool off_board = false;
  std::array<int, kPlayers> meeples{};
  std::vector<int> open_cells;
  std::vector<int> tile_cells;
  bool complete() const { return open == 0 && !off_board; }
};

// A connected farm. cities: the ids of the cities it touches; open_cells: the
// empty cells across its half-edges (both sorted, without repeats).
struct Farm {
  std::array<int, kPlayers> meeples{};
  int complete_cities = 0;
  int open_cities = 0;
  std::vector<int> cities;
  std::vector<int> complete_city_ids;
  std::vector<int> open_cells;
};

void sort_unique(std::vector<int>* v) {
  std::sort(v->begin(), v->end());
  v->erase(std::unique(v->begin(), v->end()), v->end());
}

// Connected components of every city / road / farm on the board, keyed by
// node = cell * 4 + group index on that cell's tile.
struct BoardAnalysis {
  std::vector<int> cells;
  std::array<std::int16_t, kBoardCells * 4> city{};
  std::array<std::int16_t, kBoardCells * 4> road{};
  std::array<std::int16_t, kBoardCells * 4> farm{};
  std::vector<Feature> cities;
  std::vector<Feature> roads;
  std::vector<Farm> farms;
  std::array<int, kPlayers> projected{};
};

const RotTile& rot_at(const CarcassonneState& s, int cell) {
  return rot_tile(s.board_tile[static_cast<size_t>(cell)], s.board_rotation[static_cast<size_t>(cell)]);
}

void label_features(const CarcassonneState& s, const std::vector<int>& cells, bool city,
                    std::array<std::int16_t, kBoardCells * 4>* label, std::vector<Feature>* out) {
  label->fill(-1);
  std::array<std::int16_t, kBoardCells> counted{};
  counted.fill(-1);
  std::vector<int> stack;
  for (int cell : cells) {
    const RotTile& rt = rot_at(s, cell);
    const int groups = city ? rt.city_groups : rt.road_groups;
    for (int g = 0; g < groups; ++g) {
      if ((*label)[static_cast<size_t>(cell * 4 + g)] >= 0) continue;
      const auto id = static_cast<std::int16_t>(out->size());
      out->emplace_back();
      Feature& f = out->back();
      (*label)[static_cast<size_t>(cell * 4 + g)] = id;
      stack.push_back(cell * 4 + g);
      while (!stack.empty()) {
        const int node = stack.back();
        stack.pop_back();
        const int c = node / 4;
        const RotTile& r = rot_at(s, c);
        if (counted[static_cast<size_t>(c)] != id) {
          counted[static_cast<size_t>(c)] = id;
          f.tiles += 1;
          f.tile_cells.push_back(c);
          if (city && tile_def(s.board_tile[static_cast<size_t>(c)]).shield) f.shields += 1;
        }
        const unsigned mask = city ? r.city_sides[static_cast<size_t>(node % 4)] : r.road_sides[static_cast<size_t>(node % 4)];
        for (int side = 0; side < kSides; ++side) {
          if (!(mask & (1u << side))) continue;
          const int nr = c / kBoardCols + kDr[static_cast<size_t>(side)];
          const int nc = c % kBoardCols + kDc[static_cast<size_t>(side)];
          if (!s.in_bounds(nr, nc)) {
            f.off_board = true;
            continue;
          }
          const int ncell = s.index(nr, nc);
          if (s.board_tile[static_cast<size_t>(ncell)] == kNoTile) {
            f.open += 1;
            f.open_cells.push_back(ncell);
            continue;
          }
          const RotTile& nrt = rot_at(s, ncell);
          const int opp = opposite_side(side);
          const int ng = city ? nrt.city_of_side[static_cast<size_t>(opp)] : nrt.road_of_side[static_cast<size_t>(opp)];
          if (ng < 0) throw std::runtime_error("carcassonne token encoder: feature edge mismatch");
          auto& nl = (*label)[static_cast<size_t>(ncell * 4 + ng)];
          if (nl < 0) {
            nl = id;
            stack.push_back(ncell * 4 + ng);
          }
        }
      }
    }
  }
}

void label_farms(const CarcassonneState& s, BoardAnalysis* b) {
  b->farm.fill(-1);
  std::vector<int> stack;
  std::vector<int> adjacent_cities, open_cells;
  for (int cell : b->cells) {
    const RotTile& rt = rot_at(s, cell);
    for (int g = 0; g < rt.farm_groups; ++g) {
      if (b->farm[static_cast<size_t>(cell * 4 + g)] >= 0) continue;
      const auto id = static_cast<std::int16_t>(b->farms.size());
      b->farms.emplace_back();
      adjacent_cities.clear();
      open_cells.clear();
      b->farm[static_cast<size_t>(cell * 4 + g)] = id;
      stack.push_back(cell * 4 + g);
      while (!stack.empty()) {
        const int node = stack.back();
        stack.pop_back();
        const int c = node / 4;
        const int gi = node % 4;
        const RotTile& r = rot_at(s, c);
        for (int side = 0; side < kSides; ++side) {
          if (!(r.farm_city_sides[static_cast<size_t>(gi)] & (1u << side))) continue;
          if (r.edge[static_cast<size_t>(side)] != kCity) continue;
          adjacent_cities.push_back(b->city[static_cast<size_t>(c * 4 + r.city_of_side[static_cast<size_t>(side)])]);
        }
        for (int h = 0; h < kFarmSides; ++h) {
          if (!(r.farm_halves[static_cast<size_t>(gi)] & (1u << h))) continue;
          const int edge = farmer_side_edge(h);
          const int nr = c / kBoardCols + kDr[static_cast<size_t>(edge)];
          const int nc = c % kBoardCols + kDc[static_cast<size_t>(edge)];
          if (!s.in_bounds(nr, nc)) continue;
          const int ncell = s.index(nr, nc);
          if (s.board_tile[static_cast<size_t>(ncell)] == kNoTile) {
            open_cells.push_back(ncell);
            continue;
          }
          const int ng = rot_at(s, ncell).farm_of_half[static_cast<size_t>(opposite_farmer_side(h))];
          if (ng < 0) continue;
          auto& nl = b->farm[static_cast<size_t>(ncell * 4 + ng)];
          if (nl < 0) {
            nl = id;
            stack.push_back(ncell * 4 + ng);
          }
        }
      }
      sort_unique(&adjacent_cities);
      sort_unique(&open_cells);
      Farm& farm = b->farms[static_cast<size_t>(id)];
      for (int cid : adjacent_cities) {
        if (b->cities[static_cast<size_t>(cid)].complete()) {
          farm.complete_cities += 1;
          farm.complete_city_ids.push_back(cid);
        } else {
          farm.open_cities += 1;
        }
      }
      farm.cities = adjacent_cities;
      farm.open_cells = open_cells;
    }
  }
}

int cloister_occupancy(const CarcassonneState& s, int cell) { return CarcassonneRules::cloister_occupancy(s, cell); }

void award(std::array<int, kPlayers>* scores, const std::array<int, kPlayers>& meeples, int points) {
  const int best = std::max(meeples[0], meeples[1]);
  if (best <= 0) return;
  for (int p = 0; p < kPlayers; ++p) {
    if (meeples[static_cast<size_t>(p)] == best) (*scores)[static_cast<size_t>(p)] += points;
  }
}

BoardAnalysis analyze(const CarcassonneState& s) {
  BoardAnalysis b;
  for (int cell = 0; cell < kBoardCells; ++cell) {
    if (s.board_tile[static_cast<size_t>(cell)] != kNoTile) b.cells.push_back(cell);
  }
  label_features(s, b.cells, /*city=*/true, &b.city, &b.cities);
  label_features(s, b.cells, /*city=*/false, &b.road, &b.roads);
  for (Feature& f : b.cities) {
    sort_unique(&f.open_cells);
    std::sort(f.tile_cells.begin(), f.tile_cells.end());
  }
  for (Feature& f : b.roads) {
    sort_unique(&f.open_cells);
    std::sort(f.tile_cells.begin(), f.tile_cells.end());
  }
  label_farms(s, &b);

  for (int cell : b.cells) {
    const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
    if (owner < 0) continue;
    const int pos = s.board_meeple_pos[static_cast<size_t>(cell)];
    const RotTile& rt = rot_at(s, cell);
    if (pos >= 0 && pos < kSides) {
      const int terrain = rt.edge[static_cast<size_t>(pos)];
      if (terrain == kCity) {
        b.cities[static_cast<size_t>(b.city[static_cast<size_t>(cell * 4 + rt.city_of_side[static_cast<size_t>(pos)])])]
            .meeples[static_cast<size_t>(owner)] += 1;
      } else if (terrain == kRoad) {
        b.roads[static_cast<size_t>(b.road[static_cast<size_t>(cell * 4 + rt.road_of_side[static_cast<size_t>(pos)])])]
            .meeples[static_cast<size_t>(owner)] += 1;
      }
    } else if (pos >= kSides && pos < kSides + kFarmSides) {
      const int g = rt.farm_of_half[static_cast<size_t>(pos - kSides)];
      if (g >= 0) {
        b.farms[static_cast<size_t>(b.farm[static_cast<size_t>(cell * 4 + g)])].meeples[static_cast<size_t>(owner)] += 1;
      }
    }
  }

  // Score if the game ended now, counting features the last placement
  // completed but that are only resolved after the meeple decision.
  b.projected = s.scores;
  for (const Feature& f : b.cities) {
    award(&b.projected, f.meeples, (f.complete() ? 2 : 1) * (f.tiles + f.shields));
  }
  for (const Feature& f : b.roads) award(&b.projected, f.meeples, f.tiles);
  for (const Farm& f : b.farms) award(&b.projected, f.meeples, 3 * f.complete_cities);
  for (int cell : b.cells) {
    const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
    if (owner >= 0 && s.board_meeple_pos[static_cast<size_t>(cell)] == kMeepleCenterPos) {
      b.projected[static_cast<size_t>(owner)] += cloister_occupancy(s, cell);
    }
  }
  return b;
}

float coord(int v) { return (static_cast<float>(v) - 9.5f) / 10.0f; }

// Terrain a tile placed at `cell` must show on each side (-1 = no neighbour).
std::array<int, kSides> edge_needs(const CarcassonneState& s, int cell) {
  std::array<int, kSides> need{-1, -1, -1, -1};
  for (int side = 0; side < kSides; ++side) {
    const int nr = cell / kBoardCols + kDr[static_cast<size_t>(side)];
    const int nc = cell % kBoardCols + kDc[static_cast<size_t>(side)];
    if (!s.in_bounds(nr, nc)) continue;
    const int ncell = s.index(nr, nc);
    if (s.board_tile[static_cast<size_t>(ncell)] == kNoTile) continue;
    need[static_cast<size_t>(side)] = rot_at(s, ncell).edge[static_cast<size_t>(opposite_side(side))];
  }
  return need;
}

bool fits(const std::array<int, kSides>& need, int tile, int rot) {
  const RotTile& rt = rot_tile(tile, rot);
  for (int side = 0; side < kSides; ++side) {
    if (need[static_cast<size_t>(side)] >= 0 && need[static_cast<size_t>(side)] != rt.edge[static_cast<size_t>(side)]) {
      return false;
    }
  }
  return true;
}

// [is_city, is_road, tiles, open edges, complete, my meeples, opp meeples, shields]
void write_feature(float* f, const Feature& feat, bool city, int me) {
  f[0] = city ? 1.0f : 0.0f;
  f[1] = city ? 0.0f : 1.0f;
  f[2] = static_cast<float>(feat.tiles) / 10.0f;
  f[3] = static_cast<float>(feat.open) / 10.0f;
  f[4] = feat.complete() ? 1.0f : 0.0f;
  f[5] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
  f[6] = static_cast<float>(feat.meeples[static_cast<size_t>(1 - me)]) / 3.0f;
  f[7] = static_cast<float>(feat.shields) / 5.0f;
}

// Offsets into a token's type-specific features (see the layout comment
// above encode_features).
constexpr int kCurrentRotation = 2;   // 4 rotations (meeple stage)
constexpr int kCurrentSlots = 9;      // 13 meeple positions x kMeepleSlotFeatures
constexpr int kTileSide = 13;         // 4 sides x kTileSideDim
constexpr int kTileSideDim = 8;
constexpr int kTileFarm = 45;         // 8 halves x kTileFarmDim
constexpr int kTileFarmDim = 3;
constexpr int kTileSameFeature = 71;  // 6 side pairs
static_assert(kTileFarm == kTileSide + kSides * kTileSideDim);
static_assert(kTileFarm + kFarmSides * kTileFarmDim == 69);
constexpr int kFrontierSide = 2;      // 4 sides x kFrontierSideDim
constexpr int kFrontierSideDim = 8;
constexpr int kFrontierFarm = 34;     // 8 halves x 2
constexpr int kFrontierOccupied = 50;
constexpr int kFrontierFits = 51;     // 4 rotations
constexpr int kFrontierBagShare = 55;
constexpr int kFrontierDead = 56;
constexpr int kFrontierOutcome = 57;  // 4 rotations x kFrontierOutcomeDim
constexpr int kFrontierOutcomeDim = 7;
static_assert(kFrontierOutcome + 4 * kFrontierOutcomeDim == Enc::kFrontierFeatures);
static_assert(kTileSameFeature + 6 == Enc::kTileFeatures);

// The 13 meeple-position slots of the tile at `cell`: what the city / road /
// farm / cloister at each position looks like on board `b`. `can_place` is
// whether the mover may put a meeple on the tile at all.
void write_position_slots(float* f, const CarcassonneState& s, const BoardAnalysis& b, int cell, bool can_place) {
  const int tile = s.board_tile[static_cast<size_t>(cell)];
  const RotTile& rt = rot_at(s, cell);
  for (int side = 0; side < kSides; ++side) {
    float* fp = f + side * Enc::kMeepleSlotFeatures;
    const int terrain = rt.edge[static_cast<size_t>(side)];
    if (terrain != kCity && terrain != kRoad) continue;
    const bool city = terrain == kCity;
    const int g = city ? rt.city_of_side[static_cast<size_t>(side)] : rt.road_of_side[static_cast<size_t>(side)];
    const Feature& feat = city ? b.cities[static_cast<size_t>(b.city[static_cast<size_t>(cell * 4 + g)])]
                               : b.roads[static_cast<size_t>(b.road[static_cast<size_t>(cell * 4 + g)])];
    const unsigned mask = city ? rt.city_sides[static_cast<size_t>(g)] : rt.road_sides[static_cast<size_t>(g)];
    fp[0] = can_place && lowest_bit(mask) == side && feat.meeples[0] == 0 && feat.meeples[1] == 0 ? 1.0f : 0.0f;
    fp[1] = city ? 1.0f : 0.0f;
    fp[2] = static_cast<float>(feat.tiles) / 10.0f;
    fp[3] = static_cast<float>(feat.open) / 10.0f;
    fp[4] = feat.complete() ? 1.0f : 0.0f;
    fp[5] = static_cast<float>(feat.shields) / 5.0f;
  }
  for (int h = 0; h < kFarmSides; ++h) {
    float* fp = f + (kSides + h) * Enc::kMeepleSlotFeatures;
    const int g = rt.farm_of_half[static_cast<size_t>(h)];
    if (g < 0) continue;
    const Farm& farm = b.farms[static_cast<size_t>(b.farm[static_cast<size_t>(cell * 4 + g)])];
    const int lowest = lowest_bit(rt.farm_halves[static_cast<size_t>(g)]);
    fp[0] = can_place && lowest == h && farm.meeples[0] == 0 && farm.meeples[1] == 0 ? 1.0f : 0.0f;
    // Halves of one farm of this tile share this value.
    fp[1] = static_cast<float>(lowest + 1) / static_cast<float>(kFarmSides);
    fp[2] = static_cast<float>(farm.open_cities) / 5.0f;
    fp[5] = static_cast<float>(farm.complete_cities) / 5.0f;
  }
  if (tile_def(tile).chapel) {
    float* fp = f + kMeepleCenterPos * Enc::kMeepleSlotFeatures;
    fp[0] = can_place ? 1.0f : 0.0f;
    const int occ = cloister_occupancy(s, cell);
    fp[4] = occ == 9 ? 1.0f : 0.0f;
    fp[5] = static_cast<float>(occ) / 9.0f;
  }
}

using PositionSlots = std::array<float, kMeeplePositions * Enc::kMeepleSlotFeatures>;

// Position slots of each tile type standing alone and unrotated: the
// geometry of the tile still to be placed, in the same terms the slots use
// once it is on the board.
const PositionSlots& lone_tile_slots(int tile) {
  static const auto table = [] {
    std::array<PositionSlots, kTileTypes> t{};
    CarcassonneState s;
    s.board_tile.fill(static_cast<std::int8_t>(kNoTile));
    s.board_rotation.fill(0);
    s.board_meeple_owner.fill(static_cast<std::int8_t>(kNoOwner));
    s.board_meeple_pos.fill(static_cast<std::int8_t>(kMeepleNoPos));
    const int cell = s.index(kBoardRows / 2, kBoardCols / 2);
    for (int type = 0; type < kTileTypes; ++type) {
      s.board_tile[static_cast<size_t>(cell)] = static_cast<std::int8_t>(type);
      write_position_slots(t[static_cast<size_t>(type)].data(), s, analyze(s), cell, /*can_place=*/false);
    }
    return t;
  }();
  return table[static_cast<size_t>(tile)];
}

// ---- carcassonne_rtok: scoring regions ----
//
// Region token (kRegionFeatures, after the header):
constexpr int kRgKind = 0;         // 4: city, road, farm, cloister
constexpr int kRgTiles = 4;        // tiles / 10
constexpr int kRgOpen = 5;         // open edges / 10 (city, road)
constexpr int kRgShields = 6;      // shields / 5
constexpr int kRgMeeples = 7;      // 2: my / the opponent's meeples / 3
constexpr int kRgLead = 9;         // 3: I lead, they lead, tied with meeples
constexpr int kRgNow = 12;         // points if the game ended now / 20
constexpr int kRgDone = 13;        // points once complete / 20 (farm: every adjacent city complete)
constexpr int kRgCells = 14;       // empty cells it can grow into / 6
constexpr int kRgDead = 15;        // of those, cells no tile left in the bag fits / 3
constexpr int kRgFitMin = 16;      // min / mean over those cells of the share of the bag that fits
constexpr int kRgFitMean = 17;
constexpr int kRgContacts = 18;    // 3: other regions of its kind at those cells, by leader
                                   //    (me, them, nobody; a tie counts for both) / 3
constexpr int kRgFarmCities = 21;  // 2 (farm): complete / incomplete adjacent cities / 5
constexpr int kRgFarmLead = 23;    // 2 (farm): incomplete adjacent cities led by me / them / 4
constexpr int kRgCityFarms = 25;   // 3 (city): adjacent farms by leader / 3
constexpr int kRgFilled = 28;      // (cloister) occupied neighbours / 8
constexpr int kRgLastCell = 29;    // (city, road) one empty cell left
static_assert(kRgLastCell + 1 == Enc::kRegionFeatures);
// v2 extra region features: log1p(min/mean bag tile fit count) / ln(73)
constexpr int kRgLogFitMin = 30;
constexpr int kRgLogFitMean = 31;
static_assert(kRgLogFitMean + 1 == Enc::kRegionFeaturesV2);
// Frontier token, after its own features:
constexpr int kFxRegions = 0;      // 9: city / road / farm regions open here, by leader / 4
constexpr int kFxCloses = 9;       // 2: cities and roads this is the last empty cell of, led by me / them / 2
constexpr int kFxCloisters = 11;   // 2: cloisters around with my / their monk / 2
constexpr int kFxFitTypes = 13;    // tile types left in the bag that fit / 24
constexpr int kFxScarce = 14;      // one or two bag tiles fit
constexpr int kFxBigCity = 15;     // largest city open here, tiles / 10
constexpr int kFxContested = 16;   // a kind with regions led by each player here
static_assert(kFxContested + 1 == Enc::kFrontierExtra);
// v2 extra frontier feature: log1p(fit_count) / ln(73)
constexpr int kFxLogFit = 17;
static_assert(kFxLogFit + 1 == Enc::kFrontierExtraV2);
constexpr float kInvLog73 = 0.23307494f;  // 1.0f / std::log(73.0f)
// Global token, after its own features:
constexpr int kGxMeeples = 0;      // 8: my then their meeples on cities / roads / farms / cloisters / 4
constexpr int kGxFrontier = 8;     // frontier cells / 40
constexpr int kGxDead = 9;         // frontier cells no bag tile fits / 10
constexpr int kGxScarce = 10;      // frontier cells one or two bag tiles fit / 10
constexpr int kGxPlaced = 11;      // tiles on the board / 72
static_assert(kGxPlaced + 1 == Enc::kGlobalExtra);

// Who leads a region: bit 0 me, bit 1 them (both on a tie), bit 2 nobody.
unsigned leaders(const std::array<int, kPlayers>& m, int me) {
  const int mine = m[static_cast<size_t>(me)], theirs = m[static_cast<size_t>(1 - me)];
  if (mine == 0 && theirs == 0) return 4u;
  return (mine >= theirs ? 1u : 0u) | (theirs >= mine ? 2u : 0u);
}

struct Region {
  int kind = 0;  // 0 city, 1 road, 2 farm, 3 cloister
  int id = 0;    // into b.cities / b.roads / b.farms; the cell for a cloister
  std::array<int, kPlayers> meeples{};
  std::vector<int> cells;  // frontier cells it can grow into
};

struct AdapterFitTable {
  std::uint8_t opp_edge_p1[kTileTypes][4][kSides]{};
  std::uint8_t fit_rot_mask[256][kTileTypes]{};
  std::uint32_t fit_mask[256]{};
  int tile_period[kTileTypes]{};
  bool tile_chapel[kTileTypes]{};
  bool tile_shield[kTileTypes]{};
};

const AdapterFitTable& adapter_fit_table() {
  static const AdapterFitTable tbl = [] {
    AdapterFitTable ft{};
    for (int t = 0; t < kTileTypes; ++t) {
      ft.tile_period[t] = rotation_period(t);
      ft.tile_chapel[t] = tile_def(t).chapel;
      ft.tile_shield[t] = tile_def(t).shield;
      for (int r = 0; r < 4; ++r) {
        const RotTile& rt = rot_tile(t, r);
        for (int s = 0; s < kSides; ++s) {
          ft.opp_edge_p1[t][r][s] =
              static_cast<std::uint8_t>(rt.edge[static_cast<size_t>(opposite_side(s))] + 1);
        }
      }
    }
    for (int code = 1; code < 256; ++code) {
      std::uint32_t tmask = 0;
      for (int t = 0; t < kTileTypes; ++t) {
        const int period = ft.tile_period[t];
        std::uint8_t rmask = 0;
        for (int r = 0; r < period; ++r) {
          const RotTile& rt = rot_tile(t, r);
          bool ok = true;
          for (int s = 0; s < kSides; ++s) {
            const int req = ((code >> (2 * s)) & 3) - 1;
            if (req >= 0 && rt.edge[static_cast<size_t>(s)] != req) {
              ok = false;
              break;
            }
          }
          if (ok) rmask |= static_cast<std::uint8_t>(1u << r);
        }
        ft.fit_rot_mask[code][t] = rmask;
        if (rmask != 0) tmask |= (1u << static_cast<unsigned>(t));
      }
      ft.fit_mask[code] = tmask;
    }
    return ft;
  }();
  return tbl;
}

struct FrontierInfo {
  int cell = 0;
  std::array<std::int8_t, kSides> need{};
  std::uint8_t need_code = 0;
  std::uint8_t occupied_3x3 = 0;
  std::uint32_t fit_mask = 0;
  // Neighbor city/road feature id across each side (-1 if empty/field/oob).
  std::array<std::int16_t, kSides> side_feat_id{};
  // Neighbor farm id across each farm half (-1 if none).
  std::array<std::int16_t, kFarmSides> half_farm_id{};
  // Neighboring chapels with a monk at filled==7 that placing here completes (by owner 0/1).
  std::array<std::int8_t, kPlayers> closes_monk_cloister{};
};

struct BoardEncodeCache {
  bool valid = false;
  bool regions_built = false;
  std::array<std::int8_t, kBoardCells> key_tile{};
  std::array<std::int8_t, kBoardCells> key_rot{};
  std::array<std::int8_t, kBoardCells> key_m_owner{};
  std::array<std::int8_t, kBoardCells> key_m_pos{};
  std::array<int, kPlayers> key_scores{};

  BoardAnalysis b;
  std::vector<FrontierInfo> frontiers;
  std::array<std::uint8_t, kBoardCells> is_frontier{};
  std::array<std::int8_t, kBoardCells> filled{};  // occupied 8-neighbors for chapel cells
  std::array<std::array<int, 4>, kPlayers> meeple_kind_counts{};

  // Populated lazily when regions_ == true
  std::vector<Region> regions;
  std::vector<int> city_region;
  std::array<std::vector<int>, kBoardCells> at_cell;
  std::vector<std::vector<int>> farm_open_city_regions;
  std::vector<std::vector<int>> city_adj_farms;
  std::vector<std::vector<int>> region_contacts;

  // Populated lazily when dense_v3_ == true (strictly isolated from V1/V2 regions)
  struct RegionV3 {
    int kind = 0;  // 0 city, 1 road, 2 farm, 3 cloister
    int id = 0;    // into b.cities / b.roads / b.farms; cell index for cloister
    bool is_complete = false;
    bool cloister_has_oob = false;
    std::array<int, kPlayers> meeples{};
    std::vector<int> open_frontier_cells;
    std::vector<int> cloister_empty_cells;
  };
  bool regions_v3_built = false;
  std::int8_t v3_key_stage = -1;
  std::int8_t v3_key_last_row = -1;
  std::int8_t v3_key_last_col = -1;
  std::vector<RegionV3> regions_v3;
  std::vector<int> v3_city_region;
  std::vector<int> v3_road_region;
  std::vector<int> v3_farm_region;
  std::array<int, kBoardCells> v3_cloister_region{};
  std::array<std::vector<int>, kBoardCells> v3_at_frontier;
  std::vector<std::vector<int>> v3_city_adj_farms;
  std::vector<std::vector<int>> v3_region_contacts;
  std::vector<std::vector<int>> v3_region_links;

  bool matches(const CarcassonneState& s) const {
    if (!valid) return false;
    return key_scores == s.scores &&
           std::memcmp(key_tile.data(), s.board_tile.data(), kBoardCells) == 0 &&
           std::memcmp(key_rot.data(), s.board_rotation.data(), kBoardCells) == 0 &&
           std::memcmp(key_m_owner.data(), s.board_meeple_owner.data(), kBoardCells) == 0 &&
           std::memcmp(key_m_pos.data(), s.board_meeple_pos.data(), kBoardCells) == 0;
  }

  void rebuild_base(const CarcassonneState& s) {
    const auto& ft = adapter_fit_table();
    key_tile = s.board_tile;
    key_rot = s.board_rotation;
    key_m_owner = s.board_meeple_owner;
    key_m_pos = s.board_meeple_pos;
    key_scores = s.scores;
    valid = true;
    regions_built = false;
    regions_v3_built = false;

    b = analyze(s);
    is_frontier.fill(0);
    filled.fill(0);
    meeple_kind_counts = {};
    frontiers.clear();

    // Compute chapel filled counts + meeple_kind_counts once over placed cells.
    for (int cell : b.cells) {
      const int tile = s.board_tile[static_cast<size_t>(cell)];
      const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
      if (owner >= 0) {
        const int pos = s.board_meeple_pos[static_cast<size_t>(cell)];
        int kind = 3;
        if (pos >= kSides && pos < kSides + kFarmSides) {
          kind = 2;
        } else if (pos >= 0 && pos < kSides) {
          kind = rot_at(s, cell).edge[static_cast<size_t>(pos)] == kCity ? 0 : 1;
        }
        meeple_kind_counts[static_cast<size_t>(owner)][static_cast<size_t>(kind)] += 1;
      }
      if (ft.tile_chapel[tile]) {
        const int r0 = cell / kBoardCols;
        const int c0 = cell % kBoardCols;
        int occ = 0;
        for (int dr = -1; dr <= 1; ++dr) {
          const int rr = r0 + dr;
          if (rr < 0 || rr >= kBoardRows) continue;
          const int rb = rr * kBoardCols;
          for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            const int cc = c0 + dc;
            if (cc < 0 || cc >= kBoardCols) continue;
            if (s.board_tile[static_cast<size_t>(rb + cc)] != kNoTile) ++occ;
          }
        }
        filled[static_cast<size_t>(cell)] = static_cast<std::int8_t>(occ);
      }
    }

    // Single pass over the 20x20 grid to find frontier cells and precompute their static attributes.
    for (int row = 0; row < kBoardRows; ++row) {
      const int row_base = row * kBoardCols;
      for (int col = 0; col < kBoardCols; ++col) {
        const int cell = row_base + col;
        if (s.board_tile[static_cast<size_t>(cell)] != kNoTile) continue;
        unsigned code = 0;
        if (row > 0) {
          const int n = s.board_tile[static_cast<size_t>(cell - kBoardCols)];
          if (n != kNoTile) {
            code |= ft.opp_edge_p1[n][s.board_rotation[static_cast<size_t>(cell - kBoardCols)]][0];
          }
        }
        if (col + 1 < kBoardCols) {
          const int n = s.board_tile[static_cast<size_t>(cell + 1)];
          if (n != kNoTile) {
            code |= static_cast<unsigned>(
                        ft.opp_edge_p1[n][s.board_rotation[static_cast<size_t>(cell + 1)]][1])
                    << 2;
          }
        }
        if (row + 1 < kBoardRows) {
          const int n = s.board_tile[static_cast<size_t>(cell + kBoardCols)];
          if (n != kNoTile) {
            code |= static_cast<unsigned>(
                        ft.opp_edge_p1[n][s.board_rotation[static_cast<size_t>(cell + kBoardCols)]][2])
                    << 4;
          }
        }
        if (col > 0) {
          const int n = s.board_tile[static_cast<size_t>(cell - 1)];
          if (n != kNoTile) {
            code |= static_cast<unsigned>(
                        ft.opp_edge_p1[n][s.board_rotation[static_cast<size_t>(cell - 1)]][3])
                    << 6;
          }
        }
        if (code == 0) continue;

        is_frontier[static_cast<size_t>(cell)] = 1;
        FrontierInfo fi{};
        fi.cell = cell;
        fi.need_code = static_cast<std::uint8_t>(code);
        fi.fit_mask = ft.fit_mask[code];
        fi.side_feat_id.fill(-1);
        fi.half_farm_id.fill(-1);

        for (int side = 0; side < kSides; ++side) {
          const int n = static_cast<int>((code >> (2 * side)) & 3u) - 1;
          fi.need[static_cast<size_t>(side)] = static_cast<std::int8_t>(n);
          if (n == kCity || n == kRoad) {
            const int ncell = (row + kDr[static_cast<size_t>(side)]) * kBoardCols +
                              (col + kDc[static_cast<size_t>(side)]);
            const RotTile& nrt = rot_at(s, ncell);
            const int os = opposite_side(side);
            fi.side_feat_id[static_cast<size_t>(side)] =
                n == kCity ? b.city[static_cast<size_t>(ncell * 4 + nrt.city_of_side[static_cast<size_t>(os)])]
                           : b.road[static_cast<size_t>(ncell * 4 + nrt.road_of_side[static_cast<size_t>(os)])];
          }
        }
        for (int h = 0; h < kFarmSides; ++h) {
          const int edge = farmer_side_edge(h);
          if (fi.need[static_cast<size_t>(edge)] < 0) continue;
          const int ncell = (row + kDr[static_cast<size_t>(edge)]) * kBoardCols +
                            (col + kDc[static_cast<size_t>(edge)]);
          const int g = rot_at(s, ncell).farm_of_half[static_cast<size_t>(opposite_farmer_side(h))];
          if (g >= 0) {
            fi.half_farm_id[static_cast<size_t>(h)] = b.farm[static_cast<size_t>(ncell * 4 + g)];
          }
        }
        int occ3 = 0;
        for (int dr = -1; dr <= 1; ++dr) {
          const int rr = row + dr;
          if (rr < 0 || rr >= kBoardRows) continue;
          const int rb = rr * kBoardCols;
          for (int dc = -1; dc <= 1; ++dc) {
            const int cc = col + dc;
            if (cc < 0 || cc >= kBoardCols) continue;
            const int nc = rb + cc;
            const int ntile = s.board_tile[static_cast<size_t>(nc)];
            if (ntile == kNoTile) continue;
            ++occ3;
            if (ft.tile_chapel[ntile] && filled[static_cast<size_t>(nc)] == 7) {
              const int owner = s.board_meeple_owner[static_cast<size_t>(nc)];
              if (owner >= 0 && s.board_meeple_pos[static_cast<size_t>(nc)] == kMeepleCenterPos) {
                fi.closes_monk_cloister[static_cast<size_t>(owner)] += 1;
              }
            }
          }
        }
        fi.occupied_3x3 = static_cast<std::uint8_t>(occ3);
        frontiers.push_back(fi);
      }
    }
  }

  void ensure_regions(const CarcassonneState& s) {
    if (regions_built) return;
    regions_built = true;
    const auto& ft = adapter_fit_table();

    for (const FrontierInfo& fi : frontiers) {
      at_cell[static_cast<size_t>(fi.cell)].clear();
    }
    regions.clear();
    city_region.assign(b.cities.size(), -1);
    for (std::size_t i = 0; i < b.cities.size(); ++i) {
      if (b.cities[i].complete()) continue;
      city_region[i] = static_cast<int>(regions.size());
      regions.push_back({0, static_cast<int>(i), b.cities[i].meeples, b.cities[i].open_cells});
    }
    for (std::size_t i = 0; i < b.roads.size(); ++i) {
      if (b.roads[i].complete()) continue;
      regions.push_back({1, static_cast<int>(i), b.roads[i].meeples, b.roads[i].open_cells});
    }
    for (std::size_t i = 0; i < b.farms.size(); ++i) {
      regions.push_back({2, static_cast<int>(i), b.farms[i].meeples, b.farms[i].open_cells});
    }
    for (int cell : b.cells) {
      if (!ft.tile_chapel[s.board_tile[static_cast<size_t>(cell)]]) continue;
      Region r{3, cell, {}, {}};
      int empty = 0;
      const int r0 = cell / kBoardCols;
      const int c0 = cell % kBoardCols;
      for (int dr = -1; dr <= 1; ++dr) {
        const int rr = r0 + dr;
        if (rr < 0 || rr >= kBoardRows) continue;
        const int rb = rr * kBoardCols;
        for (int dc = -1; dc <= 1; ++dc) {
          if (dr == 0 && dc == 0) continue;
          const int cc = c0 + dc;
          if (cc < 0 || cc >= kBoardCols) continue;
          const int n = rb + cc;
          if (s.board_tile[static_cast<size_t>(n)] != kNoTile) continue;
          ++empty;
          if (is_frontier[static_cast<size_t>(n)]) r.cells.push_back(n);
        }
      }
      if (empty == 0) continue;
      const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
      if (owner >= 0 && s.board_meeple_pos[static_cast<size_t>(cell)] == kMeepleCenterPos) {
        r.meeples[static_cast<size_t>(owner)] = 1;
      }
      regions.push_back(std::move(r));
    }
    for (std::size_t i = 0; i < regions.size(); ++i) {
      for (int c : regions[i].cells) {
        at_cell[static_cast<size_t>(c)].push_back(static_cast<int>(i));
      }
    }

    // Precompute city -> adjacent farms and farm -> open city region ids.
    city_adj_farms.assign(b.cities.size(), {});
    farm_open_city_regions.assign(b.farms.size(), {});
    for (std::size_t fi = 0; fi < b.farms.size(); ++fi) {
      const Farm& fm = b.farms[fi];
      auto& oc = farm_open_city_regions[fi];
      for (int cid : fm.cities) {
        city_adj_farms[static_cast<size_t>(cid)].push_back(static_cast<int>(fi));
        if (!b.cities[static_cast<size_t>(cid)].complete()) {
          oc.push_back(city_region[static_cast<size_t>(cid)]);
        }
      }
      sort_unique(&oc);
    }

    // Precompute same-kind contacts per region.
    region_contacts.assign(regions.size(), {});
    for (std::size_t i = 0; i < regions.size(); ++i) {
      const Region& r = regions[i];
      if (r.kind >= 3) continue;
      auto& others = region_contacts[i];
      for (int c : r.cells) {
        for (int oi : at_cell[static_cast<size_t>(c)]) {
          if (oi != static_cast<int>(i) && regions[static_cast<size_t>(oi)].kind == r.kind) {
            others.push_back(oi);
          }
        }
      }
      sort_unique(&others);
    }
  }

  void ensure_regions_v3(const CarcassonneState& s) {
    if (regions_v3_built && v3_key_stage == s.stage &&
        v3_key_last_row == s.last_row && v3_key_last_col == s.last_col) {
      return;
    }
    regions_v3_built = true;
    v3_key_stage = s.stage;
    v3_key_last_row = s.last_row;
    v3_key_last_col = s.last_col;
    const auto& ft = adapter_fit_table();

    for (const FrontierInfo& fi : frontiers) {
      v3_at_frontier[static_cast<size_t>(fi.cell)].clear();
    }
    regions_v3.clear();
    v3_city_region.assign(b.cities.size(), -1);
    v3_road_region.assign(b.roads.size(), -1);
    v3_farm_region.assign(b.farms.size(), -1);
    v3_cloister_region.fill(-1);

    const bool meeple_stage = (s.stage == kStageMeeple);
    const int last_cell =
        (s.last_row >= 0 && s.last_col >= 0) ? s.index(s.last_row, s.last_col) : -1;
    std::vector<std::uint8_t> road_on_last(b.roads.size(), 0);
    if (meeple_stage && last_cell >= 0 &&
        s.board_tile[static_cast<size_t>(last_cell)] != kNoTile) {
      const RotTile& lrt = rot_at(s, last_cell);
      for (int g = 0; g < lrt.road_groups; ++g) {
        const int rid = b.road[static_cast<size_t>(last_cell * 4 + g)];
        if (rid >= 0) road_on_last[static_cast<size_t>(rid)] = 1;
      }
    }

    // 1. All Cities (both complete and incomplete)
    for (std::size_t i = 0; i < b.cities.size(); ++i) {
      const Feature& city = b.cities[i];
      v3_city_region[i] = static_cast<int>(regions_v3.size());
      RegionV3 r{};
      r.kind = 0;
      r.id = static_cast<int>(i);
      r.is_complete = city.complete();
      r.meeples = city.meeples;
      if (!r.is_complete) r.open_frontier_cells = city.open_cells;
      regions_v3.push_back(std::move(r));
    }

    // 2. Incomplete Roads + roads just completed on last_cell in kStageMeeple
    for (std::size_t i = 0; i < b.roads.size(); ++i) {
      const Feature& road = b.roads[i];
      const bool comp = road.complete();
      if (comp && !road_on_last[i]) continue;
      v3_road_region[i] = static_cast<int>(regions_v3.size());
      RegionV3 r{};
      r.kind = 1;
      r.id = static_cast<int>(i);
      r.is_complete = comp;
      r.meeples = road.meeples;
      if (!comp) r.open_frontier_cells = road.open_cells;
      regions_v3.push_back(std::move(r));
    }

    // 3. All Farms
    for (std::size_t i = 0; i < b.farms.size(); ++i) {
      const Farm& fm = b.farms[i];
      v3_farm_region[i] = static_cast<int>(regions_v3.size());
      RegionV3 r{};
      r.kind = 2;
      r.id = static_cast<int>(i);
      r.is_complete = false;
      r.meeples = fm.meeples;
      r.open_frontier_cells = fm.open_cells;
      regions_v3.push_back(std::move(r));
    }

    // 4. Incomplete Cloisters + cloisters active/just-placed in kStageMeeple
    for (int cell : b.cells) {
      if (!ft.tile_chapel[s.board_tile[static_cast<size_t>(cell)]]) continue;
      const int occ = filled[static_cast<size_t>(cell)];
      const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
      const bool has_monk =
          (owner >= 0 && s.board_meeple_pos[static_cast<size_t>(cell)] == kMeepleCenterPos);
      const bool comp = (occ == 8);
      if (comp && !(meeple_stage && (cell == last_cell || has_monk))) continue;

      RegionV3 r{};
      r.kind = 3;
      r.id = cell;
      r.is_complete = comp;
      if (has_monk) r.meeples[static_cast<size_t>(owner)] = 1;
      const int r0 = cell / kBoardCols;
      const int c0 = cell % kBoardCols;
      int in_bounds_nb = 0;
      for (int dr = -1; dr <= 1; ++dr) {
        const int rr = r0 + dr;
        if (rr < 0 || rr >= kBoardRows) continue;
        const int rb = rr * kBoardCols;
        for (int dc = -1; dc <= 1; ++dc) {
          if (dr == 0 && dc == 0) continue;
          const int cc = c0 + dc;
          if (cc < 0 || cc >= kBoardCols) continue;
          ++in_bounds_nb;
          const int n = rb + cc;
          if (s.board_tile[static_cast<size_t>(n)] != kNoTile) continue;
          r.cloister_empty_cells.push_back(n);
          if (is_frontier[static_cast<size_t>(n)]) r.open_frontier_cells.push_back(n);
        }
      }
      r.cloister_has_oob = (in_bounds_nb < 8);
      v3_cloister_region[static_cast<size_t>(cell)] = static_cast<int>(regions_v3.size());
      regions_v3.push_back(std::move(r));
    }

    for (std::size_t i = 0; i < regions_v3.size(); ++i) {
      for (int c : regions_v3[i].open_frontier_cells) {
        v3_at_frontier[static_cast<size_t>(c)].push_back(static_cast<int>(i));
      }
    }

    v3_city_adj_farms.assign(b.cities.size(), {});
    for (std::size_t fi = 0; fi < b.farms.size(); ++fi) {
      for (int cid : b.farms[fi].cities) {
        v3_city_adj_farms[static_cast<size_t>(cid)].push_back(static_cast<int>(fi));
      }
    }

    v3_region_contacts.assign(regions_v3.size(), {});
    for (std::size_t i = 0; i < regions_v3.size(); ++i) {
      const RegionV3& r = regions_v3[i];
      if (r.kind >= 3 || r.is_complete) continue;
      auto& others = v3_region_contacts[i];
      for (int c : r.open_frontier_cells) {
        for (int oi : v3_at_frontier[static_cast<size_t>(c)]) {
          if (oi != static_cast<int>(i) &&
              regions_v3[static_cast<size_t>(oi)].kind == r.kind &&
              !regions_v3[static_cast<size_t>(oi)].is_complete) {
            others.push_back(oi);
          }
        }
      }
      sort_unique(&others);
    }

    v3_region_links.assign(regions_v3.size(), {});
    for (std::size_t i = 0; i < regions_v3.size(); ++i) {
      const RegionV3& r = regions_v3[i];
      auto& links = v3_region_links[i];
      if (r.kind == 2) {
        for (int cid : b.farms[static_cast<size_t>(r.id)].cities) {
          const int cri = v3_city_region[static_cast<size_t>(cid)];
          if (cri >= 0) links.push_back(cri);
        }
        for (int oi : v3_region_contacts[i]) links.push_back(oi);
      } else if (r.kind == 0) {
        for (int fid : v3_city_adj_farms[static_cast<size_t>(r.id)]) {
          const int fri = v3_farm_region[static_cast<size_t>(fid)];
          if (fri >= 0) links.push_back(fri);
        }
        for (int oi : v3_region_contacts[i]) links.push_back(oi);
      } else if (r.kind == 1) {
        for (int oi : v3_region_contacts[i]) links.push_back(oi);
      }
    }
  }
};

const BoardEncodeCache& get_board_cache(const CarcassonneState& s, bool need_regions,
                                        bool need_regions_v3 = false) {
  thread_local BoardEncodeCache cache;
  if (!cache.matches(s)) {
    cache.rebuild_base(s);
  }
  if (need_regions) {
    cache.ensure_regions(s);
  }
  if (need_regions_v3) {
    cache.ensure_regions_v3(s);
  }
  return cache;
}

PlacementPreview preview_placement_fast(const CarcassonneState& s,
                                        const BoardEncodeCache& cache,
                                        const FrontierInfo& fi,
                                        int tile_type, int rot) {
  const auto& ft = adapter_fit_table();
  const BoardAnalysis& b = cache.b;
  const RotTile& rt = rot_tile(tile_type, rot);
  const int cell = fi.cell;
  const int row = cell / kBoardCols;
  const int col = cell % kBoardCols;
  const bool has_meeple = s.meeples_remaining[static_cast<size_t>(s.current_player_)] > 0;

  PlacementPreview out;
  for (int is_road = 0; is_road < 2; ++is_road) {
    const int terrain = is_road ? kRoad : kCity;
    const auto& feats = is_road ? b.roads : b.cities;
    const auto& grp_of_side = is_road ? rt.road_of_side : rt.city_of_side;

    int n_sides = 0;
    int grp[4];
    int fid[4];
    bool oob[4];
    for (int side = 0; side < kSides; ++side) {
      if (rt.edge[static_cast<size_t>(side)] != terrain) continue;
      grp[n_sides] = grp_of_side[static_cast<size_t>(side)];
      fid[n_sides] = fi.side_feat_id[static_cast<size_t>(side)];
      const int nr = row + kDr[static_cast<size_t>(side)];
      const int nc = col + kDc[static_cast<size_t>(side)];
      oob[n_sides] = !s.in_bounds(nr, nc);
      ++n_sides;
    }
    if (n_sides == 0) continue;

    int par[4] = {0, 1, 2, 3};
    auto find = [&](int x) {
      while (par[x] != x) x = par[x];
      return x;
    };
    for (int i = 0; i < n_sides; ++i) {
      for (int j = i + 1; j < n_sides; ++j) {
        if (grp[i] == grp[j] || (fid[i] >= 0 && fid[i] == fid[j])) {
          const int ra = find(i);
          const int rb = find(j);
          if (ra != rb) par[rb] = ra;
        }
      }
    }

    for (int root = 0; root < n_sides; ++root) {
      if (find(root) != root) continue;
      int uniq_fids[4];
      int fid_uses[4];
      int n_uniq = 0;
      int new_open = 0;
      bool comp_oob = false;
      for (int i = 0; i < n_sides; ++i) {
        if (find(i) != root) continue;
        if (oob[i]) {
          comp_oob = true;
        } else if (fid[i] < 0) {
          ++new_open;
        } else {
          int idx = -1;
          for (int u = 0; u < n_uniq; ++u) {
            if (uniq_fids[u] == fid[i]) {
              idx = u;
              break;
            }
          }
          if (idx < 0) {
            uniq_fids[n_uniq] = fid[i];
            fid_uses[n_uniq] = 1;
            ++n_uniq;
          } else {
            ++fid_uses[idx];
          }
        }
      }

      int total_open = new_open;
      int owners[2] = {0, 0};
      for (int u = 0; u < n_uniq; ++u) {
        const Feature& f = feats[static_cast<size_t>(uniq_fids[u])];
        total_open += f.open - fid_uses[u];
        if (f.off_board) comp_oob = true;
        owners[0] += f.meeples[0];
        owners[1] += f.meeples[1];
      }

      const bool complete = (total_open == 0 && !comp_oob);
      if (has_meeple && owners[0] == 0 && owners[1] == 0) {
        int& claim = is_road ? out.road_claim : out.city_claim;
        claim = std::max(claim, complete ? 2 : 1);
      }
      out.meeples[0] += owners[0];
      out.meeples[1] += owners[1];
      if (!complete) continue;
      out.completed += 1;
      const int maj = std::max(owners[0], owners[1]);
      if (maj > 0) {
        if (n_uniq >= 2) {
          // Rare multi-feature merge completion with meeples: delegate to exact rules
          // to handle potential shared tiles across merged segments accurately.
          return CarcassonneRules::preview_placement(s, row, col, rot);
        }
        const int tiles = 1 + (n_uniq == 1 ? feats[static_cast<size_t>(uniq_fids[0])].tiles : 0);
        int pts = tiles;
        if (!is_road) {
          const int shields = (ft.tile_shield[tile_type] ? 1 : 0) +
                              (n_uniq == 1 ? feats[static_cast<size_t>(uniq_fids[0])].shields : 0);
          pts = 2 * (tiles + shields);
        }
        if (owners[0] == maj) out.score_delta[0] += pts;
        if (owners[1] == maj) out.score_delta[1] += pts;
      }
    }
  }

  if (ft.tile_chapel[tile_type] && fi.occupied_3x3 == 8) {
    out.completed += 1;
  }
  for (int p = 0; p < kPlayers; ++p) {
    const int cnt = fi.closes_monk_cloister[static_cast<size_t>(p)];
    if (cnt > 0) {
      out.completed += cnt;
      out.score_delta[static_cast<size_t>(p)] += 9 * cnt;
    }
  }
  return out;
}

// ---- carcassonne_rtok_v3 (kDenseConnV3) feature offsets (all <= 104) ----
// Global (0): 60 dims
constexpr int kV3GbMeepleKinds = 37;       // 8: me[0..3], opp[0..3] / 4
constexpr int kV3GbFrontier = 45;          // frontier count / 40
constexpr int kV3GbDead = 46;              // dead frontier cells / 30
constexpr int kV3GbScarce = 47;            // scarce frontier cells / 30
constexpr int kV3GbPlaced = 48;            // placed tiles / 72
constexpr int kV3GbMeWinsTies = 49;        // 1 if me == 1 else 0
constexpr int kV3GbTrapped = 50;           // 2: me, opp trapped meeples / 7
constexpr int kV3GbCompCities = 52;        // 2: completed cities led by me, opp / 10
constexpr int kV3GbCompRoads = 54;         // 2: completed roads led by me, opp / 10
constexpr int kV3GbCompCloisters = 56;     // 2: completed cloisters led by me, opp / 4
constexpr int kV3GbFarmLeadPts = 58;       // 2: complete cities on farms led by me, opp / 10
static_assert(kV3GbFarmLeadPts + 2 <= Enc::kV3TokenFeatures);

// CurrentTile (1): 32 dims
constexpr int kV3CurRot = 2;               // 4: rotation one-hot (meeple stage)
constexpr int kV3CurLegalPlace = 6;        // legal placements / 40 (place stage)
constexpr int kV3CurShield = 7;
constexpr int kV3CurChapel = 8;
constexpr int kV3CurPeriod = 9;            // period / 4
constexpr int kV3CurSides = 10;            // 12: 4 sides x 3 terrain (field, road, city)
constexpr int kV3CurSamePair = 22;         // 6: same-feature side pairs
constexpr int kV3CurGroupCounts = 28;      // 3: city/road/farm group counts / 4
constexpr int kV3CurCanMeeple = 31;        // 1 if mover can place a meeple on last_cell
static_assert(kV3CurCanMeeple + 1 <= Enc::kV3TokenFeatures);

// MeepleSlot (2): 30 dims (only side_mask[4] & half_mask[8] depend on orientation)
constexpr int kV3MsLegal = 0;
constexpr int kV3MsKind = 1;               // 4: city, road, farm, cloister
constexpr int kV3MsSideMask = 5;           // 4: sides on tile in this group
constexpr int kV3MsHalfMask = 9;           // 8: half-edges on tile in this farm group
constexpr int kV3MsComplete = 17;
constexpr int kV3MsInstantPts = 18;        // points if completed immediately / 20
constexpr int kV3MsCurrentPts = 19;        // current points of target region / 20
constexpr int kV3MsTiles = 20;             // tiles / 10
constexpr int kV3MsOpen = 21;              // open / 10
constexpr int kV3MsShields = 22;           // shields / 5
constexpr int kV3MsUnclosable = 23;
constexpr int kV3MsFarmComp = 24;          // complete_cities / 8
constexpr int kV3MsFarmLive = 25;          // live_open_cities / 8
constexpr int kV3MsFarmDead = 26;          // dead_open_cities / 5
constexpr int kV3MsCloisterOcc = 27;       // (1 + filled) / 9
constexpr int kV3MsTargetMeeples = 28;     // 2: me, opp meeples on target region / 3
static_assert(kV3MsTargetMeeples + 2 <= Enc::kV3TokenFeatures);

// Tile (3): 87 dims
constexpr int kV3TileRot = 0;              // 4: rotation one-hot
constexpr int kV3TileIsLast = 4;
constexpr int kV3TileOwner = 5;            // 2: me, opp
constexpr int kV3TileMeepleKind = 7;       // 4: city, road, farm, cloister
constexpr int kV3TileSide = 11;            // 4 x 9 = 36
constexpr int kV3TileSideDim = 9;
constexpr int kV3TileFarm = 47;            // 8 x 4 = 32
constexpr int kV3TileFarmDim = 4;
constexpr int kV3TileCloisterOcc = 79;
constexpr int kV3TileNeighbours = 80;
constexpr int kV3TileSameFeature = 81;     // 6
static_assert(kV3TileSameFeature + 6 <= Enc::kV3TokenFeatures);

// Frontier (4): 104 dims
constexpr int kV3FrSide = 0;               // 4 x 8 = 32
constexpr int kV3FrSideDim = 8;
constexpr int kV3FrFarm = 32;              // 8 x 3 = 24
constexpr int kV3FrFarmDim = 3;
constexpr int kV3FrOccupied = 56;
constexpr int kV3FrFits = 57;              // 4
constexpr int kV3FrBagShare = 61;
constexpr int kV3FrLogFit = 62;
constexpr int kV3FrDead = 63;
constexpr int kV3FrScarce = 64;
constexpr int kV3FrFitTypes = 65;
constexpr int kV3FrCloses = 66;            // 2: me, opp
constexpr int kV3FrOutcome = 68;           // 4 x 9 = 36
constexpr int kV3FrOutcomeDim = 9;
static_assert(kV3FrOutcome + 4 * kV3FrOutcomeDim == Enc::kV3TokenFeatures);

// Region (5..8): 36 dims
constexpr int kV3RgKind = 0;               // 4: city, road, farm, cloister
constexpr int kV3RgComplete = 4;
constexpr int kV3RgUnclosable = 5;
constexpr int kV3RgTiles = 6;
constexpr int kV3RgOpen = 7;
constexpr int kV3RgShields = 8;
constexpr int kV3RgMeeples = 9;            // 2: me, opp
constexpr int kV3RgLead = 11;              // 3: me, opp, tied
constexpr int kV3RgNow = 14;
constexpr int kV3RgDone = 15;
constexpr int kV3RgCells = 16;
constexpr int kV3RgDead = 17;
constexpr int kV3RgFitMin = 18;
constexpr int kV3RgFitMean = 19;
constexpr int kV3RgLogFitMin = 20;
constexpr int kV3RgLogFitMean = 21;
constexpr int kV3RgContacts = 22;          // 3: me, opp, nobody
constexpr int kV3RgFarmComp = 25;
constexpr int kV3RgFarmLive = 26;
constexpr int kV3RgFarmDead = 27;
constexpr int kV3RgFarmOpenLead = 28;      // 2: me, opp
constexpr int kV3RgCityFarms = 30;         // 3: me, opp, nobody
constexpr int kV3RgFilled = 33;
constexpr int kV3RgLastCell = 34;
constexpr int kV3RgOnLastTile = 35;
static_assert(kV3RgOnLastTile + 1 <= Enc::kV3TokenFeatures);

void write_v3_current_tile_geom(float* f, int tile, int rot) {
  const auto& ft = adapter_fit_table();
  const RotTile& rt = rot_tile(tile, rot);
  f[kV3CurShield] = ft.tile_shield[tile] ? 1.0f : 0.0f;
  f[kV3CurChapel] = ft.tile_chapel[tile] ? 1.0f : 0.0f;
  f[kV3CurPeriod] = static_cast<float>(ft.tile_period[tile]) / 4.0f;
  std::fill(f + kV3CurSides, f + kV3CurSides + 12, 0.0f);
  for (int side = 0; side < kSides; ++side) {
    f[kV3CurSides + side * 3 + rt.edge[static_cast<size_t>(side)]] = 1.0f;
  }
  std::fill(f + kV3CurSamePair, f + kV3CurSamePair + 6, 0.0f);
  int pair = 0;
  for (int a = 0; a < kSides; ++a) {
    for (int c = a + 1; c < kSides; ++c, ++pair) {
      const int terrain = rt.edge[static_cast<size_t>(a)];
      if (terrain == kField || terrain != rt.edge[static_cast<size_t>(c)]) continue;
      const auto& grp = terrain == kCity ? rt.city_of_side : rt.road_of_side;
      if (grp[static_cast<size_t>(a)] == grp[static_cast<size_t>(c)]) {
        f[kV3CurSamePair + pair] = 1.0f;
      }
    }
  }
  f[kV3CurGroupCounts] = static_cast<float>(rt.city_groups) / 4.0f;
  f[kV3CurGroupCounts + 1] = static_cast<float>(rt.road_groups) / 4.0f;
  f[kV3CurGroupCounts + 2] = static_cast<float>(rt.farm_groups) / 4.0f;
}

struct PlacementPreviewV3 {
  int completed = 0;
  std::array<int, kPlayers> score_delta{};
  std::array<int, kPlayers> meeples_returned{};
  int best_claim_pts = 0;
  int city_road_merge_delta = 0;
  int farm_claim_pts = 0;
  int farm_merge_delta = 0;
};

int dedup_sorted_union_count(const std::vector<int>* const* vecs, int n,
                             std::vector<int>* scratch_out = nullptr) {
  std::vector<int> local;
  std::vector<int>& tmp = scratch_out ? *scratch_out : local;
  tmp.clear();
  for (int i = 0; i < n; ++i) {
    tmp.insert(tmp.end(), vecs[i]->begin(), vecs[i]->end());
  }
  std::sort(tmp.begin(), tmp.end());
  tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
  return static_cast<int>(tmp.size());
}

PlacementPreviewV3 preview_placement_fast_v3(const CarcassonneState& s,
                                            const BoardEncodeCache& cache,
                                            const FrontierInfo& fi,
                                            int tile_type, int rot, int me) {
  const auto& ft = adapter_fit_table();
  const BoardAnalysis& b = cache.b;
  const RotTile& rt = rot_tile(tile_type, rot);
  const int cell = fi.cell;
  const int row = cell / kBoardCols;
  const int col = cell % kBoardCols;
  const int opp = 1 - me;
  const bool has_meeple = s.meeples_remaining[static_cast<size_t>(s.current_player_)] > 0;

  PlacementPreviewV3 out;
  std::array<int, kSides> completed_city_comp{-1, -1, -1, -1};
  int next_comp_city_id = 0;
  std::vector<int> scratch_cells;

  for (int is_road = 0; is_road < 2; ++is_road) {
    const int terrain = is_road ? kRoad : kCity;
    const auto& feats = is_road ? b.roads : b.cities;
    const auto& grp_of_side = is_road ? rt.road_of_side : rt.city_of_side;

    int n_sides = 0;
    int side_idx[4];
    int grp[4];
    int fid[4];
    bool oob[4];
    for (int side = 0; side < kSides; ++side) {
      if (rt.edge[static_cast<size_t>(side)] != terrain) continue;
      side_idx[n_sides] = side;
      grp[n_sides] = grp_of_side[static_cast<size_t>(side)];
      fid[n_sides] = fi.side_feat_id[static_cast<size_t>(side)];
      const int nr = row + kDr[static_cast<size_t>(side)];
      const int nc = col + kDc[static_cast<size_t>(side)];
      oob[n_sides] = !s.in_bounds(nr, nc);
      ++n_sides;
    }
    if (n_sides == 0) continue;

    int par[4] = {0, 1, 2, 3};
    auto find = [&](int x) {
      while (par[x] != x) x = par[x];
      return x;
    };
    for (int i = 0; i < n_sides; ++i) {
      for (int j = i + 1; j < n_sides; ++j) {
        if (grp[i] == grp[j] || (fid[i] >= 0 && fid[i] == fid[j])) {
          const int ra = find(i);
          const int rb = find(j);
          if (ra != rb) par[rb] = ra;
        }
      }
    }

    for (int root = 0; root < n_sides; ++root) {
      if (find(root) != root) continue;
      int uniq_fids[4];
      int fid_uses[4];
      int n_uniq = 0;
      int new_open = 0;
      bool comp_oob = false;
      for (int i = 0; i < n_sides; ++i) {
        if (find(i) != root) continue;
        if (oob[i]) {
          comp_oob = true;
        } else if (fid[i] < 0) {
          ++new_open;
        } else {
          int idx = -1;
          for (int u = 0; u < n_uniq; ++u) {
            if (uniq_fids[u] == fid[i]) {
              idx = u;
              break;
            }
          }
          if (idx < 0) {
            uniq_fids[n_uniq] = fid[i];
            fid_uses[n_uniq] = 1;
            ++n_uniq;
          } else {
            ++fid_uses[idx];
          }
        }
      }

      int total_open = new_open;
      int owners[2] = {0, 0};
      int before_diff = 0;
      for (int u = 0; u < n_uniq; ++u) {
        const Feature& f = feats[static_cast<size_t>(uniq_fids[u])];
        total_open += f.open - fid_uses[u];
        if (f.off_board) comp_oob = true;
        owners[0] += f.meeples[0];
        owners[1] += f.meeples[1];
        const int bpts = is_road ? f.tiles : (f.tiles + f.shields);
        if (f.meeples[static_cast<size_t>(me)] > f.meeples[static_cast<size_t>(opp)]) {
          before_diff += bpts;
        } else if (f.meeples[static_cast<size_t>(opp)] > f.meeples[static_cast<size_t>(me)]) {
          before_diff -= bpts;
        }
      }

      int tiles_after = 1;
      int shields_after = (!is_road && ft.tile_shield[tile_type]) ? 1 : 0;
      if (n_uniq == 1) {
        const Feature& f = feats[static_cast<size_t>(uniq_fids[0])];
        tiles_after += f.tiles;
        shields_after += f.shields;
      } else if (n_uniq >= 2) {
        const std::vector<int>* vecs[4];
        for (int u = 0; u < n_uniq; ++u) {
          vecs[u] = &feats[static_cast<size_t>(uniq_fids[u])].tile_cells;
        }
        tiles_after += dedup_sorted_union_count(vecs, n_uniq, &scratch_cells);
        if (!is_road) {
          for (int tc : scratch_cells) {
            if (ft.tile_shield[s.board_tile[static_cast<size_t>(tc)]]) ++shields_after;
          }
        }
      }

      const bool complete = (total_open == 0 && !comp_oob);
      const int pts_end = is_road ? tiles_after : (tiles_after + shields_after);
      const int pts_now = (!is_road && complete) ? (2 * pts_end) : pts_end;

      if (has_meeple && owners[0] == 0 && owners[1] == 0) {
        out.best_claim_pts = std::max(out.best_claim_pts, pts_now);
      }
      int after_diff = 0;
      if (owners[me] > owners[opp]) {
        after_diff = pts_now;
      } else if (owners[opp] > owners[me]) {
        after_diff = -pts_now;
      }
      out.city_road_merge_delta += (after_diff - before_diff);

      if (complete) {
        out.completed += 1;
        out.meeples_returned[0] += owners[0];
        out.meeples_returned[1] += owners[1];
        const int maj = std::max(owners[0], owners[1]);
        if (maj > 0) {
          if (owners[0] == maj) out.score_delta[0] += pts_now;
          if (owners[1] == maj) out.score_delta[1] += pts_now;
        }
        if (!is_road) {
          const int ccid = next_comp_city_id++;
          for (int i = 0; i < n_sides; ++i) {
            if (find(i) == root) completed_city_comp[static_cast<size_t>(side_idx[i])] = ccid;
          }
        }
      }
    }
  }

  if (ft.tile_chapel[tile_type]) {
    if (has_meeple) {
      out.best_claim_pts = std::max(out.best_claim_pts, 1 + static_cast<int>(fi.occupied_3x3));
    }
    if (fi.occupied_3x3 == 8) {
      out.completed += 1;
    }
  }
  for (int p = 0; p < kPlayers; ++p) {
    const int cnt = fi.closes_monk_cloister[static_cast<size_t>(p)];
    if (cnt > 0) {
      out.completed += cnt;
      out.score_delta[static_cast<size_t>(p)] += 9 * cnt;
      out.meeples_returned[static_cast<size_t>(p)] += cnt;
    }
  }

  // Farm claim and merge deltas across the placed tile's farm groups.
  if (rt.farm_groups > 0) {
    int f_par[4] = {0, 1, 2, 3};
    auto f_find = [&](int x) {
      while (f_par[x] != x) x = f_par[x];
      return x;
    };
    int grp_fids[4][8];
    int grp_fid_cnt[4]{};
    for (int h = 0; h < kFarmSides; ++h) {
      const int g = rt.farm_of_half[static_cast<size_t>(h)];
      const int fid_h = fi.half_farm_id[static_cast<size_t>(h)];
      if (g < 0 || fid_h < 0) continue;
      bool dup = false;
      for (int k = 0; k < grp_fid_cnt[g]; ++k) {
        if (grp_fids[g][k] == fid_h) {
          dup = true;
          break;
        }
      }
      if (!dup) grp_fids[g][grp_fid_cnt[g]++] = fid_h;
    }
    for (int g1 = 0; g1 < rt.farm_groups; ++g1) {
      for (int g2 = g1 + 1; g2 < rt.farm_groups; ++g2) {
        bool share = false;
        for (int a = 0; a < grp_fid_cnt[g1] && !share; ++a) {
          for (int b_idx = 0; b_idx < grp_fid_cnt[g2]; ++b_idx) {
            if (grp_fids[g1][a] == grp_fids[g2][b_idx]) {
              share = true;
              break;
            }
          }
        }
        if (share) {
          const int ra = f_find(g1);
          const int rb = f_find(g2);
          if (ra != rb) f_par[rb] = ra;
        }
      }
    }
    for (int froot = 0; froot < rt.farm_groups; ++froot) {
      if (f_find(froot) != froot) continue;
      int uniq_f[16];
      int n_uf = 0;
      unsigned cc_mask = 0;
      for (int g = 0; g < rt.farm_groups; ++g) {
        if (f_find(g) != froot) continue;
        for (int k = 0; k < grp_fid_cnt[g]; ++k) {
          const int fid_k = grp_fids[g][k];
          bool dup = false;
          for (int u = 0; u < n_uf; ++u) {
            if (uniq_f[u] == fid_k) {
              dup = true;
              break;
            }
          }
          if (!dup && n_uf < 16) uniq_f[n_uf++] = fid_k;
        }
        for (int side = 0; side < kSides; ++side) {
          if ((rt.farm_city_sides[static_cast<size_t>(g)] & (1u << side)) &&
              completed_city_comp[static_cast<size_t>(side)] >= 0) {
            cc_mask |= (1u << static_cast<unsigned>(completed_city_comp[static_cast<size_t>(side)]));
          }
        }
      }
      int owners[2] = {0, 0};
      int before_diff = 0;
      const std::vector<int>* cvecs[16];
      for (int u = 0; u < n_uf; ++u) {
        const Farm& fm = b.farms[static_cast<size_t>(uniq_f[u])];
        owners[0] += fm.meeples[0];
        owners[1] += fm.meeples[1];
        const int bpts = 3 * fm.complete_cities;
        if (fm.meeples[static_cast<size_t>(me)] > fm.meeples[static_cast<size_t>(opp)]) {
          before_diff += bpts;
        } else if (fm.meeples[static_cast<size_t>(opp)] > fm.meeples[static_cast<size_t>(me)]) {
          before_diff -= bpts;
        }
        cvecs[u] = &fm.complete_city_ids;
      }
      int comp_cities = n_uf > 0 ? (n_uf == 1 ? b.farms[static_cast<size_t>(uniq_f[0])].complete_cities
                                              : dedup_sorted_union_count(cvecs, n_uf, &scratch_cells))
                                 : 0;
      for (int c = 0; c < next_comp_city_id; ++c) {
        if (cc_mask & (1u << static_cast<unsigned>(c))) ++comp_cities;
      }
      const int pts_after = 3 * comp_cities;
      if (has_meeple && owners[0] == 0 && owners[1] == 0) {
        out.farm_claim_pts = std::max(out.farm_claim_pts, pts_after);
      }
      int after_diff = 0;
      if (owners[me] > owners[opp]) {
        after_diff = pts_after;
      } else if (owners[opp] > owners[me]) {
        after_diff = -pts_after;
      }
      out.farm_merge_delta += (after_diff - before_diff);
    }
  }
  return out;
}

}  // namespace

CarcassonneTokenEncoder::CarcassonneTokenEncoder(bool regions)
    : CarcassonneTokenEncoder(regions ? CarcassonneTokenMode::kRegions : CarcassonneTokenMode::kBasic) {}

CarcassonneTokenEncoder::CarcassonneTokenEncoder(CarcassonneTokenMode mode)
    : regions_(mode == CarcassonneTokenMode::kRegions || mode == CarcassonneTokenMode::kSparseRegionsV2),
      sparse_v2_(mode == CarcassonneTokenMode::kSparseRegionsV2),
      dense_v3_(mode == CarcassonneTokenMode::kDenseConnV3),
      var_dim_(mode == CarcassonneTokenMode::kDenseConnV3
                   ? kV3TokenDim
                   : (mode == CarcassonneTokenMode::kSparseRegionsV2
                          ? kVarHeader + kRegionTokenFeaturesV2 + kRelationColumns
                          : (mode == CarcassonneTokenMode::kRegions
                                 ? kVarHeader + kRegionTokenFeatures + kRelationColumns
                                 : kVarTokenDim))) {
  static_assert(kV3TokenDim == 136 && kV3TokenDim % 8 == 0);
  static_assert(kTokenFeatures <= kRegionTokenFeatures && kGlobalFeatures + kGlobalExtra <= kRegionTokenFeatures &&
                kRegionFeatures <= kRegionTokenFeatures);
  static_assert(kTokenFeatures <= kRegionTokenFeaturesV2 && kRegionFeaturesV2 <= kRegionTokenFeaturesV2);
  static_assert(kGlobalFeatures <= kTokenFeatures && kTileFeatures <= kTokenFeatures &&
                kFrontierFeatures <= kTokenFeatures);
  static_assert(kMeepleCenterAction - kMeepleSideActionBase + 1 == kMeeplePositions);
  layout_.variable_tokens = true;
  layout_.token_positions = true;
  layout_.token_dim = var_dim_;
  if (dense_v3_) {
    layout_.graph_sparse_mask = false;
    layout_.global_token_types = 0;
    layout_.num_token_types = kV3NumTokenTypes;
    layout_.relation_key_column = kVarHeader + kV3TokenFeatures;
    layout_.relation_link_column = layout_.relation_key_column + 1;
    layout_.relation_link_count = kV3RelationLinks;
    layout_.relation_max_id = kV3RelationMaxId;
    layout_.num_entity_ids = 1 + kTileTypes;
    layout_.num_pointer_heads = kV3PointerHeadCount;
    layout_.action_token.assign(kActionSpace, -1);
    layout_.action_head.assign(kActionSpace, -1);
    layout_.num_anchor_ids = kV3NumAnchorIds;
    layout_.anchor_action.assign(static_cast<size_t>(kV3NumAnchorIds * kV3PointerHeadCount), -1);
    for (int cell = 0; cell < kBoardCells; ++cell) {
      for (int rot = 0; rot < 4; ++rot) {
        layout_.anchor_action[static_cast<size_t>(cell * kV3PointerHeadCount + rot)] =
            CarcassonneRules::encode_place_action(cell / kBoardCols, cell % kBoardCols, rot);
      }
    }
    for (int pos = 0; pos < kMeeplePositions; ++pos) {
      layout_.anchor_action[static_cast<size_t>((kBoardCells + pos) * kV3PointerHeadCount + 0)] =
          kMeepleSideActionBase + pos;
    }
    return;
  }
  layout_.num_token_types = sparse_v2_ ? (kV2RegionToken + kRegionKinds)
                                       : (regions_ ? (kRegionToken + kRegionKinds) : kRegionToken);
  if (regions_) {
    const int feat_width = sparse_v2_ ? kRegionTokenFeaturesV2 : kRegionTokenFeatures;
    layout_.relation_key_column = kVarHeader + feat_width;
    layout_.relation_link_column = layout_.relation_key_column + 1;
    layout_.relation_link_count = kRelationLinks;
    layout_.relation_max_id = kRelationMaxId;
  }
  if (sparse_v2_) {
    layout_.graph_sparse_mask = true;
    layout_.global_token_types = 2;  // Global (0) and CurrentTile (1) are star-global hubs.
  }
  layout_.num_entity_ids = 1 + kTileTypes;
  layout_.num_pointer_heads = kPointerHeadCount;
  layout_.action_token.assign(kActionSpace, -1);
  layout_.action_head.assign(kActionSpace, -1);
  layout_.num_anchor_ids = kCurrentAnchor;
  layout_.anchor_action.assign(static_cast<size_t>(kCurrentAnchor * kPointerHeadCount), -1);
  for (int cell = 0; cell < kBoardCells; ++cell) {
    for (int rot = 0; rot < 4; ++rot) {
      layout_.anchor_action[static_cast<size_t>(cell * kPointerHeadCount + rot)] =
          CarcassonneRules::encode_place_action(cell / kBoardCols, cell % kBoardCols, rot);
    }
  }
  for (ActionId a = kMeepleSideActionBase; a <= kMeepleCenterAction; ++a) {
    layout_.anchor_action[static_cast<size_t>((kCurrentAnchor - 1) * kPointerHeadCount + kMeepleHeadBase +
                                              CarcassonneRules::decode_meeple_position(a))] = a;
  }
}

// Token features (offsets into the type-specific block, after
// [valid, entity, anchor]):
//   global:   [0..2] my / opp score, margin; [3..5] same if the game ended
//             now; [6,7] my / opp meeples left; [8] tiles left in bag;
//             [9,10] stage place / meeple; [11] perspective to move;
//             [12..35] bag count per tile type; [36] tiles discarded.
//   current:  [0,1] stage place / meeple; [2..5] rotation and [6,7] cell of
//             the tile just placed (meeple stage); [8] legal placements;
//             [9..86] per meeple position 6 values: legal, side is city
//             (farm: which farm of the tile, shared by its halves), size
//             (farm: adjacent open cities), open edges, complete, extra
//             (city shields / farm adjacent complete cities / cloister
//             occupancy). In the placement stage the slots describe the
//             tile to place as if it stood alone, unrotated (never legal).
//   tile:     [0..3] rotation; [4,5] cell; [6] most recent placement;
//             [7,8] my / opp meeple; [9..12] meeple on city / road / farm /
//             cloister; [13..44] per side the feature it belongs to
//             (write_feature); [45..68] per farm half my / opp farmers and
//             adjacent complete cities; [69] cloister occupancy; [70]
//             occupied neighbours; [71..76] sides (0,1) (0,2) (0,3) (1,2)
//             (1,3) (2,3) are the same city / road.
//   frontier: [0,1] cell; [2..33] per side the required terrain (field /
//             road / city, all zero without a neighbour) and the
//             neighbouring feature's size, open edges, my / opp meeples,
//             shields; [34..49] per farm half my / opp farmers across it;
//             [50] occupied cells in the 3x3 block; [51..54] placing the
//             current tile here at rotation r is legal; [55] share of bag
//             tiles that fit; [56] nothing in the bag fits; [57..84] per
//             legal rotation what that placement does (PlacementPreview):
//             features completed, my / opp points scored at once, best
//             city and best road the mover could claim (0.5 open, 1
//             completed), my / opp meeples on the cities / roads joined.
void CarcassonneTokenEncoder::encode_features_v3(const IGameState& masked_state,
                                                 int perspective_player,
                                                 std::vector<float>* out) const {
  const auto& s = checked_cast<CarcassonneState>(masked_state);
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto& ft = adapter_fit_table();
  const BoardEncodeCache& cache = get_board_cache(s, /*need_regions=*/false, /*need_regions_v3=*/true);
  const BoardAnalysis& b = cache.b;
  if (static_cast<int>(b.cells.size()) > kMaxPlacedTiles) {
    throw std::runtime_error("CarcassonneTokenEncoder: more placed tiles than token slots");
  }
  if (static_cast<int>(cache.frontiers.size()) > kMaxFrontierCells) {
    throw std::runtime_error("CarcassonneTokenEncoder: more frontier cells than token slots");
  }

  const bool meeple_stage = s.stage == kStageMeeple;
  const bool place_stage = !meeple_stage && s.current_tile != kNoTile;
  const int last_cell =
      (s.last_row >= 0 && s.last_col >= 0) ? s.index(s.last_row, s.last_col) : -1;

  int bag_total = 0;
  std::uint32_t bag_present_mask = 0;
  int discarded = 0;
  for (int t2 = 0; t2 < kTileTypes; ++t2) {
    const int c = s.bag_counts[static_cast<size_t>(t2)];
    bag_total += c;
    if (c > 0) bag_present_mask |= (1u << static_cast<unsigned>(t2));
    discarded += s.discarded_tile_counts[static_cast<size_t>(t2)];
  }

  std::array<int, kBoardCells> fit_count{};
  std::array<int, kBoardCells> fit_types{};
  int n_dead = 0, n_scarce = 0;
  for (const FrontierInfo& fi : cache.frontiers) {
    int fitting = 0;
    int ftypes = 0;
    std::uint32_t m = fi.fit_mask & bag_present_mask;
    while (m != 0) {
      const int t = __builtin_ctz(m);
      m &= m - 1;
      fitting += s.bag_counts[static_cast<size_t>(t)];
      ++ftypes;
    }
    fit_count[static_cast<size_t>(fi.cell)] = fitting;
    fit_types[static_cast<size_t>(fi.cell)] = ftypes;
    if (bag_total > 0) {
      if (fitting == 0) ++n_dead;
      else if (fitting <= 2) ++n_scarce;
    }
  }

  auto cell_is_dead = [&](int cell, bool is_front, std::uint8_t need_code) -> bool {
    if (bag_total > 0) {
      return is_front && fit_count[static_cast<size_t>(cell)] == 0;
    }
    if (place_stage && is_front) {
      return ft.fit_rot_mask[need_code][s.current_tile] == 0;
    }
    return true;
  };
  std::array<std::uint8_t, kBoardCells> frontier_need_code{};
  for (const FrontierInfo& fi : cache.frontiers) {
    frontier_need_code[static_cast<size_t>(fi.cell)] = fi.need_code;
  }

  const std::size_t n_regions = cache.regions_v3.size();
  std::vector<std::uint8_t> region_unclosable(n_regions, 0);
  for (std::size_t i = 0; i < n_regions; ++i) {
    const auto& r = cache.regions_v3[i];
    if (r.is_complete || r.kind == 2) continue;
    bool unclosable = false;
    if (r.kind <= 1) {
      const Feature& feat =
          r.kind == 0 ? b.cities[static_cast<size_t>(r.id)] : b.roads[static_cast<size_t>(r.id)];
      unclosable = feat.off_board;
      if (!unclosable) {
        if (bag_total == 0) {
          unclosable = meeple_stage || r.open_frontier_cells.size() > 1 ||
                       (r.open_frontier_cells.size() == 1 &&
                        ft.fit_rot_mask[frontier_need_code[static_cast<size_t>(r.open_frontier_cells[0])]]
                                       [s.current_tile] == 0);
        } else {
          for (int c : r.open_frontier_cells) {
            if (fit_count[static_cast<size_t>(c)] == 0) {
              unclosable = true;
              break;
            }
          }
        }
      }
    } else if (r.kind == 3) {
      unclosable = r.cloister_has_oob;
      if (!unclosable) {
        if (bag_total == 0) {
          unclosable = meeple_stage || r.cloister_empty_cells.size() > 1 ||
                       (r.cloister_empty_cells.size() == 1 &&
                        (!cache.is_frontier[static_cast<size_t>(r.cloister_empty_cells[0])] ||
                         ft.fit_rot_mask[frontier_need_code[static_cast<size_t>(r.cloister_empty_cells[0])]]
                                        [s.current_tile] == 0));
        } else {
          for (int c : r.cloister_empty_cells) {
            if (cache.is_frontier[static_cast<size_t>(c)] && fit_count[static_cast<size_t>(c)] == 0) {
              unclosable = true;
              break;
            }
          }
        }
      }
    }
    region_unclosable[i] = unclosable ? 1 : 0;
  }

  const std::size_t n_farms = b.farms.size();
  std::vector<int> farm_live_open(n_farms, 0);
  std::vector<int> farm_dead_open(n_farms, 0);
  std::vector<std::array<int, 2>> farm_open_lead(n_farms);
  for (std::size_t fi_idx = 0; fi_idx < n_farms; ++fi_idx) {
    for (int cid : b.farms[fi_idx].cities) {
      const Feature& city = b.cities[static_cast<size_t>(cid)];
      if (city.complete()) continue;
      const int cri = cache.v3_city_region[static_cast<size_t>(cid)];
      if (cri >= 0 && region_unclosable[static_cast<size_t>(cri)]) {
        farm_dead_open[fi_idx] += 1;
      } else {
        farm_live_open[fi_idx] += 1;
        const unsigned who = leaders(city.meeples, me);
        if (who & 1u) farm_open_lead[fi_idx][0] += 1;
        if (who & 2u) farm_open_lead[fi_idx][1] += 1;
      }
    }
  }

  int n_meeple_slots = 0;
  if (meeple_stage) {
    if (last_cell < 0) {
      throw std::runtime_error("CarcassonneTokenEncoder: meeple stage without a placed tile");
    }
    const int ltile = s.board_tile[static_cast<size_t>(last_cell)];
    const RotTile& lrt = rot_at(s, last_cell);
    n_meeple_slots = lrt.city_groups + lrt.road_groups + lrt.farm_groups + (ft.tile_chapel[ltile] ? 1 : 0);
  }

  const std::size_t total_tokens = 2 + static_cast<std::size_t>(n_meeple_slots) + b.cells.size() +
                                   cache.frontiers.size() + n_regions;
  const std::size_t first = out->size();
  const auto dim = static_cast<std::size_t>(kV3TokenDim);
  out->resize(first + total_tokens * dim, 0.0f);
  auto tok = [&](std::size_t idx) { return out->data() + first + idx * dim; };

  constexpr int rel_col = kVarHeader + kV3TokenFeatures;
  auto id_of_v3 = [](int region) -> float {
    return (region >= 0 && region < kV3RelationMaxId) ? static_cast<float>(region + 1) : 0.0f;
  };
  auto write_links_v3 = [&](float* v, const int* linked, int count) {
    int m = 0;
    for (int idx = 0; idx < count && m < kV3RelationLinks; ++idx) {
      const int ri = linked[idx];
      if (ri >= 0 && ri < kV3RelationMaxId) v[rel_col + 1 + m++] = id_of_v3(ri);
    }
  };
  auto collect_cell_regions = [&](int cell, int* out_ids, int max_ids) -> int {
    const RotTile& rt = rot_at(s, cell);
    int cnt = 0;
    auto push = [&](int ri) {
      if (ri < 0 || cnt >= max_ids) return;
      for (int k = 0; k < cnt; ++k) {
        if (out_ids[k] == ri) return;
      }
      out_ids[cnt++] = ri;
    };
    for (int g = 0; g < rt.city_groups; ++g) {
      const int cid = b.city[static_cast<size_t>(cell * 4 + g)];
      if (cid >= 0) push(cache.v3_city_region[static_cast<size_t>(cid)]);
    }
    for (int g = 0; g < rt.road_groups; ++g) {
      const int rid = b.road[static_cast<size_t>(cell * 4 + g)];
      if (rid >= 0) push(cache.v3_road_region[static_cast<size_t>(rid)]);
    }
    for (int g = 0; g < rt.farm_groups; ++g) {
      const int fid = b.farm[static_cast<size_t>(cell * 4 + g)];
      if (fid >= 0) push(cache.v3_farm_region[static_cast<size_t>(fid)]);
    }
    push(cache.v3_cloister_region[static_cast<size_t>(cell)]);
    return cnt;
  };

  // --- Token 0: Global ---
  {
    float* v = tok(0);
    v[0] = 1.0f;
    v[3] = static_cast<float>(kGlobalToken);
    float* f = v + kVarHeader;
    f[0] = static_cast<float>(s.scores[static_cast<size_t>(me)]) / 100.0f;
    f[1] = static_cast<float>(s.scores[static_cast<size_t>(opp)]) / 100.0f;
    f[2] = static_cast<float>(s.scores[static_cast<size_t>(me)] - s.scores[static_cast<size_t>(opp)]) / 50.0f;
    f[3] = static_cast<float>(b.projected[static_cast<size_t>(me)]) / 100.0f;
    f[4] = static_cast<float>(b.projected[static_cast<size_t>(opp)]) / 100.0f;
    f[5] = static_cast<float>(b.projected[static_cast<size_t>(me)] - b.projected[static_cast<size_t>(opp)]) / 50.0f;
    f[6] = static_cast<float>(s.meeples_remaining[static_cast<size_t>(me)]) / static_cast<float>(kMeeplesPerPlayer);
    f[7] = static_cast<float>(s.meeples_remaining[static_cast<size_t>(opp)]) / static_cast<float>(kMeeplesPerPlayer);
    f[8] = static_cast<float>(bag_total) / static_cast<float>(kDeckSlots);
    f[9] = meeple_stage ? 0.0f : 1.0f;
    f[10] = meeple_stage ? 1.0f : 0.0f;
    f[11] = s.current_player_ == me ? 1.0f : 0.0f;
    for (int t2 = 0; t2 < kTileTypes; ++t2) {
      f[12 + t2] = static_cast<float>(s.bag_counts[static_cast<size_t>(t2)]) / 9.0f;
    }
    f[36] = static_cast<float>(discarded) / 5.0f;
    for (int kind = 0; kind < 4; ++kind) {
      f[kV3GbMeepleKinds + kind] =
          static_cast<float>(cache.meeple_kind_counts[static_cast<size_t>(me)][static_cast<size_t>(kind)]) * 0.25f;
      f[kV3GbMeepleKinds + 4 + kind] =
          static_cast<float>(cache.meeple_kind_counts[static_cast<size_t>(opp)][static_cast<size_t>(kind)]) * 0.25f;
    }
    f[kV3GbFrontier] = static_cast<float>(cache.frontiers.size()) / 40.0f;
    f[kV3GbDead] = static_cast<float>(n_dead) / 30.0f;
    f[kV3GbScarce] = static_cast<float>(n_scarce) / 30.0f;
    f[kV3GbPlaced] = static_cast<float>(b.cells.size()) / 72.0f;
    f[kV3GbMeWinsTies] = (me == 1) ? 1.0f : 0.0f;

    std::array<int, 2> trapped{};
    for (std::size_t ri = 0; ri < n_regions; ++ri) {
      const auto& r = cache.regions_v3[ri];
      if (r.kind != 2 && !r.is_complete && region_unclosable[ri]) {
        trapped[0] += r.meeples[static_cast<size_t>(me)];
        trapped[1] += r.meeples[static_cast<size_t>(opp)];
      }
    }
    f[kV3GbTrapped] = static_cast<float>(trapped[0]) / 7.0f;
    f[kV3GbTrapped + 1] = static_cast<float>(trapped[1]) / 7.0f;

    int comp_c[2]{}, comp_r[2]{}, comp_cl[2]{}, farm_pts[2]{};
    for (const Feature& city : b.cities) {
      if (!city.complete()) continue;
      const unsigned who = leaders(city.meeples, me);
      if (who & 1u) ++comp_c[0];
      if (who & 2u) ++comp_c[1];
    }
    for (const Feature& road : b.roads) {
      if (!road.complete()) continue;
      const unsigned who = leaders(road.meeples, me);
      if (who & 1u) ++comp_r[0];
      if (who & 2u) ++comp_r[1];
    }
    for (int cell : b.cells) {
      if (!ft.tile_chapel[s.board_tile[static_cast<size_t>(cell)]]) continue;
      if (cache.filled[static_cast<size_t>(cell)] != 8) continue;
      const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
      if (owner >= 0 && s.board_meeple_pos[static_cast<size_t>(cell)] == kMeepleCenterPos) {
        comp_cl[owner == me ? 0 : 1] += 1;
      }
    }
    for (const Farm& fm : b.farms) {
      const unsigned who = leaders(fm.meeples, me);
      if (who & 1u) farm_pts[0] += fm.complete_cities;
      if (who & 2u) farm_pts[1] += fm.complete_cities;
    }
    f[kV3GbCompCities] = static_cast<float>(comp_c[0]) / 10.0f;
    f[kV3GbCompCities + 1] = static_cast<float>(comp_c[1]) / 10.0f;
    f[kV3GbCompRoads] = static_cast<float>(comp_r[0]) / 10.0f;
    f[kV3GbCompRoads + 1] = static_cast<float>(comp_r[1]) / 10.0f;
    f[kV3GbCompCloisters] = static_cast<float>(comp_cl[0]) / 4.0f;
    f[kV3GbCompCloisters + 1] = static_cast<float>(comp_cl[1]) / 4.0f;
    f[kV3GbFarmLeadPts] = static_cast<float>(farm_pts[0]) / 10.0f;
    f[kV3GbFarmLeadPts + 1] = static_cast<float>(farm_pts[1]) / 10.0f;
  }

  std::size_t cursor = 2;

  // --- MeepleSlot tokens (meeple_stage only) ---
  if (meeple_stage) {
    const int ltile = s.board_tile[static_cast<size_t>(last_cell)];
    const RotTile& lrt = rot_at(s, last_cell);
    const int lcol = last_cell % kBoardCols;
    const int lrow = last_cell / kBoardCols;
    const bool can_place = s.meeples_remaining[static_cast<size_t>(s.current_player_)] > 0 &&
                           s.board_meeple_owner[static_cast<size_t>(last_cell)] == kNoOwner;

    auto init_ms = [&](int cpos, int kind, int ri) -> float* {
      float* v = tok(cursor++);
      v[0] = 1.0f;
      v[1] = static_cast<float>(1 + ltile);
      v[2] = static_cast<float>(kBoardCells + 1 + cpos);
      v[3] = static_cast<float>(kV3MeepleSlotToken);
      v[4] = 1.0f;
      v[5] = static_cast<float>(lcol);
      v[6] = static_cast<float>(lrow);
      float* f = v + kVarHeader;
      f[kV3MsKind + kind] = 1.0f;
      if (ri >= 0 && ri < kV3RelationMaxId) v[rel_col + 1] = id_of_v3(ri);
      return v;
    };

    for (int g = 0; g < lrt.city_groups; ++g) {
      const unsigned mask = lrt.city_sides[static_cast<size_t>(g)];
      const int cpos = lowest_bit(mask);
      const int cid = b.city[static_cast<size_t>(last_cell * 4 + g)];
      const Feature& feat = b.cities[static_cast<size_t>(cid)];
      const int ri = cache.v3_city_region[static_cast<size_t>(cid)];
      float* v = init_ms(cpos, 0, ri);
      float* f = v + kVarHeader;
      f[kV3MsLegal] = (can_place && feat.meeples[0] == 0 && feat.meeples[1] == 0) ? 1.0f : 0.0f;
      for (int side = 0; side < kSides; ++side) {
        if (mask & (1u << side)) f[kV3MsSideMask + side] = 1.0f;
      }
      const bool comp = feat.complete();
      const int pts = (comp ? 2 : 1) * (feat.tiles + feat.shields);
      f[kV3MsComplete] = comp ? 1.0f : 0.0f;
      f[kV3MsInstantPts] = comp ? static_cast<float>(pts) / 20.0f : 0.0f;
      f[kV3MsCurrentPts] = static_cast<float>(pts) / 20.0f;
      f[kV3MsTiles] = static_cast<float>(feat.tiles) / 10.0f;
      f[kV3MsOpen] = static_cast<float>(feat.open) / 10.0f;
      f[kV3MsShields] = static_cast<float>(feat.shields) / 5.0f;
      f[kV3MsUnclosable] = (ri >= 0 && region_unclosable[static_cast<size_t>(ri)]) ? 1.0f : 0.0f;
      f[kV3MsTargetMeeples] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
      f[kV3MsTargetMeeples + 1] = static_cast<float>(feat.meeples[static_cast<size_t>(opp)]) / 3.0f;
    }

    for (int g = 0; g < lrt.road_groups; ++g) {
      const unsigned mask = lrt.road_sides[static_cast<size_t>(g)];
      const int cpos = lowest_bit(mask);
      const int rid = b.road[static_cast<size_t>(last_cell * 4 + g)];
      const Feature& feat = b.roads[static_cast<size_t>(rid)];
      const int ri = cache.v3_road_region[static_cast<size_t>(rid)];
      float* v = init_ms(cpos, 1, ri);
      float* f = v + kVarHeader;
      f[kV3MsLegal] = (can_place && feat.meeples[0] == 0 && feat.meeples[1] == 0) ? 1.0f : 0.0f;
      for (int side = 0; side < kSides; ++side) {
        if (mask & (1u << side)) f[kV3MsSideMask + side] = 1.0f;
      }
      const bool comp = feat.complete();
      f[kV3MsComplete] = comp ? 1.0f : 0.0f;
      f[kV3MsInstantPts] = comp ? static_cast<float>(feat.tiles) / 20.0f : 0.0f;
      f[kV3MsCurrentPts] = static_cast<float>(feat.tiles) / 20.0f;
      f[kV3MsTiles] = static_cast<float>(feat.tiles) / 10.0f;
      f[kV3MsOpen] = static_cast<float>(feat.open) / 10.0f;
      f[kV3MsUnclosable] = (ri >= 0 && region_unclosable[static_cast<size_t>(ri)]) ? 1.0f : 0.0f;
      f[kV3MsTargetMeeples] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
      f[kV3MsTargetMeeples + 1] = static_cast<float>(feat.meeples[static_cast<size_t>(opp)]) / 3.0f;
    }

    for (int g = 0; g < lrt.farm_groups; ++g) {
      const unsigned mask = lrt.farm_halves[static_cast<size_t>(g)];
      const int cpos = kSides + lowest_bit(mask);
      const int fid = b.farm[static_cast<size_t>(last_cell * 4 + g)];
      const Farm& fm = b.farms[static_cast<size_t>(fid)];
      const int ri = cache.v3_farm_region[static_cast<size_t>(fid)];
      float* v = init_ms(cpos, 2, ri);
      float* f = v + kVarHeader;
      f[kV3MsLegal] = (can_place && fm.meeples[0] == 0 && fm.meeples[1] == 0) ? 1.0f : 0.0f;
      for (int h = 0; h < kFarmSides; ++h) {
        if (mask & (1u << h)) f[kV3MsHalfMask + h] = 1.0f;
      }
      f[kV3MsCurrentPts] = static_cast<float>(3 * fm.complete_cities) / 20.0f;
      f[kV3MsFarmComp] = static_cast<float>(fm.complete_cities) / 8.0f;
      f[kV3MsFarmLive] = static_cast<float>(farm_live_open[static_cast<size_t>(fid)]) / 8.0f;
      f[kV3MsFarmDead] = static_cast<float>(farm_dead_open[static_cast<size_t>(fid)]) / 5.0f;
      f[kV3MsTargetMeeples] = static_cast<float>(fm.meeples[static_cast<size_t>(me)]) / 3.0f;
      f[kV3MsTargetMeeples + 1] = static_cast<float>(fm.meeples[static_cast<size_t>(opp)]) / 3.0f;
      int m = (ri >= 0 && ri < kV3RelationMaxId) ? 1 : 0;
      for (int cid : fm.cities) {
        if (m >= kV3RelationLinks) break;
        const int cri = cache.v3_city_region[static_cast<size_t>(cid)];
        if (cri >= 0 && cri < kV3RelationMaxId) v[rel_col + 1 + m++] = id_of_v3(cri);
      }
    }

    if (ft.tile_chapel[ltile]) {
      const int ri = cache.v3_cloister_region[static_cast<size_t>(last_cell)];
      const int occ = cache.filled[static_cast<size_t>(last_cell)];
      const bool comp = (occ == 8);
      float* v = init_ms(kMeepleCenterPos, 3, ri);
      float* f = v + kVarHeader;
      f[kV3MsLegal] = can_place ? 1.0f : 0.0f;
      f[kV3MsComplete] = comp ? 1.0f : 0.0f;
      f[kV3MsInstantPts] = comp ? 9.0f / 20.0f : 0.0f;
      f[kV3MsCurrentPts] = static_cast<float>(1 + occ) / 20.0f;
      f[kV3MsTiles] = 0.1f;
      f[kV3MsUnclosable] = (ri >= 0 && region_unclosable[static_cast<size_t>(ri)]) ? 1.0f : 0.0f;
      f[kV3MsCloisterOcc] = static_cast<float>(1 + occ) / 9.0f;
    }
  }

  // --- Tile tokens (placed tiles, no anchor) ---
  for (int cell : b.cells) {
    const int tile = s.board_tile[static_cast<size_t>(cell)];
    const int rot = s.board_rotation[static_cast<size_t>(cell)];
    const RotTile& rt = rot_tile(tile, rot);
    float* v = tok(cursor++);
    v[0] = 1.0f;
    v[1] = static_cast<float>(1 + tile);
    v[2] = 0.0f;
    v[3] = static_cast<float>(kV3TileToken);
    v[4] = 1.0f;
    v[5] = static_cast<float>(cell % kBoardCols);
    v[6] = static_cast<float>(cell / kBoardCols);
    float* f = v + kVarHeader;
    f[kV3TileRot + rot] = 1.0f;
    f[kV3TileIsLast] = (cell == last_cell) ? 1.0f : 0.0f;
    const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
    if (owner >= 0) {
      f[kV3TileOwner + (owner == me ? 0 : 1)] = 1.0f;
      const int pos = s.board_meeple_pos[static_cast<size_t>(cell)];
      if (pos == kMeepleCenterPos) {
        f[kV3TileMeepleKind + 3] = 1.0f;
      } else if (pos >= kSides) {
        f[kV3TileMeepleKind + 2] = 1.0f;
      } else {
        f[kV3TileMeepleKind + (rt.edge[static_cast<size_t>(pos)] == kCity ? 0 : 1)] = 1.0f;
      }
    }
    for (int side = 0; side < kSides; ++side) {
      const int terrain = rt.edge[static_cast<size_t>(side)];
      float* fs = f + kV3TileSide + side * kV3TileSideDim;
      if (terrain == kCity || terrain == kRoad) {
        const bool is_city = (terrain == kCity);
        const int fid_s = is_city ? b.city[static_cast<size_t>(cell * 4 + rt.city_of_side[static_cast<size_t>(side)])]
                                  : b.road[static_cast<size_t>(cell * 4 + rt.road_of_side[static_cast<size_t>(side)])];
        const Feature& feat = is_city ? b.cities[static_cast<size_t>(fid_s)] : b.roads[static_cast<size_t>(fid_s)];
        const int ri = is_city ? cache.v3_city_region[static_cast<size_t>(fid_s)]
                               : cache.v3_road_region[static_cast<size_t>(fid_s)];
        fs[is_city ? 0 : 1] = 1.0f;
        fs[2] = static_cast<float>(feat.tiles) / 10.0f;
        fs[3] = static_cast<float>(feat.open) / 10.0f;
        fs[4] = feat.complete() ? 1.0f : 0.0f;
        fs[5] = (ri >= 0 && region_unclosable[static_cast<size_t>(ri)]) ? 1.0f : 0.0f;
        fs[6] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
        fs[7] = static_cast<float>(feat.meeples[static_cast<size_t>(opp)]) / 3.0f;
        fs[8] = static_cast<float>(feat.shields) / 5.0f;
      }
    }
    for (int h = 0; h < kFarmSides; ++h) {
      const int g = rt.farm_of_half[static_cast<size_t>(h)];
      if (g < 0) continue;
      const int fid = b.farm[static_cast<size_t>(cell * 4 + g)];
      const Farm& farm = b.farms[static_cast<size_t>(fid)];
      float* fh = f + kV3TileFarm + h * kV3TileFarmDim;
      fh[0] = static_cast<float>(farm.meeples[static_cast<size_t>(me)]) / 3.0f;
      fh[1] = static_cast<float>(farm.meeples[static_cast<size_t>(opp)]) / 3.0f;
      fh[2] = static_cast<float>(farm.complete_cities) / 8.0f;
      fh[3] = static_cast<float>(farm_live_open[static_cast<size_t>(fid)]) / 8.0f;
    }
    if (ft.tile_chapel[tile]) {
      f[kV3TileCloisterOcc] = static_cast<float>(1 + cache.filled[static_cast<size_t>(cell)]) / 9.0f;
    }
    int neighbours = 0;
    const int cr = cell / kBoardCols;
    const int cc = cell % kBoardCols;
    if (cr > 0 && s.board_tile[static_cast<size_t>(cell - kBoardCols)] != kNoTile) ++neighbours;
    if (cc + 1 < kBoardCols && s.board_tile[static_cast<size_t>(cell + 1)] != kNoTile) ++neighbours;
    if (cr + 1 < kBoardRows && s.board_tile[static_cast<size_t>(cell + kBoardCols)] != kNoTile) ++neighbours;
    if (cc > 0 && s.board_tile[static_cast<size_t>(cell - 1)] != kNoTile) ++neighbours;
    f[kV3TileNeighbours] = static_cast<float>(neighbours) / 4.0f;
    int pair = 0;
    for (int a = 0; a < kSides; ++a) {
      for (int c = a + 1; c < kSides; ++c, ++pair) {
        const int terrain = rt.edge[static_cast<size_t>(a)];
        if (terrain == kField || terrain != rt.edge[static_cast<size_t>(c)]) continue;
        const auto& label = terrain == kCity ? b.city : b.road;
        const auto& group = terrain == kCity ? rt.city_of_side : rt.road_of_side;
        if (label[static_cast<size_t>(cell * 4 + group[static_cast<size_t>(a)])] ==
            label[static_cast<size_t>(cell * 4 + group[static_cast<size_t>(c)])]) {
          f[kV3TileSameFeature + pair] = 1.0f;
        }
      }
    }
    int cell_rids[16];
    const int n_rids = collect_cell_regions(cell, cell_rids, 16);
    write_links_v3(v, cell_rids, n_rids);
  }

  // --- Frontier tokens ---
  int legal_placements = 0;
  for (const FrontierInfo& fi : cache.frontiers) {
    const int cell = fi.cell;
    float* v = tok(cursor++);
    v[0] = 1.0f;
    v[2] = static_cast<float>(1 + cell);
    v[3] = static_cast<float>(kV3FrontierToken);
    v[4] = 1.0f;
    v[5] = static_cast<float>(cell % kBoardCols);
    v[6] = static_cast<float>(cell / kBoardCols);
    float* f = v + kVarHeader;

    for (int side = 0; side < kSides; ++side) {
      const int n = fi.need[static_cast<size_t>(side)];
      if (n < 0) continue;
      float* fs = f + kV3FrSide + side * kV3FrSideDim;
      fs[n] = 1.0f;
      if (n != kCity && n != kRoad) continue;
      const Feature& feat = n == kCity ? b.cities[static_cast<size_t>(fi.side_feat_id[static_cast<size_t>(side)])]
                                       : b.roads[static_cast<size_t>(fi.side_feat_id[static_cast<size_t>(side)])];
      fs[3] = static_cast<float>(feat.tiles) / 10.0f;
      fs[4] = static_cast<float>(feat.open) / 10.0f;
      fs[5] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
      fs[6] = static_cast<float>(feat.meeples[static_cast<size_t>(opp)]) / 3.0f;
      fs[7] = static_cast<float>(feat.shields) / 5.0f;
    }
    for (int h = 0; h < kFarmSides; ++h) {
      const int fid = fi.half_farm_id[static_cast<size_t>(h)];
      if (fid < 0) continue;
      const Farm& fm = b.farms[static_cast<size_t>(fid)];
      float* fh = f + kV3FrFarm + h * kV3FrFarmDim;
      fh[0] = static_cast<float>(fm.meeples[static_cast<size_t>(me)]) / 3.0f;
      fh[1] = static_cast<float>(fm.meeples[static_cast<size_t>(opp)]) / 3.0f;
      fh[2] = static_cast<float>(fm.complete_cities) / 8.0f;
    }
    f[kV3FrOccupied] = static_cast<float>(fi.occupied_3x3) / 8.0f;

    if (place_stage) {
      unsigned rmask = ft.fit_rot_mask[fi.need_code][s.current_tile];
      while (rmask != 0) {
        const int rot = __builtin_ctz(rmask);
        rmask &= rmask - 1;
        f[kV3FrFits + rot] = 1.0f;
        ++legal_placements;
        const PlacementPreviewV3 pv = preview_placement_fast_v3(s, cache, fi, s.current_tile, rot, me);
        float* fo = f + kV3FrOutcome + rot * kV3FrOutcomeDim;
        fo[0] = static_cast<float>(pv.completed) / 4.0f;
        fo[1] = static_cast<float>(pv.score_delta[static_cast<size_t>(me)]) / 20.0f;
        fo[2] = static_cast<float>(pv.score_delta[static_cast<size_t>(opp)]) / 20.0f;
        fo[3] = static_cast<float>(pv.meeples_returned[static_cast<size_t>(me)]) / 3.0f;
        fo[4] = static_cast<float>(pv.meeples_returned[static_cast<size_t>(opp)]) / 3.0f;
        fo[5] = static_cast<float>(pv.best_claim_pts) / 20.0f;
        fo[6] = static_cast<float>(pv.city_road_merge_delta) / 20.0f;
        fo[7] = static_cast<float>(pv.farm_claim_pts) / 20.0f;
        fo[8] = static_cast<float>(pv.farm_merge_delta) / 20.0f;
      }
    }

    const int fitting = fit_count[static_cast<size_t>(cell)];
    const int ftypes = fit_types[static_cast<size_t>(cell)];
    if (bag_total > 0) {
      f[kV3FrBagShare] = static_cast<float>(fitting) / static_cast<float>(bag_total);
      f[kV3FrDead] = (fitting == 0) ? 1.0f : 0.0f;
    }
    f[kV3FrLogFit] = std::log1p(static_cast<float>(fitting)) * kInvLog73;
    f[kV3FrScarce] = (bag_total > 0 && fitting > 0 && fitting <= 2) ? 1.0f : 0.0f;
    f[kV3FrFitTypes] = static_cast<float>(ftypes) / 24.0f;

    const auto& linked = cache.v3_at_frontier[static_cast<size_t>(cell)];
    int closes_cnt[2]{};
    for (int ri : linked) {
      const auto& r = cache.regions_v3[static_cast<size_t>(ri)];
      if (r.is_complete) continue;
      const unsigned who = leaders(r.meeples, me);
      bool is_last = false;
      if (r.kind <= 1) {
        const Feature& feat =
            r.kind == 0 ? b.cities[static_cast<size_t>(r.id)] : b.roads[static_cast<size_t>(r.id)];
        is_last = (!feat.off_board && r.open_frontier_cells.size() == 1);
      } else if (r.kind == 3) {
        is_last = (!r.cloister_has_oob && r.cloister_empty_cells.size() == 1);
      }
      if (is_last) {
        if (who & 1u) closes_cnt[0] += 1;
        if (who & 2u) closes_cnt[1] += 1;
      }
    }
    f[kV3FrCloses] = static_cast<float>(closes_cnt[0]) * 0.5f;
    f[kV3FrCloses + 1] = static_cast<float>(closes_cnt[1]) * 0.5f;
    write_links_v3(v, linked.data(), static_cast<int>(linked.size()));
  }

  // --- Token 1: CurrentTile (no anchor) ---
  {
    float* v = tok(1);
    v[0] = 1.0f;
    v[2] = 0.0f;
    v[3] = static_cast<float>(kCurrentToken);
    float* f = v + kVarHeader;
    f[0] = place_stage ? 1.0f : 0.0f;
    f[1] = meeple_stage ? 1.0f : 0.0f;
    int tile = kNoTile;
    int rot = 0;
    if (place_stage) {
      tile = s.current_tile;
      f[kV3CurLegalPlace] = static_cast<float>(legal_placements) / 40.0f;
    } else if (meeple_stage) {
      tile = s.board_tile[static_cast<size_t>(last_cell)];
      rot = s.board_rotation[static_cast<size_t>(last_cell)];
      v[4] = 1.0f;
      v[5] = static_cast<float>(last_cell % kBoardCols);
      v[6] = static_cast<float>(last_cell / kBoardCols);
      f[kV3CurRot + rot] = 1.0f;
      const bool can_place = s.meeples_remaining[static_cast<size_t>(s.current_player_)] > 0 &&
                             s.board_meeple_owner[static_cast<size_t>(last_cell)] == kNoOwner;
      f[kV3CurCanMeeple] = can_place ? 1.0f : 0.0f;
      int cell_rids[16];
      const int n_rids = collect_cell_regions(last_cell, cell_rids, 16);
      write_links_v3(v, cell_rids, n_rids);
    }
    if (tile >= 0 && tile < kTileTypes) {
      v[1] = static_cast<float>(1 + tile);
      write_v3_current_tile_geom(f, tile, rot);
    }
  }

  // --- Region tokens (5..8) ---
  std::vector<std::uint8_t> on_last_tile(n_regions, 0);
  if (meeple_stage && last_cell >= 0) {
    int cell_rids[16];
    const int n_rids = collect_cell_regions(last_cell, cell_rids, 16);
    for (int k = 0; k < n_rids; ++k) {
      on_last_tile[static_cast<size_t>(cell_rids[k])] = 1;
    }
  }

  for (std::size_t i = 0; i < n_regions; ++i) {
    const auto& r = cache.regions_v3[i];
    float* v = tok(cursor++);
    float* f = v + kVarHeader;
    v[0] = 1.0f;
    v[3] = static_cast<float>(kV3RegionToken + r.kind);
    v[rel_col] = id_of_v3(static_cast<int>(i));
    if (r.kind == 3) {
      v[4] = 1.0f;
      v[5] = static_cast<float>(r.id % kBoardCols);
      v[6] = static_cast<float>(r.id / kBoardCols);
    }

    const bool unclosable = region_unclosable[i] != 0;
    f[kV3RgKind + r.kind] = 1.0f;
    f[kV3RgComplete] = r.is_complete ? 1.0f : 0.0f;
    f[kV3RgUnclosable] = unclosable ? 1.0f : 0.0f;

    const int mine = r.meeples[static_cast<size_t>(me)];
    const int theirs = r.meeples[static_cast<size_t>(opp)];
    f[kV3RgMeeples] = static_cast<float>(mine) / 3.0f;
    f[kV3RgMeeples + 1] = static_cast<float>(theirs) / 3.0f;
    f[kV3RgLead] = mine > theirs ? 1.0f : 0.0f;
    f[kV3RgLead + 1] = theirs > mine ? 1.0f : 0.0f;
    f[kV3RgLead + 2] = (mine == theirs && mine > 0) ? 1.0f : 0.0f;

    int now = 0, done = 0;
    if (r.kind <= 1) {
      const Feature& feat =
          r.kind == 0 ? b.cities[static_cast<size_t>(r.id)] : b.roads[static_cast<size_t>(r.id)];
      f[kV3RgTiles] = static_cast<float>(feat.tiles) / 10.0f;
      f[kV3RgOpen] = static_cast<float>(feat.open) / 10.0f;
      f[kV3RgShields] = static_cast<float>(feat.shields) / 5.0f;
      now = (r.kind == 0 && r.is_complete) ? 2 * (feat.tiles + feat.shields) : (feat.tiles + feat.shields);
      if (r.kind == 0) {
        done = (r.is_complete || !unclosable) ? 2 * (feat.tiles + feat.shields) : now;
      } else {
        done = feat.tiles;
      }
      f[kV3RgLastCell] = (!r.is_complete && !feat.off_board && r.open_frontier_cells.size() == 1) ? 1.0f : 0.0f;
      if (r.kind == 0) {
        for (int fi_idx : cache.v3_city_adj_farms[static_cast<size_t>(r.id)]) {
          const unsigned who = leaders(b.farms[static_cast<size_t>(fi_idx)].meeples, me);
          for (int k = 0; k < 3; ++k) {
            if ((who >> k) & 1u) f[kV3RgCityFarms + k] += 0.25f;
          }
        }
      }
    } else if (r.kind == 2) {
      const Farm& fm = b.farms[static_cast<size_t>(r.id)];
      now = 3 * fm.complete_cities;
      done = 3 * (fm.complete_cities + farm_live_open[static_cast<size_t>(r.id)]);
      f[kV3RgFarmComp] = static_cast<float>(fm.complete_cities) / 8.0f;
      f[kV3RgFarmLive] = static_cast<float>(farm_live_open[static_cast<size_t>(r.id)]) / 8.0f;
      f[kV3RgFarmDead] = static_cast<float>(farm_dead_open[static_cast<size_t>(r.id)]) / 5.0f;
      f[kV3RgFarmOpenLead] = static_cast<float>(farm_open_lead[static_cast<size_t>(r.id)][0]) / 4.0f;
      f[kV3RgFarmOpenLead + 1] = static_cast<float>(farm_open_lead[static_cast<size_t>(r.id)][1]) / 4.0f;
    } else {
      const int occ = cache.filled[static_cast<size_t>(r.id)];
      f[kV3RgTiles] = 0.1f;
      f[kV3RgFilled] = static_cast<float>(occ) / 8.0f;
      now = 1 + occ;
      done = (r.is_complete || !unclosable) ? 9 : now;
      f[kV3RgLastCell] = (!r.is_complete && !r.cloister_has_oob && r.cloister_empty_cells.size() == 1) ? 1.0f : 0.0f;
    }
    f[kV3RgNow] = static_cast<float>(now) / 20.0f;
    f[kV3RgDone] = static_cast<float>(done) / 20.0f;
    f[kV3RgOnLastTile] = on_last_tile[i] ? 1.0f : 0.0f;

    const auto& empty_cells = (r.kind == 3) ? r.cloister_empty_cells : r.open_frontier_cells;
    f[kV3RgCells] = static_cast<float>(empty_cells.size()) / 8.0f;
    if (!empty_cells.empty()) {
      float lo = 1.0f;
      double sum = 0.0;
      int lo_cnt = 72;
      double sum_cnt = 0.0;
      int dead = 0;
      for (int c : empty_cells) {
        const bool is_fr = cache.is_frontier[static_cast<size_t>(c)] != 0;
        const int fc = is_fr ? fit_count[static_cast<size_t>(c)] : bag_total;
        const float sh = bag_total > 0 ? static_cast<float>(fc) / static_cast<float>(bag_total) : 0.0f;
        lo = std::min(lo, sh);
        sum += sh;
        lo_cnt = std::min(lo_cnt, fc);
        sum_cnt += static_cast<double>(fc);
        if (cell_is_dead(c, is_fr, frontier_need_code[static_cast<size_t>(c)])) ++dead;
      }
      f[kV3RgDead] = static_cast<float>(dead) / 4.0f;
      f[kV3RgFitMin] = lo;
      f[kV3RgFitMean] = static_cast<float>(sum / static_cast<double>(empty_cells.size()));
      f[kV3RgLogFitMin] = std::log1p(static_cast<float>(lo_cnt)) * kInvLog73;
      f[kV3RgLogFitMean] = std::log1p(static_cast<float>(sum_cnt / static_cast<double>(empty_cells.size()))) * kInvLog73;
    }

    if (r.kind < 3) {
      for (int oi : cache.v3_region_contacts[i]) {
        const unsigned who = leaders(cache.regions_v3[static_cast<size_t>(oi)].meeples, me);
        for (int k = 0; k < 3; ++k) {
          if ((who >> k) & 1u) f[kV3RgContacts + k] += 0.25f;
        }
      }
    }
    const auto& rlinks = cache.v3_region_links[i];
    write_links_v3(v, rlinks.data(), static_cast<int>(rlinks.size()));
  }
}

void CarcassonneTokenEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                              const IBeliefTracker* /*tracker*/,
                                              std::vector<float>* out) const {
  if (perspective_player < 0 || perspective_player >= kPlayers) {
    throw std::invalid_argument("CarcassonneTokenEncoder: perspective out of range");
  }
  if (out == nullptr) throw std::invalid_argument("CarcassonneTokenEncoder: output is null");
  if (dense_v3_) {
    encode_features_v3(masked_state, perspective_player, out);
    return;
  }

  const auto& s = checked_cast<CarcassonneState>(masked_state);
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto& ft = adapter_fit_table();
  const BoardEncodeCache& cache = get_board_cache(s, regions_);
  const BoardAnalysis& b = cache.b;
  if (static_cast<int>(b.cells.size()) > kMaxPlacedTiles) {
    throw std::runtime_error("CarcassonneTokenEncoder: more placed tiles than token slots");
  }
  if (static_cast<int>(cache.frontiers.size()) > kMaxFrontierCells) {
    throw std::runtime_error("CarcassonneTokenEncoder: more frontier cells than token slots");
  }

  const bool meeple_stage = s.stage == kStageMeeple;
  const bool place_stage = !meeple_stage && s.current_tile != kNoTile;
  const int last_cell = s.last_row >= 0 && s.last_col >= 0 ? s.index(s.last_row, s.last_col) : -1;

  int bag_total = 0;
  std::uint32_t bag_present_mask = 0;
  int discarded = 0;
  for (int t2 = 0; t2 < kTileTypes; ++t2) {
    const int c = s.bag_counts[static_cast<size_t>(t2)];
    bag_total += c;
    if (c > 0) bag_present_mask |= (1u << static_cast<unsigned>(t2));
    discarded += s.discarded_tile_counts[static_cast<size_t>(t2)];
  }

  // Pre-allocate exact token buffer in one resize (zeroes everything once).
  const std::size_t n_tile_tokens = sparse_v2_ ? 0 : b.cells.size();
  const std::size_t n_frontier_tokens = cache.frontiers.size();
  const std::size_t n_region_tokens = regions_ ? cache.regions.size() : 0;
  const std::size_t total_tokens = 2 + n_tile_tokens + n_frontier_tokens + n_region_tokens;
  const std::size_t first = out->size();
  const auto dim = static_cast<std::size_t>(var_dim_);
  out->resize(first + total_tokens * dim, 0.0f);

  auto tok = [&](std::size_t idx) { return out->data() + first + idx * dim; };

  const int rel = kVarHeader + (sparse_v2_ ? kRegionTokenFeaturesV2 : kRegionTokenFeatures);
  auto id_of = [](int region) { return region < kRelationMaxId ? static_cast<float>(region + 1) : 0.0f; };
  auto write_links = [&](float* v, const std::vector<int>& linked) {
    int m = 0;
    for (int ri : linked) {
      if (m == kRelationLinks) break;
      if (ri < kRelationMaxId) v[rel + 1 + m++] = id_of(ri);
    }
  };

  // --- Token 0: Global ---
  {
    float* v = tok(0);
    v[0] = 1.0f;
    v[3] = static_cast<float>(kGlobalToken);
    float* f = v + kVarHeader;
    f[0] = static_cast<float>(s.scores[static_cast<size_t>(me)]) / 100.0f;
    f[1] = static_cast<float>(s.scores[static_cast<size_t>(opp)]) / 100.0f;
    f[2] = static_cast<float>(s.scores[static_cast<size_t>(me)] - s.scores[static_cast<size_t>(opp)]) / 50.0f;
    f[3] = static_cast<float>(b.projected[static_cast<size_t>(me)]) / 100.0f;
    f[4] = static_cast<float>(b.projected[static_cast<size_t>(opp)]) / 100.0f;
    f[5] = static_cast<float>(b.projected[static_cast<size_t>(me)] - b.projected[static_cast<size_t>(opp)]) / 50.0f;
    f[6] = static_cast<float>(s.meeples_remaining[static_cast<size_t>(me)]) / static_cast<float>(kMeeplesPerPlayer);
    f[7] = static_cast<float>(s.meeples_remaining[static_cast<size_t>(opp)]) / static_cast<float>(kMeeplesPerPlayer);
    f[8] = static_cast<float>(bag_total) / static_cast<float>(kDeckSlots);
    f[9] = meeple_stage ? 0.0f : 1.0f;
    f[10] = meeple_stage ? 1.0f : 0.0f;
    f[11] = s.current_player_ == me ? 1.0f : 0.0f;
    for (int t2 = 0; t2 < kTileTypes; ++t2) {
      f[12 + t2] = static_cast<float>(s.bag_counts[static_cast<size_t>(t2)]) / 9.0f;
    }
    f[36] = static_cast<float>(discarded) / 5.0f;
    if (regions_) {
      float* g = f + kGlobalFeatures;
      for (int kind = 0; kind < 4; ++kind) {
        g[kGxMeeples + kind] = static_cast<float>(cache.meeple_kind_counts[static_cast<size_t>(me)][static_cast<size_t>(kind)]) * 0.25f;
        g[kGxMeeples + 4 + kind] = static_cast<float>(cache.meeple_kind_counts[static_cast<size_t>(opp)][static_cast<size_t>(kind)]) * 0.25f;
      }
      g[kGxFrontier] = static_cast<float>(n_frontier_tokens) / 40.0f;
      g[kGxPlaced] = static_cast<float>(b.cells.size()) / 72.0f;
    }
  }

  // --- Placed Tile tokens (skipped in sparse_v2_) ---
  std::size_t cursor = 2;
  if (!sparse_v2_) {
    for (std::size_t i = 0; i < b.cells.size(); ++i) {
      const int cell = b.cells[i];
      const int tile = s.board_tile[static_cast<size_t>(cell)];
      const int rot = s.board_rotation[static_cast<size_t>(cell)];
      const RotTile& rt = rot_tile(tile, rot);
      float* v = tok(cursor++);
      v[0] = 1.0f;
      v[1] = static_cast<float>(1 + tile);
      v[2] = static_cast<float>(1 + cell);
      v[3] = static_cast<float>(kTileToken);
      v[4] = 1.0f;
      v[5] = static_cast<float>(cell % kBoardCols);
      v[6] = static_cast<float>(cell / kBoardCols);
      float* f = v + kVarHeader;
      f[rot] = 1.0f;
      // f[4], f[5] are zeroed in compact()
      f[6] = cell == last_cell ? 1.0f : 0.0f;
      const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
      if (owner >= 0) {
        f[owner == me ? 7 : 8] = 1.0f;
        const int pos = s.board_meeple_pos[static_cast<size_t>(cell)];
        if (pos == kMeepleCenterPos) {
          f[12] = 1.0f;
        } else if (pos >= kSides) {
          f[11] = 1.0f;
        } else {
          f[rt.edge[static_cast<size_t>(pos)] == kCity ? 9 : 10] = 1.0f;
        }
      }
      for (int side = 0; side < kSides; ++side) {
        const int terrain = rt.edge[static_cast<size_t>(side)];
        float* fs = f + kTileSide + side * kTileSideDim;
        if (terrain == kCity) {
          write_feature(fs, b.cities[static_cast<size_t>(b.city[static_cast<size_t>(cell * 4 + rt.city_of_side[static_cast<size_t>(side)])])], true, me);
        } else if (terrain == kRoad) {
          write_feature(fs, b.roads[static_cast<size_t>(b.road[static_cast<size_t>(cell * 4 + rt.road_of_side[static_cast<size_t>(side)])])], false, me);
        }
      }
      for (int h = 0; h < kFarmSides; ++h) {
        const int g = rt.farm_of_half[static_cast<size_t>(h)];
        if (g < 0) continue;
        const Farm& farm = b.farms[static_cast<size_t>(b.farm[static_cast<size_t>(cell * 4 + g)])];
        float* fh = f + kTileFarm + h * kTileFarmDim;
        fh[0] = static_cast<float>(farm.meeples[static_cast<size_t>(me)]) / 3.0f;
        fh[1] = static_cast<float>(farm.meeples[static_cast<size_t>(opp)]) / 3.0f;
        fh[2] = static_cast<float>(farm.complete_cities) / 5.0f;
      }
      if (ft.tile_chapel[tile]) {
        f[69] = static_cast<float>(1 + cache.filled[static_cast<size_t>(cell)]) / 9.0f;
      }
      int pair = 0;
      for (int a = 0; a < kSides; ++a) {
        for (int c = a + 1; c < kSides; ++c, ++pair) {
          const int terrain = rt.edge[static_cast<size_t>(a)];
          if (terrain == kField || terrain != rt.edge[static_cast<size_t>(c)]) continue;
          const auto& label = terrain == kCity ? b.city : b.road;
          const auto& group = terrain == kCity ? rt.city_of_side : rt.road_of_side;
          if (label[static_cast<size_t>(cell * 4 + group[static_cast<size_t>(a)])] ==
              label[static_cast<size_t>(cell * 4 + group[static_cast<size_t>(c)])]) {
            f[kTileSameFeature + pair] = 1.0f;
          }
        }
      }
      int neighbours = 0;
      const int cr = cell / kBoardCols;
      const int cc = cell % kBoardCols;
      if (cr > 0 && s.board_tile[static_cast<size_t>(cell - kBoardCols)] != kNoTile) ++neighbours;
      if (cc + 1 < kBoardCols && s.board_tile[static_cast<size_t>(cell + 1)] != kNoTile) ++neighbours;
      if (cr + 1 < kBoardRows && s.board_tile[static_cast<size_t>(cell + kBoardCols)] != kNoTile) ++neighbours;
      if (cc > 0 && s.board_tile[static_cast<size_t>(cell - 1)] != kNoTile) ++neighbours;
      f[70] = static_cast<float>(neighbours) / 4.0f;
    }
  }

  // --- Frontier tokens ---
  std::array<int, kBoardCells> fit_count{};
  int legal_placements = 0;
  int n_dead = 0, n_scarce = 0;
  const int f_type = frontier_token_type();
  for (const FrontierInfo& fi : cache.frontiers) {
    const int cell = fi.cell;
    float* v = tok(cursor++);
    v[0] = 1.0f;
    v[2] = static_cast<float>(1 + cell);
    v[3] = static_cast<float>(f_type);
    v[4] = 1.0f;
    v[5] = static_cast<float>(cell % kBoardCols);
    v[6] = static_cast<float>(cell / kBoardCols);
    float* f = v + kVarHeader;
    // f[0], f[1] are zeroed in compact()
    for (int side = 0; side < kSides; ++side) {
      const int n = fi.need[static_cast<size_t>(side)];
      if (n < 0) continue;
      float* fs = f + kFrontierSide + side * kFrontierSideDim;
      fs[n] = 1.0f;
      if (n != kCity && n != kRoad) continue;
      const Feature& feat = n == kCity ? b.cities[static_cast<size_t>(fi.side_feat_id[static_cast<size_t>(side)])]
                                       : b.roads[static_cast<size_t>(fi.side_feat_id[static_cast<size_t>(side)])];
      fs[3] = static_cast<float>(feat.tiles) / 10.0f;
      fs[4] = static_cast<float>(feat.open) / 10.0f;
      fs[5] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
      fs[6] = static_cast<float>(feat.meeples[static_cast<size_t>(opp)]) / 3.0f;
      fs[7] = static_cast<float>(feat.shields) / 5.0f;
    }
    for (int h = 0; h < kFarmSides; ++h) {
      const int fid = fi.half_farm_id[static_cast<size_t>(h)];
      if (fid < 0) continue;
      const Farm& farm = b.farms[static_cast<size_t>(fid)];
      f[kFrontierFarm + h * 2] = static_cast<float>(farm.meeples[static_cast<size_t>(me)]) / 3.0f;
      f[kFrontierFarm + h * 2 + 1] = static_cast<float>(farm.meeples[static_cast<size_t>(opp)]) / 3.0f;
    }
    f[kFrontierOccupied] = static_cast<float>(fi.occupied_3x3) / 8.0f;

    if (place_stage) {
      unsigned rmask = ft.fit_rot_mask[fi.need_code][s.current_tile];
      while (rmask != 0) {
        const int rot = __builtin_ctz(rmask);
        rmask &= rmask - 1;
        f[kFrontierFits + rot] = 1.0f;
        ++legal_placements;
        const PlacementPreview pv = preview_placement_fast(s, cache, fi, s.current_tile, rot);
        float* fo = f + kFrontierOutcome + rot * kFrontierOutcomeDim;
        fo[0] = static_cast<float>(pv.completed) / 4.0f;
        fo[1] = static_cast<float>(pv.score_delta[static_cast<size_t>(me)]) / 20.0f;
        fo[2] = static_cast<float>(pv.score_delta[static_cast<size_t>(opp)]) / 20.0f;
        fo[3] = static_cast<float>(pv.city_claim) / 2.0f;
        fo[4] = static_cast<float>(pv.road_claim) / 2.0f;
        fo[5] = static_cast<float>(pv.meeples[static_cast<size_t>(me)]) / 3.0f;
        fo[6] = static_cast<float>(pv.meeples[static_cast<size_t>(opp)]) / 3.0f;
      }
    }

    int fitting = 0;
    int ftypes = 0;
    std::uint32_t m = fi.fit_mask & bag_present_mask;
    while (m != 0) {
      const int t = __builtin_ctz(m);
      m &= m - 1;
      fitting += s.bag_counts[static_cast<size_t>(t)];
      ++ftypes;
    }
    fit_count[static_cast<size_t>(cell)] = fitting;
    if (bag_total > 0) {
      f[kFrontierBagShare] = static_cast<float>(fitting) / static_cast<float>(bag_total);
      f[kFrontierDead] = fitting == 0 ? 1.0f : 0.0f;
    }
    n_dead += fitting == 0;
    n_scarce += (fitting > 0 && fitting <= 2);

    if (regions_) {
      float* x = f + kFrontierFeatures;
      std::array<unsigned, 3> seen{};
      int big = 0;
      const auto& linked = cache.at_cell[static_cast<size_t>(cell)];
      for (int ri : linked) {
        const Region& r = cache.regions[static_cast<size_t>(ri)];
        const unsigned who = leaders(r.meeples, me);
        if (r.kind < 3) {
          for (int k = 0; k < 3; ++k) {
            if (who >> k & 1u) x[kFxRegions + 3 * r.kind + k] += 0.25f;
          }
          seen[static_cast<size_t>(r.kind)] |= who;
        }
        if (r.kind == 0) big = std::max(big, b.cities[static_cast<size_t>(r.id)].tiles);
        if (r.kind <= 1 && r.cells.size() == 1) {
          if (who & 1u) x[kFxCloses] += 0.5f;
          if (who & 2u) x[kFxCloses + 1] += 0.5f;
        }
        if (r.kind == 3) {
          if (who & 1u) x[kFxCloisters] += 0.5f;
          if (who & 2u) x[kFxCloisters + 1] += 0.5f;
        }
      }
      x[kFxFitTypes] = static_cast<float>(ftypes) / 24.0f;
      x[kFxScarce] = (fitting > 0 && fitting <= 2) ? 1.0f : 0.0f;
      x[kFxBigCity] = static_cast<float>(big) / 10.0f;
      x[kFxContested] = std::any_of(seen.begin(), seen.end(), [](unsigned w) { return (w & 3u) == 3u; }) ? 1.0f : 0.0f;
      if (sparse_v2_) {
        x[kFxLogFit] = std::log1p(static_cast<float>(fitting)) * kInvLog73;
      }
      write_links(v, linked);
    }
  }

  // Finalize global n_dead / n_scarce now that frontier loop finished.
  if (regions_) {
    float* g = tok(0) + kVarHeader + kGlobalFeatures;
    g[kGxDead] = static_cast<float>(n_dead) / 10.0f;
    g[kGxScarce] = static_cast<float>(n_scarce) / 10.0f;
  }

  // --- Token 1: Current Tile ---
  {
    float* v = tok(1);
    v[0] = 1.0f;
    v[2] = static_cast<float>(kCurrentAnchor);
    v[3] = static_cast<float>(kCurrentToken);
    float* f = v + kVarHeader;
    f[0] = place_stage ? 1.0f : 0.0f;
    f[1] = meeple_stage ? 1.0f : 0.0f;
    if (place_stage) {
      v[1] = static_cast<float>(1 + s.current_tile);
      f[8] = static_cast<float>(legal_placements) / 40.0f;
      const PositionSlots& slots = lone_tile_slots(s.current_tile);
      std::copy(slots.begin(), slots.end(), f + kCurrentSlots);
    }
    if (meeple_stage) {
      if (last_cell < 0) throw std::runtime_error("CarcassonneTokenEncoder: meeple stage without a placed tile");
      v[1] = static_cast<float>(1 + s.board_tile[static_cast<size_t>(last_cell)]);
      v[4] = 1.0f;
      v[5] = static_cast<float>(last_cell % kBoardCols);
      v[6] = static_cast<float>(last_cell / kBoardCols);
      f[2 + s.board_rotation[static_cast<size_t>(last_cell)]] = 1.0f;
      // f[6], f[7] are zeroed in compact()
      const bool can_place = s.meeples_remaining[static_cast<size_t>(s.current_player_)] > 0 &&
                             s.board_meeple_owner[static_cast<size_t>(last_cell)] == kNoOwner;
      write_position_slots(f + kCurrentSlots, s, b, last_cell, can_place);
    }
  }

  // --- Region tokens ---
  if (regions_) {
    const int region_base = region_token_base();
    const auto share = [&](int cell) {
      return bag_total > 0 ? static_cast<float>(fit_count[static_cast<size_t>(cell)]) / static_cast<float>(bag_total)
                           : 0.0f;
    };
    for (std::size_t i = 0; i < cache.regions.size(); ++i) {
      const Region& r = cache.regions[i];
      float* v = tok(cursor++);
      float* f = v + kVarHeader;
      v[0] = 1.0f;
      v[3] = static_cast<float>(region_base + r.kind);
      v[rel] = id_of(static_cast<int>(i));
      f[kRgKind + r.kind] = 1.0f;
      const int mine = r.meeples[static_cast<size_t>(me)];
      const int theirs = r.meeples[static_cast<size_t>(opp)];
      f[kRgMeeples] = static_cast<float>(mine) / 3.0f;
      f[kRgMeeples + 1] = static_cast<float>(theirs) / 3.0f;
      f[kRgLead] = mine > theirs ? 1.0f : 0.0f;
      f[kRgLead + 1] = theirs > mine ? 1.0f : 0.0f;
      f[kRgLead + 2] = (mine == theirs && mine > 0) ? 1.0f : 0.0f;
      int now = 0, done = 0;
      if (r.kind <= 1) {
        const Feature& feat = r.kind == 0 ? b.cities[static_cast<size_t>(r.id)] : b.roads[static_cast<size_t>(r.id)];
        f[kRgTiles] = static_cast<float>(feat.tiles) / 10.0f;
        f[kRgOpen] = static_cast<float>(feat.open) / 10.0f;
        f[kRgShields] = static_cast<float>(feat.shields) / 5.0f;
        now = feat.tiles + feat.shields;
        done = r.kind == 0 ? 2 * (feat.tiles + feat.shields) : feat.tiles;
        f[kRgLastCell] = r.cells.size() == 1 ? 1.0f : 0.0f;
      } else if (r.kind == 2) {
        const Farm& fm = b.farms[static_cast<size_t>(r.id)];
        now = 3 * fm.complete_cities;
        done = 3 * (fm.complete_cities + fm.open_cities);
        f[kRgFarmCities] = static_cast<float>(fm.complete_cities) / 5.0f;
        f[kRgFarmCities + 1] = static_cast<float>(fm.open_cities) / 5.0f;
        for (int cid : fm.cities) {
          const Feature& city = b.cities[static_cast<size_t>(cid)];
          if (city.complete()) continue;
          const unsigned who = leaders(city.meeples, me);
          if (who & 1u) f[kRgFarmLead] += 0.25f;
          if (who & 2u) f[kRgFarmLead + 1] += 0.25f;
        }
        write_links(v, cache.farm_open_city_regions[static_cast<size_t>(r.id)]);
      } else {
        const int occ = cache.filled[static_cast<size_t>(r.id)];
        f[kRgTiles] = 0.1f;
        f[kRgFilled] = static_cast<float>(occ) / 8.0f;
        now = 1 + occ;
        done = 9;
      }
      if (r.kind == 0) {
        for (int fi_idx : cache.city_adj_farms[static_cast<size_t>(r.id)]) {
          const unsigned who = leaders(b.farms[static_cast<size_t>(fi_idx)].meeples, me);
          for (int k = 0; k < 3; ++k) {
            if (who >> k & 1u) f[kRgCityFarms + k] += 1.0f / 3.0f;
          }
        }
      }
      f[kRgNow] = static_cast<float>(now) / 20.0f;
      f[kRgDone] = static_cast<float>(done) / 20.0f;
      f[kRgCells] = static_cast<float>(r.cells.size()) / 6.0f;
      if (!r.cells.empty()) {
        float lo = 1.0f;
        double sum = 0.0;
        int lo_cnt = 72;
        double sum_cnt = 0.0;
        int dead = 0;
        for (int c : r.cells) {
          const float sh = share(c);
          lo = std::min(lo, sh);
          sum += sh;
          const int fc = fit_count[static_cast<size_t>(c)];
          lo_cnt = std::min(lo_cnt, fc);
          sum_cnt += static_cast<double>(fc);
          dead += fc == 0;
        }
        f[kRgDead] = static_cast<float>(dead) / 3.0f;
        f[kRgFitMin] = lo;
        f[kRgFitMean] = static_cast<float>(sum / static_cast<double>(r.cells.size()));
        if (sparse_v2_) {
          f[kRgLogFitMin] = std::log1p(static_cast<float>(lo_cnt)) * kInvLog73;
          f[kRgLogFitMean] = std::log1p(static_cast<float>(sum_cnt / static_cast<double>(r.cells.size()))) * kInvLog73;
        }
      }
      if (r.kind < 3) {
        for (int oi : cache.region_contacts[i]) {
          const unsigned who = leaders(cache.regions[static_cast<size_t>(oi)].meeples, me);
          for (int k = 0; k < 3; ++k) {
            if (who >> k & 1u) f[kRgContacts + k] += 1.0f / 3.0f;
          }
        }
      }
    }
  }
}

void CarcassonneTokenEncoder::compact(const IGameState& masked_state, const float* slots,
                                      std::vector<float>* out) const {
  const auto& s = checked_cast<CarcassonneState>(masked_state);
  const int last_cell = s.last_row >= 0 && s.last_col >= 0 ? s.index(s.last_row, s.last_col) : -1;
  for (int i = 0; i < kNumTokens; ++i) {
    const float* t = slots + static_cast<std::size_t>(i) * kTokenDim;
    if (t[0] == 0.0f) continue;
    const std::size_t base = out->size();
    out->resize(base + static_cast<std::size_t>(var_dim_), 0.0f);
    float* v = out->data() + base;
    std::copy(t + 3, t + 3 + kTokenFeatures, v + kVarHeader);
    float* f = v + kVarHeader;
    v[0] = 1.0f;
    v[1] = t[1];
    int cell = -1;
    if (i == 0) {
      v[3] = kGlobalToken;
    } else if (i == kCurrentSlot) {
      v[3] = kCurrentToken;
      v[2] = kCurrentAnchor;
      if (s.stage == kStageMeeple) cell = last_cell;
      f[6] = f[7] = 0.0f;
    } else {
      v[3] = i < kFrontierBase ? kTileToken : frontier_token_type();
      v[2] = t[2];
      cell = static_cast<int>(t[2]) - 1;
      if (i < kFrontierBase) {
        f[4] = f[5] = 0.0f;
      } else {
        f[0] = f[1] = 0.0f;
      }
    }
    if (cell >= 0) {
      v[4] = 1.0f;
      v[5] = static_cast<float>(cell % kBoardCols);
      v[6] = static_cast<float>(cell / kBoardCols);
    }
  }
}

void CarcassonneTokenEncoder::encode_slots(const IGameState& masked_state, int perspective_player,
                                           std::vector<float>* out) const {
  const auto& s = checked_cast<CarcassonneState>(masked_state);
  const int me = perspective_player;
  const int opp = 1 - me;
  const BoardAnalysis b = analyze(s);
  if (static_cast<int>(b.cells.size()) > kMaxPlacedTiles) {
    throw std::runtime_error("CarcassonneTokenEncoder: more placed tiles than token slots");
  }

  const std::size_t base = out->size();
  out->resize(base + static_cast<std::size_t>(kNumTokens * kTokenDim), 0.0f);
  auto token = [&](int i) { return out->data() + base + static_cast<std::size_t>(i) * kTokenDim; };
  constexpr int kF = 3;

  const bool meeple_stage = s.stage == kStageMeeple;
  const int last_cell = s.last_row >= 0 && s.last_col >= 0 ? s.index(s.last_row, s.last_col) : -1;
  int bag_total = 0;
  for (int c : s.bag_counts) bag_total += c;

  {
    float* t = token(0);
    t[0] = 1.0f;
    float* f = t + kF;
    f[0] = static_cast<float>(s.scores[static_cast<size_t>(me)]) / 100.0f;
    f[1] = static_cast<float>(s.scores[static_cast<size_t>(opp)]) / 100.0f;
    f[2] = static_cast<float>(s.scores[static_cast<size_t>(me)] - s.scores[static_cast<size_t>(opp)]) / 50.0f;
    f[3] = static_cast<float>(b.projected[static_cast<size_t>(me)]) / 100.0f;
    f[4] = static_cast<float>(b.projected[static_cast<size_t>(opp)]) / 100.0f;
    f[5] = static_cast<float>(b.projected[static_cast<size_t>(me)] - b.projected[static_cast<size_t>(opp)]) / 50.0f;
    f[6] = static_cast<float>(s.meeples_remaining[static_cast<size_t>(me)]) / static_cast<float>(kMeeplesPerPlayer);
    f[7] = static_cast<float>(s.meeples_remaining[static_cast<size_t>(opp)]) / static_cast<float>(kMeeplesPerPlayer);
    f[8] = static_cast<float>(bag_total) / static_cast<float>(kDeckSlots);
    f[9] = meeple_stage ? 0.0f : 1.0f;
    f[10] = meeple_stage ? 1.0f : 0.0f;
    f[11] = s.current_player_ == me ? 1.0f : 0.0f;
    int discarded = 0;
    for (int t2 = 0; t2 < kTileTypes; ++t2) {
      f[12 + t2] = static_cast<float>(s.bag_counts[static_cast<size_t>(t2)]) / 9.0f;
      discarded += s.discarded_tile_counts[static_cast<size_t>(t2)];
    }
    f[36] = static_cast<float>(discarded) / 5.0f;
  }

  for (std::size_t i = 0; !sparse_v2_ && i < b.cells.size(); ++i) {
    const int cell = b.cells[i];
    const int tile = s.board_tile[static_cast<size_t>(cell)];
    const int rot = s.board_rotation[static_cast<size_t>(cell)];
    const RotTile& rt = rot_tile(tile, rot);
    float* t = token(kTileBase + static_cast<int>(i));
    t[0] = 1.0f;
    t[1] = static_cast<float>(1 + tile);
    t[2] = static_cast<float>(1 + cell);
    float* f = t + kF;
    f[rot] = 1.0f;
    f[4] = coord(cell / kBoardCols);
    f[5] = coord(cell % kBoardCols);
    f[6] = cell == last_cell ? 1.0f : 0.0f;
    const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
    if (owner >= 0) {
      f[owner == me ? 7 : 8] = 1.0f;
      const int pos = s.board_meeple_pos[static_cast<size_t>(cell)];
      if (pos == kMeepleCenterPos) {
        f[12] = 1.0f;
      } else if (pos >= kSides) {
        f[11] = 1.0f;
      } else {
        f[rt.edge[static_cast<size_t>(pos)] == kCity ? 9 : 10] = 1.0f;
      }
    }
    for (int side = 0; side < kSides; ++side) {
      const int terrain = rt.edge[static_cast<size_t>(side)];
      float* fs = f + kTileSide + side * kTileSideDim;
      if (terrain == kCity) {
        write_feature(fs, b.cities[static_cast<size_t>(b.city[static_cast<size_t>(cell * 4 + rt.city_of_side[static_cast<size_t>(side)])])], true, me);
      } else if (terrain == kRoad) {
        write_feature(fs, b.roads[static_cast<size_t>(b.road[static_cast<size_t>(cell * 4 + rt.road_of_side[static_cast<size_t>(side)])])], false, me);
      }
    }
    for (int h = 0; h < kFarmSides; ++h) {
      const int g = rt.farm_of_half[static_cast<size_t>(h)];
      if (g < 0) continue;
      const Farm& farm = b.farms[static_cast<size_t>(b.farm[static_cast<size_t>(cell * 4 + g)])];
      float* fh = f + kTileFarm + h * kTileFarmDim;
      fh[0] = static_cast<float>(farm.meeples[static_cast<size_t>(me)]) / 3.0f;
      fh[1] = static_cast<float>(farm.meeples[static_cast<size_t>(opp)]) / 3.0f;
      fh[2] = static_cast<float>(farm.complete_cities) / 5.0f;
    }
    if (tile_def(tile).chapel) f[69] = static_cast<float>(cloister_occupancy(s, cell)) / 9.0f;
    int pair = 0;
    for (int a = 0; a < kSides; ++a) {
      for (int c = a + 1; c < kSides; ++c, ++pair) {
        const int terrain = rt.edge[static_cast<size_t>(a)];
        if (terrain == kField || terrain != rt.edge[static_cast<size_t>(c)]) continue;
        const auto& label = terrain == kCity ? b.city : b.road;
        const auto& group = terrain == kCity ? rt.city_of_side : rt.road_of_side;
        if (label[static_cast<size_t>(cell * 4 + group[static_cast<size_t>(a)])] ==
            label[static_cast<size_t>(cell * 4 + group[static_cast<size_t>(c)])]) {
          f[kTileSameFeature + pair] = 1.0f;
        }
      }
    }
    int neighbours = 0;
    for (int side = 0; side < kSides; ++side) {
      const int nr = cell / kBoardCols + kDr[static_cast<size_t>(side)];
      const int nc = cell % kBoardCols + kDc[static_cast<size_t>(side)];
      if (s.in_bounds(nr, nc) && s.board_tile[static_cast<size_t>(s.index(nr, nc))] != kNoTile) ++neighbours;
    }
    f[70] = static_cast<float>(neighbours) / 4.0f;
  }

  const bool place_stage = !meeple_stage && s.current_tile != kNoTile;
  int frontier = 0;
  int legal_placements = 0;
  for (int cell = 0; cell < kBoardCells; ++cell) {
    if (s.board_tile[static_cast<size_t>(cell)] != kNoTile) continue;
    const auto need = edge_needs(s, cell);
    if (std::all_of(need.begin(), need.end(), [](int n) { return n < 0; })) continue;
    if (frontier >= kMaxFrontierCells) {
      throw std::runtime_error("CarcassonneTokenEncoder: more frontier cells than token slots");
    }
    float* t = token(kFrontierBase + frontier++);
    t[0] = 1.0f;
    t[2] = static_cast<float>(1 + cell);
    float* f = t + kF;
    f[0] = coord(cell / kBoardCols);
    f[1] = coord(cell % kBoardCols);
    for (int side = 0; side < kSides; ++side) {
      float* fs = f + kFrontierSide + side * kFrontierSideDim;
      const int n = need[static_cast<size_t>(side)];
      if (n < 0) continue;
      fs[n] = 1.0f;
      if (n != kCity && n != kRoad) continue;
      const int ncell = s.index(cell / kBoardCols + kDr[static_cast<size_t>(side)], cell % kBoardCols + kDc[static_cast<size_t>(side)]);
      const RotTile& nrt = rot_at(s, ncell);
      const int os = opposite_side(side);
      const Feature& feat = n == kCity
          ? b.cities[static_cast<size_t>(b.city[static_cast<size_t>(ncell * 4 + nrt.city_of_side[static_cast<size_t>(os)])])]
          : b.roads[static_cast<size_t>(b.road[static_cast<size_t>(ncell * 4 + nrt.road_of_side[static_cast<size_t>(os)])])];
      fs[3] = static_cast<float>(feat.tiles) / 10.0f;
      fs[4] = static_cast<float>(feat.open) / 10.0f;
      fs[5] = static_cast<float>(feat.meeples[static_cast<size_t>(me)]) / 3.0f;
      fs[6] = static_cast<float>(feat.meeples[static_cast<size_t>(opp)]) / 3.0f;
      fs[7] = static_cast<float>(feat.shields) / 5.0f;
    }
    for (int h = 0; h < kFarmSides; ++h) {
      const int edge = farmer_side_edge(h);
      if (need[static_cast<size_t>(edge)] < 0) continue;
      const int ncell = s.index(cell / kBoardCols + kDr[static_cast<size_t>(edge)], cell % kBoardCols + kDc[static_cast<size_t>(edge)]);
      const int g = rot_at(s, ncell).farm_of_half[static_cast<size_t>(opposite_farmer_side(h))];
      if (g < 0) continue;
      const Farm& farm = b.farms[static_cast<size_t>(b.farm[static_cast<size_t>(ncell * 4 + g)])];
      f[kFrontierFarm + h * 2] = static_cast<float>(farm.meeples[static_cast<size_t>(me)]) / 3.0f;
      f[kFrontierFarm + h * 2 + 1] = static_cast<float>(farm.meeples[static_cast<size_t>(opp)]) / 3.0f;
    }
    int occupied = 0;
    for (int dr = -1; dr <= 1; ++dr) {
      for (int dc = -1; dc <= 1; ++dc) {
        const int rr = cell / kBoardCols + dr;
        const int cc = cell % kBoardCols + dc;
        if (s.in_bounds(rr, cc) && s.board_tile[static_cast<size_t>(s.index(rr, cc))] != kNoTile) ++occupied;
      }
    }
    f[kFrontierOccupied] = static_cast<float>(occupied) / 8.0f;
    if (place_stage) {
      // Rotations at or past the tile's period repeat an earlier one and are
      // not actions (CarcassonneRules::can_place_tile_at).
      for (int rot = 0; rot < rotation_period(s.current_tile); ++rot) {
        if (!fits(need, s.current_tile, rot)) continue;
        f[kFrontierFits + rot] = 1.0f;
        ++legal_placements;
        const PlacementPreview pv =
            CarcassonneRules::preview_placement(s, cell / kBoardCols, cell % kBoardCols, rot);
        float* fo = f + kFrontierOutcome + rot * kFrontierOutcomeDim;
        fo[0] = static_cast<float>(pv.completed) / 4.0f;
        fo[1] = static_cast<float>(pv.score_delta[static_cast<size_t>(me)]) / 20.0f;
        fo[2] = static_cast<float>(pv.score_delta[static_cast<size_t>(opp)]) / 20.0f;
        fo[3] = static_cast<float>(pv.city_claim) / 2.0f;
        fo[4] = static_cast<float>(pv.road_claim) / 2.0f;
        fo[5] = static_cast<float>(pv.meeples[static_cast<size_t>(me)]) / 3.0f;
        fo[6] = static_cast<float>(pv.meeples[static_cast<size_t>(opp)]) / 3.0f;
      }
    }
    int fitting = 0;
    for (int type = 0; type < kTileTypes; ++type) {
      const int count = s.bag_counts[static_cast<size_t>(type)];
      if (count == 0) continue;
      for (int rot = 0; rot < 4; ++rot) {
        if (fits(need, type, rot)) {
          fitting += count;
          break;
        }
      }
    }
    if (bag_total > 0) {
      f[kFrontierBagShare] = static_cast<float>(fitting) / static_cast<float>(bag_total);
      f[kFrontierDead] = fitting == 0 ? 1.0f : 0.0f;
    }
  }

  {
    float* t = token(kCurrentSlot);
    t[0] = 1.0f;
    float* f = t + kF;
    f[0] = place_stage ? 1.0f : 0.0f;
    f[1] = meeple_stage ? 1.0f : 0.0f;
    if (place_stage) {
      t[1] = static_cast<float>(1 + s.current_tile);
      f[8] = static_cast<float>(legal_placements) / 40.0f;
      const PositionSlots& slots = lone_tile_slots(s.current_tile);
      std::copy(slots.begin(), slots.end(), f + kCurrentSlots);
    }
    if (meeple_stage) {
      if (last_cell < 0) throw std::runtime_error("CarcassonneTokenEncoder: meeple stage without a placed tile");
      t[1] = static_cast<float>(1 + s.board_tile[static_cast<size_t>(last_cell)]);
      f[2 + s.board_rotation[static_cast<size_t>(last_cell)]] = 1.0f;
      f[6] = coord(last_cell / kBoardCols);
      f[7] = coord(last_cell % kBoardCols);
      const bool can_place = s.meeples_remaining[static_cast<size_t>(s.current_player_)] > 0 &&
                             s.board_meeple_owner[static_cast<size_t>(last_cell)] == kNoOwner;
      write_position_slots(f + kCurrentSlots, s, b, last_cell, can_place);
    }
  }
}

namespace {

int turned_cell(int cell, int g) {
  if (cell < 0 || cell >= kBoardCells) throw std::invalid_argument("CarcassonneTokenEncoder: cell out of range");
  int row = cell / kBoardCols;
  int col = cell % kBoardCols;
  for (int i = 0; i < g; ++i) {
    const int r = col;
    col = kBoardRows - 1 - row;
    row = r;
  }
  return row * kBoardCols + col;
}

// `count` consecutive blocks of `width` floats: block i moves to block (i + shift) % count.
void turn_blocks(float* f, int count, int width, int shift) {
  std::array<float, 64> old{};
  std::copy(f, f + count * width, old.begin());
  for (int i = 0; i < count; ++i) {
    std::copy(old.begin() + i * width, old.begin() + (i + 1) * width, f + ((i + shift) % count) * width);
  }
}

// Index of the one-hot among f[0..4).
int one_hot_rotation(const float* f) {
  int rot = -1;
  for (int r = 0; r < 4; ++r) {
    if (f[r] == 0.0f) continue;
    if (f[r] != 1.0f || rot >= 0) throw std::invalid_argument("CarcassonneTokenEncoder: rotation is not one-hot");
    rot = r;
  }
  if (rot < 0) throw std::invalid_argument("CarcassonneTokenEncoder: token has no rotation");
  return rot;
}

int tile_of_token(const float* token) {
  const int tile = static_cast<int>(token[1]) - 1;
  if (tile < 0 || tile >= kTileTypes) throw std::invalid_argument("CarcassonneTokenEncoder: token has no tile type");
  return tile;
}

// Anchor and position header of a board token after g quarter turns.
void turn_token_cell(float* token, int cell, int g, bool anchored) {
  const int turned = turned_cell(cell, g);
  if (anchored) token[2] = static_cast<float>(1 + turned);
  token[5] = static_cast<float>(turned % kBoardCols);
  token[6] = static_cast<float>(turned / kBoardCols);
}

constexpr std::array<int, kSides> kMirSide{{0, 3, 2, 1}};

int mirror_cell(int cell) {
  if (cell < 0 || cell >= kBoardCells) throw std::invalid_argument("CarcassonneTokenEncoder: cell out of range");
  const int row = cell / kBoardCols;
  const int col = cell % kBoardCols;
  return row * kBoardCols + (kBoardCols - 1 - col);
}

void mirror_token_cell(float* token, int cell, bool anchored) {
  const int mc = mirror_cell(cell);
  if (anchored) token[2] = static_cast<float>(1 + mc);
  token[5] = static_cast<float>(mc % kBoardCols);
  token[6] = static_cast<float>(mc / kBoardCols);
}

int mirror_position(int pos) {
  if (pos >= 0 && pos < kSides) return kMirSide[static_cast<size_t>(pos)];
  if (pos >= kSides && pos < kSides + kFarmSides) return kSides + ((pos - kSides) ^ 3);
  return pos;
}

template <typename MapFn>
void permute_blocks(float* f, int count, int width, MapFn map_idx) {
  if (count * width > 64) throw std::logic_error("CarcassonneTokenEncoder: permute_blocks buffer overflow");
  std::array<float, 64> old{};
  std::copy(f, f + count * width, old.begin());
  for (int i = 0; i < count; ++i) {
    std::copy(old.begin() + i * width, old.begin() + (i + 1) * width, f + map_idx(i) * width);
  }
}

template <typename MapFn>
void remap_same_pairs(float* p, MapFn map_side) {
  std::array<float, 6> pairs{};
  std::array<std::array<int, kSides>, kSides> pair_index{};
  int idx = 0;
  for (int a = 0; a < kSides; ++a) {
    for (int c = a + 1; c < kSides; ++c, ++idx) pair_index[static_cast<size_t>(a)][static_cast<size_t>(c)] = idx;
  }
  for (int a = 0; a < kSides; ++a) {
    for (int c = a + 1; c < kSides; ++c) {
      const int ta = map_side(a);
      const int tc = map_side(c);
      const int lo = std::min(ta, tc);
      const int hi = std::max(ta, tc);
      pairs[static_cast<size_t>(pair_index[static_cast<size_t>(lo)][static_cast<size_t>(hi)])] =
          p[pair_index[static_cast<size_t>(a)][static_cast<size_t>(c)]];
    }
  }
  std::copy(pairs.begin(), pairs.end(), p);
}

struct TileMirrorTable {
  std::array<int, kTileTypes> mir_tile{};
  std::array<std::array<int, 4>, kTileTypes> mir_rot{};
};

const TileMirrorTable& tile_mirror_table() {
  static const TileMirrorTable table = [] {
    struct ShapeSig {
      bool shield = false;
      bool chapel = false;
      std::array<std::int8_t, kSides> edges{};
      std::vector<unsigned> cities;
      std::vector<unsigned> roads;
      std::vector<unsigned> farms;
      bool operator==(const ShapeSig& o) const {
        return shield == o.shield && chapel == o.chapel && edges == o.edges &&
               cities == o.cities && roads == o.roads && farms == o.farms;
      }
    };
    auto remap_bits = [](unsigned mask, auto fn, int nbits) {
      unsigned out = 0;
      for (int i = 0; i < nbits; ++i) {
        if (mask & (1u << i)) out |= (1u << fn(i));
      }
      return out;
    };
    auto make_sig = [&](int tile, int rot, bool mirror) {
      const TileDef& d = tile_def(tile);
      const RotTile& rt = rot_tile(tile, rot);
      ShapeSig sig;
      sig.shield = d.shield;
      sig.chapel = d.chapel;
      for (int s = 0; s < kSides; ++s) {
        sig.edges[static_cast<size_t>(mirror ? kMirSide[static_cast<size_t>(s)] : s)] = rt.edge[static_cast<size_t>(s)];
      }
      for (int g = 0; g < rt.city_groups; ++g) {
        const unsigned m = rt.city_sides[static_cast<size_t>(g)];
        sig.cities.push_back(mirror ? remap_bits(m, [](int s) { return kMirSide[static_cast<size_t>(s)]; }, kSides) : m);
      }
      for (int g = 0; g < rt.road_groups; ++g) {
        const unsigned m = rt.road_sides[static_cast<size_t>(g)];
        sig.roads.push_back(mirror ? remap_bits(m, [](int s) { return kMirSide[static_cast<size_t>(s)]; }, kSides) : m);
      }
      for (int g = 0; g < rt.farm_groups; ++g) {
        const unsigned hm = rt.farm_halves[static_cast<size_t>(g)];
        const unsigned cm = rt.farm_city_sides[static_cast<size_t>(g)];
        const unsigned h2 = mirror ? remap_bits(hm, [](int h) { return h ^ 3; }, kFarmSides) : hm;
        const unsigned c2 = mirror ? remap_bits(cm, [](int s) { return kMirSide[static_cast<size_t>(s)]; }, kSides) : cm;
        sig.farms.push_back(h2 | (c2 << 8));
      }
      std::sort(sig.cities.begin(), sig.cities.end());
      std::sort(sig.roads.begin(), sig.roads.end());
      std::sort(sig.farms.begin(), sig.farms.end());
      return sig;
    };

    TileMirrorTable out;
    out.mir_tile.fill(-1);
    for (int t = 0; t < kTileTypes; ++t) {
      for (int rot = 0; rot < 4; ++rot) {
        const ShapeSig mir = make_sig(t, rot, /*mirror=*/true);
        int match_t = -1, match_r = -1, matches = 0;
        for (int t2 = 0; t2 < kTileTypes; ++t2) {
          for (int r2 = 0; r2 < rotation_period(t2); ++r2) {
            if (make_sig(t2, r2, /*mirror=*/false) == mir) {
              match_t = t2;
              match_r = r2;
              ++matches;
            }
          }
        }
        if (matches != 1) {
          throw std::runtime_error("CarcassonneTokenEncoder: non-unique mirror tile match");
        }
        if (rot == 0) {
          out.mir_tile[static_cast<size_t>(t)] = match_t;
        } else if (out.mir_tile[static_cast<size_t>(t)] != match_t) {
          throw std::runtime_error("CarcassonneTokenEncoder: mirror tile depends on rotation");
        }
        out.mir_rot[static_cast<size_t>(t)][static_cast<size_t>(rot)] = match_r;
      }
    }
    for (int t = 0; t < kTileTypes; ++t) {
      const int t2 = out.mir_tile[static_cast<size_t>(t)];
      const int p = rotation_period(t);
      if (out.mir_tile[static_cast<size_t>(t2)] != t || rotation_period(t2) != p) {
        throw std::runtime_error("CarcassonneTokenEncoder: mirror table involution/period mismatch");
      }
      unsigned seen = 0;
      for (int r = 0; r < p; ++r) seen |= (1u << out.mir_rot[static_cast<size_t>(t)][static_cast<size_t>(r)]);
      if (seen != ((1u << p) - 1u)) {
        throw std::runtime_error("CarcassonneTokenEncoder: mirror rotation is not a bijection");
      }
    }
    return out;
  }();
  return table;
}

struct V3CurrentContext {
  float* cur = nullptr;
  bool place_stage = false;
  bool meeple_stage = false;
  int tile = kNoTile;
  int period = 1;
};

V3CurrentContext find_current_token_v3(float* features, int n, std::size_t dim) {
  V3CurrentContext ctx;
  for (int i = 0; i < n; ++i) {
    float* t = features + static_cast<std::size_t>(i) * dim;
    if (t[0] == 0.0f || static_cast<int>(t[3]) != Enc::kCurrentToken) continue;
    if (ctx.cur != nullptr) throw std::invalid_argument("CarcassonneTokenEncoder: two current-tile tokens");
    ctx.cur = t;
  }
  if (ctx.cur == nullptr) throw std::invalid_argument("CarcassonneTokenEncoder: no current-tile token");
  float* cf = ctx.cur + Enc::kVarHeader;
  ctx.place_stage = cf[0] == 1.0f;
  ctx.meeple_stage = cf[1] == 1.0f;
  if (ctx.place_stage == ctx.meeple_stage) {
    throw std::invalid_argument("CarcassonneTokenEncoder: sample is neither a placement nor a meeple decision");
  }
  ctx.tile = tile_of_token(ctx.cur);
  ctx.period = rotation_period(ctx.tile);
  return ctx;
}

template <typename CellFn, typename RotFn, typename MeepleFn>
void remap_action_rows_v3(float* const* action_rows, int num_action_rows, const V3CurrentContext& ctx,
                          CellFn map_cell, RotFn map_rot, MeepleFn map_meeple) {
  for (int k = 0; k < num_action_rows; ++k) {
    float* row = action_rows[k];
    if (row == nullptr) throw std::invalid_argument("CarcassonneTokenEncoder: action row is null");
    std::array<float, kPlaceActionCount> placed;
    std::copy(row, row + kPlaceActionCount, placed.begin());
    std::fill(row, row + kPlaceActionCount, 0.0f);
    for (int cell = 0; cell < kBoardCells; ++cell) {
      for (int r = 0; r < 4; ++r) {
        const float v = placed[static_cast<size_t>(cell * 4 + r)];
        if (v == 0.0f) continue;
        if (!ctx.place_stage || r >= ctx.period) {
          throw std::invalid_argument("CarcassonneTokenEncoder: action row has weight on a placement that is no action");
        }
        row[map_cell(cell) * 4 + map_rot(r)] = v;
      }
    }
    std::array<float, kSides + kFarmSides> meeples;
    std::copy(row + kMeepleSideActionBase, row + kMeepleCenterAction, meeples.begin());
    std::fill(row + kMeepleSideActionBase, row + kMeepleCenterAction, 0.0f);
    for (int p = 0; p < kSides + kFarmSides; ++p) {
      const float v = meeples[static_cast<size_t>(p)];
      if (v == 0.0f) continue;
      if (!ctx.meeple_stage) {
        throw std::invalid_argument("CarcassonneTokenEncoder: action row has weight on a meeple outside the meeple stage");
      }
      row[kMeepleSideActionBase + map_meeple(p)] += v;
    }
  }
}

void apply_horizontal_mirror_v3(float* features, int n, std::size_t dim,
                                float* const* action_rows, int num_action_rows) {
  const auto& mt = tile_mirror_table();
  const V3CurrentContext ctx = find_current_token_v3(features, n, dim);
  const int old_cur_tile = ctx.tile;
  const int new_cur_tile = mt.mir_tile[static_cast<size_t>(old_cur_tile)];
  const int period = ctx.period;
  int new_cur_rot = -1;

  float* cf = ctx.cur + Enc::kVarHeader;
  ctx.cur[1] = static_cast<float>(1 + new_cur_tile);
  if (ctx.place_stage) {
    write_v3_current_tile_geom(cf, new_cur_tile, 0);
  } else {
    if (ctx.cur[4] != 1.0f) throw std::invalid_argument("CarcassonneTokenEncoder: meeple stage without a position");
    const int old_rot = one_hot_rotation(cf + kV3CurRot);
    new_cur_rot = mt.mir_rot[static_cast<size_t>(old_cur_tile)][static_cast<size_t>(old_rot)];
    cf[kV3CurRot + old_rot] = 0.0f;
    cf[kV3CurRot + new_cur_rot] = 1.0f;
    mirror_token_cell(ctx.cur, static_cast<int>(ctx.cur[6]) * kBoardCols + static_cast<int>(ctx.cur[5]), false);
    write_v3_current_tile_geom(cf, new_cur_tile, new_cur_rot);
  }

  auto token = [&](int i) { return features + static_cast<std::size_t>(i) * dim; };
  for (int i = 0; i < n; ++i) {
    float* t = token(i);
    if (t[0] == 0.0f) continue;
    const int type = static_cast<int>(t[3]);
    float* f = t + Enc::kVarHeader;
    if (type == Enc::kGlobalToken) {
      for (int t2 = 0; t2 < kTileTypes; ++t2) {
        const int tm = mt.mir_tile[static_cast<size_t>(t2)];
        if (tm > t2) std::swap(f[12 + t2], f[12 + tm]);
      }
    } else if (type == Enc::kV3MeepleSlotToken) {
      if (!ctx.meeple_stage) throw std::invalid_argument("CarcassonneTokenEncoder: meeple slot outside meeple stage");
      t[1] = static_cast<float>(1 + new_cur_tile);
      const int old_pos = static_cast<int>(t[2]) - (kBoardCells + 1);
      if (old_pos < 0 || old_pos >= kMeeplePositions) {
        throw std::invalid_argument("CarcassonneTokenEncoder: meeple slot anchor out of range");
      }
      const int new_pos = canonical_meeple_position(new_cur_tile, new_cur_rot, mirror_position(old_pos));
      t[2] = static_cast<float>(kBoardCells + 1 + new_pos);
      mirror_token_cell(t, static_cast<int>(t[6]) * kBoardCols + static_cast<int>(t[5]), false);
      permute_blocks(f + kV3MsSideMask, kSides, 1, [](int s) { return kMirSide[static_cast<size_t>(s)]; });
      permute_blocks(f + kV3MsHalfMask, kFarmSides, 1, [](int h) { return h ^ 3; });
    } else if (type == Enc::kV3TileToken) {
      const int old_tile = tile_of_token(t);
      const int new_tile = mt.mir_tile[static_cast<size_t>(old_tile)];
      t[1] = static_cast<float>(1 + new_tile);
      mirror_token_cell(t, static_cast<int>(t[6]) * kBoardCols + static_cast<int>(t[5]), false);
      const int old_rot = one_hot_rotation(f + kV3TileRot);
      f[kV3TileRot + old_rot] = 0.0f;
      f[kV3TileRot + mt.mir_rot[static_cast<size_t>(old_tile)][static_cast<size_t>(old_rot)]] = 1.0f;
      permute_blocks(f + kV3TileSide, kSides, kV3TileSideDim, [](int s) { return kMirSide[static_cast<size_t>(s)]; });
      permute_blocks(f + kV3TileFarm, kFarmSides, kV3TileFarmDim, [](int h) { return h ^ 3; });
      remap_same_pairs(f + kV3TileSameFeature, [](int s) { return kMirSide[static_cast<size_t>(s)]; });
    } else if (type == Enc::kV3FrontierToken) {
      mirror_token_cell(t, static_cast<int>(t[2]) - 1, true);
      permute_blocks(f + kV3FrSide, kSides, kV3FrSideDim, [](int s) { return kMirSide[static_cast<size_t>(s)]; });
      permute_blocks(f + kV3FrFarm, kFarmSides, kV3FrFarmDim, [](int h) { return h ^ 3; });
      for (int r = ctx.place_stage ? period : 0; r < 4; ++r) {
        if (f[kV3FrFits + r] != 0.0f) {
          throw std::invalid_argument("CarcassonneTokenEncoder: placement marked legal at a rotation that is no action");
        }
      }
      if (ctx.place_stage) {
        auto map_rot = [&](int r) { return mt.mir_rot[static_cast<size_t>(old_cur_tile)][static_cast<size_t>(r)]; };
        permute_blocks(f + kV3FrFits, period, 1, map_rot);
        permute_blocks(f + kV3FrOutcome, period, kV3FrOutcomeDim, map_rot);
      }
    } else if (type == Enc::kV3RegionToken + 3 && t[4] == 1.0f) {
      mirror_token_cell(t, static_cast<int>(t[6]) * kBoardCols + static_cast<int>(t[5]), false);
    }
  }

  remap_action_rows_v3(
      action_rows, num_action_rows, ctx, mirror_cell,
      [&](int r) { return mt.mir_rot[static_cast<size_t>(old_cur_tile)][static_cast<size_t>(r)]; },
      [&](int p) { return canonical_meeple_position(new_cur_tile, new_cur_rot, mirror_position(p)); });
}

void apply_quarter_turns_v3(int rot_g, float* features, int n, std::size_t dim,
                            float* const* action_rows, int num_action_rows) {
  const V3CurrentContext ctx = find_current_token_v3(features, n, dim);
  const int tile = ctx.tile;
  const int period = ctx.period;
  int placed_rot = -1;

  float* cf = ctx.cur + Enc::kVarHeader;
  if (ctx.meeple_stage) {
    if (ctx.cur[4] != 1.0f) throw std::invalid_argument("CarcassonneTokenEncoder: meeple stage without a position");
    const int old_rot = one_hot_rotation(cf + kV3CurRot);
    placed_rot = CarcassonneState::canonical_rotation(tile, (old_rot + rot_g) % 4);
    cf[kV3CurRot + old_rot] = 0.0f;
    cf[kV3CurRot + placed_rot] = 1.0f;
    turn_token_cell(ctx.cur, static_cast<int>(ctx.cur[6]) * kBoardCols + static_cast<int>(ctx.cur[5]), rot_g, false);
    write_v3_current_tile_geom(cf, tile, placed_rot);
  }

  auto turn_pos = [rot_g](int p) {
    if (p < kSides) return (p + rot_g) % kSides;
    if (p < kSides + kFarmSides) return kSides + (p - kSides + 2 * rot_g) % kFarmSides;
    return p;
  };
  auto token = [&](int i) { return features + static_cast<std::size_t>(i) * dim; };
  for (int i = 0; i < n; ++i) {
    float* t = token(i);
    if (t[0] == 0.0f) continue;
    const int type = static_cast<int>(t[3]);
    float* f = t + Enc::kVarHeader;
    if (type == Enc::kV3MeepleSlotToken) {
      if (!ctx.meeple_stage) throw std::invalid_argument("CarcassonneTokenEncoder: meeple slot outside meeple stage");
      const int old_pos = static_cast<int>(t[2]) - (kBoardCells + 1);
      if (old_pos < 0 || old_pos >= kMeeplePositions) {
        throw std::invalid_argument("CarcassonneTokenEncoder: meeple slot anchor out of range");
      }
      const int new_pos = canonical_meeple_position(tile, placed_rot, turn_pos(old_pos));
      t[2] = static_cast<float>(kBoardCells + 1 + new_pos);
      turn_token_cell(t, static_cast<int>(t[6]) * kBoardCols + static_cast<int>(t[5]), rot_g, false);
      turn_blocks(f + kV3MsSideMask, kSides, 1, rot_g);
      turn_blocks(f + kV3MsHalfMask, kFarmSides, 1, 2 * rot_g);
    } else if (type == Enc::kV3TileToken) {
      turn_token_cell(t, static_cast<int>(t[6]) * kBoardCols + static_cast<int>(t[5]), rot_g, false);
      const int old_rot = one_hot_rotation(f + kV3TileRot);
      f[kV3TileRot + old_rot] = 0.0f;
      f[kV3TileRot + CarcassonneState::canonical_rotation(tile_of_token(t), (old_rot + rot_g) % 4)] = 1.0f;
      turn_blocks(f + kV3TileSide, kSides, kV3TileSideDim, rot_g);
      turn_blocks(f + kV3TileFarm, kFarmSides, kV3TileFarmDim, 2 * rot_g);
      remap_same_pairs(f + kV3TileSameFeature, [rot_g](int s) { return (s + rot_g) % kSides; });
    } else if (type == Enc::kV3FrontierToken) {
      turn_token_cell(t, static_cast<int>(t[2]) - 1, rot_g, true);
      turn_blocks(f + kV3FrSide, kSides, kV3FrSideDim, rot_g);
      turn_blocks(f + kV3FrFarm, kFarmSides, kV3FrFarmDim, 2 * rot_g);
      for (int r = ctx.place_stage ? period : 0; r < 4; ++r) {
        if (f[kV3FrFits + r] != 0.0f) {
          throw std::invalid_argument("CarcassonneTokenEncoder: placement marked legal at a rotation that is no action");
        }
      }
      if (ctx.place_stage) {
        turn_blocks(f + kV3FrFits, period, 1, rot_g);
        turn_blocks(f + kV3FrOutcome, period, kV3FrOutcomeDim, rot_g);
      }
    } else if (type == Enc::kV3RegionToken + 3 && t[4] == 1.0f) {
      turn_token_cell(t, static_cast<int>(t[6]) * kBoardCols + static_cast<int>(t[5]), rot_g, false);
    }
  }

  remap_action_rows_v3(
      action_rows, num_action_rows, ctx,
      [rot_g](int cell) { return turned_cell(cell, rot_g); },
      [rot_g, period](int r) { return (r + rot_g) % period; },
      [&](int p) { return canonical_meeple_position(tile, placed_rot, turn_pos(p)); });
}

}  // namespace

void CarcassonneTokenEncoder::apply_sample_symmetry(int g, float* features, std::size_t feature_len,
                                                    float* const* action_rows, int num_action_rows) const {
  if (dense_v3_) {
    apply_sample_symmetry_v3(g, features, feature_len, action_rows, num_action_rows);
    return;
  }
  if (g < 0 || g >= kBoardSymmetries) throw std::invalid_argument("CarcassonneTokenEncoder: symmetry out of range");
  const auto dim = static_cast<std::size_t>(var_dim_);
  if (features == nullptr || feature_len == 0 || feature_len % dim != 0) {
    throw std::invalid_argument("CarcassonneTokenEncoder: features are not a whole token encoding");
  }
  if (g == 0) return;
  const int n = static_cast<int>(feature_len / dim);
  auto token = [&](int i) { return features + static_cast<std::size_t>(i) * dim; };

  int current = -1;
  for (int i = 0; i < n; ++i) {
    if (token(i)[0] == 0.0f || static_cast<int>(token(i)[3]) != kCurrentToken) continue;
    if (current >= 0) throw std::invalid_argument("CarcassonneTokenEncoder: two current-tile tokens");
    current = i;
  }
  if (current < 0) throw std::invalid_argument("CarcassonneTokenEncoder: no current-tile token");
  float* cur = token(current);
  float* cf = cur + kVarHeader;
  const bool place_stage = cf[0] == 1.0f;
  const bool meeple_stage = cf[1] == 1.0f;
  if (place_stage == meeple_stage) {
    throw std::invalid_argument("CarcassonneTokenEncoder: sample is neither a placement nor a meeple decision");
  }
  // Placement stage: the tile to place. Meeple stage: the tile just placed.
  const int tile = tile_of_token(cur);
  const int period = rotation_period(tile);
  int placed_rotation = -1;

  if (meeple_stage) {
    if (cur[4] != 1.0f) throw std::invalid_argument("CarcassonneTokenEncoder: meeple stage without a position");
    const int old_rotation = one_hot_rotation(cf + kCurrentRotation);
    placed_rotation = CarcassonneState::canonical_rotation(tile, (old_rotation + g) % 4);
    cf[kCurrentRotation + old_rotation] = 0.0f;
    cf[kCurrentRotation + placed_rotation] = 1.0f;
    turn_token_cell(cur, static_cast<int>(cur[6]) * kBoardCols + static_cast<int>(cur[5]), g, /*anchored=*/false);
    float* slots = cf + kCurrentSlots;
    turn_blocks(slots, kSides, kMeepleSlotFeatures, g);
    turn_blocks(slots + kSides * kMeepleSlotFeatures, kFarmSides, kMeepleSlotFeatures, 2 * g);
    // The "may be placed" flag sits on the lowest side / half-edge of each
    // city, road and farm, and a farm's id is its lowest half-edge.
    const RotTile& rt = rot_tile(tile, placed_rotation);
    auto relabel = [&](unsigned mask, int first_slot, int members, bool farm) {
      bool legal = false;
      for (int m = 0; m < members; ++m) {
        if (mask & (1u << m)) legal = legal || slots[(first_slot + m) * kMeepleSlotFeatures] == 1.0f;
      }
      const int lowest = lowest_bit(mask);
      for (int m = 0; m < members; ++m) {
        if (!(mask & (1u << m))) continue;
        float* fp = slots + (first_slot + m) * kMeepleSlotFeatures;
        fp[0] = legal && m == lowest ? 1.0f : 0.0f;
        if (farm) fp[1] = static_cast<float>(lowest + 1) / static_cast<float>(kFarmSides);
      }
    };
    for (int group = 0; group < rt.city_groups; ++group) {
      relabel(rt.city_sides[static_cast<size_t>(group)], 0, kSides, false);
    }
    for (int group = 0; group < rt.road_groups; ++group) {
      relabel(rt.road_sides[static_cast<size_t>(group)], 0, kSides, false);
    }
    for (int group = 0; group < rt.farm_groups; ++group) {
      relabel(rt.farm_halves[static_cast<size_t>(group)], kSides, kFarmSides, true);
    }
  }

  const int frontier_type = frontier_token_type();
  for (int i = 0; i < n; ++i) {
    float* t = token(i);
    if (t[0] == 0.0f) continue;
    const int type = static_cast<int>(t[3]);
    const bool is_tile = !sparse_v2_ && type == kTileToken;
    const bool is_frontier = type == frontier_type;
    if (!is_tile && !is_frontier) continue;
    float* f = t + kVarHeader;
    turn_token_cell(t, static_cast<int>(t[2]) - 1, g, /*anchored=*/true);
    if (is_tile) {
      const int old_rotation = one_hot_rotation(f);
      f[old_rotation] = 0.0f;
      f[CarcassonneState::canonical_rotation(tile_of_token(t), (old_rotation + g) % 4)] = 1.0f;
      turn_blocks(f + kTileSide, kSides, kTileSideDim, g);
      turn_blocks(f + kTileFarm, kFarmSides, kTileFarmDim, 2 * g);
      std::array<float, 6> pairs{};
      std::array<std::array<int, kSides>, kSides> pair_index{};
      int pair = 0;
      for (int a = 0; a < kSides; ++a) {
        for (int c = a + 1; c < kSides; ++c, ++pair) pair_index[static_cast<size_t>(a)][static_cast<size_t>(c)] = pair;
      }
      for (int a = 0; a < kSides; ++a) {
        for (int c = a + 1; c < kSides; ++c) {
          const int ta = (a + g) % kSides;
          const int tc = (c + g) % kSides;
          pairs[static_cast<size_t>(pair_index[static_cast<size_t>(std::min(ta, tc))][static_cast<size_t>(std::max(ta, tc))])] =
              f[kTileSameFeature + pair_index[static_cast<size_t>(a)][static_cast<size_t>(c)]];
        }
      }
      std::copy(pairs.begin(), pairs.end(), f + kTileSameFeature);
    } else {
      turn_blocks(f + kFrontierSide, kSides, kFrontierSideDim, g);
      turn_blocks(f + kFrontierFarm, kFarmSides, 2, 2 * g);
      // Per-rotation entries exist for the rotations below the period of the
      // tile to place; rotation r of it becomes rotation (r + g) % period.
      for (int r = place_stage ? period : 0; r < 4; ++r) {
        if (f[kFrontierFits + r] != 0.0f) {
          throw std::invalid_argument("CarcassonneTokenEncoder: placement marked legal at a rotation that is no action");
        }
      }
      if (place_stage) {
        turn_blocks(f + kFrontierFits, period, 1, g);
        turn_blocks(f + kFrontierOutcome, period, kFrontierOutcomeDim, g);
      }
    }
  }

  for (int k = 0; k < num_action_rows; ++k) {
    float* row = action_rows[k];
    if (row == nullptr) throw std::invalid_argument("CarcassonneTokenEncoder: action row is null");
    std::array<float, kPlaceActionCount> placed;
    std::copy(row, row + kPlaceActionCount, placed.begin());
    std::fill(row, row + kPlaceActionCount, 0.0f);
    for (int cell = 0; cell < kBoardCells; ++cell) {
      for (int r = 0; r < 4; ++r) {
        const float v = placed[static_cast<size_t>(cell * 4 + r)];
        if (v == 0.0f) continue;
        if (!place_stage || r >= period) {
          throw std::invalid_argument("CarcassonneTokenEncoder: action row has weight on a placement that is no action");
        }
        row[turned_cell(cell, g) * 4 + (r + g) % period] = v;
      }
    }
    std::array<float, kSides + kFarmSides> meeples;
    std::copy(row + kMeepleSideActionBase, row + kMeepleCenterAction, meeples.begin());
    std::fill(row + kMeepleSideActionBase, row + kMeepleCenterAction, 0.0f);
    for (int p = 0; p < kSides + kFarmSides; ++p) {
      const float v = meeples[static_cast<size_t>(p)];
      if (v == 0.0f) continue;
      if (!meeple_stage) {
        throw std::invalid_argument("CarcassonneTokenEncoder: action row has weight on a meeple outside the meeple stage");
      }
      const int turned = p < kSides ? (p + g) % kSides : kSides + (p - kSides + 2 * g) % kFarmSides;
      row[kMeepleSideActionBase + canonical_meeple_position(tile, placed_rotation, turned)] += v;
    }
  }
}

void CarcassonneTokenEncoder::apply_sample_symmetry_v3(int g, float* features,
                                                       std::size_t feature_len,
                                                       float* const* action_rows,
                                                       int num_action_rows) const {
  if (g < 0 || g >= kBoardSymmetriesV3) {
    throw std::invalid_argument("CarcassonneTokenEncoder: symmetry out of range");
  }
  const auto dim = static_cast<std::size_t>(var_dim_);
  if (features == nullptr || feature_len == 0 || feature_len % dim != 0) {
    throw std::invalid_argument("CarcassonneTokenEncoder: features are not a whole token encoding");
  }
  if (g == 0) return;
  const int n = static_cast<int>(feature_len / dim);
  if (g >= 4) {
    apply_horizontal_mirror_v3(features, n, dim, action_rows, num_action_rows);
  }
  const int rot_g = g % 4;
  if (rot_g != 0) {
    apply_quarter_turns_v3(rot_g, features, n, dim, action_rows, num_action_rows);
  }
}

}  // namespace board_ai::carcassonne
