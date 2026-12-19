#include "carcassonne_endgame_solver.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "carcassonne_rules.h"
#include "carcassonne_tiles.h"

namespace board_ai::carcassonne {

namespace {

constexpr int kGridDim = 48;
constexpr int kGridCells = kGridDim * kGridDim;
constexpr int kPadOffset = 14;
constexpr std::array<int, kSides> kStep{{-kGridDim, 1, kGridDim, -1}};
constexpr std::array<int, kSides> kDr{{-1, 0, 1, 0}};
constexpr std::array<int, kSides> kDc{{0, 1, 0, -1}};

constexpr int kMaxCities = 256;
constexpr int kMaxRoads = 512;
constexpr int kMaxFarms = 512;
constexpr int kMaxCloisters = 32;

struct Bit128 {
  std::uint64_t w[2]{0, 0};

  void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
  void clear_bit(int idx) { w[idx >> 6] &= ~(1ULL << (idx & 63)); }
  bool test(int idx) const { return ((w[idx >> 6] >> (idx & 63)) & 1ULL) != 0; }
  void or_with(const Bit128& o) {
    w[0] |= o.w[0];
    w[1] |= o.w[1];
  }
  int popcount() const {
    return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]);
  }
};

struct Bit256 {
  std::uint64_t w[4]{0, 0, 0, 0};

  void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
  void clear_bit(int idx) { w[idx >> 6] &= ~(1ULL << (idx & 63)); }
  bool test(int idx) const { return ((w[idx >> 6] >> (idx & 63)) & 1ULL) != 0; }
  void or_with(const Bit256& o) {
    w[0] |= o.w[0];
    w[1] |= o.w[1];
    w[2] |= o.w[2];
    w[3] |= o.w[3];
  }
  int popcount() const {
    return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
           __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
  }
};

struct Bit512 {
  std::uint64_t w[8]{0, 0, 0, 0, 0, 0, 0, 0};

  void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
  void clear_bit(int idx) { w[idx >> 6] &= ~(1ULL << (idx & 63)); }
  bool test(int idx) const { return ((w[idx >> 6] >> (idx & 63)) & 1ULL) != 0; }
};

struct FastGroupGeom {
  std::uint8_t num_sides = 0;
  std::uint8_t canonical_side = 0;
  std::array<std::int8_t, kSides> sides{{-1, -1, -1, -1}};
};

struct FastFarmGeom {
  std::uint8_t conn_count = 0;
  std::uint8_t canonical_fs = 0;
  std::uint8_t adj_city_group_mask = 0;
  std::array<std::int8_t, kFarmSides> conns{{-1, -1, -1, -1, -1, -1, -1, -1}};
};

struct FastTileRot {
  std::uint8_t city_count = 0;
  std::uint8_t road_count = 0;
  std::uint8_t farm_count = 0;
  std::array<std::int8_t, kSides> edge_terrain{};
  std::array<std::int8_t, kSides> side_to_city{{-1, -1, -1, -1}};
  std::array<std::int8_t, kSides> side_to_road{{-1, -1, -1, -1}};
  std::array<std::int8_t, kFarmSides> fs_to_farm{{-1, -1, -1, -1, -1, -1, -1, -1}};
  std::array<FastGroupGeom, kSides> cities{};
  std::array<FastGroupGeom, kSides> roads{};
  std::array<FastFarmGeom, kSides> farms{};
};

struct FastStaticTable {
  std::uint8_t period[kTileTypes]{};
  bool is_shield[kTileTypes]{};
  bool is_chapel[kTileTypes]{};
  std::uint8_t opp_side[kSides]{};
  std::uint8_t opp_fs[kFarmSides]{};
  std::uint8_t fs_edge[kFarmSides]{};
  std::uint8_t opp_edge_p1[kTileTypes][4][kSides]{};
  std::uint8_t fit_rot_mask[256][kTileTypes]{};
  std::uint32_t fit_mask[256]{};
  FastTileRot tr[kTileTypes][4]{};

  // Zobrist random keys.
  std::uint64_t zob_tile[kGridCells][kTileTypes][4]{};
  std::uint64_t zob_meeple[kGridCells][kPlayers][16]{};
  std::uint64_t zob_root_comp[512]{};
  std::uint64_t zob_bag[kTileTypes][16]{};
  std::uint64_t zob_score[kPlayers][512]{};
  std::uint64_t zob_turn[kPlayers][kTileTypes + 1]{};
};

inline std::uint64_t splitmix64_next(std::uint64_t& x) {
  x += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

const FastStaticTable& fast_table() {
  static const FastStaticTable tbl = [] {
    FastStaticTable t{};
    for (int s = 0; s < kSides; ++s) {
      t.opp_side[s] = static_cast<std::uint8_t>(opposite_side(s));
    }
    for (int fs = 0; fs < kFarmSides; ++fs) {
      t.opp_fs[fs] = static_cast<std::uint8_t>(opposite_farmer_side(fs));
      t.fs_edge[fs] = static_cast<std::uint8_t>(farmer_side_edge(fs));
    }
    for (int tile = 0; tile < kTileTypes; ++tile) {
      const auto& def = tile_def(tile);
      t.period[tile] = static_cast<std::uint8_t>(rotation_period(tile));
      t.is_shield[tile] = def.shield;
      t.is_chapel[tile] = def.chapel;
      for (int rot = 0; rot < 4; ++rot) {
        for (int s = 0; s < kSides; ++s) {
          t.opp_edge_p1[tile][rot][s] = static_cast<std::uint8_t>(
              static_cast<int>(edge_terrain_at(tile, rot, opposite_side(s))) + 1);
        }
        auto& dst = t.tr[tile][rot];
        for (int s = 0; s < kSides; ++s) {
          dst.edge_terrain[s] = static_cast<std::int8_t>(edge_terrain_at(tile, rot, s));
        }
        dst.city_count = static_cast<std::uint8_t>(def.city_group_count);
        for (int gi = 0; gi < def.city_group_count; ++gi) {
          auto sides = rotated_group_sides(def.city_groups[static_cast<size_t>(gi)], rot);
          auto& g = dst.cities[static_cast<size_t>(gi)];
          g.num_sides = static_cast<std::uint8_t>(sides.size());
          g.canonical_side = static_cast<std::uint8_t>(
              *std::min_element(sides.begin(), sides.end()));
          for (size_t i = 0; i < sides.size(); ++i) {
            g.sides[i] = static_cast<std::int8_t>(sides[i]);
            dst.side_to_city[static_cast<size_t>(sides[i])] =
                static_cast<std::int8_t>(gi);
          }
        }
        dst.road_count = static_cast<std::uint8_t>(def.road_group_count);
        for (int gi = 0; gi < def.road_group_count; ++gi) {
          auto sides = rotated_group_sides(def.road_groups[static_cast<size_t>(gi)], rot);
          auto& g = dst.roads[static_cast<size_t>(gi)];
          g.num_sides = static_cast<std::uint8_t>(sides.size());
          g.canonical_side = static_cast<std::uint8_t>(
              *std::min_element(sides.begin(), sides.end()));
          for (size_t i = 0; i < sides.size(); ++i) {
            g.sides[i] = static_cast<std::int8_t>(sides[i]);
            dst.side_to_road[static_cast<size_t>(sides[i])] =
                static_cast<std::int8_t>(gi);
          }
        }
        dst.farm_count = static_cast<std::uint8_t>(def.farm_group_count);
        for (int gi = 0; gi < def.farm_group_count; ++gi) {
          const auto& fg = def.farm_groups[static_cast<size_t>(gi)];
          auto conns = rotated_farm_connections(fg, rot);
          auto csides = rotated_farm_city_sides(fg, rot);
          auto& g = dst.farms[static_cast<size_t>(gi)];
          g.conn_count = static_cast<std::uint8_t>(conns.size());
          g.canonical_fs = static_cast<std::uint8_t>(
              *std::min_element(conns.begin(), conns.end()));
          for (size_t i = 0; i < conns.size(); ++i) {
            g.conns[i] = static_cast<std::int8_t>(conns[i]);
            dst.fs_to_farm[static_cast<size_t>(conns[i])] =
                static_cast<std::int8_t>(gi);
          }
          std::uint8_t cmask = 0;
          for (int cs : csides) {
            const int cgi = dst.side_to_city[static_cast<size_t>(cs)];
            if (cgi >= 0) cmask |= static_cast<std::uint8_t>(1u << cgi);
          }
          g.adj_city_group_mask = cmask;
        }
      }
    }
    for (int code = 1; code < 256; ++code) {
      std::uint32_t tmask = 0;
      for (int tile = 0; tile < kTileTypes; ++tile) {
        const int period = t.period[tile];
        std::uint8_t rmask = 0;
        for (int rot = 0; rot < period; ++rot) {
          bool ok = true;
          for (int s = 0; s < kSides; ++s) {
            const int req = ((code >> (2 * s)) & 3) - 1;
            if (req >= 0 && t.tr[tile][rot].edge_terrain[s] != req) {
              ok = false;
              break;
            }
          }
          if (ok) rmask |= static_cast<std::uint8_t>(1u << rot);
        }
        t.fit_rot_mask[code][tile] = rmask;
        if (rmask != 0) tmask |= (1u << static_cast<unsigned>(tile));
      }
      t.fit_mask[code] = tmask;
    }

    std::uint64_t seed = 0xCA4CA550E4D6A3E1ULL;
    for (int c = 0; c < kGridCells; ++c) {
      for (int tile = 0; tile < kTileTypes; ++tile) {
        for (int r = 0; r < 4; ++r) {
          t.zob_tile[c][tile][r] = splitmix64_next(seed);
        }
      }
      for (int p = 0; p < kPlayers; ++p) {
        for (int m = 0; m < 16; ++m) {
          t.zob_meeple[c][p][m] = splitmix64_next(seed);
        }
      }
    }
    for (int i = 0; i < 512; ++i) t.zob_root_comp[i] = splitmix64_next(seed);
    for (int tile = 0; tile < kTileTypes; ++tile) {
      t.zob_bag[tile][0] = 0;
      for (int cnt = 1; cnt < 16; ++cnt) {
        t.zob_bag[tile][cnt] = splitmix64_next(seed);
      }
    }
    for (int p = 0; p < kPlayers; ++p) {
      for (int sc = 0; sc < 512; ++sc) {
        t.zob_score[p][sc] = splitmix64_next(seed);
      }
      for (int tile = 0; tile <= kTileTypes; ++tile) {
        t.zob_turn[p][tile] = splitmix64_next(seed);
      }
    }
    return t;
  }();
  return tbl;
}

struct CityNode {
  std::int16_t parent = 0;
  std::int16_t open_edges = 0;
  std::int16_t single_tiles = 0;
  std::int16_t shields = 0;
  std::int8_t owners[kPlayers]{0, 0};
  bool complete = false;
  Bit128 multi_mask{};
  std::uint64_t meeple_hash = 0;
};

struct RoadNode {
  std::int16_t parent = 0;
  std::int16_t open_edges = 0;
  std::int16_t single_tiles = 0;
  std::int8_t owners[kPlayers]{0, 0};
  bool complete = false;
  Bit128 multi_mask{};
  std::uint64_t meeple_hash = 0;
};

struct FarmNode {
  std::int16_t parent = 0;
  std::int8_t owners[kPlayers]{0, 0};
  Bit256 completed_cities{};
  Bit256 inc_cities{};
};

struct CloisterNode {
  std::int16_t pcell = 0;
  std::int8_t pr = 0;
  std::int8_t pc = 0;
  std::int8_t occ = 0;
  std::int8_t owner = -1;
  std::uint64_t meeple_hash = 0;
};

struct TTEntry {
  std::uint64_t key = 0;
  std::int64_t lower = 0;
  std::int64_t upper = 0;
  std::int16_t score0 = 0;
  std::int16_t score1 = 0;
  std::uint8_t bag_total = 0xFF;
  std::uint8_t cp = 0;
  std::uint8_t tile_or_chance = 0;
  std::uint8_t margin_mode = 0;
};

class TranspositionTable {
 public:
  static constexpr std::size_t kSize = 1u << 16;  // 65,536 entries (2 MB)
  static constexpr std::size_t kMask = kSize - 1;

  TranspositionTable() : entries_(kSize) {}

  const TTEntry* probe(std::uint64_t key, int s0, int s1, int bag_total,
                       int cp, int tile_or_chance, bool margin_mode) const {
    const TTEntry& e = entries_[static_cast<std::size_t>(key) & kMask];
    if (e.key == key && e.bag_total == static_cast<std::uint8_t>(bag_total) &&
        e.score0 == static_cast<std::int16_t>(s0) &&
        e.score1 == static_cast<std::int16_t>(s1) &&
        e.cp == static_cast<std::uint8_t>(cp) &&
        e.tile_or_chance == static_cast<std::uint8_t>(tile_or_chance) &&
        e.margin_mode == static_cast<std::uint8_t>(margin_mode ? 1 : 0)) {
      return &e;
    }
    return nullptr;
  }

  void store(std::uint64_t key, int s0, int s1, int bag_total, int cp,
             int tile_or_chance, bool margin_mode, std::int64_t lower,
             std::int64_t upper) {
    TTEntry& e = entries_[static_cast<std::size_t>(key) & kMask];
    if (e.key == key && e.bag_total == static_cast<std::uint8_t>(bag_total) &&
        e.score0 == static_cast<std::int16_t>(s0) &&
        e.score1 == static_cast<std::int16_t>(s1) &&
        e.cp == static_cast<std::uint8_t>(cp) &&
        e.tile_or_chance == static_cast<std::uint8_t>(tile_or_chance) &&
        e.margin_mode == static_cast<std::uint8_t>(margin_mode ? 1 : 0)) {
      if (lower > e.lower) e.lower = lower;
      if (upper < e.upper) e.upper = upper;
      return;
    }
    e.key = key;
    e.lower = lower;
    e.upper = upper;
    e.score0 = static_cast<std::int16_t>(s0);
    e.score1 = static_cast<std::int16_t>(s1);
    e.bag_total = static_cast<std::uint8_t>(bag_total);
    e.cp = static_cast<std::uint8_t>(cp);
    e.tile_or_chance = static_cast<std::uint8_t>(tile_or_chance);
    e.margin_mode = static_cast<std::uint8_t>(margin_mode ? 1 : 0);
  }

 private:
  std::vector<TTEntry> entries_;
};

template <typename NodeT>
struct NodeUndo {
  std::int16_t idx;
  NodeT old_val;
};

struct NeedCodeUndo {
  std::int16_t pcell;
  std::uint8_t old_code;
};

struct FrameMark {
  int scores[kPlayers];
  std::int8_t meeples[kPlayers];
  int min_r, max_r, min_c, max_c;
  int frontier_count;
  int num_cities;
  int num_roads;
  int num_farms;
  int num_cloisters;
  int next_multi_city_bit;
  int next_multi_road_bit;
  std::uint64_t board_hash;
  Bit256 occ_cities;
  Bit512 occ_roads;
  Bit512 occ_farms;
  std::array<CloisterNode, kMaxCloisters> cloisters;
  int city_undo_top;
  int road_undo_top;
  int farm_undo_top;
  int need_undo_top;
};

class EndgameWorker {
 public:
  EndgameWorker(const FastStaticTable& tbl, int perspective, bool tie_as_draw,
                bool margin_mode, const std::atomic<bool>* stop_flag,
                std::atomic<std::int64_t>* global_nodes,
                std::int64_t node_budget,
                std::chrono::steady_clock::time_point deadline,
                bool has_deadline)
      : tbl_(tbl),
        perspective_(perspective),
        tie_as_draw_(tie_as_draw),
        margin_mode_(margin_mode),
        stop_flag_(stop_flag),
        global_nodes_(global_nodes),
        node_budget_(node_budget),
        deadline_(deadline),
        has_deadline_(has_deadline) {
    grid_tile_.fill(static_cast<std::int8_t>(kNoTile));
    grid_rot_.fill(0);
    need_code_.fill(0);
  }

  // Copy board state (excluding 2MB TT) for spawning worker threads cleanly.
  void copy_root_state_from(const EndgameWorker& src) {
    scores_[0] = src.scores_[0];
    scores_[1] = src.scores_[1];
    meeples_[0] = src.meeples_[0];
    meeples_[1] = src.meeples_[1];
    bag_counts_ = src.bag_counts_;
    bag_total_ = src.bag_total_;
    bag_hash_ = src.bag_hash_;
    board_hash_ = src.board_hash_;
    min_r_ = src.min_r_;
    max_r_ = src.max_r_;
    min_c_ = src.min_c_;
    max_c_ = src.max_c_;
    grid_tile_ = src.grid_tile_;
    grid_rot_ = src.grid_rot_;
    need_code_ = src.need_code_;
    frontier_count_ = src.frontier_count_;
    std::memcpy(frontier_list_.data(), src.frontier_list_.data(),
                static_cast<std::size_t>(frontier_count_) * sizeof(std::int16_t));
    num_cities_ = src.num_cities_;
    num_roads_ = src.num_roads_;
    num_farms_ = src.num_farms_;
    num_cloisters_ = src.num_cloisters_;
    next_multi_city_bit_ = src.next_multi_city_bit_;
    next_multi_road_bit_ = src.next_multi_road_bit_;
    std::memcpy(cities_.data(), src.cities_.data(),
                static_cast<std::size_t>(num_cities_) * sizeof(CityNode));
    std::memcpy(roads_.data(), src.roads_.data(),
                static_cast<std::size_t>(num_roads_) * sizeof(RoadNode));
    std::memcpy(farms_.data(), src.farms_.data(),
                static_cast<std::size_t>(num_farms_) * sizeof(FarmNode));
    cloisters_ = src.cloisters_;
    occ_cities_ = src.occ_cities_;
    occ_roads_ = src.occ_roads_;
    occ_farms_ = src.occ_farms_;
    cell_city_id_ = src.cell_city_id_;
    cell_road_id_ = src.cell_road_id_;
    cell_farm_id_ = src.cell_farm_id_;
  }

  void init_from_state(const CarcassonneState& s) {
    scores_[0] = s.scores[0];
    scores_[1] = s.scores[1];
    meeples_[0] = s.meeples_remaining[0];
    meeples_[1] = s.meeples_remaining[1];
    bag_counts_ = s.bag_counts;
    bag_total_ = 0;
    bag_hash_ = 0;
    for (int t = 0; t < kTileTypes; ++t) {
      const int cnt = std::max(0, bag_counts_[static_cast<size_t>(t)]);
      bag_counts_[static_cast<size_t>(t)] = cnt;
      bag_total_ += cnt;
      if (cnt > 0 && cnt < 16) bag_hash_ ^= tbl_.zob_bag[t][cnt];
    }

    grid_tile_.fill(static_cast<std::int8_t>(kNoTile));
    grid_rot_.fill(0);
    need_code_.fill(0);
    min_r_ = kGridDim;
    max_r_ = -1;
    min_c_ = kGridDim;
    max_c_ = -1;
    frontier_count_ = 0;
    num_cities_ = 0;
    num_roads_ = 0;
    num_farms_ = 0;
    num_cloisters_ = 0;
    next_multi_city_bit_ = 0;
    next_multi_road_bit_ = 0;
    board_hash_ = 0;
    occ_cities_ = Bit256{};
    occ_roads_ = Bit512{};
    occ_farms_ = Bit512{};
    city_undo_top_ = 0;
    road_undo_top_ = 0;
    farm_undo_top_ = 0;
    need_undo_top_ = 0;

    const int omit_cell =
        (s.stage == kStageMeeple && s.last_row >= 0 && s.last_col >= 0)
            ? s.index(s.last_row, s.last_col)
            : -1;

    for (int row = 0; row < kBoardRows; ++row) {
      for (int col = 0; col < kBoardCols; ++col) {
        const int cell = s.index(row, col);
        if (cell == omit_cell) continue;
        const int tile = s.board_tile[static_cast<size_t>(cell)];
        if (tile == kNoTile) continue;
        const int rot = s.board_rotation[static_cast<size_t>(cell)];
        place_tile_only(row + kPadOffset, col + kPadOffset, tile, rot,
                        /*record_undo=*/false, 0, 0, 0);
      }
    }

    // Mark already-completed root features (open_edges == 0) before placing
    // existing root meeples or the pending stage-1 tile.
    for (int cid = 0; cid < num_cities_; ++cid) {
      if (cities_[cid].parent == cid && cities_[cid].open_edges == 0) {
        cities_[cid].complete = true;
      }
    }
    for (int rid = 0; rid < num_roads_; ++rid) {
      if (roads_[rid].parent == rid && roads_[rid].open_edges == 0) {
        roads_[rid].complete = true;
      }
    }

    // Attach existing meeples on the board (excluding omit_cell).
    for (int row = 0; row < kBoardRows; ++row) {
      for (int col = 0; col < kBoardCols; ++col) {
        const int cell = s.index(row, col);
        if (cell == omit_cell) continue;
        const int tile = s.board_tile[static_cast<size_t>(cell)];
        if (tile == kNoTile) continue;
        const int owner = s.board_meeple_owner[static_cast<size_t>(cell)];
        if (owner < 0 || owner >= kPlayers) continue;
        const int pos = s.board_meeple_pos[static_cast<size_t>(cell)];
        const int rot = s.board_rotation[static_cast<size_t>(cell)];
        const int pcell = (row + kPadOffset) * kGridDim + (col + kPadOffset);
        const auto& tr = tbl_.tr[tile][rot];
        if (pos >= 0 && pos < kSides) {
          if (tr.side_to_city[static_cast<size_t>(pos)] >= 0) {
            const int gi = tr.side_to_city[static_cast<size_t>(pos)];
            const int r = find_city(cell_city_id_[pcell][gi]);
            if (!cities_[r].complete) {
              cities_[r].owners[owner] += 1;
              occ_cities_.set(r);
            }
          } else if (tr.side_to_road[static_cast<size_t>(pos)] >= 0) {
            const int gi = tr.side_to_road[static_cast<size_t>(pos)];
            const int r = find_road(cell_road_id_[pcell][gi]);
            if (!roads_[r].complete) {
              roads_[r].owners[owner] += 1;
              occ_roads_.set(r);
            }
          }
        } else if (pos >= kSides && pos < kSides + kFarmSides) {
          const int fs = pos - kSides;
          const int gi = tr.fs_to_farm[static_cast<size_t>(fs)];
          if (gi >= 0) {
            const int r = find_farm(cell_farm_id_[pcell][gi]);
            farms_[r].owners[owner] += 1;
            occ_farms_.set(r);
          }
        } else if (pos == kMeepleCenterPos) {
          for (int ci = 0; ci < num_cloisters_; ++ci) {
            if (cloisters_[static_cast<size_t>(ci)].pcell == pcell &&
                cloisters_[static_cast<size_t>(ci)].occ < 9) {
              cloisters_[static_cast<size_t>(ci)].owner =
                  static_cast<std::int8_t>(owner);
              break;
            }
          }
        }
      }
    }

    // Assign root meeple hashes so feature completions during search update
    // Zobrist state cleanly when root meeples are returned.
    int comp_hash_idx = 1;
    for (int cid = 0; cid < num_cities_; ++cid) {
      if (cities_[cid].parent == cid &&
          (cities_[cid].owners[0] > 0 || cities_[cid].owners[1] > 0)) {
        const std::uint64_t h = tbl_.zob_root_comp[comp_hash_idx++ & 511];
        cities_[cid].meeple_hash = h;
        board_hash_ ^= h;
      }
    }
    for (int rid = 0; rid < num_roads_; ++rid) {
      if (roads_[rid].parent == rid &&
          (roads_[rid].owners[0] > 0 || roads_[rid].owners[1] > 0)) {
        const std::uint64_t h = tbl_.zob_root_comp[comp_hash_idx++ & 511];
        roads_[rid].meeple_hash = h;
        board_hash_ ^= h;
      }
    }
    for (int ci = 0; ci < num_cloisters_; ++ci) {
      if (cloisters_[static_cast<size_t>(ci)].owner >= 0) {
        const std::uint64_t h = tbl_.zob_root_comp[comp_hash_idx++ & 511];
        cloisters_[static_cast<size_t>(ci)].meeple_hash = h;
        board_hash_ ^= h;
      }
    }

    // Rebuild frontier_list_ in deterministic row-major order without duplicates.
    rebuild_frontier();

    // If root is at kStageMeeple, place the just-placed tile now (before
    // resolving completed features, matching CarcassonneRules).
    if (omit_cell >= 0) {
      const int tile = s.board_tile[static_cast<size_t>(omit_cell)];
      const int rot = s.board_rotation[static_cast<size_t>(omit_cell)];
      place_tile_only(s.last_row + kPadOffset, s.last_col + kPadOffset, tile,
                      rot, /*record_undo=*/false, 0, 0, 0);
      rebuild_frontier();
    }
  }

  int find_city(int x) const {
    while (cities_[x].parent != x) x = cities_[x].parent;
    return x;
  }
  int find_road(int x) const {
    while (roads_[x].parent != x) x = roads_[x].parent;
    return x;
  }
  int find_farm(int x) const {
    while (farms_[x].parent != x) x = farms_[x].parent;
    return x;
  }

  FrameMark save_frame() const {
    FrameMark m;
    m.scores[0] = scores_[0];
    m.scores[1] = scores_[1];
    m.meeples[0] = meeples_[0];
    m.meeples[1] = meeples_[1];
    m.min_r = min_r_;
    m.max_r = max_r_;
    m.min_c = min_c_;
    m.max_c = max_c_;
    m.frontier_count = frontier_count_;
    m.num_cities = num_cities_;
    m.num_roads = num_roads_;
    m.num_farms = num_farms_;
    m.num_cloisters = num_cloisters_;
    m.next_multi_city_bit = next_multi_city_bit_;
    m.next_multi_road_bit = next_multi_road_bit_;
    m.board_hash = board_hash_;
    m.occ_cities = occ_cities_;
    m.occ_roads = occ_roads_;
    m.occ_farms = occ_farms_;
    m.cloisters = cloisters_;
    m.city_undo_top = city_undo_top_;
    m.road_undo_top = road_undo_top_;
    m.farm_undo_top = farm_undo_top_;
    m.need_undo_top = need_undo_top_;
    return m;
  }

  void restore_frame(const FrameMark& m, int placed_pcell = -1) {
    if (placed_pcell >= 0) {
      grid_tile_[static_cast<size_t>(placed_pcell)] =
          static_cast<std::int8_t>(kNoTile);
      grid_rot_[static_cast<size_t>(placed_pcell)] = 0;
    }
    for (int i = need_undo_top_ - 1; i >= m.need_undo_top; --i) {
      const auto& u = need_undo_[static_cast<size_t>(i)];
      need_code_[static_cast<size_t>(u.pcell)] = u.old_code;
    }
    need_undo_top_ = m.need_undo_top;

    for (int i = city_undo_top_ - 1; i >= m.city_undo_top; --i) {
      const auto& u = city_undo_[static_cast<size_t>(i)];
      cities_[u.idx] = u.old_val;
    }
    city_undo_top_ = m.city_undo_top;

    for (int i = road_undo_top_ - 1; i >= m.road_undo_top; --i) {
      const auto& u = road_undo_[static_cast<size_t>(i)];
      roads_[u.idx] = u.old_val;
    }
    road_undo_top_ = m.road_undo_top;

    for (int i = farm_undo_top_ - 1; i >= m.farm_undo_top; --i) {
      const auto& u = farm_undo_[static_cast<size_t>(i)];
      farms_[u.idx] = u.old_val;
    }
    farm_undo_top_ = m.farm_undo_top;

    scores_[0] = m.scores[0];
    scores_[1] = m.scores[1];
    meeples_[0] = m.meeples[0];
    meeples_[1] = m.meeples[1];
    min_r_ = m.min_r;
    max_r_ = m.max_r;
    min_c_ = m.min_c;
    max_c_ = m.max_c;
    frontier_count_ = m.frontier_count;
    num_cities_ = m.num_cities;
    num_roads_ = m.num_roads;
    num_farms_ = m.num_farms;
    num_cloisters_ = m.num_cloisters;
    next_multi_city_bit_ = m.next_multi_city_bit;
    next_multi_road_bit_ = m.next_multi_road_bit;
    board_hash_ = m.board_hash;
    occ_cities_ = m.occ_cities;
    occ_roads_ = m.occ_roads;
    occ_farms_ = m.occ_farms;
    cloisters_ = m.cloisters;
  }

  void place_tile_only(int pr, int pc, int tile, int rot, bool record_undo,
                       int old_cities, int old_roads, int old_farms) {
    const int pcell = pr * kGridDim + pc;
    grid_tile_[static_cast<size_t>(pcell)] = static_cast<std::int8_t>(tile);
    grid_rot_[static_cast<size_t>(pcell)] = static_cast<std::int8_t>(rot);
    board_hash_ ^= tbl_.zob_tile[pcell][tile][rot];

    if (max_r_ < 0) {
      min_r_ = max_r_ = pr;
      min_c_ = max_c_ = pc;
    } else {
      if (pr < min_r_) min_r_ = pr;
      if (pr > max_r_) max_r_ = pr;
      if (pc < min_c_) min_c_ = pc;
      if (pc > max_c_) max_c_ = pc;
    }

    const auto& tr = tbl_.tr[tile][rot];

    // Update neighbor need_code and frontier_list.
    if (record_undo) {
      for (int s = 0; s < kSides; ++s) {
        const int ncell = pcell + kStep[static_cast<size_t>(s)];
        if (grid_tile_[static_cast<size_t>(ncell)] != kNoTile) continue;
        const std::uint8_t old_code = need_code_[static_cast<size_t>(ncell)];
        need_undo_[static_cast<size_t>(need_undo_top_++)] = {
            static_cast<std::int16_t>(ncell), old_code};
        const int opp = tbl_.opp_side[s];
        const std::uint8_t bits = static_cast<std::uint8_t>(
            (static_cast<int>(tr.edge_terrain[static_cast<size_t>(s)]) + 1)
            << (2 * opp));
        need_code_[static_cast<size_t>(ncell)] =
            static_cast<std::uint8_t>(old_code | bits);
        if (old_code == 0) {
          frontier_list_[static_cast<size_t>(frontier_count_++)] =
              static_cast<std::int16_t>(ncell);
        }
      }
    }

    // 1. Cities
    int mcity_bit = -1;
    if (tr.city_count >= 2) {
      mcity_bit = next_multi_city_bit_++ & 127;
    }
    for (int gi = 0; gi < tr.city_count; ++gi) {
      const auto& grp = tr.cities[static_cast<size_t>(gi)];
      const int cid = num_cities_++;
      CityNode& cn = cities_[cid];
      cn.parent = static_cast<std::int16_t>(cid);
      cn.open_edges = grp.num_sides;
      cn.single_tiles = (tr.city_count == 1) ? 1 : 0;
      cn.shields = tbl_.is_shield[tile] ? 1 : 0;
      cn.owners[0] = 0;
      cn.owners[1] = 0;
      cn.complete = false;
      cn.multi_mask = Bit128{};
      if (mcity_bit >= 0) cn.multi_mask.set(mcity_bit);
      cn.meeple_hash = 0;
      cell_city_id_[pcell][gi] = static_cast<std::int16_t>(cid);

      for (int i = 0; i < grp.num_sides; ++i) {
        const int s = grp.sides[static_cast<size_t>(i)];
        const int ncell = pcell + kStep[static_cast<size_t>(s)];
        const int ntile = grid_tile_[static_cast<size_t>(ncell)];
        if (ntile == kNoTile) continue;
        const int nrot = grid_rot_[static_cast<size_t>(ncell)];
        const int opp = tbl_.opp_side[s];
        const int ngi = tbl_.tr[ntile][nrot].side_to_city[opp];
        if (ngi >= 0) {
          union_city(cid, cell_city_id_[ncell][ngi], record_undo, old_cities);
        }
      }
    }

    // 2. Roads
    int mroad_bit = -1;
    if (tr.road_count >= 2) {
      mroad_bit = next_multi_road_bit_++ & 127;
    }
    for (int gi = 0; gi < tr.road_count; ++gi) {
      const auto& grp = tr.roads[static_cast<size_t>(gi)];
      const int rid = num_roads_++;
      RoadNode& rn = roads_[rid];
      rn.parent = static_cast<std::int16_t>(rid);
      rn.open_edges = grp.num_sides;
      rn.single_tiles = (tr.road_count == 1) ? 1 : 0;
      rn.owners[0] = 0;
      rn.owners[1] = 0;
      rn.complete = false;
      rn.multi_mask = Bit128{};
      if (mroad_bit >= 0) rn.multi_mask.set(mroad_bit);
      rn.meeple_hash = 0;
      cell_road_id_[pcell][gi] = static_cast<std::int16_t>(rid);

      for (int i = 0; i < grp.num_sides; ++i) {
        const int s = grp.sides[static_cast<size_t>(i)];
        const int ncell = pcell + kStep[static_cast<size_t>(s)];
        const int ntile = grid_tile_[static_cast<size_t>(ncell)];
        if (ntile == kNoTile) continue;
        const int nrot = grid_rot_[static_cast<size_t>(ncell)];
        const int opp = tbl_.opp_side[s];
        const int ngi = tbl_.tr[ntile][nrot].side_to_road[opp];
        if (ngi >= 0) {
          union_road(rid, cell_road_id_[ncell][ngi], record_undo, old_roads);
        }
      }
    }

    // 3. Farms
    for (int gi = 0; gi < tr.farm_count; ++gi) {
      const auto& grp = tr.farms[static_cast<size_t>(gi)];
      const int fid = num_farms_++;
      FarmNode& fn = farms_[fid];
      fn.parent = static_cast<std::int16_t>(fid);
      fn.owners[0] = 0;
      fn.owners[1] = 0;
      fn.completed_cities = Bit256{};
      fn.inc_cities = Bit256{};
      unsigned cmask = grp.adj_city_group_mask;
      while (cmask != 0) {
        const int cgi = __builtin_ctz(cmask);
        cmask &= cmask - 1;
        fn.inc_cities.set(cell_city_id_[pcell][cgi]);
      }
      cell_farm_id_[pcell][gi] = static_cast<std::int16_t>(fid);

      for (int i = 0; i < grp.conn_count; ++i) {
        const int fs = grp.conns[static_cast<size_t>(i)];
        const int edge = tbl_.fs_edge[fs];
        const int ncell = pcell + kStep[static_cast<size_t>(edge)];
        const int ntile = grid_tile_[static_cast<size_t>(ncell)];
        if (ntile == kNoTile) continue;
        const int nrot = grid_rot_[static_cast<size_t>(ncell)];
        const int opp_fs = tbl_.opp_fs[fs];
        const int ngi = tbl_.tr[ntile][nrot].fs_to_farm[opp_fs];
        if (ngi >= 0) {
          union_farm(fid, cell_farm_id_[ncell][ngi], record_undo, old_farms);
        }
      }
    }

    // 4. Cloisters
    for (int ci = 0; ci < num_cloisters_; ++ci) {
      auto& cl = cloisters_[static_cast<size_t>(ci)];
      if (std::abs(pr - static_cast<int>(cl.pr)) <= 1 &&
          std::abs(pc - static_cast<int>(cl.pc)) <= 1) {
        cl.occ = static_cast<std::int8_t>(cl.occ + 1);
      }
    }
    if (tbl_.is_chapel[tile] && num_cloisters_ < kMaxCloisters) {
      int occ = 0;
      for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
          if (grid_tile_[static_cast<size_t>((pr + dr) * kGridDim + (pc + dc))] !=
              kNoTile) {
            ++occ;
          }
        }
      }
      cloisters_[static_cast<size_t>(num_cloisters_++)] = {
          static_cast<std::int16_t>(pcell),
          static_cast<std::int8_t>(pr),
          static_cast<std::int8_t>(pc),
          static_cast<std::int8_t>(occ),
          static_cast<std::int8_t>(-1),
          0ULL};
    }
  }

  void apply_meeple_and_resolve(int pr, int pc, int tile, int rot, int cp,
                                ActionId m_action, bool record_undo,
                                int old_cities, int old_roads, int old_farms) {
    const int pcell = pr * kGridDim + pc;
    const auto& tr = tbl_.tr[tile][rot];

    if (m_action != kMeeplePassAction) {
      meeples_[cp] = static_cast<std::int8_t>(meeples_[cp] - 1);
      if (m_action >= kMeepleSideActionBase &&
          m_action < kMeepleSideActionBase + kSides) {
        const int side = static_cast<int>(m_action - kMeepleSideActionBase);
        const std::uint64_t mh = tbl_.zob_meeple[pcell][cp][side];
        if (tr.side_to_city[static_cast<size_t>(side)] >= 0) {
          const int gi = tr.side_to_city[static_cast<size_t>(side)];
          const int r = find_city(cell_city_id_[pcell][gi]);
          save_city_if_needed(r, record_undo, old_cities);
          cities_[r].owners[cp] += 1;
          cities_[r].meeple_hash ^= mh;
          board_hash_ ^= mh;
          occ_cities_.set(r);
        } else {
          const int gi = tr.side_to_road[static_cast<size_t>(side)];
          const int r = find_road(cell_road_id_[pcell][gi]);
          save_road_if_needed(r, record_undo, old_roads);
          roads_[r].owners[cp] += 1;
          roads_[r].meeple_hash ^= mh;
          board_hash_ ^= mh;
          occ_roads_.set(r);
        }
      } else if (m_action >= kMeepleFarmActionBase &&
                 m_action < kMeepleFarmActionBase + kFarmSides) {
        const int fs = static_cast<int>(m_action - kMeepleFarmActionBase);
        const std::uint64_t mh = tbl_.zob_meeple[pcell][cp][4 + fs];
        const int gi = tr.fs_to_farm[static_cast<size_t>(fs)];
        const int r = find_farm(cell_farm_id_[pcell][gi]);
        save_farm_if_needed(r, record_undo, old_farms);
        farms_[r].owners[cp] += 1;
        board_hash_ ^= mh;
        occ_farms_.set(r);
      } else if (m_action == kMeepleCenterAction) {
        const std::uint64_t mh = tbl_.zob_meeple[pcell][cp][12];
        for (int ci = num_cloisters_ - 1; ci >= 0; --ci) {
          if (cloisters_[static_cast<size_t>(ci)].pcell == pcell) {
            cloisters_[static_cast<size_t>(ci)].owner =
                static_cast<std::int8_t>(cp);
            cloisters_[static_cast<size_t>(ci)].meeple_hash = mh;
            board_hash_ ^= mh;
            break;
          }
        }
      }
    }

    // Resolve completed cities on pcell.
    int seen_city[kSides]{-1, -1, -1, -1};
    int seen_city_n = 0;
    for (int gi = 0; gi < tr.city_count; ++gi) {
      const int r = find_city(cell_city_id_[pcell][gi]);
      bool dup = false;
      for (int i = 0; i < seen_city_n; ++i) {
        if (seen_city[i] == r) dup = true;
      }
      if (dup) continue;
      seen_city[seen_city_n++] = r;
      if (cities_[r].open_edges == 0 && !cities_[r].complete) {
        save_city_if_needed(r, record_undo, old_cities);
        CityNode& cn = cities_[r];
        cn.complete = true;
        const int tiles = cn.single_tiles + cn.multi_mask.popcount();
        const int pts = 2 * (tiles + cn.shields);
        award_majority(cn.owners[0], cn.owners[1], pts);
        meeples_[0] = static_cast<std::int8_t>(meeples_[0] + cn.owners[0]);
        meeples_[1] = static_cast<std::int8_t>(meeples_[1] + cn.owners[1]);
        cn.owners[0] = 0;
        cn.owners[1] = 0;
        board_hash_ ^= cn.meeple_hash;
        cn.meeple_hash = 0;
        occ_cities_.clear_bit(r);
      }
    }

    // Resolve completed roads on pcell.
    int seen_road[kSides]{-1, -1, -1, -1};
    int seen_road_n = 0;
    for (int gi = 0; gi < tr.road_count; ++gi) {
      const int r = find_road(cell_road_id_[pcell][gi]);
      bool dup = false;
      for (int i = 0; i < seen_road_n; ++i) {
        if (seen_road[i] == r) dup = true;
      }
      if (dup) continue;
      seen_road[seen_road_n++] = r;
      if (roads_[r].open_edges == 0 && !roads_[r].complete) {
        save_road_if_needed(r, record_undo, old_roads);
        RoadNode& rn = roads_[r];
        rn.complete = true;
        const int pts = rn.single_tiles + rn.multi_mask.popcount();
        award_majority(rn.owners[0], rn.owners[1], pts);
        meeples_[0] = static_cast<std::int8_t>(meeples_[0] + rn.owners[0]);
        meeples_[1] = static_cast<std::int8_t>(meeples_[1] + rn.owners[1]);
        rn.owners[0] = 0;
        rn.owners[1] = 0;
        board_hash_ ^= rn.meeple_hash;
        rn.meeple_hash = 0;
        occ_roads_.clear_bit(r);
      }
    }

    // Resolve completed cloisters in 3x3 around (pr, pc).
    for (int ci = 0; ci < num_cloisters_; ++ci) {
      auto& cl = cloisters_[static_cast<size_t>(ci)];
      if (cl.owner >= 0 && cl.occ == 9 &&
          std::abs(pr - static_cast<int>(cl.pr)) <= 1 &&
          std::abs(pc - static_cast<int>(cl.pc)) <= 1) {
        const int owner = cl.owner;
        scores_[owner] += 9;
        meeples_[owner] = static_cast<std::int8_t>(meeples_[owner] + 1);
        board_hash_ ^= cl.meeple_hash;
        cl.meeple_hash = 0;
        cl.owner = -1;
      }
    }
  }

  // O(occupied_features) exact final scoring without mutating DSU.
  void compute_final_scores_fast(int out_scores[kPlayers]) const {
    int s0 = scores_[0];
    int s1 = scores_[1];

    // 1. Occupied incomplete cities.
    for (int w = 0; w < 4; ++w) {
      std::uint64_t mask = occ_cities_.w[w];
      while (mask != 0) {
        const int bit = __builtin_ctzll(mask);
        mask &= mask - 1;
        const int r = (w << 6) + bit;
        const CityNode& cn = cities_[r];
        if (cn.complete) continue;
        const int pts = cn.single_tiles + cn.multi_mask.popcount() + cn.shields;
        const int o0 = cn.owners[0];
        const int o1 = cn.owners[1];
        if (o0 > 0 || o1 > 0) {
          if (o0 >= o1) s0 += pts;
          if (o1 >= o0) s1 += pts;
        }
      }
    }

    // 2. Occupied incomplete roads.
    for (int w = 0; w < 8; ++w) {
      std::uint64_t mask = occ_roads_.w[w];
      while (mask != 0) {
        const int bit = __builtin_ctzll(mask);
        mask &= mask - 1;
        const int r = (w << 6) + bit;
        const RoadNode& rn = roads_[r];
        if (rn.complete) continue;
        const int pts = rn.single_tiles + rn.multi_mask.popcount();
        const int o0 = rn.owners[0];
        const int o1 = rn.owners[1];
        if (o0 > 0 || o1 > 0) {
          if (o0 >= o1) s0 += pts;
          if (o1 >= o0) s1 += pts;
        }
      }
    }

    // 3. Occupied incomplete cloisters.
    for (int ci = 0; ci < num_cloisters_; ++ci) {
      const auto& cl = cloisters_[static_cast<size_t>(ci)];
      if (cl.owner >= 0 && cl.occ < 9) {
        if (cl.owner == 0) s0 += cl.occ;
        else s1 += cl.occ;
      }
    }

    // 4. Occupied farms: 3 * distinct completed adjacent cities.
    for (int w = 0; w < 8; ++w) {
      std::uint64_t mask = occ_farms_.w[w];
      while (mask != 0) {
        const int bit = __builtin_ctzll(mask);
        mask &= mask - 1;
        const int r = (w << 6) + bit;
        const FarmNode& fn = farms_[r];
        const int o0 = fn.owners[0];
        const int o1 = fn.owners[1];
        if (o0 <= 0 && o1 <= 0) continue;
        Bit256 seen_roots{};
        for (int cw = 0; cw < 4; ++cw) {
          std::uint64_t cm = fn.inc_cities.w[cw];
          while (cm != 0) {
            const int cb = __builtin_ctzll(cm);
            cm &= cm - 1;
            const int cid = (cw << 6) + cb;
            const int croot = find_city(cid);
            if (cities_[croot].complete) {
              seen_roots.set(croot);
            }
          }
        }
        const int pts = 3 * seen_roots.popcount();
        if (pts > 0) {
          if (o0 >= o1) s0 += pts;
          if (o1 >= o0) s1 += pts;
        }
      }
    }

    out_scores[0] = s0;
    out_scores[1] = s1;
  }

  static std::int64_t floor_div_i64(std::int64_t a, std::int64_t b) {
    std::int64_t q = a / b;
    if ((a % b) < 0) --q;
    return q;
  }

  static std::int64_t ceil_div_i64(std::int64_t a, std::int64_t b) {
    std::int64_t q = a / b;
    if ((a % b) > 0) ++q;
    return q;
  }

  void flush_pending_nodes() {
    if (pending_nodes_ > 0 && global_nodes_ != nullptr) {
      global_nodes_->fetch_add(pending_nodes_, std::memory_order_relaxed);
      pending_nodes_ = 0;
    }
  }

  bool check_abort() {
    if (aborted_) return true;
    ++local_nodes_;
    if (++pending_nodes_ >= 4096) {
      flush_pending_nodes();
      if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
        aborted_ = true;
        return true;
      }
      if (node_budget_ > 0 && global_nodes_ != nullptr &&
          global_nodes_->load(std::memory_order_relaxed) >= node_budget_) {
        aborted_ = true;
        return true;
      }
      if (has_deadline_ && std::chrono::steady_clock::now() >= deadline_) {
        aborted_ = true;
        return true;
      }
    }
    return false;
  }

  bool in_play_bounds(int pr, int pc, bool raw_root_coords) const {
    if (raw_root_coords) {
      const int r = pr - kPadOffset;
      const int c = pc - kPadOffset;
      return r >= 0 && r < kBoardRows && c >= 0 && c < kBoardCols;
    }
    const int occ_r = max_r_ - min_r_ + 1;
    const int occ_c = max_c_ - min_c_ + 1;
    const int c_min_r = (kBoardRows - occ_r + 1) / 2;
    const int c_min_c = (kBoardCols - occ_c + 1) / 2;
    const int r = c_min_r + (pr - min_r_);
    const int c = c_min_c + (pc - min_c_);
    return r >= 0 && r < kBoardRows && c >= 0 && c < kBoardCols;
  }

  std::uint32_t any_fit_bag_mask(bool raw_root_coords) const {
    std::uint32_t bag_mask = 0;
    for (int t = 0; t < kTileTypes; ++t) {
      if (bag_counts_[static_cast<size_t>(t)] > 0) {
        bag_mask |= (1u << static_cast<unsigned>(t));
      }
    }
    if (bag_mask == 0) return 0;
    std::uint32_t any_fit = 0;
    for (int i = 0; i < frontier_count_; ++i) {
      const int pcell = frontier_list_[static_cast<size_t>(i)];
      if (grid_tile_[static_cast<size_t>(pcell)] != kNoTile) continue;
      const int pr = pcell / kGridDim;
      const int pc = pcell % kGridDim;
      if (!in_play_bounds(pr, pc, raw_root_coords)) continue;
      any_fit |= tbl_.fit_mask[need_code_[static_cast<size_t>(pcell)]];
      if ((any_fit & bag_mask) == bag_mask) break;
    }
    return any_fit & bag_mask;
  }

  std::int64_t terminal_value(std::int64_t scale) {
    ++leaves_;
    int fs[kPlayers];
    compute_final_scores_fast(fs);
    const int diff = fs[perspective_] - fs[1 - perspective_];
    if (margin_mode_) {
      return static_cast<std::int64_t>(diff) * scale;
    }
    if (diff > 0) return scale;
    if (diff < 0) return 0;
    if (tie_as_draw_) return scale >> 1;
    return (perspective_ == 1) ? scale : 0;
  }

  std::uint64_t make_tt_key() const {
    std::uint64_t h = board_hash_ ^ bag_hash_;
    h ^= (static_cast<std::uint64_t>(meeples_[0] & 15) << 40);
    h ^= (static_cast<std::uint64_t>(meeples_[1] & 15) << 44);
    return h;
  }

  void pop_bag_tile(int t) {
    const int old_c = bag_counts_[static_cast<size_t>(t)];
    const int new_c = old_c - 1;
    if (old_c > 0 && old_c < 16) bag_hash_ ^= tbl_.zob_bag[t][old_c];
    if (new_c > 0 && new_c < 16) bag_hash_ ^= tbl_.zob_bag[t][new_c];
    bag_counts_[static_cast<size_t>(t)] = new_c;
    --bag_total_;
  }

  void push_bag_tile(int t) {
    const int old_c = bag_counts_[static_cast<size_t>(t)];
    const int new_c = old_c + 1;
    if (old_c > 0 && old_c < 16) bag_hash_ ^= tbl_.zob_bag[t][old_c];
    if (new_c > 0 && new_c < 16) bag_hash_ ^= tbl_.zob_bag[t][new_c];
    bag_counts_[static_cast<size_t>(t)] = new_c;
    ++bag_total_;
  }

  int score_placement_heuristic(int pcell, int tile, int rot, int cp) const {
    const auto& tr = tbl_.tr[tile][rot];
    const int opp_p = 1 - cp;
    int score = 0;
    for (int s = 0; s < kSides; ++s) {
      const int ncell = pcell + kStep[static_cast<size_t>(s)];
      const int ntile = grid_tile_[static_cast<size_t>(ncell)];
      if (ntile == kNoTile) continue;
      score += 4;
      const int nrot = grid_rot_[static_cast<size_t>(ncell)];
      const int opp_s = tbl_.opp_side[s];
      const int et = tr.edge_terrain[static_cast<size_t>(s)];
      if (et == kCity) {
        const int ngi = tbl_.tr[ntile][nrot].side_to_city[opp_s];
        if (ngi >= 0) {
          const int r = find_city(cell_city_id_[ncell][ngi]);
          const CityNode& cn = cities_[r];
          const int sz = cn.single_tiles + cn.multi_mask.popcount() + cn.shields;
          const int my_m = cn.owners[cp];
          const int op_m = cn.owners[opp_p];
          if (cn.open_edges <= 2) {
            if (my_m > 0 && my_m >= op_m) score += 40 + 6 * sz;
            else if (my_m == 0 && op_m == 0 && meeples_[cp] > 0) score += 32 + 5 * sz;
            else if (op_m > my_m) score -= 12 * sz;
          } else {
            if (my_m > op_m) score += 12 + 2 * sz;
            else if (op_m > my_m && tr.cities[tr.side_to_city[s]].num_sides == 1) {
              // Possible cap/block or merge.
              score += 4;
            }
          }
        }
      } else if (et == kRoad) {
        const int ngi = tbl_.tr[ntile][nrot].side_to_road[opp_s];
        if (ngi >= 0) {
          const int r = find_road(cell_road_id_[ncell][ngi]);
          const RoadNode& rn = roads_[r];
          const int sz = rn.single_tiles + rn.multi_mask.popcount();
          if (rn.owners[cp] > 0 && rn.owners[cp] >= rn.owners[opp_p]) {
            score += (rn.open_edges == 1 ? 20 : 8) + 2 * sz;
          } else if (rn.owners[0] == 0 && rn.owners[1] == 0 &&
                     meeples_[cp] > 0 && rn.open_edges == 1) {
            score += 14 + 2 * sz;
          }
        }
      }
    }
    const int pr = pcell / kGridDim;
    const int pc = pcell % kGridDim;
    for (int ci = 0; ci < num_cloisters_; ++ci) {
      const auto& cl = cloisters_[static_cast<size_t>(ci)];
      if (cl.owner >= 0 && std::abs(pr - static_cast<int>(cl.pr)) <= 1 &&
          std::abs(pc - static_cast<int>(cl.pc)) <= 1) {
        score += (cl.owner == cp) ? (cl.occ == 8 ? 30 : 10) : -8;
      }
    }
    return score;
  }

  int enumerate_meeple_actions(int pcell, int tile, int rot, int cp,
                               bool dedup_and_dominate,
                               ActionId out_actions[16]) const {
    const auto& tr = tbl_.tr[tile][rot];
    if (!dedup_and_dominate) {
      int n = 0;
      out_actions[n++] = kMeeplePassAction;
      if (meeples_[cp] <= 0) return n;
      for (int side = 0; side < kSides; ++side) {
        if (tr.side_to_city[static_cast<size_t>(side)] >= 0) {
          const int gi = tr.side_to_city[static_cast<size_t>(side)];
          if (tr.cities[static_cast<size_t>(gi)].canonical_side == side) {
            const int r = find_city(cell_city_id_[pcell][gi]);
            if (cities_[r].owners[0] == 0 && cities_[r].owners[1] == 0) {
              out_actions[n++] = kMeepleSideActionBase + side;
            }
          }
        } else if (tr.side_to_road[static_cast<size_t>(side)] >= 0) {
          const int gi = tr.side_to_road[static_cast<size_t>(side)];
          if (tr.roads[static_cast<size_t>(gi)].canonical_side == side) {
            const int r = find_road(cell_road_id_[pcell][gi]);
            if (roads_[r].owners[0] == 0 && roads_[r].owners[1] == 0) {
              out_actions[n++] = kMeepleSideActionBase + side;
            }
          }
        }
      }
      for (int fs = 0; fs < kFarmSides; ++fs) {
        const int gi = tr.fs_to_farm[static_cast<size_t>(fs)];
        if (gi >= 0 && tr.farms[static_cast<size_t>(gi)].canonical_fs == fs) {
          const int r = find_farm(cell_farm_id_[pcell][gi]);
          if (farms_[r].owners[0] == 0 && farms_[r].owners[1] == 0) {
            out_actions[n++] = kMeepleFarmActionBase + fs;
          }
        }
      }
      if (tbl_.is_chapel[tile]) {
        out_actions[n++] = kMeepleCenterAction;
      }
      return n;
    }

    if (meeples_[cp] <= 0) {
      out_actions[0] = kMeeplePassAction;
      return 1;
    }

    struct Cand {
      ActionId act;
      int prio;
    };
    Cand cands[16];
    int nc = 0;
    ActionId best_imm_act = -1;
    int best_imm_pts = 0;

    int seen_c[4], seen_cn = 0;
    for (int gi = 0; gi < tr.city_count; ++gi) {
      const int r = find_city(cell_city_id_[pcell][gi]);
      bool dup = false;
      for (int i = 0; i < seen_cn; ++i) {
        if (seen_c[i] == r) dup = true;
      }
      if (dup) continue;
      seen_c[seen_cn++] = r;
      if (cities_[r].complete || cities_[r].owners[0] != 0 ||
          cities_[r].owners[1] != 0) {
        continue;
      }
      const ActionId act =
          kMeepleSideActionBase + tr.cities[static_cast<size_t>(gi)].canonical_side;
      const int sz = cities_[r].single_tiles + cities_[r].multi_mask.popcount() +
                     cities_[r].shields;
      if (cities_[r].open_edges == 0) {
        const int pts = 2 * sz;
        if (pts > best_imm_pts) {
          best_imm_pts = pts;
          best_imm_act = act;
        }
      } else {
        cands[nc++] = {act, 36 + 6 * sz - 4 * cities_[r].open_edges};
      }
    }

    int seen_r[4], seen_rn = 0;
    for (int gi = 0; gi < tr.road_count; ++gi) {
      const int r = find_road(cell_road_id_[pcell][gi]);
      bool dup = false;
      for (int i = 0; i < seen_rn; ++i) {
        if (seen_r[i] == r) dup = true;
      }
      if (dup) continue;
      seen_r[seen_rn++] = r;
      if (roads_[r].complete || roads_[r].owners[0] != 0 ||
          roads_[r].owners[1] != 0) {
        continue;
      }
      const ActionId act =
          kMeepleSideActionBase + tr.roads[static_cast<size_t>(gi)].canonical_side;
      const int sz = roads_[r].single_tiles + roads_[r].multi_mask.popcount();
      if (roads_[r].open_edges == 0) {
        if (sz > best_imm_pts) {
          best_imm_pts = sz;
          best_imm_act = act;
        }
      } else {
        cands[nc++] = {act, 16 + 3 * sz};
      }
    }

    if (tbl_.is_chapel[tile] && num_cloisters_ > 0) {
      const int occ = cloisters_[static_cast<size_t>(num_cloisters_ - 1)].occ;
      if (occ == 9) {
        if (9 > best_imm_pts) {
          best_imm_pts = 9;
          best_imm_act = kMeepleCenterAction;
        }
      } else {
        cands[nc++] = {kMeepleCenterAction, 28 + 4 * occ};
      }
    }

    int seen_f[4], seen_fn = 0;
    for (int gi = 0; gi < tr.farm_count; ++gi) {
      const int r = find_farm(cell_farm_id_[pcell][gi]);
      bool dup = false;
      for (int i = 0; i < seen_fn; ++i) {
        if (seen_f[i] == r) dup = true;
      }
      if (dup) continue;
      seen_f[seen_fn++] = r;
      if (farms_[r].owners[0] != 0 || farms_[r].owners[1] != 0) continue;
      Bit256 seen_cities{};
      for (int cw = 0; cw < 4; ++cw) {
        std::uint64_t cm = farms_[r].inc_cities.w[cw];
        while (cm != 0) {
          const int cb = __builtin_ctzll(cm);
          cm &= cm - 1;
          const int croot = find_city((cw << 6) + cb);
          if (cities_[croot].complete || cities_[croot].open_edges == 0) {
            seen_cities.set(croot);
          }
        }
      }
      const int comp_n = seen_cities.popcount();
      const ActionId act =
          kMeepleFarmActionBase + tr.farms[static_cast<size_t>(gi)].canonical_fs;
      cands[nc++] = {act, 14 + 10 * comp_n};
    }

    if (best_imm_act >= 0) {
      cands[nc++] = {best_imm_act, 1000 + best_imm_pts};
    } else {
      cands[nc++] = {kMeeplePassAction,
                     (meeples_[cp] <= 1 && bag_total_ >= 2) ? 38 : 22};
    }

    for (int i = 1; i < nc; ++i) {
      const Cand key = cands[i];
      int j = i - 1;
      while (j >= 0 && cands[j].prio < key.prio) {
        cands[j + 1] = cands[j];
        --j;
      }
      cands[j + 1] = key;
    }
    for (int i = 0; i < nc; ++i) out_actions[i] = cands[i].act;
    return nc;
  }

  std::int64_t search_chance(int next_cp, std::int64_t scale,
                             std::int64_t alpha, std::int64_t beta,
                             bool raw_root_coords) {
    if (bag_total_ <= 0) return terminal_value(scale);
    const std::uint32_t fit_bag = any_fit_bag_mask(raw_root_coords);
    if (fit_bag == 0) return terminal_value(scale);
    if (check_abort()) return 0;

    constexpr std::int64_t kInf = (1LL << 60);
    const bool use_tt = (bag_total_ >= 2 && !raw_root_coords);
    std::uint64_t tt_key = 0;
    if (use_tt) {
      tt_key = make_tt_key();
      if (const TTEntry* e = tt_.probe(tt_key, scores_[0], scores_[1],
                                       bag_total_, next_cp, kTileTypes,
                                       margin_mode_)) {
        if (e->lower >= beta) return e->lower;
        if (e->upper <= alpha) return e->upper;
        if (e->lower == e->upper) return e->lower;
        if (e->lower > alpha) alpha = e->lower;
        if (e->upper < beta) beta = e->upper;
      }
    }

    const int n_total = bag_total_;
    const std::int64_t child_scale = scale / n_total;
    const std::int64_t l_bound = margin_mode_ ? (-1000 * child_scale) : 0;
    const std::int64_t u_bound =
        margin_mode_ ? (1000 * child_scale) : child_scale;

    struct BagItem {
      int tile;
      int cnt;
      int prio;
    };
    BagItem items[kTileTypes];
    int n_items = 0;
    for (int t = 0; t < kTileTypes; ++t) {
      const int cnt = bag_counts_[static_cast<size_t>(t)];
      if (cnt <= 0) continue;
      const bool dead = ((fit_bag & (1u << static_cast<unsigned>(t))) == 0);
      items[n_items++] = {t, cnt, cnt * 8 + (dead ? 4 : 0)};
    }
    for (int i = 1; i < n_items; ++i) {
      const BagItem key = items[i];
      int j = i - 1;
      while (j >= 0 && items[j].prio < key.prio) {
        items[j + 1] = items[j];
        --j;
      }
      items[j + 1] = key;
    }

    std::int64_t acc = 0;
    int rem = n_total;
    bool exact_sum = true;
    bool failed_high = false;
    bool failed_low = false;

    for (int idx = 0; idx < n_items; ++idx) {
      if (acc + static_cast<std::int64_t>(rem) * l_bound >= beta) {
        acc += static_cast<std::int64_t>(rem) * l_bound;
        failed_high = true;
        exact_sum = false;
        break;
      }
      if (acc + static_cast<std::int64_t>(rem) * u_bound <= alpha) {
        acc += static_cast<std::int64_t>(rem) * u_bound;
        failed_low = true;
        exact_sum = false;
        break;
      }
      const int t = items[idx].tile;
      const int cnt = items[idx].cnt;
      const int rem_after = rem - cnt;
      const std::int64_t min_after =
          static_cast<std::int64_t>(rem_after) * l_bound;
      const std::int64_t max_after =
          static_cast<std::int64_t>(rem_after) * u_bound;
      const std::int64_t c_alpha =
          floor_div_i64(alpha - acc - max_after, cnt);
      const std::int64_t c_beta =
          ceil_div_i64(beta - acc - min_after, cnt);
      const std::int64_t q_alpha = std::max(c_alpha, l_bound - 1);
      const std::int64_t q_beta = std::min(c_beta, u_bound + 1);

      pop_bag_tile(t);
      std::int64_t child_val = 0;
      if ((fit_bag & (1u << static_cast<unsigned>(t))) != 0) {
        child_val = search_turn(next_cp, t, child_scale, q_alpha, q_beta);
      } else {
        child_val = search_chance(next_cp, child_scale, q_alpha, q_beta,
                                  raw_root_coords);
      }
      push_bag_tile(t);
      if (aborted_) return 0;

      if (child_val >= c_beta) {
        acc += static_cast<std::int64_t>(cnt) * child_val + min_after;
        failed_high = true;
        exact_sum = false;
        break;
      }
      if (child_val <= c_alpha) {
        acc += static_cast<std::int64_t>(cnt) * child_val + max_after;
        failed_low = true;
        exact_sum = false;
        break;
      }
      acc += static_cast<std::int64_t>(cnt) * child_val;
      rem = rem_after;
    }

    if (use_tt && !aborted_) {
      if (exact_sum) {
        tt_.store(tt_key, scores_[0], scores_[1], bag_total_, next_cp,
                  kTileTypes, margin_mode_, acc, acc);
      } else if (failed_high) {
        tt_.store(tt_key, scores_[0], scores_[1], bag_total_, next_cp,
                  kTileTypes, margin_mode_, acc, kInf);
      } else if (failed_low) {
        tt_.store(tt_key, scores_[0], scores_[1], bag_total_, next_cp,
                  kTileTypes, margin_mode_, -kInf, acc);
      }
    }
    return acc;
  }

  struct PlaceCand {
    int pcell;
    int rot;
    int prio;
  };

  std::int64_t search_turn(int cp, int tile, std::int64_t scale,
                           std::int64_t alpha, std::int64_t beta) {
    if (check_abort()) return 0;

    constexpr std::int64_t kInf = (1LL << 60);
    const bool use_tt = (bag_total_ >= 1);
    std::uint64_t tt_key = 0;
    if (use_tt) {
      tt_key = make_tt_key();
      if (const TTEntry* e = tt_.probe(tt_key, scores_[0], scores_[1],
                                       bag_total_, cp, tile, margin_mode_)) {
        if (e->lower >= beta) return e->lower;
        if (e->upper <= alpha) return e->upper;
        if (e->lower == e->upper) return e->lower;
        if (e->lower > alpha) alpha = e->lower;
        if (e->upper < beta) beta = e->upper;
      }
    }

    const std::int64_t alpha0 = alpha;
    const std::int64_t beta0 = beta;

    std::array<PlaceCand, 640> cands;
    int n_cands = 0;
    for (int i = 0; i < frontier_count_; ++i) {
      const int pcell = frontier_list_[static_cast<size_t>(i)];
      if (grid_tile_[static_cast<size_t>(pcell)] != kNoTile) continue;
      const int pr = pcell / kGridDim;
      const int pc = pcell % kGridDim;
      if (!in_play_bounds(pr, pc, /*raw_root_coords=*/false)) continue;
      unsigned rmask = tbl_.fit_rot_mask[need_code_[static_cast<size_t>(pcell)]][tile];
      while (rmask != 0) {
        const int rot = __builtin_ctz(rmask);
        rmask &= rmask - 1;
        if (n_cands < static_cast<int>(cands.size())) {
          cands[static_cast<size_t>(n_cands++)] = {
              pcell, rot, score_placement_heuristic(pcell, tile, rot, cp)};
        }
      }
    }

    if (n_cands == 0) return terminal_value(scale);

    std::sort(cands.begin(), cands.begin() + n_cands,
              [](const PlaceCand& a, const PlaceCand& b) {
                return a.prio > b.prio;
              });

    const bool maximizing = (cp == perspective_);
    std::int64_t best = maximizing ? -kInf : kInf;

    for (int ci = 0; ci < n_cands; ++ci) {
      const int pcell = cands[static_cast<size_t>(ci)].pcell;
      const int rot = cands[static_cast<size_t>(ci)].rot;
      const int pr = pcell / kGridDim;
      const int pc = pcell % kGridDim;

      const FrameMark tile_mark = save_frame();
      place_tile_only(pr, pc, tile, rot, /*record_undo=*/true,
                      tile_mark.num_cities, tile_mark.num_roads,
                      tile_mark.num_farms);

      ActionId m_acts[16];
      const int nm = enumerate_meeple_actions(
          pcell, tile, rot, cp, /*dedup_and_dominate=*/true, m_acts);
      const FrameMark meep_mark = save_frame();

      for (int mi = 0; mi < nm; ++mi) {
        apply_meeple_and_resolve(pr, pc, tile, rot, cp, m_acts[mi],
                                 /*record_undo=*/true, meep_mark.num_cities,
                                 meep_mark.num_roads, meep_mark.num_farms);
        const std::int64_t val =
            search_chance(1 - cp, scale, alpha, beta, /*raw_root_coords=*/false);
        restore_frame(meep_mark, -1);
        if (aborted_) {
          restore_frame(tile_mark, pcell);
          return 0;
        }
        if (maximizing) {
          if (val > best) best = val;
          if (best > alpha) alpha = best;
        } else {
          if (val < best) best = val;
          if (best < beta) beta = best;
        }
        if (alpha >= beta) break;
      }

      restore_frame(tile_mark, pcell);
      if (alpha >= beta) break;
    }

    if (use_tt && !aborted_) {
      if (best <= alpha0) {
        tt_.store(tt_key, scores_[0], scores_[1], bag_total_, cp, tile,
                  margin_mode_, -kInf, best);
      } else if (best >= beta0) {
        tt_.store(tt_key, scores_[0], scores_[1], bag_total_, cp, tile,
                  margin_mode_, best, kInf);
      } else {
        tt_.store(tt_key, scores_[0], scores_[1], bag_total_, cp, tile,
                  margin_mode_, best, best);
      }
    }
    return best;
  }

  std::int64_t eval_root_placement(int pr, int pc, int tile, int rot, int cp,
                                   std::int64_t scale,
                                   ActionId* out_best_meeple) {
    constexpr std::int64_t kInf = (1LL << 60);
    const int pcell = pr * kGridDim + pc;
    const FrameMark tile_mark = save_frame();
    place_tile_only(pr, pc, tile, rot, /*record_undo=*/true,
                    tile_mark.num_cities, tile_mark.num_roads,
                    tile_mark.num_farms);

    ActionId m_acts[16];
    const int nm = enumerate_meeple_actions(
        pcell, tile, rot, cp, /*dedup_and_dominate=*/true, m_acts);
    const FrameMark meep_mark = save_frame();

    std::int64_t best = -kInf;
    ActionId best_m = kMeeplePassAction;
    for (int mi = 0; mi < nm; ++mi) {
      apply_meeple_and_resolve(pr, pc, tile, rot, cp, m_acts[mi],
                               /*record_undo=*/true, meep_mark.num_cities,
                               meep_mark.num_roads, meep_mark.num_farms);
      const std::int64_t val =
          search_chance(1 - cp, scale, best, kInf, /*raw_root_coords=*/false);
      restore_frame(meep_mark, -1);
      if (aborted_) {
        restore_frame(tile_mark, pcell);
        return 0;
      }
      if (val > best) {
        best = val;
        best_m = m_acts[mi];
      }
    }
    restore_frame(tile_mark, pcell);
    if (out_best_meeple != nullptr) *out_best_meeple = best_m;
    return best;
  }

  std::int64_t eval_root_meeple(int pr, int pc, int tile, int rot, int cp,
                                ActionId m_act, std::int64_t scale) {
    constexpr std::int64_t kInf = (1LL << 60);
    const FrameMark meep_mark = save_frame();
    apply_meeple_and_resolve(pr, pc, tile, rot, cp, m_act,
                             /*record_undo=*/true, meep_mark.num_cities,
                             meep_mark.num_roads, meep_mark.num_farms);
    const std::int64_t val =
        search_chance(1 - cp, scale, -kInf, kInf, /*raw_root_coords=*/true);
    restore_frame(meep_mark, -1);
    return val;
  }

  bool aborted() const { return aborted_; }
  std::int64_t local_nodes() const { return local_nodes_; }
  std::int64_t leaves() const { return leaves_; }
  int bag_total() const { return bag_total_; }
  void set_margin_mode(bool m) { margin_mode_ = m; }

 private:
  void rebuild_frontier() {
    need_code_.fill(0);
    frontier_count_ = 0;
    if (max_r_ < 0) return;
    const int r0 = std::max(1, min_r_ - 1);
    const int r1 = std::min(kGridDim - 2, max_r_ + 1);
    const int c0 = std::max(1, min_c_ - 1);
    const int c1 = std::min(kGridDim - 2, max_c_ + 1);
    for (int pr = r0; pr <= r1; ++pr) {
      for (int pc = c0; pc <= c1; ++pc) {
        const int pcell = pr * kGridDim + pc;
        if (grid_tile_[static_cast<size_t>(pcell)] != kNoTile) continue;
        std::uint8_t code = 0;
        for (int s = 0; s < kSides; ++s) {
          const int ncell = pcell + kStep[static_cast<size_t>(s)];
          const int ntile = grid_tile_[static_cast<size_t>(ncell)];
          if (ntile == kNoTile) continue;
          const int nrot = grid_rot_[static_cast<size_t>(ncell)];
          code |= static_cast<std::uint8_t>(
              tbl_.opp_edge_p1[ntile][nrot][s] << (2 * s));
        }
        if (code != 0) {
          need_code_[static_cast<size_t>(pcell)] = code;
          frontier_list_[static_cast<size_t>(frontier_count_++)] =
              static_cast<std::int16_t>(pcell);
        }
      }
    }
  }

  void save_city_if_needed(int idx, bool record_undo, int old_cities) {
    if (record_undo && idx < old_cities) {
      city_undo_[static_cast<size_t>(city_undo_top_++)] = {
          static_cast<std::int16_t>(idx), cities_[idx]};
    }
  }

  void save_road_if_needed(int idx, bool record_undo, int old_roads) {
    if (record_undo && idx < old_roads) {
      road_undo_[static_cast<size_t>(road_undo_top_++)] = {
          static_cast<std::int16_t>(idx), roads_[idx]};
    }
  }

  void save_farm_if_needed(int idx, bool record_undo, int old_farms) {
    if (record_undo && idx < old_farms) {
      farm_undo_[static_cast<size_t>(farm_undo_top_++)] = {
          static_cast<std::int16_t>(idx), farms_[idx]};
    }
  }

  void union_city(int a, int b, bool record_undo, int old_cities) {
    int ra = find_city(a);
    int rb = find_city(b);
    if (ra == rb) {
      save_city_if_needed(ra, record_undo, old_cities);
      cities_[ra].open_edges =
          static_cast<std::int16_t>(cities_[ra].open_edges - 2);
      return;
    }
    if (ra > rb) std::swap(ra, rb);
    save_city_if_needed(ra, record_undo, old_cities);
    save_city_if_needed(rb, record_undo, old_cities);
    cities_[rb].parent = static_cast<std::int16_t>(ra);
    cities_[ra].open_edges = static_cast<std::int16_t>(
        cities_[ra].open_edges + cities_[rb].open_edges - 2);
    cities_[ra].single_tiles = static_cast<std::int16_t>(
        cities_[ra].single_tiles + cities_[rb].single_tiles);
    cities_[ra].shields =
        static_cast<std::int16_t>(cities_[ra].shields + cities_[rb].shields);
    cities_[ra].owners[0] =
        static_cast<std::int8_t>(cities_[ra].owners[0] + cities_[rb].owners[0]);
    cities_[ra].owners[1] =
        static_cast<std::int8_t>(cities_[ra].owners[1] + cities_[rb].owners[1]);
    cities_[ra].multi_mask.or_with(cities_[rb].multi_mask);
    cities_[ra].meeple_hash ^= cities_[rb].meeple_hash;
    occ_cities_.clear_bit(rb);
    if (!cities_[ra].complete &&
        (cities_[ra].owners[0] > 0 || cities_[ra].owners[1] > 0)) {
      occ_cities_.set(ra);
    }
  }

  void union_road(int a, int b, bool record_undo, int old_roads) {
    int ra = find_road(a);
    int rb = find_road(b);
    if (ra == rb) {
      save_road_if_needed(ra, record_undo, old_roads);
      roads_[ra].open_edges =
          static_cast<std::int16_t>(roads_[ra].open_edges - 2);
      return;
    }
    if (ra > rb) std::swap(ra, rb);
    save_road_if_needed(ra, record_undo, old_roads);
    save_road_if_needed(rb, record_undo, old_roads);
    roads_[rb].parent = static_cast<std::int16_t>(ra);
    roads_[ra].open_edges = static_cast<std::int16_t>(
        roads_[ra].open_edges + roads_[rb].open_edges - 2);
    roads_[ra].single_tiles = static_cast<std::int16_t>(
        roads_[ra].single_tiles + roads_[rb].single_tiles);
    roads_[ra].owners[0] =
        static_cast<std::int8_t>(roads_[ra].owners[0] + roads_[rb].owners[0]);
    roads_[ra].owners[1] =
        static_cast<std::int8_t>(roads_[ra].owners[1] + roads_[rb].owners[1]);
    roads_[ra].multi_mask.or_with(roads_[rb].multi_mask);
    roads_[ra].meeple_hash ^= roads_[rb].meeple_hash;
    occ_roads_.clear_bit(rb);
    if (!roads_[ra].complete &&
        (roads_[ra].owners[0] > 0 || roads_[ra].owners[1] > 0)) {
      occ_roads_.set(ra);
    }
  }

  void union_farm(int a, int b, bool record_undo, int old_farms) {
    int ra = find_farm(a);
    int rb = find_farm(b);
    if (ra == rb) return;
    if (ra > rb) std::swap(ra, rb);
    save_farm_if_needed(ra, record_undo, old_farms);
    save_farm_if_needed(rb, record_undo, old_farms);
    farms_[rb].parent = static_cast<std::int16_t>(ra);
    farms_[ra].owners[0] =
        static_cast<std::int8_t>(farms_[ra].owners[0] + farms_[rb].owners[0]);
    farms_[ra].owners[1] =
        static_cast<std::int8_t>(farms_[ra].owners[1] + farms_[rb].owners[1]);
    farms_[ra].inc_cities.or_with(farms_[rb].inc_cities);
    occ_farms_.clear_bit(rb);
    if (farms_[ra].owners[0] > 0 || farms_[ra].owners[1] > 0) {
      occ_farms_.set(ra);
    }
  }

  void award_majority(int o0, int o1, int pts) {
    if (pts <= 0 || (o0 <= 0 && o1 <= 0)) return;
    if (o0 >= o1) scores_[0] += pts;
    if (o1 >= o0) scores_[1] += pts;
  }

  const FastStaticTable& tbl_;
  int perspective_ = 0;
  bool tie_as_draw_ = false;
  bool margin_mode_ = false;
  const std::atomic<bool>* stop_flag_ = nullptr;
  std::atomic<std::int64_t>* global_nodes_ = nullptr;
  std::int64_t node_budget_ = 0;
  std::chrono::steady_clock::time_point deadline_{};
  bool has_deadline_ = false;

  bool aborted_ = false;
  std::int64_t local_nodes_ = 0;
  std::int64_t pending_nodes_ = 0;
  std::int64_t leaves_ = 0;

  int scores_[kPlayers]{0, 0};
  std::int8_t meeples_[kPlayers]{0, 0};
  std::array<int, kTileTypes> bag_counts_{};
  int bag_total_ = 0;
  std::uint64_t bag_hash_ = 0;
  std::uint64_t board_hash_ = 0;

  int min_r_ = kGridDim;
  int max_r_ = -1;
  int min_c_ = kGridDim;
  int max_c_ = -1;
  std::array<std::int8_t, kGridCells> grid_tile_{};
  std::array<std::int8_t, kGridCells> grid_rot_{};
  std::array<std::uint8_t, kGridCells> need_code_{};
  std::array<std::int16_t, kGridCells> frontier_list_{};
  int frontier_count_ = 0;

  int num_cities_ = 0;
  int num_roads_ = 0;
  int num_farms_ = 0;
  int num_cloisters_ = 0;
  int next_multi_city_bit_ = 0;
  int next_multi_road_bit_ = 0;

  std::array<CityNode, kMaxCities> cities_{};
  std::array<RoadNode, kMaxRoads> roads_{};
  std::array<FarmNode, kMaxFarms> farms_{};
  std::array<CloisterNode, kMaxCloisters> cloisters_{};

  Bit256 occ_cities_{};
  Bit512 occ_roads_{};
  Bit512 occ_farms_{};

  std::array<std::array<std::int16_t, kSides>, kGridCells> cell_city_id_{};
  std::array<std::array<std::int16_t, kSides>, kGridCells> cell_road_id_{};
  std::array<std::array<std::int16_t, kSides>, kGridCells> cell_farm_id_{};

  std::array<NodeUndo<CityNode>, 4096> city_undo_{};
  std::array<NodeUndo<RoadNode>, 4096> road_undo_{};
  std::array<NodeUndo<FarmNode>, 4096> farm_undo_{};
  std::array<NeedCodeUndo, 2048> need_undo_{};
  int city_undo_top_ = 0;
  int road_undo_top_ = 0;
  int farm_undo_top_ = 0;
  int need_undo_top_ = 0;

  TranspositionTable tt_;
};

}  // namespace

CarcassonneEndgameResult solve_carcassonne_endgame(
    const CarcassonneState& state, const CarcassonneEndgameConfig& cfg) {
  const auto t_start = std::chrono::steady_clock::now();
  CarcassonneEndgameResult res;
  res.perspective_player = state.current_player_;
  res.stage = state.stage;

  int bag_total = 0;
  for (int t = 0; t < kTileTypes; ++t) {
    bag_total += std::max(0, state.bag_counts[static_cast<size_t>(t)]);
  }
  res.deck_count = bag_total;
  res.total_tiles_left =
      bag_total +
      ((state.stage == kStagePlaceTile && state.current_tile != kNoTile) ? 1
                                                                         : 0);

  if (state.terminal || cfg.max_bag_tiles < 0 || bag_total > cfg.max_bag_tiles ||
      bag_total > 15) {
    res.eligible = false;
    return res;
  }
  if (state.stage == kStagePlaceTile &&
      (state.current_tile < 0 || state.current_tile >= kTileTypes)) {
    res.eligible = false;
    return res;
  }
  if (state.stage == kStageMeeple) {
    if (state.last_row < 0 || state.last_row >= kBoardRows ||
        state.last_col < 0 || state.last_col >= kBoardCols) {
      res.eligible = false;
      return res;
    }
    const int c = state.index(state.last_row, state.last_col);
    if (state.board_tile[static_cast<size_t>(c)] == kNoTile) {
      res.eligible = false;
      return res;
    }
  }

  res.eligible = true;
  CarcassonneRules rules;
  const std::vector<ActionId> legal = rules.legal_actions(state);
  if (legal.empty()) {
    res.completed = true;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_start)
                         .count();
    return res;
  }

  const std::size_t n_actions = legal.size();
  res.actions.resize(n_actions);
  for (std::size_t i = 0; i < n_actions; ++i) {
    res.actions[i].action = legal[i];
  }

  const bool has_deadline = (cfg.time_limit_ms > 0.0);
  const auto deadline =
      t_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double, std::milli>(
                        std::max(0.0, cfg.time_limit_ms)));
  std::atomic<bool> stop_flag{false};
  std::atomic<std::int64_t> global_nodes{0};

  const auto& tbl = fast_table();
  auto master = std::make_unique<EndgameWorker>(
      tbl, state.current_player_, cfg.tie_as_draw, /*margin_mode=*/false,
      &stop_flag, &global_nodes, cfg.node_budget, deadline, has_deadline);
  master->init_from_state(state);

  std::int64_t fact = 1;
  for (int k = 2; k <= bag_total; ++k) fact *= k;
  const std::int64_t win_scale = 2 * fact;
  const double inv_win_scale = 1.0 / static_cast<double>(win_scale);

  std::vector<std::size_t> task_order(n_actions);
  for (std::size_t i = 0; i < n_actions; ++i) task_order[i] = i;
  if (state.stage == kStagePlaceTile && n_actions > 1) {
    std::vector<int> prios(n_actions);
    const int tile = state.current_tile;
    for (std::size_t i = 0; i < n_actions; ++i) {
      const int pr = CarcassonneRules::decode_row(legal[i]) + kPadOffset;
      const int pc = CarcassonneRules::decode_col(legal[i]) + kPadOffset;
      const int rot = CarcassonneRules::decode_rotation(legal[i]);
      prios[i] = master->score_placement_heuristic(
          pr * kGridDim + pc, tile, rot, state.current_player_);
    }
    std::sort(task_order.begin(), task_order.end(),
              [&](std::size_t a, std::size_t b) { return prios[a] > prios[b]; });
  }

  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 0) hw = 4;
  int n_threads = (cfg.num_threads > 0) ? cfg.num_threads : std::min(hw, 8);
  if (bag_total == 0 || n_actions <= 1) n_threads = 1;
  n_threads = std::max(1, std::min(n_threads, static_cast<int>(n_actions)));

  std::atomic<std::size_t> next_task{0};
  std::atomic<bool> any_aborted{false};
  std::atomic<std::int64_t> total_nodes{0};
  std::atomic<std::int64_t> total_leaves{0};

  const int stage = state.stage;
  const int cp = state.current_player_;
  const int cur_tile = state.current_tile;
  const int s1_pr = state.last_row + kPadOffset;
  const int s1_pc = state.last_col + kPadOffset;
  const int s1_cell =
      (stage == kStageMeeple) ? state.index(state.last_row, state.last_col) : 0;
  const int s1_tile =
      (stage == kStageMeeple) ? state.board_tile[static_cast<size_t>(s1_cell)] : 0;
  const int s1_rot =
      (stage == kStageMeeple)
          ? state.board_rotation[static_cast<size_t>(s1_cell)]
          : 0;

  auto run_worker = [&](EndgameWorker& w) {
    while (!stop_flag.load(std::memory_order_relaxed)) {
      const std::size_t tidx =
          next_task.fetch_add(1, std::memory_order_relaxed);
      if (tidx >= n_actions) break;
      const std::size_t aidx = task_order[tidx];
      const ActionId act = legal[aidx];
      ActionId best_m = -1;
      std::int64_t val = 0;
      if (stage == kStagePlaceTile) {
        const int pr = CarcassonneRules::decode_row(act) + kPadOffset;
        const int pc = CarcassonneRules::decode_col(act) + kPadOffset;
        const int rot = CarcassonneRules::decode_rotation(act);
        val = w.eval_root_placement(pr, pc, cur_tile, rot, cp, win_scale,
                                    &best_m);
      } else {
        val = w.eval_root_meeple(s1_pr, s1_pc, s1_tile, s1_rot, cp, act,
                                 win_scale);
      }
      if (w.aborted()) {
        any_aborted.store(true, std::memory_order_relaxed);
        stop_flag.store(true, std::memory_order_relaxed);
        break;
      }
      auto& dst = res.actions[aidx];
      dst.win_rate = static_cast<double>(val) * inv_win_scale;
      dst.value = 2.0 * dst.win_rate - 1.0;
      dst.best_meeple_action = best_m;
      dst.exact = true;
    }
    w.flush_pending_nodes();
    total_nodes.fetch_add(w.local_nodes(), std::memory_order_relaxed);
    total_leaves.fetch_add(w.leaves(), std::memory_order_relaxed);
  };

  if (n_threads == 1) {
    run_worker(*master);
  } else {
    std::vector<std::unique_ptr<EndgameWorker>> workers;
    workers.reserve(static_cast<std::size_t>(n_threads - 1));
    for (int ti = 0; ti < n_threads - 1; ++ti) {
      auto w = std::make_unique<EndgameWorker>(
          tbl, cp, cfg.tie_as_draw, /*margin_mode=*/false, &stop_flag,
          &global_nodes, cfg.node_budget, deadline, has_deadline);
      w->copy_root_state_from(*master);
      workers.push_back(std::move(w));
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(n_threads - 1));
    for (int ti = 0; ti < n_threads - 1; ++ti) {
      EndgameWorker* wp = workers[static_cast<size_t>(ti)].get();
      threads.emplace_back([&, wp]() { run_worker(*wp); });
    }
    run_worker(*master);
    for (auto& th : threads) th.join();
  }

  std::int64_t margin_nodes = 0;
  std::int64_t margin_leaves = 0;
  if (cfg.compute_margin && bag_total <= 1 &&
      !any_aborted.load(std::memory_order_relaxed)) {
    const std::int64_t prev_nodes = master->local_nodes();
    const std::int64_t prev_leaves = master->leaves();
    master->set_margin_mode(true);
    const std::int64_t m_scale = fact;
    const double inv_m_scale = 1.0 / static_cast<double>(m_scale);
    for (std::size_t i = 0; i < n_actions; ++i) {
      const ActionId act = legal[i];
      std::int64_t mval = 0;
      if (stage == kStagePlaceTile) {
        const int pr = CarcassonneRules::decode_row(act) + kPadOffset;
        const int pc = CarcassonneRules::decode_col(act) + kPadOffset;
        const int rot = CarcassonneRules::decode_rotation(act);
        mval = master->eval_root_placement(pr, pc, cur_tile, rot, cp, m_scale,
                                           nullptr);
      } else {
        mval = master->eval_root_meeple(s1_pr, s1_pc, s1_tile, s1_rot, cp, act,
                                        m_scale);
      }
      if (master->aborted()) {
        any_aborted.store(true, std::memory_order_relaxed);
        break;
      }
      res.actions[i].score_margin = static_cast<double>(mval) * inv_m_scale;
      res.actions[i].has_margin = true;
    }
    master->flush_pending_nodes();
    margin_nodes = master->local_nodes() - prev_nodes;
    margin_leaves = master->leaves() - prev_leaves;
  }

  res.nodes_searched =
      total_nodes.load(std::memory_order_relaxed) + margin_nodes;
  res.leaves_evaluated =
      total_leaves.load(std::memory_order_relaxed) + margin_leaves;
  res.timed_out = any_aborted.load(std::memory_order_relaxed);
  res.completed = !res.timed_out;

  std::size_t best_idx = 0;
  bool found_exact = false;
  for (std::size_t i = 0; i < n_actions; ++i) {
    if (!res.actions[i].exact && found_exact) continue;
    if (res.actions[i].exact && !found_exact) {
      best_idx = i;
      found_exact = true;
      continue;
    }
    const auto& cur = res.actions[i];
    const auto& bst = res.actions[best_idx];
    if (cur.win_rate > bst.win_rate + 1e-12) {
      best_idx = i;
    } else if (std::abs(cur.win_rate - bst.win_rate) <= 1e-12 &&
               cur.has_margin && bst.has_margin &&
               cur.score_margin > bst.score_margin + 1e-12) {
      best_idx = i;
    }
  }
  res.best_action = res.actions[best_idx].action;
  res.best_win_rate = res.actions[best_idx].win_rate;
  res.best_value = res.actions[best_idx].value;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_start)
                       .count();
  return res;
}

}  // namespace board_ai::carcassonne
