#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "burgundy_data.h"

namespace board_ai::burgundy {

struct PlayerState {
  // 37 duchy hexes: -1 = empty, >=0 = TileId (0..48). Hex 18 starts with kTileCastle.
  std::array<int8_t, kNumHexes> duchy{};
  uint64_t filled_mask = 0;

  // 3 hex tile storage slots (-1 = empty, >=0 = TileId).
  std::array<int8_t, kStorageCap> storage{{-1, -1, -1}};

  // Unsold goods counts by color 0..5 (at most 3 colors may be > 0).
  std::array<uint8_t, kNumGoodsColors> goods{};
  // Sold goods counts by color 0..5.
  std::array<uint8_t, kNumGoodsColors> sold_goods{};

  // Bitmask of placed knowledge tiles: bit (k-1) for knowledge #k (1..26).
  uint32_t knowledge_mask = 0;

  int16_t vp = 0;
  int16_t silver = 1;
  int16_t workers = 1;
  int8_t bridge_pos = 0;
  int8_t bridge_prio = 0;  // higher = on top = acts earlier when bridge_pos tied
  int8_t bonus_tiles_count = 0;
  int8_t mines_count = 0;

  // 6-category score breakdown (sums exactly to final vp at terminal):
  //   0: completed area + phase bonus
  //   1: color completion bonus tiles (5/2)
  //   2: livestock placement + #7 bonus
  //   3: sold goods VP (2/tile)
  //   4: watchtower (+4) + endgame leftover resources (unsold goods + silver + workers/2)
  //   5: endgame knowledge scoring (#15..#26)
  std::array<int16_t, 6> score_cat{};

  bool has_k(int k_1based) const {
    return (knowledge_mask & (uint32_t{1} << (k_1based - 1))) != 0;
  }

  int goods_color_count() const {
    int c = 0;
    for (int i = 0; i < kNumGoodsColors; ++i) {
      if (goods[static_cast<size_t>(i)] > 0) ++c;
    }
    return c;
  }

  int storage_count() const {
    int c = 0;
    for (int i = 0; i < kStorageCap; ++i) {
      if (storage[static_cast<size_t>(i)] >= 0) ++c;
    }
    return c;
  }

  int empty_hex_count() const {
    return kNumHexes - __builtin_popcountll(filled_mask);
  }
};

struct BurgundyData {
  int8_t board_id = 0;  // 0..9 -> legacy alias for player_board_id[0]
  std::array<int8_t, kNumPlayers> player_board_id{0, 0};  // 0..9 per player (supports same or different boards)

  int board_for(int seat) const { return player_board_id[static_cast<size_t>(seat)]; }
  int8_t current_player = 0;
  int8_t game_first_player = 0;
  int8_t winner = -1;
  bool terminal = false;
  bool is_1st_edition = false;

  int8_t phase = 0;        // 0..4 (A..E)
  int8_t round = 0;        // 0..4 (1..5)
  int8_t turn_in_round = 0;// 0..1
  int8_t white_die = 1;    // 1..6

  std::array<int8_t, kNumPlayers> round_order{{0, 1}};
  // Rolled dice for both players this round (visible to all per official rules).
  // Value 1..6 if unused, 0 if already spent.
  std::array<std::array<int8_t, 2>, kNumPlayers> dice{};

  // Active player's turn state
  int8_t free_actions = 0;
  int8_t bought_this_turn = 0;
  int8_t pending_len = 0;
  std::array<PendingFrame, kPendingCap> pending{};

  // Board state:
  // 6 depots x 2 hex tile slots (-1 = empty, 0..48 = TileId)
  std::array<int8_t, kTotalDepotSlots> depot_tiles{};
  // 4 black depot hex tile slots (-1 = empty, 0..48 = TileId)
  std::array<int8_t, kBlackSlots2P> black_tiles{};
  // Goods accumulated on each numbered depot: [depot][goods_color] count
  std::array<std::array<uint8_t, kNumGoodsColors>, kNumDepots> depot_goods{};
  // Publicly revealed goods for the 5 rounds of the current phase (-1 if already placed onto depot)
  std::array<int8_t, kNumRounds> phase_round_goods{{-1, -1, -1, -1, -1}};

  // Color bonus tiles remaining:
  //   0 = none claimed (large 5 + small 2 left)
  //   1 = large claimed (small 2 left)
  //   2 = both claimed
  std::array<int8_t, kNumColors> color_bonus_claimed{};
  std::array<int8_t, kNumColors> color_bonus_first_seat{{-1, -1, -1, -1, -1, -1}};
  std::array<int8_t, kNumColors> color_bonus_second_seat{{-1, -1, -1, -1, -1, -1}};

  // Publicly derivable remaining bag counts (exact bag-draw.md model — no hidden deck order!)
  std::array<uint8_t, kNumTileKinds> regular_bag{};
  std::array<uint8_t, kNumTileKinds> black_bag{};
  std::array<uint8_t, kNumGoodsColors> goods_bag{};

  // Per-player boards
  std::array<PlayerState, kNumPlayers> players{};

  // Global tie-breaking counter for bridge arrival priority (monotonically increasing)
  int16_t next_bridge_prio = 2;

  // Helpers
  const PendingFrame& top_pending() const {
    static constexpr PendingFrame kEmpty{};
    return pending_len > 0 ? pending[static_cast<size_t>(pending_len - 1)] : kEmpty;
  }
  void push_pending(PendingKind kind, int8_t p0 = -1, int8_t p1 = -1) {
    if (pending_len < kPendingCap) {
      pending[static_cast<size_t>(pending_len++)] = PendingFrame{static_cast<int8_t>(kind), p0, p1};
    }
  }
  void pop_pending() {
    if (pending_len > 0) --pending_len;
  }
};

class BurgundyState final : public CloneableState<BurgundyState> {
 public:
  enum class EditionMode : uint8_t {
    k2019 = 0,
    kFirst = 1,
    kMixed50 = 2,
  };

  explicit BurgundyState(EditionMode mode = EditionMode::k2019);

  EditionMode edition_mode() const { return edition_mode_; }
  void set_edition_mode(EditionMode mode) { edition_mode_ = mode; }

  static const viz::VisibilitySchema& schema();
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid,
                       const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid,
                       const viz::VizTensor& v,
                       int perspective) const override;

  std::any read_field_slot(viz::FieldId fid,
                           const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid,
                        const std::vector<int>& idx,
                        const std::any& value) override;

  int current_player() const override { return data.current_player; }
  int first_player() const override { return data.game_first_player; }
  bool is_terminal() const override { return data.terminal; }
  int num_players() const override { return kNumPlayers; }
  int winner() const override { return data.winner; }

  void reset_with_seed(std::uint64_t seed) override;

  // Helpers for phase/round setup using external RNG (bag-draw.md)
  static int draw_from_regular_bag(BurgundyData& d, int color, std::mt19937_64& rng);
  static int draw_from_black_bag(BurgundyData& d, std::mt19937_64& rng);
  static int draw_from_goods_bag(BurgundyData& d, std::mt19937_64& rng);
  static void setup_phase(BurgundyData& d, std::mt19937_64& rng);
  static void setup_round(BurgundyData& d, std::mt19937_64& rng);

  BurgundyData data{};
  std::vector<BurgundyData> undo_stack{};

 private:
  EditionMode edition_mode_ = EditionMode::k2019;
};

}  // namespace board_ai::burgundy
