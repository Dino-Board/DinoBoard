#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "forestshuffle_data.h"

namespace board_ai::forestshuffle {

enum Phase : std::int8_t {
  kPhaseMain = 0,          // Start of turn: draw deck, take clearing, or play a card
  kPhaseDrawSecond = 1,    // Took 1st card; hand < 10: take 2nd card from deck or clearing
  kPhasePickTree = 2,      // Chose a dweller; pick which own tree/shrub to attach it to
  kPhasePay = 3,           // Pay cost cards from hand into clearing (canonical non-decreasing kind order)
  kPhaseRaccoon = 4,       // Raccoon: place 0..hand cards face-down into cave (or Done to draw that many)
  kPhaseFreePlay = 5,      // Play 1 card matching pending_free_arg for 0 cost (or Done)
  kPhaseFreePlayAll = 6,   // Gnat / Mosquito (BAT) or Water Vole (SAPLING): play any number for 0 cost (or Done)
  kPhaseMole = 7,          // Mole: play any number of cards by paying cost (or Done to draw deferred)
  kPhaseTakeClearing = 8,  // Pick up to pending_take_left cards from clearing into hand or cave (or Done)
};

enum PlayMode : std::int8_t {
  kPlayNormal = 0,
  kPlayFreeOne = 1,
  kPlayFreeAll = 2,
  kPlayMole = 3,
};

enum PendingActionType : std::int8_t {
  kPendNone = 0,
  kPendFreePlay = 1,       // arg = tag idx (0..13) or kFreeArgSqueaker
  kPendFreePlayAll = 2,    // arg = tag idx (BAT) or kFreeArgSapling
  kPendRaccoon = 3,
  kPendMole = 4,
  kPendBear = 5,           // Brown Bear played during Mole: sweep clearing to cave at end of Mole
  kPendPlayAgain = 6,
  kPendDiscardClearing = 7,// Wild Boar (Female): remove all cards from clearing from game
  kPendTakeClearing = 8,   // arg encodes: bit 0..3 = count (0=all of mask), bit 4 = dest (0=hand,1=cave), bit 5..15 = filter mode
};

// Filter modes packed into kPendTakeClearing arg >> 5:
constexpr int kTakeFilterAny = 0;
constexpr int kTakeFilterPlantShrubTree = 1;  // Beehive: all PLANT/SHRUB/TREE -> cave
constexpr int kTakeFilterBat = 2;             // Mosquito bonus: all BAT -> hand

inline int pack_take_clearing_arg(int count, int dest_cave, int filter_mode) {
  return (count & 0xF) | ((dest_cave & 1) << 4) | ((filter_mode & 0x7) << 5);
}

struct ForestShuffleData {
  // Public turn/phase state
  std::int8_t current_player = 0;
  bool terminal = false;
  std::int8_t winner = -1;
  int ply = 0;
  int turn_number = 0;
  std::int8_t phase = kPhaseMain;

  std::int16_t deck_size = 0;
  std::int8_t winter_revealed = 0;
  std::int8_t clearing_count = 0;
  std::int8_t has_alpine = 1;
  std::int8_t has_woodland = 1;

  constexpr std::uint8_t expansion_mask() const noexcept {
    return static_cast<std::uint8_t>((has_alpine != 0 ? kExpAlpine : 0) |
                                     (has_woodland != 0 ? kExpWoodland : 0));
  }
  constexpr int playable_pool_size() const noexcept {
    return playable_pool_for_mode(has_alpine != 0, has_woodland != 0);
  }
  constexpr int removed_at_setup() const noexcept {
    return removed_at_setup_for_mode(has_alpine != 0, has_woodland != 0);
  }
  constexpr int winter1_deck_idx() const noexcept {
    return winter1_deck_idx_for_mode(has_alpine != 0, has_woodland != 0);
  }
  constexpr int deck_init_size() const noexcept {
    return deck_init_size_for_mode(has_alpine != 0, has_woodland != 0);
  }

  // Public pending play state (only set for face-up plays)
  std::int8_t pending_play_mode = kPlayNormal;
  std::int16_t pending_card_id = -1;
  std::int16_t pending_card_kind = -1;  // 0..159 (int16_t!)
  std::int8_t pending_side = -1;
  std::int8_t pending_tree_idx = -1;
  std::int8_t pending_pay_left = 0;
  std::int16_t pending_pay_min_kind = 0;
  std::int8_t pending_bonus_ok = 1;
  std::int8_t pending_paid_count = 0;
  std::int16_t pending_free_arg = -1;   // tag bit idx 0..13, or kFreeArgSqueaker / kFreeArgSapling
  std::int8_t pending_raccoon_placed = 0;
  std::int8_t pending_mole_draws = 0;

  // Public TakeClearing sub-phase state
  std::int8_t pending_take_left = 0;
  std::int8_t pending_take_dest = 0;    // 0 = HAND, 1 = CAVE
  std::int8_t pending_take_filter = 0;  // kTakeFilter*

  // Public pending action queue
  std::int8_t pending_q_len = 0;
  std::array<std::int8_t, kMaxPendingActions> pending_q_type{};
  std::array<std::int16_t, kMaxPendingActions> pending_q_arg{};

  // Public card zones (0/1 bitmaps over physical cards 0..232)
  std::array<std::int8_t, kNumCards> clearing{};
  std::array<std::int8_t, kNumCards> discard_public{};
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> cave_public{};
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> hand_known_public{};
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> hand_maybe_facedown{};

  // Public per-player counters & live score breakdown
  std::array<std::int8_t, kNumPlayers> hand_count{};
  std::array<std::int16_t, kNumPlayers> cave_count{};
  std::array<std::int8_t, kNumPlayers> sapling_count{};
  std::array<std::int16_t, kNumPlayers> secret_cave_count{};

  std::array<std::int8_t, kNumPlayers> tree_count{};
  std::array<std::array<std::int8_t, kMaxTreesPerPlayer>, kNumPlayers> tree_species{};
  std::array<std::array<std::int16_t, kMaxTreesPerPlayer>, kNumPlayers> tree_faceup_card{};
  std::array<std::array<std::int8_t, kMaxTreesPerPlayer>, kNumPlayers> slot_top_count{};
  std::array<std::array<std::array<std::int16_t, kMaxTopStack>, kMaxTreesPerPlayer>, kNumPlayers> slot_top_cards{};
  std::array<std::array<std::int8_t, kMaxTreesPerPlayer>, kNumPlayers> slot_bot_count{};
  std::array<std::array<std::array<std::int16_t, kMaxToadsPerSlot>, kMaxTreesPerPlayer>, kNumPlayers> slot_bot_cards{};
  std::array<std::array<std::int8_t, kMaxTreesPerPlayer>, kNumPlayers> slot_left_count{};
  std::array<std::array<std::array<std::int16_t, kMaxHaresPerSlot>, kMaxTreesPerPlayer>, kNumPlayers> slot_left_cards{};
  std::array<std::array<std::int8_t, kMaxTreesPerPlayer>, kNumPlayers> slot_right_count{};
  std::array<std::array<std::array<std::int16_t, kMaxHaresPerSlot>, kMaxTreesPerPlayer>, kNumPlayers> slot_right_cards{};

  std::array<int, kNumPlayers> scores{};
  std::array<int, kNumPlayers> score_tree{};
  std::array<int, kNumPlayers> score_top_bot{};
  std::array<int, kNumPlayers> score_left_right{};
  std::array<int, kNumPlayers> score_cave{};

  // Owner-only private fields (masked for opponent)
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> hand_cards{};
  std::array<std::array<std::int16_t, kMaxTreesPerPlayer>, kNumPlayers> tree_sapling_card{};
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> cave_secret{};
  std::array<std::int16_t, kNumPlayers> raccoon_min_kind{};
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> vole_allowed{};

  // All-hidden fields (masked for all players)
  std::array<std::int16_t, kDeckInitSize> deck{};
  std::array<std::int8_t, kNumCards> initial_removed{};
};

struct ForestShuffleState final : public CloneableState<ForestShuffleState> {
  static constexpr std::int8_t kPlaceholderInt8 = -99;
  static constexpr std::int16_t kPlaceholderInt16 = -99;

  ForestShuffleData data;
  std::vector<ForestShuffleData> undo_stack_;
  ForestShuffleMixMode mix_mode_ = ForestShuffleMixMode::kFixedBoth;

  explicit ForestShuffleState(ForestShuffleMixMode mode = ForestShuffleMixMode::kFixedBoth);

  ForestShuffleMixMode mix_mode() const noexcept { return mix_mode_; }
  void set_mix_mode(ForestShuffleMixMode mode) noexcept { mix_mode_ = mode; }
  std::uint8_t expansion_mask() const noexcept { return data.expansion_mask(); }

  static const viz::VisibilitySchema& schema();

  void reset_with_seed(std::uint64_t seed) override;

  void reset_from_setup(const std::vector<int>& removed,
                        const std::vector<int>& deck_cards,
                        bool has_alpine,
                        bool has_woodland);

  void reset_from_setup(const std::array<int, kRemovedAtSetup>& removed_90,
                        const std::array<int, kDeckInitSize>& deck_143);

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  int current_player() const override { return data.current_player; }
  int num_players() const override { return kNumPlayers; }
  bool is_terminal() const override { return data.terminal; }
  int winner() const override { return data.winner; }

  std::vector<int> winners() const override {
    if (!data.terminal) return {};
    if (data.winner >= 0) return {data.winner};
    return {0, 1};
  }
  std::vector<int> losers() const override {
    if (!data.terminal || data.winner < 0) return {};
    return {1 - data.winner};
  }
};

}  // namespace board_ai::forestshuffle
