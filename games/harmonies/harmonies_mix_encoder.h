#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/feature_encoder.h"
#include "../../engine/core/game_interfaces.h"
#include "harmonies_card_data.h"
#include "harmonies_mix_state.h"
#include "harmonies_net_adapter.h"

namespace board_ai::harmonies {

// ---- Unified Mixed-Mode V2 Token Transformer Encoder (`harmonies_mix`) ----
//
// Encodes all 4 combinations of {Side A (23 hexes, River), Side B (25 hexes,
// Islands)} x {Base 32 cards, Base+Pulse 42 cards} into one 128-dim variable
// token stream with:
//   - Full dense attention (`graph_sparse_mask = false`)
//   - Multi-board 2D axial coordinates (`token_positions = true`, radius <= 6;
//     `has_position = 1` on my Cell/Cube tokens, `1 + k` on opponent k's OppCell)
//   - Non-zero 2D RelationBias (`rel_key` col 121, 6 `rel_links` cols 122..127):
//       1..5   = market Card slots (sorted by card_id)
//       6..9   = my held Card slots (sorted by card_id)
//       10..13 = opponent held Card slots (sorted by card_id)
//       14..38 = my Cell hexes 0..24
//       39..63 = opponent Cell hexes 0..24
//     Cube links to its Card (6..9) and its Cell (14..38); Cell/OppCell link
//     to up to 6 Card keys (1..13) where that hex is ready / 1-step / pattern.
//   - Prefix-compatible `action_space = 1248` (`kMixActionSpace`) bound via 6
//     pointer heads on Cell/Slot/Card/Cube anchors + global head for `end_turn`.
//   - Sample-dependent 4x Klein-4 board symmetry (`sample_symmetry_count() = 4`)
//     dispatching dynamically to Side A or Side B via Global `board_side_is_b`.

#define HARMONIES_MIX_GLOBAL_FEATURES(X)                                                    \
  X(board_side_is_b, 1) X(pulse_enabled, 1) X(phase, 3) X(turn_started, 1)                  \
  X(took_card, 1) X(end_triggered, 1) X(my_turn, 1) X(pool, 6) X(pool_total, 1)             \
  X(pouch, 6) X(pouch_total, 1) X(pouch_ratio, 6) X(deck_count, 1) X(market_cards, 1)       \
  X(refills_left, 1) X(min_spaces, 1) X(unseen_habitat, 6) X(unseen_3color, 1)              \
  X(unseen_pulse, 1) X(unseen_chiral, 1)

#define HARMONIES_MIX_PLAYER_FEATURES(X)                                                    \
  X(seat, 4) X(to_move, 1) X(first_player, 1) X(animal_score, 1) X(landscape_score, 1)      \
  X(total_score, 1) X(margin, 1) X(trees, 1) X(mountains, 1) X(fields, 1) X(buildings, 1)   \
  X(water, 1) X(water_progress, 1) X(spaces, 1) X(spaces_raw, 1) X(cubes_placed, 1)         \
  X(cards_held, 1) X(remaining_cube_cap, 1) X(held_pulse, 1) X(held_chiral, 1)              \
  X(card_points_open, 1) X(ready_points, 1) X(ready_marginal_sum, 1) X(ready_cubes, 1)      \
  X(one_step_points, 1) X(within_one_step_points, 1) X(potential_total, 1)                  \
  X(potential_margin, 1) X(potential_1step_total, 1) X(potential_1step_margin, 1)           \
  X(color_need, 6) X(best_color_delta, 6)

#define HARMONIES_MIX_SLOT_FEATURES(X)                                                      \
  X(tokens, 6) X(total, 1) X(best_landscape, 1) X(advancing, 1) X(completing, 1)            \
  X(opp_best_landscape, 1) X(opp_advancing, 1) X(opp_completing, 1)

#define HARMONIES_MIX_CARD_FEATURES(X)                                                      \
  X(market, 1) X(my_hand, 1) X(opp_hand, 1) X(holder_seat, 4) X(rank, 4) X(mkt_rank, 5)     \
  X(pattern_size, 1) X(is_pulse, 1) X(is_chiral, 1) X(need, 6) X(habitat, 6)                \
  X(piece_desc, 32) X(cubes_total, 1) X(cubes_left, 1) X(points_now, 1) X(next_points, 1)   \
  X(remaining_points, 1) X(full_points, 1) X(missing, 1) X(no_fit, 1) X(ready, 1)           \
  X(one_step_anchors, 1) X(placeable, 1) X(opp_missing, 1) X(opp_ready, 1)                  \
  X(opp_one_step_anchors, 1)

#define HARMONIES_MIX_CELL_FEATURES(X)                                                      \
  X(tower, 13) X(height, 1) X(top_color, 7) X(animal, 1) X(degree, 1) X(points, 1)          \
  X(field_group, 1) X(water_group, 1) X(water_join, 1) X(nb_colours, 1) X(nb_empty, 1)      \
  X(can_place, 6) X(legal, 6) X(delta, 6) X(nb_dir, 12) X(card_part, 4) X(card_missing, 4)  \
  X(card_ready, 4) X(card_missing_1, 4) X(card_advance, 24) X(mkt_part, 5)                  \
  X(mkt_missing, 5) X(mkt_ready, 5)

#define HARMONIES_MIX_OPP_CELL_FEATURES(X)                                                  \
  X(owner_seat, 3) X(tower, 13) X(height, 1) X(top_color, 7) X(animal, 1) X(degree, 1)      \
  X(points, 1) X(field_group, 1) X(water_group, 1) X(water_join, 1) X(nb_colours, 1)        \
  X(nb_empty, 1) X(delta, 6) X(nb_dir, 12) X(opp_card_part, 4) X(opp_card_missing, 4)       \
  X(opp_card_ready, 4) X(opp_card_missing_1, 4)

#define HARMONIES_MIX_CUBE_FEATURES(X)                                                      \
  X(rank, 4) X(points, 1) X(completes, 1) X(cubes_left, 1) X(blocks, 1) X(is_pulse, 1)      \
  X(is_chiral, 1)

#define HARMONIES_MIX_ENUM(name, width) name, name##_last = name + (width) - 1,
namespace hmgf { enum : int { HARMONIES_MIX_GLOBAL_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
namespace hmpf { enum : int { HARMONIES_MIX_PLAYER_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
namespace hmsf { enum : int { HARMONIES_MIX_SLOT_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
namespace hmkf { enum : int { HARMONIES_MIX_CARD_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
namespace hmcf { enum : int { HARMONIES_MIX_CELL_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
namespace hmof { enum : int { HARMONIES_MIX_OPP_CELL_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
namespace hmqf { enum : int { HARMONIES_MIX_CUBE_FEATURES(HARMONIES_MIX_ENUM) kCount }; }
#undef HARMONIES_MIX_ENUM

template <int NPlayers = 2>
class HarmoniesMixTokenEncoder final : public IFeatureEncoder {
 public:
  static_assert(NPlayers >= 2 && NPlayers <= 4);

  enum TokenType {
    kGlobalToken = 0,
    kPlayerToken = 1,
    kSlotToken = 2,
    kCardToken = 3,
    kCellToken = 4,
    kOppCellToken = 5,
    kCubeToken = 6,
    kTokenTypeCount = 7,
  };

  static constexpr int kHeader = 7;
  static constexpr int kFeatures = hmcf::kCount;          // 114
  static constexpr int kRelKeyCol = kHeader + kFeatures;  // 121
  static constexpr int kRelLinkCol = kRelKeyCol + 1;      // 122
  static constexpr int kRelLinkCount = 6;                 // [122..127]
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 128 (% 8 == 0)
  static_assert(kTokenDim == 128 && (kTokenDim % 8) == 0);

  static constexpr int kNumHeads = kColors;               // 6
  static constexpr int kNumEntities = 1 + kNumAllCards;   // 43 (0=none, 1..32 base, 33..42 Pulse)

  // Relation ID space:
  //   1..5   : market cards sorted by card_id
  //   6..9   : my held cards sorted by card_id
  //   10..13 : opp 1 held cards sorted by card_id (10 + (k-1)*4 + rank for seat offset k>=1)
  //   14 + k * kMaxHexes + h : seat offset k's cell hex h
  static constexpr int kRelMarketBase = 1;
  static constexpr int kRelMyHandBase = 6;
  static constexpr int kRelOppHandBase = 10;
  static constexpr int kRelCellBase = 10 + (NPlayers - 1) * kHandSize;  // 14 for 2p
  static constexpr int kRelMaxId = kRelCellBase + NPlayers * kMaxHexes;  // 64 for 2p

  // 0-indexed anchor bases (token column [2] stores 1 + anchor_idx).
  static constexpr int kAnchorCell = 0;                                   // + hex (0..24), heads 0..5 -> place_token
  static constexpr int kAnchorSlot = kAnchorCell + kMaxHexes;             // + slot (0..4), head 0 -> select_slot
  static constexpr int kAnchorCard = kAnchorSlot + kSlots;                // + (cid - 1) (0..41), head 0 -> take_card
  static constexpr int kAnchorCube = kAnchorCard + kNumAllCards;          // + hex * 42 + (cid - 1), head 0 -> place_cube
  static constexpr int kNumAnchors = kAnchorCube + kMaxHexes * kNumAllCards;  // 1122

  HarmoniesMixTokenEncoder();

  int action_space() const override { return kMixActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  int sample_symmetry_count() const override { return 4; }
  void apply_sample_symmetry(int g, float* features, std::size_t feature_len,
                             float* const* action_rows, int num_action_rows) const override;

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

extern template class HarmoniesMixTokenEncoder<2>;

// Projects a `HarmoniesMixState<2>` configured as (Side B, Pulse Off) into
// `HarmoniesState<2, kSideB>` and runs `HarmoniesTokenEncoder<2, kSideB>`,
// producing bit-for-bit identical [N, 86] tokens and [988] legal masks to
// legacy `harmonies_tok` for benchmark evaluation against `harmonies_tok_2p.onnx`.
class HarmoniesMixToLegacySideBV1Encoder final : public IFeatureEncoder {
 public:
  HarmoniesMixToLegacySideBV1Encoder() = default;

  int action_space() const override { return inner_.action_space(); }  // 988
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return inner_.token_layout(); }
  std::vector<EncoderSymmetry> symmetries() const override { return inner_.symmetries(); }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;

 private:
  HarmoniesTokenEncoder<2, kSideB> inner_{};
};

}  // namespace board_ai::harmonies
