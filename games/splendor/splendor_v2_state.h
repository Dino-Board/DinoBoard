#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "splendor_state.h"

namespace board_ai::splendor_v2 {

using board_ai::splendor::kColorCount;
using board_ai::splendor::kHiddenCardId;
using board_ai::splendor::kMaxPlies;
using board_ai::splendor::kTargetPoints;
using board_ai::splendor::kTokenTypes;
using board_ai::splendor::SplendorCard;
using board_ai::splendor::splendor_card_pool;
using board_ai::splendor::splendor_nobles;

// Multiset sizes for single-step token return from 6 token types (5 gems + gold):
//   k=1: C(6, 1) = 6
//   k=2: C(6+2-1, 2) = 21
//   k=3: C(6+3-1, 3) = 56
constexpr int kReturn1CombosCount = 6;
constexpr int kReturn2CombosCount = 21;
constexpr int kReturn3CombosCount = 56;
constexpr int kReturnTotalCombosCount =
    kReturn1CombosCount + kReturn2CombosCount + kReturn3CombosCount;  // 83

// Payment modes in Step 2 of card purchase:
//   0     : normal payment (spend colored gems up to net cost, cover shortfall with gold)
//   1..5  : voluntarily replace 1 colored gem of color (mode - 1) with 1 spare gold
constexpr int kPaymentModeCount = 6;

const std::array<std::array<int, 2>, kReturn2CombosCount>& return_two_combos();
const std::array<std::array<int, 3>, kReturn3CombosCount>& return_three_combos();

template <int NPlayers>
struct SplendorV2Config {
  static_assert(NPlayers >= 2 && NPlayers <= 4);
  static constexpr int kPlayers = NPlayers;
  static constexpr int kGemCount = NPlayers == 2 ? 4 : (NPlayers == 3 ? 5 : 7);
  static constexpr int kGoldCount = 5;
  static constexpr int kNobleCount = NPlayers + 1;

  // Main-turn & noble offsets 0 .. (60 + kNobleCount - 1) match V1 1-to-1.
  static constexpr int kBuyFaceupOffset = 0;
  static constexpr int kBuyFaceupCount = 12;
  static constexpr int kReserveFaceupOffset = kBuyFaceupOffset + kBuyFaceupCount;
  static constexpr int kReserveFaceupCount = 12;
  static constexpr int kReserveDeckOffset = kReserveFaceupOffset + kReserveFaceupCount;
  static constexpr int kReserveDeckCount = 3;
  static constexpr int kBuyReservedOffset = kReserveDeckOffset + kReserveDeckCount;
  static constexpr int kBuyReservedCount = 3;
  static constexpr int kTakeThreeOffset = kBuyReservedOffset + kBuyReservedCount;
  static constexpr int kTakeThreeCount = 10;
  static constexpr int kTakeTwoDifferentOffset = kTakeThreeOffset + kTakeThreeCount;
  static constexpr int kTakeTwoDifferentCount = 10;
  static constexpr int kTakeOneOffset = kTakeTwoDifferentOffset + kTakeTwoDifferentCount;
  static constexpr int kTakeOneCount = 5;
  static constexpr int kTakeTwoSameOffset = kTakeOneOffset + kTakeOneCount;
  static constexpr int kTakeTwoSameCount = 5;
  static constexpr int kChooseNobleOffset = kTakeTwoSameOffset + kTakeTwoSameCount;
  static constexpr int kChooseNobleCount = kNobleCount;

  // Step-2 payment selection (6 modes: normal + 5 voluntary gold-for-color replacements)
  static constexpr int kPayOffset = kChooseNobleOffset + kChooseNobleCount;
  static constexpr int kPayCount = kPaymentModeCount;

  // Single-step combination token return (6 + 21 + 56 = 83 actions)
  static constexpr int kReturnTokenOffset = kPayOffset + kPayCount;
  static constexpr int kReturn1Offset = kReturnTokenOffset;
  static constexpr int kReturn1Count = kReturn1CombosCount;
  static constexpr int kReturn2Offset = kReturn1Offset + kReturn1Count;
  static constexpr int kReturn2Count = kReturn2CombosCount;
  static constexpr int kReturn3Offset = kReturn2Offset + kReturn2Count;
  static constexpr int kReturn3Count = kReturn3CombosCount;
  static constexpr int kReturnTokenCount = kReturnTotalCombosCount;

  static constexpr int kPassAction = kReturnTokenOffset + kReturnTokenCount;
  static constexpr int kActionSpace = kPassAction + 1;  // 2p: 153, 3p: 154, 4p: 155

  static constexpr int kPerPlayerFeatures = 15;
  static constexpr int kPerPlayerReserves = 3 * 13;
  // V1 flat features + 15 pending-payment features (is_choose_payment + from_reserve + 13 card dims)
  static constexpr int kFeatureDim = 6 + kPerPlayerFeatures * kPlayers +
      kNobleCount * 6 + 12 * 13 + kPerPlayerReserves * kPlayers + 7 + 15;
};

enum class SplendorV2TurnStage : std::int8_t {
  kNormal = 0,
  kReturnTokens = 1,
  kChooseNoble = 2,
  kChoosePayment = 3,
};

template <int NPlayers>
struct SplendorV2Data {
  using Cfg = SplendorV2Config<NPlayers>;
  int current_player = 0;
  std::int8_t first_player = 0;
  int plies = 0;
  int final_round_remaining = -1;
  std::int8_t stage = static_cast<std::int8_t>(SplendorV2TurnStage::kNormal);
  int pending_returns = 0;
  std::array<std::int8_t, Cfg::kNobleCount> pending_noble_slots{};
  std::int8_t pending_nobles_size = 0;
  // Pending purchase selected in Step 1 (`kNormal` -> `kChoosePayment`):
  //   pending_buy_source: 0..11 = tableau[tier][slot], 12..14 = reserved[player][idx], -1 = none
  //   pending_buy_cid   : public card id (0..89) being paid for, -1 = none
  std::int8_t pending_buy_source = -1;
  std::int16_t pending_buy_cid = -1;
  std::int16_t forced_draw_override = -1;
  int winner = -1;
  bool terminal = false;
  bool shared_victory = false;
  bool team_2v2 = false;
  std::array<int, Cfg::kPlayers> scores{};

  std::array<std::int8_t, kTokenTypes> bank{};
  std::array<std::array<std::int8_t, kTokenTypes>, Cfg::kPlayers> player_gems{};
  std::array<std::array<std::int8_t, kColorCount>, Cfg::kPlayers> player_bonuses{};
  std::array<std::int16_t, Cfg::kPlayers> player_points{};
  std::array<std::int16_t, Cfg::kPlayers> player_cards_count{};
  std::array<std::int16_t, Cfg::kPlayers> player_nobles_count{};

  std::array<std::array<std::int16_t, 3>, Cfg::kPlayers> reserved{};
  std::array<std::array<std::int8_t, 3>, Cfg::kPlayers> reserved_visible{};
  std::array<std::array<std::int8_t, 3>, Cfg::kPlayers> reserved_tier{};
  std::array<std::int8_t, Cfg::kPlayers> reserved_size{};

  std::array<std::vector<std::int16_t>, 3> decks{};
  std::array<std::int16_t, 3> deck_sizes{};
  std::array<std::array<std::int16_t, 4>, 3> tableau{};
  std::array<std::int8_t, 3> tableau_size{};

  std::array<std::int16_t, Cfg::kNobleCount> nobles{};
  std::int8_t nobles_size = 0;
};

template <int NPlayers>
struct SplendorV2PersistentNode {
  std::shared_ptr<const SplendorV2PersistentNode<NPlayers>> parent{};
  ActionId action_from_parent = -1;
  mutable std::shared_ptr<const SplendorV2Data<NPlayers>> materialized{};
};

template <int NPlayers>
class SplendorV2PersistentState {
 public:
  SplendorV2PersistentState() = default;
  explicit SplendorV2PersistentState(
      std::shared_ptr<const SplendorV2PersistentNode<NPlayers>> node);

  static SplendorV2PersistentState root_from_state(
      std::mt19937_64& rng, bool team_2v2 = false);

  bool valid() const { return static_cast<bool>(node_); }
  const SplendorV2Data<NPlayers>& data() const;
  SplendorV2PersistentState advance(ActionId action, std::mt19937_64& rng) const;
  StateHash64 state_hash() const;

 private:
  std::shared_ptr<const SplendorV2PersistentNode<NPlayers>> node_{};
};

template <int NPlayers>
struct SplendorV2UndoFrame {
  SplendorV2PersistentState<NPlayers> persistent{};
  std::vector<viz::VizTensor> viz_snapshot{};
};

template <int NPlayers>
struct SplendorV2State final : public CloneableState<SplendorV2State<NPlayers>> {
  using Cfg = SplendorV2Config<NPlayers>;
  SplendorV2PersistentState<NPlayers> persistent{};
  std::vector<SplendorV2UndoFrame<NPlayers>> undo_stack{};
  bool team_2v2 = false;

  explicit SplendorV2State(bool team_2v2_mode = false);

  static const viz::VisibilitySchema& schema();

  void reset_with_seed(std::uint64_t seed) override;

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
  void mask_field_slot(viz::FieldId fid,
                       const std::vector<int>& idx) override;
  void mask_all_hidden_slots(
      const viz::VisibilitySchema& schema, int perspective) override;
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }
  int current_player() const override;
  int first_player() const override;
  bool is_terminal() const override;
  bool is_turn_start() const override;
  int num_players() const override { return Cfg::kPlayers; }
  int winner() const override;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;
};

extern template struct SplendorV2Data<2>;
extern template struct SplendorV2Data<3>;
extern template struct SplendorV2Data<4>;
extern template class SplendorV2PersistentState<2>;
extern template class SplendorV2PersistentState<3>;
extern template class SplendorV2PersistentState<4>;
extern template struct SplendorV2State<2>;
extern template struct SplendorV2State<3>;
extern template struct SplendorV2State<4>;

}  // namespace board_ai::splendor_v2
