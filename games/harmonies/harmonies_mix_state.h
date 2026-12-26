#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "harmonies_card_data.h"
#include "harmonies_state.h"

namespace board_ai::harmonies {

// Runtime board-side & expansion mix mode for Harmonies V2 (`harmonies_mix`).
enum class MixMode : std::uint8_t {
  kMixAll = 0,            // 25% each {Side A, Side B} x {Base 32, Pulse 42}
  kFixedSideA_Base = 1,   // Side A (23 hexes, river) + Base 32 cards
  kFixedSideB_Base = 2,   // Side B (25 hexes, islands) + Base 32 cards
  kFixedSideA_Pulse = 3,  // Side A (23 hexes, river) + Base+Pulse 42 cards
  kFixedSideB_Pulse = 4,  // Side B (25 hexes, islands) + Base+Pulse 42 cards
};

// Fixed-capacity board & prefix-compatible action space (1248 actions).
// On (Side B, Pulse Off), every legal ActionId lies in [0, 987] and matches
// legacy `harmonies_tok` (Board<kSideB>) integer-for-integer.
constexpr int kMaxHexes = Board<kSideB>::kHexes;            // 25
constexpr int kMixActSelectSlotBase = 0;                    // [0, 5)
constexpr int kMixActTakeBaseCardBase = 5;                  // [5, 37)   card_id 1..32
constexpr int kMixActPlaceTokenBase = 37;                   // [37, 187) hex 0..24 * 6 + (color-1)
constexpr int kMixActPlaceBaseCubeBase = 187;               // [187, 987) hex 0..24 * 32 + (card_id-1)
constexpr int kMixActEndTurn = 987;                         // 987
constexpr int kMixActTakePulseCardBase = 988;               // [988, 998) card_id 33..42
constexpr int kMixActPlacePulseCubeBase = 998;              // [998, 1248) hex 0..24 * 10 + (card_id-33)
constexpr int kMixActionSpace = 1248;

constexpr int encode_mix_take_card(int card_id) {
  return (card_id <= kNumBaseCards)
             ? (kMixActTakeBaseCardBase + (card_id - 1))
             : (kMixActTakePulseCardBase + (card_id - kNumBaseCards - 1));
}

constexpr int encode_mix_place_token(int hex, int color_1based) {
  return kMixActPlaceTokenBase + hex * kColors + (color_1based - 1);
}

constexpr int encode_mix_place_cube(int hex, int card_id) {
  return (card_id <= kNumBaseCards)
             ? (kMixActPlaceBaseCubeBase + hex * kNumBaseCards + (card_id - 1))
             : (kMixActPlacePulseCubeBase + hex * kNumPulseCards +
                (card_id - kNumBaseCards - 1));
}

template <int NPlayers = 2>
class HarmoniesMixState final : public CloneableState<HarmoniesMixState<NPlayers>> {
 public:
  static_assert(NPlayers >= 2 && NPlayers <= 4);

  struct UndoRecord {
    int current_player = 0;
    int winner = -1;
    bool terminal = false;
    bool end_triggered = false;
    bool turn_started = false;
    bool took_card_this_turn = false;
    std::array<std::int8_t, kColors> selected_tokens{};
    std::array<std::array<int, kColors>, kSlots> central_board_counts{};
    std::array<std::int8_t, kSlots> animal_market{};
    std::array<std::int8_t, kNumAllCards> animal_deck{};
    int animal_deck_count = 0;
    std::array<std::int8_t, kNumAllCards> completed_cards{};
    std::array<int, kColors> pouch_counts{};
    std::array<std::array<std::int8_t, kMaxHexes>, NPlayers> tower_type{};
    std::array<std::array<std::int8_t, kMaxHexes>, NPlayers> has_animal{};
    std::array<std::array<std::int8_t, kHandSize>, NPlayers> held_cards{};
    std::array<std::array<std::int8_t, kHandSize>, NPlayers> cube_remaining{};
    std::array<std::array<std::int8_t, kHandSize>, NPlayers> cube_initial{};
    std::array<std::int8_t, NPlayers> space_remaining{};
    std::array<int, NPlayers> animal_scores{};
    std::array<int, NPlayers> landscape_scores{};
  };

  explicit HarmoniesMixState(MixMode mode = MixMode::kMixAll);

  static const viz::VisibilitySchema& schema();
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  MixMode mix_mode() const { return mix_mode_; }
  int num_hexes() const {
    return board_side == kSideB ? Board<kSideB>::kHexes : Board<kSideA>::kHexes;
  }
  int active_hexes() const { return num_hexes(); }
  int num_active_cards() const {
    return pulse_enabled ? kNumAllCards : kNumBaseCards;
  }
  static int tower_height(int tt) {
    return HarmoniesState<2, kSideB>::tower_height(tt);
  }

  // ---- Public episode configuration (schema-declared!) ----
  int board_side = kSideB;     // 0 = kSideA (23 hexes), 1 = kSideB (25 hexes)
  bool pulse_enabled = false;  // false = 32 base cards, true = 42 base+Pulse cards

  // ---- Public scalars / small arrays ----
  int current_player_ = 0;
  int game_first_player_ = 0;
  int winner_ = -1;
  bool terminal = false;
  bool end_triggered = false;

  bool turn_started = false;
  bool took_card_this_turn = false;
  std::array<std::int8_t, kColors> selected_tokens{};

  std::array<std::array<int, kColors>, kSlots> central_board_counts{};
  std::array<std::int8_t, kSlots> animal_market{};

  // Hidden draw pile membership (1 = in draw pile, 0 = drawn/unused).
  std::array<std::int8_t, kNumAllCards> animal_deck{};
  int animal_deck_count = 0;
  std::array<std::int8_t, kNumAllCards> completed_cards{};

  std::array<int, kColors> pouch_counts{};

  // Per-player public state (padded to kMaxHexes = 25; slots 23..24 stay 0 on Side A).
  std::array<std::array<std::int8_t, kMaxHexes>, NPlayers> tower_type{};
  std::array<std::array<std::int8_t, kMaxHexes>, NPlayers> has_animal{};
  std::array<std::array<std::int8_t, kHandSize>, NPlayers> held_cards{};
  std::array<std::array<std::int8_t, kHandSize>, NPlayers> cube_remaining{};
  std::array<std::array<std::int8_t, kHandSize>, NPlayers> cube_initial{};
  std::array<std::int8_t, NPlayers> space_remaining{};
  std::array<int, NPlayers> animal_scores{};
  std::array<int, NPlayers> landscape_scores{};

  // Used ONLY by do_action_deterministic_impl / undo_action_impl (never on MCTS fast path).
  std::vector<UndoRecord> undo_stack;

  // ---- IGameState overrides ----
  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid,
                       const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid,
                       const viz::VizTensor& v,
                       int perspective) const override;
  void mask_field_slot(viz::FieldId fid,
                       const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid,
                           const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid,
                        const std::vector<int>& idx,
                        const std::any& value) override;

  int current_player() const override { return current_player_; }
  int first_player() const override { return game_first_player_; }
  bool is_terminal() const override { return terminal; }
  int num_players() const override { return NPlayers; }
  int winner() const override { return winner_; }
  std::vector<int> first_place() const;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;

  void reset_with_seed(std::uint64_t seed) override;

 private:
  MixMode mix_mode_ = MixMode::kMixAll;
};

template <int NPlayers = 2>
class HarmoniesMixBeliefTracker final : public IBeliefTracker {
 public:
  void init(IGameState& state, int perspective,
            const AnyMap& payload) override;
  void observe_public_event(
      int actor, ActionId action,
      const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer,
                        std::mt19937_64& rng) const override;
  std::unique_ptr<IBeliefTracker> clone() const override;
  AnyMap serialize() const override;
};

extern template class HarmoniesMixState<2>;
extern template class HarmoniesMixBeliefTracker<2>;

template <int NPlayers = 2>
AnyMap serialize_harmonies_mix(const IGameState& state);

AnyMap describe_harmonies_mix(ActionId a);

std::vector<PublicEvent> extract_harmonies_mix_events(
    const IGameState& before, ActionId action,
    const IGameState& after, int perspective);

template <int NPlayers = 2>
void apply_harmonies_mix_public_state(
    IGameState& state, const AnyMap& snap, int receiver_seat);

extern template AnyMap serialize_harmonies_mix<2>(const IGameState& state);
extern template void apply_harmonies_mix_public_state<2>(
    IGameState& state, const AnyMap& snap, int receiver_seat);

}  // namespace board_ai::harmonies
