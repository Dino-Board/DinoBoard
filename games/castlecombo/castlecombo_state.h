#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "castlecombo_data.h"

namespace board_ai::castlecombo {

// 5-category endgame score breakdown (sums identically to final_vp[player]).
using ScoreBreakdown = std::array<int, kNumScoreCategories>;

constexpr DeckType opposite_deck(DeckType d) noexcept {
  return d == DeckType::kCastle ? DeckType::kVillage : DeckType::kCastle;
}

// External world-coordinate card descriptor for BGA / HullQin / GamePark state loading.
struct WorldCardInit {
  int x = 0;
  int y = 0;
  int card_id = kEmptyCard;  // 0..89 if known, or kFaceDownCastle(-2)/kFaceDownVillage(-3)/kFaceDownUnknownDeck(-4)/-1 if untracked
  CellState state = CellState::kCellFaceUp;
  int purse_gold = 0;
  int lock_key = 0;
  int order = 0;
};

class CastleComboState final : public CloneableState<CastleComboState> {
 public:
  static constexpr int kNumSchemaFields = 39;
  static constexpr int kMaxFaceDownCards = kMaxPlayers * kGridCells;

  struct UndoRecord {
    std::int8_t has_expansion = 0;
    int current_player = 0;
    int game_first_player = 0;
    bool terminal = false;
    int winner = -1;
    Phase phase = Phase::kPhaseTurn;
    DeckType messenger = DeckType::kVillage;
    std::int8_t key_spent_this_turn = 0;
    std::int8_t lock_used_this_turn = 0;
    std::int8_t active_source_card = kEmptyCard;
    std::int8_t active_cell = -1;
    std::int8_t bought_cell = -1;
    ReturnStep return_step = ReturnStep::kRetToTurn;
    int castle_river_len = 0;
    int village_river_len = 0;
    int castle_deck_len = 0;
    int village_deck_len = 0;
    int castle_discard_len = 0;
    int village_discard_len = 0;
    std::array<std::int8_t, kRiverSize> castle_river{};
    std::array<std::int8_t, kRiverSize> village_river{};
    std::array<std::int8_t, kMaxDeckSize> castle_discard{};
    std::array<std::int8_t, kMaxDeckSize> village_discard{};
    std::array<int, kMaxPlayers> gold{};
    std::array<int, kMaxPlayers> keys{};
    std::array<std::int8_t, kMaxPlayers> tableau_count{};
    std::array<std::int8_t, kMaxPlayers> grid_h{};
    std::array<std::int8_t, kMaxPlayers> grid_w{};
    std::array<int, kMaxPlayers> final_vp{};
    std::array<int, kMaxPlayers> leftover_gold{};
    std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_state{};
    std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_card{};
    std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_purse_gold{};
    std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_lock_key{};
    std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_order{};
    std::array<std::int8_t, kMaxDeckSize> castle_deck{};
    std::array<std::int8_t, kMaxDeckSize> village_deck{};
    std::array<std::int8_t, kMaxPlayers> origin_x{};
    std::array<std::int8_t, kMaxPlayers> origin_y{};
    int known_buried_len = 0;
    std::array<std::int8_t, kMaxFaceDownCards> known_buried_cards{};
  };

  explicit CastleComboState(MixMode mode = MixMode::kMixAll,
                            int num_players = kDefaultPlayers);

  static const viz::VisibilitySchema& schema_for_players(int num_players);
  static const viz::VisibilitySchema& schema() {
    return schema_for_players(kDefaultPlayers);
  }
  const viz::VisibilitySchema& schema_ref() const override {
    return schema_for_players(num_players_);
  }

  MixMode mix_mode() const noexcept { return mix_mode_; }
  void set_mix_mode(MixMode mode) noexcept { mix_mode_ = mode; }
  bool is_expansion() const noexcept { return has_expansion != 0; }
  int active_deck_capacity() const noexcept {
    return has_expansion != 0 ? kMaxDeckSize : kBaseDeckSize;
  }
  int num_active_cards() const noexcept {
    return has_expansion != 0 ? kNumTotalCards : kNumBaseCards;
  }

  // ---- Schema-backed public scalars ----
  std::int8_t has_expansion = 0;  // 0 = Base (78 cards), 1 = Out of the Oubliette! (90 cards)
  int current_player_ = 0;
  int game_first_player_ = 0;
  bool terminal_ = false;
  int winner_ = -1;
  Phase phase = Phase::kPhaseTurn;
  DeckType messenger = DeckType::kVillage;
  std::int8_t key_spent_this_turn = 0;
  std::int8_t lock_used_this_turn = 0;
  std::int8_t active_source_card = kEmptyCard;
  std::int8_t active_cell = -1;
  std::int8_t bought_cell = -1;
  ReturnStep return_step = ReturnStep::kRetToTurn;

  int castle_river_len = 0;
  int village_river_len = 0;
  int castle_deck_len = 0;
  int village_deck_len = 0;
  int castle_discard_len = 0;
  int village_discard_len = 0;

  // ---- Schema-backed public markets & discards (padded with kEmptyCard = -1) ----
  std::array<std::int8_t, kRiverSize> castle_river{};
  std::array<std::int8_t, kRiverSize> village_river{};
  std::array<std::int8_t, kMaxDeckSize> castle_discard{};
  std::array<std::int8_t, kMaxDeckSize> village_discard{};

  // ---- Schema-backed per-player public fields (active seats 0 .. num_players_ - 1) ----
  std::array<int, kMaxPlayers> gold{};
  std::array<int, kMaxPlayers> keys{};
  std::array<std::int8_t, kMaxPlayers> tableau_count{};
  std::array<std::int8_t, kMaxPlayers> grid_h{};
  std::array<std::int8_t, kMaxPlayers> grid_w{};
  std::array<int, kMaxPlayers> final_vp{};
  std::array<int, kMaxPlayers> leftover_gold{};

  std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_state{};
  std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_card{};
  std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_purse_gold{};
  std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_lock_key{};
  std::array<std::array<std::int8_t, kGridCells>, kMaxPlayers> grid_order{};

  // ---- Schema-backed public sorted buried card IDs (known_buried_len = -1 if unknown on reconnect) ----
  int known_buried_len = 0;
  std::array<std::int8_t, kMaxFaceDownCards> known_buried_cards{};

  // ---- Schema-backed viz::all_hidden draw decks (index 0 = top of deck, padded -1) ----
  std::array<std::int8_t, kMaxDeckSize> castle_deck{};
  std::array<std::int8_t, kMaxDeckSize> village_deck{};

  // Used only by deterministic undo path (empty on MCTS fast path -> zero heap copy cost).
  std::vector<UndoRecord> undo_stack;
  void push_undo();
  void pop_undo();

  // ---- Convenience size & neighbor accessors ----
  int castle_deck_size() const noexcept { return castle_deck_len; }
  int village_deck_size() const noexcept { return village_deck_len; }
  int castle_river_size() const noexcept { return castle_river_len; }
  int village_river_size() const noexcept { return village_river_len; }
  int castle_discard_size() const noexcept { return castle_discard_len; }
  int village_discard_size() const noexcept { return village_discard_len; }

  int left_neighbor(int player) const noexcept {
    return (player + num_players_ - 1) % num_players_;
  }
  int right_neighbor(int player) const noexcept {
    return (player + 1) % num_players_;
  }

  // Returns canonical card ID (0..89) iff cell is face-up, else kEmptyCard (-1).
  int face_up_card(int player, int cell) const noexcept {
    if (grid_state[static_cast<std::size_t>(player)][static_cast<std::size_t>(cell)] ==
        static_cast<std::int8_t>(CellState::kCellFaceUp)) {
      return grid_card[static_cast<std::size_t>(player)][static_cast<std::size_t>(cell)];
    }
    return kEmptyCard;
  }

  CellState cell_state_enum(int player, int cell) const noexcept {
    return static_cast<CellState>(
        grid_state[static_cast<std::size_t>(player)][static_cast<std::size_t>(cell)]);
  }

  // Non-schema external world coordinate origin (excluded from VisibilitySchema & hash).
  int origin_x(int player) const noexcept {
    return origin_x_[static_cast<std::size_t>(player)];
  }
  int origin_y(int player) const noexcept {
    return origin_y_[static_cast<std::size_t>(player)];
  }
  void set_origin(int player, int ox, int oy) noexcept {
    origin_x_[static_cast<std::size_t>(player)] = static_cast<std::int8_t>(ox);
    origin_y_[static_cast<std::size_t>(player)] = static_cast<std::int8_t>(oy);
  }

  // ---- Deterministic setup & bridge / differential-testing builders ----
  void init_with_decks(bool use_expansion,
                       const std::vector<int>& castle_deck_top_first,
                       const std::vector<int>& village_deck_top_first);
  void inject_reshuffle_deck(DeckType deck, const std::vector<int>& order_top_first);
  void clear_injected_reshuffles() noexcept;
  bool has_injected_reshuffle(DeckType deck) const noexcept;

  void set_deck_top_first(DeckType deck, const std::vector<int>& cards_top_first);
  void set_river_cards(DeckType deck, const std::vector<int>& cards);
  void set_discard_cards(DeckType deck, const std::vector<int>& cards);
  void set_player_tableau_from_world_coords(
      int player, const std::vector<WorldCardInit>& cards);
  void record_face_down_card(int card_id) noexcept;
  int face_down_recorded_count() const noexcept {
    return known_buried_len > 0 ? known_buried_len : 0;
  }

  // ---- 3x3 shifting grid & market/deck primitives ----
  bool is_pos_slot_legal(int player, int pos_slot) const noexcept;
  std::pair<int, int> pos_slot_to_world_coord(int player, int pos_slot) const;
  int world_coord_to_pos_slot(int player, int x_ext, int y_ext) const noexcept;
  int place_card_on_grid(int player, int pos_slot, int card_id, CellState state);
  int recruitment_discount(int player, DeckType deck) const;
  int discounted_cost(int player, int card_id) const;

  int river_len(DeckType deck) const noexcept {
    return deck == DeckType::kCastle ? castle_river_len : village_river_len;
  }
  int deck_len(DeckType deck) const noexcept {
    return deck == DeckType::kCastle ? castle_deck_len : village_deck_len;
  }
  int discard_len(DeckType deck) const noexcept {
    return deck == DeckType::kCastle ? castle_discard_len : village_discard_len;
  }
  int river_card(DeckType deck, int slot) const;
  int remove_river_slot(DeckType deck, int slot);
  void push_discard(DeckType deck, int card_id);
  int discard_entire_river(DeckType deck);
  int draw_from_deck(DeckType deck);
  void reshuffle_discard_into_deck(DeckType deck, std::mt19937_64* rng);
  void refill_river(DeckType deck, std::mt19937_64* rng);

  // ---- Exact uniform-posterior unseen deck determinization ----
  void randomize_unseen(int observer, std::mt19937_64& rng);
  void randomize_unseen(int observer, std::uint64_t seed);

  // ---- Rule & scoring methods (defined in castlecombo_rules.cpp) ----
  std::vector<ActionId> legal_actions() const;
  void apply_action(ActionId action, std::mt19937_64& rng);
  void apply_action(ActionId action);
  bool has_effective_lock_move(int player, int cell) const;
  bool has_any_activatable_lock(int player) const;
  ScoreBreakdown compute_score_breakdown(int player) const;
  std::array<int, kMaxPlayers> compute_final_scores() const;

  // ---- IGameState overrides ----
  void reset_with_seed(std::uint64_t seed) override;
  int current_player() const override { return current_player_; }
  int first_player() const override { return game_first_player_; }
  bool is_terminal() const override { return terminal_; }
  int num_players() const override { return num_players_; }
  int winner() const override { return winner_; }
  bool is_turn_start() const override {
    return phase == Phase::kPhaseTurn && key_spent_this_turn == 0 &&
           lock_used_this_turn == 0;
  }
  std::vector<int> first_place() const;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid,
                       const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid,
                       const viz::VizTensor& v,
                       int perspective) const override;
  void mask_field_slot(viz::FieldId fid,
                       const std::vector<int>& idx) override;
  void mask_field_bulk(viz::FieldId fid,
                       const viz::VizTensor& v,
                       int perspective) override;
  std::any read_field_slot(viz::FieldId fid,
                           const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid,
                        const std::vector<int>& idx,
                        const std::any& value) override;

 private:
  MixMode mix_mode_ = MixMode::kMixAll;
  int num_players_ = kDefaultPlayers;

  // External world origin offsets (non-schema).
  std::array<std::int8_t, kMaxPlayers> origin_x_{};
  std::array<std::int8_t, kMaxPlayers> origin_y_{};

  // Optional lockstep reshuffle orders for differential testing (non-schema).
  std::array<std::vector<std::vector<int>>, 2> injected_reshuffles_{};
};

class CastleComboBeliefTracker final : public IBeliefTracker {
 public:
  void init(IGameState& state, int perspective,
            const AnyMap& payload) override;
  void observe_public_event(int actor, ActionId action,
                            const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer,
                        std::mt19937_64& rng) const override;
  std::unique_ptr<IBeliefTracker> clone() const override;
  AnyMap serialize() const override;
};

}  // namespace board_ai::castlecombo
