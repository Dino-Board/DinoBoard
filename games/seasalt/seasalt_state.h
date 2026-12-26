#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "seasalt_data.h"

namespace board_ai::seasalt {

struct SeaSaltScoreBreakdown {
  int pairs = 0;
  int collection = 0;
  int seahorse = 0;
  int multiplier = 0;
  int mermaid = 0;
  int total = 0;
  int color_bonus = 0;
};

struct SeaSaltData {
  // Public control & phase fields.
  int current_player = 0;
  int winner = -1;
  std::int8_t terminal = 0;
  int ply = 0;
  int round = 1;
  std::int8_t phase = kPhaseDraw;
  std::int8_t turn_player = 0;
  std::int8_t caller = -1;
  std::int8_t announcement = kAnnNone;
  std::int8_t pending_effect = kEffNone;
  std::int8_t pending_end_action = kEndTurn;
  std::int8_t pending_pile = -1;
  std::int8_t pending_piles_mask = 0;
  std::int8_t pending_drawn_count = 0;

  // Public match & event fields.
  static constexpr int kNumScoreCategories = 6;  // 0=pairs,1=collection,2=seahorse,3=multiplier,4=mermaid,5=color_and_bonus
  std::int8_t extra_salt = 1;
  std::int8_t extra_pepper = 1;
  std::int8_t bga_rules = 1;
  std::array<int, kNumPlayers> scores{0, 0};
  std::array<int, kNumPlayers> last_round_scores{0, 0};
  std::array<std::array<int, kNumScoreCategories>, kNumPlayers> cum_score_breakdown{};
  std::int8_t table_event = 0;
  std::array<std::int8_t, kNumPlayers> player_event{0, 0};
  std::int8_t event_deck_size = 0;
  int event_discard_mask = 0;  // Bitmask over bit (ev - 1) for discarded events

  // Public card sizes, discard tops, status flags, and table cards.
  std::int8_t deck_size = 0;
  std::array<std::int8_t, 2> discard_size{0, 0};
  std::array<std::int8_t, 2> discard_top{-1, -1};
  std::array<std::int8_t, kNumPlayers> hand_size{0, 0};
  std::array<std::int8_t, kNumPlayers> has_shield{0, 0};
  std::array<std::int8_t, kNumPlayers> stunned{0, 0};
  std::array<std::int8_t, kNumPlayers> revealed{0, 0};
  std::array<std::array<std::int8_t, kNumDuos>, kNumPlayers> played_duo_counts{};
  std::array<std::array<std::int8_t, kNumArchetypes>, kNumPlayers> played_trio_card_counts{};
  std::array<std::int8_t, kNumPlayers> played_trio_count{0, 0};

  // Owner-only private fields (masked to placeholder when viz == 0).
  std::array<std::array<std::int8_t, kNumArchetypes>, kNumPlayers> hand_counts{};
  std::array<std::array<std::int8_t, kNumArchetypes>, kNumPlayers> drawn_counts{};
  std::array<std::array<std::int8_t, kNumArchetypes>, kNumPlayers> peeked_opp_hand{};
  std::array<std::int8_t, kNumPlayers> private_pending_arch{-1, -1};
  std::array<std::int8_t, kNumPlayers> shield_arch{-1, -1};

  // All-hidden fields (`discard_buried_counts` gets reveal_slot_to during kPhaseCrabCard).
  std::array<std::array<std::int8_t, kNumArchetypes>, 2> discard_buried_counts{};
  std::array<std::array<std::int8_t, kNumCards>, 2> discard_pile{};
  std::array<std::int8_t, kNumCards> deck{};       // Top of deck is deck[deck_size - 1]
  std::array<std::int8_t, kNumEvents> event_deck{};  // Top is event_deck[event_deck_size - 1]
};

bool player_has_event(const SeaSaltData& d, int p, int event_id);
int mermaids_to_win(const SeaSaltData& d, int p);
int points_to_end_round(const SeaSaltData& d, int p);
bool is_protected(const SeaSaltData& d, int p);
int total_played_duos(const SeaSaltData& d, int p);
SeaSaltScoreBreakdown compute_score_breakdown(const SeaSaltData& d, int p);
int compute_card_points(const SeaSaltData& d, int p);
int compute_color_bonus(const SeaSaltData& d, int p);

// Deck and discard stack helpers (maintain sizes, tops, and buried counts consistently).
int draw_top_card(SeaSaltData& d);
void push_discard(SeaSaltData& d, int pile, int arch);
int pop_discard_top(SeaSaltData& d, int pile);
bool remove_discard_arch(SeaSaltData& d, int pile, int arch);

class SeaSaltState final : public CloneableState<SeaSaltState> {
 public:
  SeaSaltData data;

  struct UndoSnapshot {
    SeaSaltData data;
    std::vector<viz::VizTensor> viz;
  };
  std::vector<UndoSnapshot> undo_stack;

  SeaSaltState(int default_extra_salt = 1, int default_extra_pepper = 1,
               bool randomize_on_reset = false, int default_bga_rules = 1);

  static const viz::VisibilitySchema& schema();
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  void reset_with_seed(std::uint64_t seed) override;
  void reset_with_seed_and_options(std::uint64_t seed, int extra_salt, int extra_pepper,
                                   int bga_rules = -1);
  void start_new_round(int starting_player, std::mt19937_64& rng);

  // Deterministic setup/sync helpers for external differential testing.
  void reset_from_setup(const std::vector<int>& deck_top_first,
                        const std::vector<int>& event_top_first,
                        int first_player,
                        int extra_salt = -1,
                        int extra_pepper = -1,
                        int bga_rules = 0);
  void sync_hidden_decks(const std::vector<int>& deck_top_first,
                         const std::vector<int>& event_top_first);

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx,
                        const std::any& value) override;

  int current_player() const override { return data.current_player; }
  bool is_terminal() const override { return data.terminal != 0; }
  int num_players() const override { return kNumPlayers; }
  int winner() const override { return data.winner; }

 private:
  std::int8_t default_extra_salt_ = 1;
  std::int8_t default_extra_pepper_ = 1;
  std::int8_t default_bga_rules_ = 1;
  bool randomize_on_reset_ = false;
};

}  // namespace board_ai::seasalt
