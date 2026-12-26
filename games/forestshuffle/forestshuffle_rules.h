#pragma once

#include <array>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "forestshuffle_state.h"

namespace board_ai::forestshuffle {

struct PlayerSummary {
  int tree_total = 0;            // real trees + saplings (TREE tag count, excludes shrubs)
  int effective_trees = 0;       // tree_total + violet carpenter bees on real trees
  int shrub_total = 0;
  int distinct_real_trees = 0;   // 0..10
  int distinct_plants = 0;
  int distinct_birds = 0;
  int distinct_bats = 0;         // 0..6
  int distinct_butterflies = 0;  // 0..7
  int full_4side_real_trees = 0; // 4 sides occupied on REAL trees (Beech Marten)
  int open_top = 0;
  int open_bot = 0;
  int open_left = 0;
  int open_right = 0;
  int bottom_on_real_trees = 0;  // Wood Ant counts bottom cards on real trees only
  int hares_total = 0;           // European Hare + Lepus Timidus
  int squeakers_total = 0;       // Squeaker + Squeaker Edge
  int active_mushrooms = 0;      // Placed bottom mushrooms providing passive card draw
  int active_draw_engines = 0;   // 5 bottom mushrooms + 3 woodland shrubs
  std::uint16_t real_tree_mask = 0;
  int polecat_solo_trees = 0;    // Trees where European Polecat is the ONLY dweller (attached == 1)
  int empty_trees = 0;           // Trees/shrubs/saplings with attached == 0 (for Polecat +10)
  int safe_open_top = 0;         // Open top slots excluding solo-polecat trees
  int safe_open_bot = 0;         // Open bottom slots excluding solo-polecat trees
  int safe_open_left = 0;        // Open left slots excluding solo-polecat trees
  int safe_open_right = 0;       // Open right slots excluding solo-polecat trees
  int safe_open_tb = 0;          // safe_open_top + safe_open_bot
  int safe_open_lr = 0;          // safe_open_left + safe_open_right
  int pairable_toad_slots = 0;   // Bottom slots with bc == 1 && CommonToad
  int bat_real_trees_open_l = 0; // Real trees with a Bat and open left slot
  int bat_real_trees_open_r = 0; // Real trees with a Bat and open right slot
  int urtica_bfly_top_trees = 0; // Trees with Urtica on bottom and >=1 Butterfly on top (< kMaxTopStack)
  std::array<int, 8> draw_engines{}; // [Chanterelle, PennyBun, FlyAgaric, Parasol, Craterellus, Sambucus, Hazel, Blackthorn]
  std::array<int, kNumTags> tag_counts{};
  std::array<int, kNumTreeSyms> tree_sym_counts{};
  std::array<int, kNumRealTrees> eff_tree_species{};
  std::array<int, kNumSpecies> species_counts{};
};

PlayerSummary summarize_player(const ForestShuffleData& d, int p);
void recompute_scores(ForestShuffleData& d);

bool can_place_on_tree(const ForestShuffleData& d, int p, int t, int sp, SlotPos slot);
bool has_eligible_tree(const ForestShuffleData& d, int p, int sp, SlotPos slot);
int count_hand_kind(const ForestShuffleData& d, int p, int kind);
int find_lowest_hand_card_of_kind(const ForestShuffleData& d, int p, int kind);
int find_lowest_clearing_card_of_kind(const ForestShuffleData& d, int kind);
bool card_matches_take_filter(int cid, int filter_mode);

int estimate_marginal_vp(const ForestShuffleData& d, int p, int sp, int sym, SlotPos slot, int tree_idx = -1);
float fast_exact_marginal_vp_swing(const ForestShuffleData& d, int p,
                                   const PlayerSummary& me, const PlayerSummary& opp,
                                   int sp, int sym, SlotPos slot, int tree_idx = -1) noexcept;
float bidirectional_marginal_vp(const ForestShuffleData& d, int p,
                                const PlayerSummary& self_s, const PlayerSummary& other_s,
                                int sp, int sym, int forced_tree_idx = -1,
                                SlotPos forced_slot = static_cast<SlotPos>(-1)) noexcept;
float actual_dweller_on_board_vp(const ForestShuffleData& d, int p,
                                 const PlayerSummary& self_s, const PlayerSummary& other_s,
                                 int tr_i, int sp, int sym) noexcept;
int count_passive_engine_draws(const PlayerSummary& self_s, int sp, SlotPos slot, int sym,
                               bool on_real_tree = true) noexcept;
float hypergeom_winter_end_prob(int deck_size, int winter_revealed, int num_draws,
                                int winter1_deck_idx = kWinter1DeckIdx) noexcept;
float compute_budget_feasible_hand_vp(const ForestShuffleData& d, int p,
                                      const PlayerSummary& self_s, const PlayerSummary& other_s) noexcept;
int species_synergy_target_tag(int sp) noexcept;
int realized_tree_card_on_board_vp(const ForestShuffleData& d, int p,
                                   const PlayerSummary& self_s, const PlayerSummary& other_s,
                                   int tr_i) noexcept;
float species_tempo_value(int sp, bool bonus_ok, int clearing_count, const PlayerSummary& me) noexcept;
float evaluate_forestshuffle_position(const ForestShuffleData& d, int perspective);

std::vector<PublicEvent> extract_events_forestshuffle(const IGameState& before, ActionId action,
                                                      const IGameState& after, int actor);

class ForestShuffleRules final : public IGameRules {
 public:
  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  void apply_action(IGameState& state, ActionId action) const;
  ActionId public_action(const IGameState& state, ActionId action) const override;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

}  // namespace board_ai::forestshuffle
