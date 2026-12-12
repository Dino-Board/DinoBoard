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
                                   int sp, int sym, SlotPos slot, int tree_idx = -1);
float species_tempo_value(int sp, bool bonus_ok, int clearing_count, const PlayerSummary& me);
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
