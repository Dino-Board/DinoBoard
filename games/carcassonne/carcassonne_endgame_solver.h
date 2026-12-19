#pragma once

#include <cstdint>
#include <vector>

#include "carcassonne_state.h"

namespace board_ai::carcassonne {

struct CarcassonneEndgameConfig {
  // Maximum tiles remaining in the bag (not counting current_tile at stage 0).
  // E.g. max_bag_tiles = 3 solves up to 4 remaining tiles (current + 3 in bag).
  int max_bag_tiles = 4;
  // Soft wall-clock deadline in milliseconds (0 = no time limit).
  double time_limit_ms = 3000.0;
  // Optional search-node cap across all worker threads (0 = unlimited).
  std::int64_t node_budget = 0;
  // Worker threads for parallel root-action solving (0 = auto).
  int num_threads = 0;
  // Tie-break rule at terminal scoring:
  //   false (default): matches CarcassonneRules::set_winner (player 1 wins ties).
  //   true: shared victory counts as 0.5 win rate (standard BGA / HullQin rule).
  bool tie_as_draw = false;
  // Also compute exact minimax score margin (current_player - opponent) for
  // deterministic endgames (deck_count <= 1) to break 0%/100% win-rate ties.
  bool compute_margin = true;
};

struct CarcassonneActionEval {
  ActionId action = -1;
  // Exact win probability for perspective_player (state.current_player()) in [0, 1].
  double win_rate = 0.5;
  // Value in [-1, 1] matching MCTS Q convention: 2 * win_rate - 1.
  double value = 0.0;
  // Exact minimax score margin (perspective_player - opponent) when has_margin is true.
  double score_margin = 0.0;
  bool has_margin = false;
  // True iff this action was solved completely without hitting time/node budget.
  bool exact = false;
  // At stage 0 (tile placement), the optimal meeple action following this placement.
  ActionId best_meeple_action = -1;
};

struct CarcassonneEndgameResult {
  bool eligible = false;
  bool completed = false;
  bool timed_out = false;
  int perspective_player = 0;
  int stage = 0;
  int deck_count = 0;
  int total_tiles_left = 0;
  ActionId best_action = -1;
  double best_win_rate = 0.5;
  double best_value = 0.0;
  std::vector<CarcassonneActionEval> actions;
  std::int64_t nodes_searched = 0;
  std::int64_t leaves_evaluated = 0;
  double elapsed_ms = 0.0;
};

// Solves a Carcassonne endgame state exactly (expectimax with integer Star1/
// alpha-beta pruning over remaining bag draws) and returns the exact win rate
// for every legal action of `state.current_player()`.
CarcassonneEndgameResult solve_carcassonne_endgame(
    const CarcassonneState& state,
    const CarcassonneEndgameConfig& cfg = {});

}  // namespace board_ai::carcassonne
