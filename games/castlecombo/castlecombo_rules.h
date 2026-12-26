#pragma once

#include <array>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "castlecombo_state.h"

namespace board_ai::castlecombo {

int eval_condition(const CastleComboState& st, int player, int src_cell,
                   const ConditionSpec& cond, int total_keys_override = -1,
                   int stored_gold_override = -1);

int count_refresh_bonus_on_card(int cid, const ConditionSpec& cond);

int compute_best_joint_pos_vp(
    const CastleComboState& st, int player,
    std::array<int, kGridCells>* per_cell_best = nullptr,
    std::array<int, kGridCells>* per_cell_min_shifts = nullptr);

class CastleComboRules final : public IGameRules {
 public:
  CastleComboRules() = default;

  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  void apply_action(IGameState& state, ActionId action) const;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state,
                                         ActionId action) const override;
  void undo_action_impl(IGameState& state,
                        const UndoToken& token) const override;
};

}  // namespace board_ai::castlecombo
