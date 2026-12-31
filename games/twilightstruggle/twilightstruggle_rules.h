#pragma once

#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "twilightstruggle_state.h"

namespace board_ai::twilightstruggle {

class TwilightStruggleRules final : public board_ai::IGameRules {
 public:
  bool validate_action(const board_ai::IGameState& state,
                       board_ai::ActionId action) const override;
  std::vector<board_ai::ActionId> legal_actions(
      const board_ai::IGameState& state) const override;

  board_ai::ActionId public_action(const board_ai::IGameState& state_before,
                                   board_ai::ActionId action) const override;

 protected:
  void do_action_fast_impl(board_ai::IGameState& state, board_ai::ActionId action,
                           std::mt19937_64& rng) const override;
  board_ai::UndoToken do_action_deterministic_impl(board_ai::IGameState& state,
                                                   board_ai::ActionId action) const override;
  void undo_action_impl(board_ai::IGameState& state,
                        const board_ai::UndoToken& token) const override;
};

}  // namespace board_ai::twilightstruggle
