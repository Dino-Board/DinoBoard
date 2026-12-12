#pragma once

#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "swd_state.h"

namespace board_ai::sevenwondersduel {

// Sample all pending chance nodes on `core_state` using `rng` until a player node or terminal is reached.
void resolve_chance_nodes(core::DuelState& core_state, std::mt19937_64& rng);

// Extend forced factored atoms and apply completed options until a real choice or terminal is reached.
void advance_forced(SevenWondersDuelState& st, std::mt19937_64& rng);

// Apply one factored atom and advance forced/chance continuations.
void apply_atom(SevenWondersDuelState& st, ActionId a, std::mt19937_64& rng);

class SevenWondersDuelRules final : public IGameRules {
 public:
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  bool validate_action(const IGameState& state, ActionId action) const override;
  ActionId public_action(const IGameState& state_before, ActionId action) const override;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

}  // namespace board_ai::sevenwondersduel
