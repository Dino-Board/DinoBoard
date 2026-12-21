#pragma once

#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "wingspan_state.h"

namespace board_ai::wingspan {

bool can_afford_bird_food(const WingspanData& d, int player, int bird_id) noexcept;
bool can_play_bird_in_hab(const WingspanState& st, int player, int bird_id, Habitat hab) noexcept;
bool can_play_bird_anywhere(const WingspanState& st, int player, int bird_id,
                            Habitat forced_hab = kHabNone) noexcept;

std::vector<PublicEvent> extract_events_wingspan(const IGameState& before, ActionId action,
                                                 const IGameState& after, int perspective);

class WingspanRules final : public IGameRules {
 public:
  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  ActionId public_action(const IGameState& state_before, ActionId action) const override;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

}  // namespace board_ai::wingspan
