#pragma once

#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "thewhitecastle_state.h"

namespace board_ai::thewhitecastle {

// Helper queries shared with encoder, heuristic, and BGA bridge
int matching_room_row_mask(const TheWhiteCastleState& st,
                           CastleRoomId room,
                           DieColor die_color) noexcept;

bool can_place_die_on_space(const TheWhiteCastleState& st,
                            int player,
                            int bridge,
                            bool from_right,
                            int space,
                            int* out_coin_delta = nullptr) noexcept;

std::vector<PublicEvent> extract_events_thewhitecastle(
    const IGameState& before,
    ActionId action,
    const IGameState& after,
    int actor);

class TheWhiteCastleRules final : public IGameRules {
 public:
  TheWhiteCastleRules() = default;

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

 private:
  mutable std::vector<TheWhiteCastleState> undo_stack_;
};

}  // namespace board_ai::thewhitecastle
