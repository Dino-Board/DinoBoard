#pragma once

#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "splendor_v2_state.h"

namespace board_ai::splendor_v2 {

template <int NPlayers, bool Team2v2 = false>
class SplendorV2Rules final : public IGameRules {
 public:
  using Cfg = SplendorV2Config<NPlayers>;

  SplendorV2Rules() = default;

  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;

  static bool is_terminal_data(const SplendorV2Data<NPlayers>& data);
  static std::vector<ActionId> legal_actions_data(const SplendorV2Data<NPlayers>& d);
  static SplendorV2Data<NPlayers> apply_action_copy(
      const SplendorV2Data<NPlayers>& src, ActionId action,
      std::mt19937_64& rng);

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

extern template class SplendorV2Rules<2, false>;
extern template class SplendorV2Rules<3, false>;
extern template class SplendorV2Rules<4, false>;
extern template class SplendorV2Rules<4, true>;

}  // namespace board_ai::splendor_v2
