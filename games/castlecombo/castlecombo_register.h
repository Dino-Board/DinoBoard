#pragma once

#include <string>

#include "../../engine/core/game_interfaces.h"

namespace board_ai::castlecombo {

std::string action_to_string(ActionId action);
AnyMap describe_castlecombo_action(ActionId action);
AnyMap serialize_castlecombo_state(const IGameState& state);

}  // namespace board_ai::castlecombo
