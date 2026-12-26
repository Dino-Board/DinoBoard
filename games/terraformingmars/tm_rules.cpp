#include "tm_rules.h"

#include "../../engine/core/viz_runtime.h"

namespace board_ai::terraformingmars {

void tm_viz_reset_to_base(TMState& st, const char* field, std::initializer_list<int> idx) {
  viz::reset_to_base(st, field, TMState::schema(), idx);
}

void tm_viz_reveal_slot_to(TMState& st, const char* field, std::initializer_list<int> idx,
                           int player) {
  viz::reveal_slot_to(st, field, idx, player);
}

}  // namespace board_ai::terraformingmars
