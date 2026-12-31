#pragma once

#include <cstdint>
#include <string>

#include "../../../engine/core/heuristic.h"

namespace board_ai::twilightstruggle {

class TwilightStruggleRuleHeuristic final : public board_ai::IHeuristic {
 public:
  explicit TwilightStruggleRuleHeuristic(std::string name = "rule_v1")
      : name_(std::move(name)) {}

  std::string name() const override { return name_; }

  board_ai::HeuristicResult pick(board_ai::IGameState& masked_state,
                                 const board_ai::IBeliefTracker* tracker,
                                 const board_ai::IGameRules& rules,
                                 std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::twilightstruggle
