#pragma once

#include <string>

#include "../../../engine/core/heuristic.h"
#include "../burgundy_state.h"

namespace board_ai::burgundy {

// Strong 2-player strategic position evaluator (returns value in VP-equivalent margin for `seat`).
float evaluate_burgundy_position(const BurgundyData& d, int seat);

class BurgundyRuleHeuristic final : public IHeuristic {
 public:
  explicit BurgundyRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::burgundy
