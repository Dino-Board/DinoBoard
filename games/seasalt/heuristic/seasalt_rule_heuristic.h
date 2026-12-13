#pragma once

#include <string>

#include "../../../engine/core/heuristic.h"
#include "../seasalt_state.h"

namespace board_ai::seasalt {

float evaluate_seasalt_public(const SeaSaltData& d, int seat);

class SeaSaltRuleHeuristic final : public IHeuristic {
 public:
  explicit SeaSaltRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state, const IBeliefTracker* tracker,
                       const IGameRules& rules, std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::seasalt
