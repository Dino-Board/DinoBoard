#pragma once

#include <string>

#include "../../../engine/core/heuristic.h"
#include "../brass_state.h"

namespace board_ai::brass {

// Fast, strong position-evaluating heuristic inspired by BrassBot's tuned 2p weights.
// Uses only public state + current player's own hand (zero hidden-info access).
float evaluate_brass_position(const BrassData& d, int seat);

class BrassRuleHeuristic final : public IHeuristic {
 public:
  explicit BrassRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::brass
