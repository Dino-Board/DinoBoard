#pragma once

#include <string>

#include "../../../engine/core/heuristic.h"
#include "../thewhitecastle_state.h"

namespace board_ai::thewhitecastle {

// Evaluates the public-visible state of The White Castle for `seat` and returns
// a normalized continuous score in [-1.0, 1.0].
float evaluate_thewhitecastle_position(const TheWhiteCastleState& state,
                                       int seat);

class TheWhiteCastleRuleHeuristic final : public IHeuristic {
 public:
  explicit TheWhiteCastleRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::thewhitecastle
