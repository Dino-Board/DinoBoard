#ifndef BOARD_AI_GAMES_ARNAK_HEURISTIC_ARNAK_HEURISTIC_H_
#define BOARD_AI_GAMES_ARNAK_HEURISTIC_ARNAK_HEURISTIC_H_

#include <cstdint>
#include <string>

#include "engine/core/heuristic.h"

namespace board_ai::arnak {

class ArnakRuleHeuristic final : public IHeuristic {
 public:
  explicit ArnakRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state, const IBeliefTracker* tracker,
                       const IGameRules& rules, std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_HEURISTIC_ARNAK_HEURISTIC_H_
