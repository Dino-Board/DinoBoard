#pragma once

#include <cstdint>
#include <string>

#include "../engine/core/heuristic.h"
#include "../games/castlecombo/castlecombo_state.h"

namespace board_ai::castlecombo {

// Evaluates `seat`'s strategic position in VP-equivalent margin over opponents.
//Strictly reads only viz=1 public schema fields; never inspects hidden decks.
double evaluate_castlecombo_position(const CastleComboState& st, int seat);

class CastleComboRuleHeuristic final : public IHeuristic {
 public:
  explicit CastleComboRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::castlecombo
