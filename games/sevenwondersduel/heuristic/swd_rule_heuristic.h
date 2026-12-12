#pragma once

#include <cstdint>
#include <string>

#include "../../../engine/core/heuristic.h"

namespace board_ai::sevenwondersduel {

// Port of titanxxh/7wd DuelHeuristic wrapped for DinoBoard's factored-action interface.
// Performs 1-step core-action lookahead on a randomized world (via tracker when available),
// evaluates resulting positions with core::DuelHeuristic (including immediate win/loss checks),
// and aggregates the best downstream option score onto each legal factored next atom.
class SevenWondersDuelRuleHeuristic final : public IHeuristic {
 public:
  explicit SevenWondersDuelRuleHeuristic(std::string name = "rule_v1") : name_(std::move(name)) {}
  std::string name() const override { return name_; }
  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::sevenwondersduel
