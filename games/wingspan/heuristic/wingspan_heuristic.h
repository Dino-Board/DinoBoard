#pragma once

#include <cstdint>
#include <string>

#include "../../../engine/core/heuristic.h"

namespace board_ai::wingspan {

// GM-calibrated fast tactical heuristic ("rule_v1") for 2-player Wingspan.
// Combines empirical 11,172-game ELO>=400 BGA GM tables (kBirdGmPriorVp,
// kBirdGmMargin, kBonusGmExpectedVp) with live 2P Green Goal Board swings,
// bonus threshold progress, food/egg scarcity preservation, and 2P tray denial.
class WingspanRuleHeuristic final : public IHeuristic {
 public:
  explicit WingspanRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::wingspan
