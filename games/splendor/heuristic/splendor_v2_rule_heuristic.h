#pragma once

#include <string>

#include "../../../engine/core/heuristic.h"

namespace board_ai::splendor_v2 {

// Hand-scored A-flavor rule heuristic for Splendor V2. Compatible with 2-step
// card purchases (kChoosePayment) and single-step combination token returns
// (kReturnTokens). Reads only public + own-private state.
template <int NPlayers, bool Team2v2 = false>
class SplendorV2RuleHeuristic final : public IHeuristic {
 public:
  explicit SplendorV2RuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::splendor_v2
