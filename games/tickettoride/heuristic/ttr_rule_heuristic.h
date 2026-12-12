#pragma once

#include <string>

#include "../../../engine/core/heuristic.h"
#include "../ttr_state.h"

namespace board_ai::tickettoride {

// Public-only position evaluation for adjudication (never reads hidden opponent fields).
float evaluate_ttr_position(const TicketToRideData& d, int seat);

// Strategy-driven 2p Ticket to Ride rule heuristic (path planning, bottleneck priority,
// ticket synergy selection, wild economy, and endgame tempo).
class TicketToRideRuleHeuristic final : public IHeuristic {
 public:
  explicit TicketToRideRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state, const IBeliefTracker* tracker,
                       const IGameRules& rules, std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

}  // namespace board_ai::tickettoride
