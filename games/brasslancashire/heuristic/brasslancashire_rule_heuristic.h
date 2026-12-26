#pragma once

#include <cstdint>
#include <string>

#include "../../../engine/core/heuristic.h"
#include "../brasslancashire_state.h"

namespace board_ai::brasslancashire {

// Public-state-only position evaluator for Brass: Lancashire (2p / 3p / 4p).
// Strictly reads only public fields (zero access to hidden hands or decks).
template <int NPlayers>
float evaluate_brasslancashire_position(const BrassLancashireData<NPlayers>& d, int seat);

template <int NPlayers>
class BrassLancashireRuleHeuristic final : public IHeuristic {
 public:
  explicit BrassLancashireRuleHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

extern template float evaluate_brasslancashire_position<2>(const BrassLancashireData<2>&, int);
extern template float evaluate_brasslancashire_position<3>(const BrassLancashireData<3>&, int);
extern template float evaluate_brasslancashire_position<4>(const BrassLancashireData<4>&, int);

extern template class BrassLancashireRuleHeuristic<2>;
extern template class BrassLancashireRuleHeuristic<3>;
extern template class BrassLancashireRuleHeuristic<4>;

}  // namespace board_ai::brasslancashire
