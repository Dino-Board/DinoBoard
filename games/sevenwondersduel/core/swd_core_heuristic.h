#ifndef SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_HEURISTIC_H_
#define SEVEN_WONDERS_DUEL_CPP_BOTS_DUEL_HEURISTIC_H_

#include "swd_core.h"

namespace board_ai::sevenwondersduel::core {

struct EvaluationBreakdown {
  double terminal = 0;
  double immediate_threat = 0;
  double economy = 0;
  double military = 0;
  double science = 0;
  double politics = 0;
  double pantheon = 0;
  double conspiracy = 0;
  double wonders = 0;
  double tempo = 0;
  double card_access = 0;
  double victory_points = 0;

  double Total() const;
};

enum class TacticalRank {
  kTerminalLoss,
  kAllowsForcedWin,
  kSafe,
  kBlocksForcedWin,
  kImmediateWin,
};

struct ActionEvaluation {
  TacticalRank rank = TacticalRank::kSafe;
  EvaluationBreakdown breakdown;
};

class DuelHeuristic {
 public:
  EvaluationBreakdown EvaluateState(const DuelState& state,
                                    Player player) const;
  bool HasImmediateWinPotential(const DuelState& state,
                                Player player) const;
};

}

#endif
