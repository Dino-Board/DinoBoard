#include "swd_rule_heuristic.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

#include "../../../engine/core/belief_tracker.h"
#include "../core/swd_core_heuristic.h"
#include "../core/swd_core_rules.h"
#include "../swd_actions.h"
#include "../swd_state.h"

namespace board_ai::sevenwondersduel {

namespace {

using namespace core;

void resolve_chance_with_rng(DuelState& s, std::mt19937_64& rng) {
  while (!s.IsTerminal() && s.IsChanceNode()) {
    const auto outcomes = s.ChanceOutcomes();
    if (outcomes.empty()) break;
    double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double acc = 0.0;
    Action chosen = outcomes.back().first;
    for (const auto& [a, p] : outcomes) {
      acc += p;
      if (r <= acc) { chosen = a; break; }
    }
    s.ApplyAction(chosen);
  }
}

bool is_midturn_subnode(const DuelState& s, Player player) {
  if (s.IsTerminal() || s.IsChanceNode()) return false;
  if (s.CurrentPlayer() != player) return false;
  const NodeKind nk = s.Data().current.kind;
  return nk != NodeKind::kPlayerTurn &&
         nk != NodeKind::kSelectWonder &&
         nk != NodeKind::kSelectStartPlayer;
}

double evaluate_state_raw(const DuelState& child, Player player, bool check_opp_win) {
  if (child.IsTerminal()) {
    const double ret = child.Returns()[static_cast<std::size_t>(player)];
    if (ret > 0.0) return 1e6;
    if (ret < 0.0) return -1e6;
    return 0.0;
  }

  static const DuelHeuristic kHeuristic{};
  const EvaluationBreakdown bd = kHeuristic.EvaluateState(child, player);
  const auto& cd = child.Data();
  const int age = cd.tracks.age;
  const int opp = 1 - player;

  // Balance DuelHeuristic breakdown: keep strong supremacy threat signal when near winning,
  // while scaling VP smoothly from Age I (economy-first) to Age III (VP-first).
  double threat_scale = (std::abs(bd.immediate_threat) >= 3000.0) ? 1.0 : 0.04;
  double vp_weight = (age >= 3) ? 6.5 : (age == 2 ? 3.2 : 1.5);
  double vp_diff = static_cast<double>(rules::CivilianScore(cd, player) -
                                       rules::CivilianScore(cd, opp));
  double val = bd.terminal +
               threat_scale * bd.immediate_threat +
               bd.economy +
               bd.military +
               bd.science +
               bd.politics +
               bd.pantheon +
               bd.conspiracy +
               bd.wonders +
               bd.tempo +
               bd.card_access +
               bd.victory_points +
               vp_weight * vp_diff;

  // True extra-turn tempo bonus & immediate-loss avoidance
  if (!child.IsChanceNode()) {
    Player next_turn_player = cd.current.actor;
    if (cd.current.kind != NodeKind::kPlayerTurn && cd.pending_turn.has_value()) {
      next_turn_player = cd.pending_turn->extra_turn
                             ? cd.pending_turn->actor
                             : (1 - cd.pending_turn->actor);
    }
    if (next_turn_player == player && cd.current.kind != NodeKind::kSelectWonder) {
      val += 18.0;
    } else if (check_opp_win && cd.current.kind == NodeKind::kPlayerTurn &&
               cd.current.actor == opp) {
      const auto opp_legal = child.LegalActions();
      if (opp_legal.size() <= 40 && kHeuristic.HasImmediateWinPotential(child, opp)) {
        for (Action oa : opp_legal) {
          DuelState g = child;
          g.ApplyAction(oa);
          if (g.IsTerminal() && g.Returns()[static_cast<std::size_t>(opp)] > 0.0) {
            val -= 5e5;
            break;
          }
        }
      }
    }
  }
  return val;
}

// Greedily finish mid-turn follow-up sub-steps (e.g., Politician/Conspirator influence,
// progress token choice, mythology divinity placement) so we evaluate the true end-of-turn state.
void resolve_midturn_subnodes(DuelState& s, Player player, std::mt19937_64& rng) {
  for (int step = 0; step < 3 && is_midturn_subnode(s, player); ++step) {
    const auto legal = s.LegalActions();
    if (legal.empty()) break;
    if (legal.size() == 1) {
      s.ApplyAction(legal[0]);
      resolve_chance_with_rng(s, rng);
      continue;
    }
    if (legal.size() > 18) break;
    double best_sc = -std::numeric_limits<double>::infinity();
    DuelState best_state = s;
    bool found = false;
    for (Action a : legal) {
      DuelState nxt = s;
      nxt.ApplyAction(a);
      resolve_chance_with_rng(nxt, rng);
      const double sc = evaluate_state_raw(nxt, player, false);
      if (!found || sc > best_sc) {
        best_sc = sc;
        best_state = std::move(nxt);
        found = true;
      }
    }
    if (!found) break;
    s = std::move(best_state);
  }
}

double score_core_action(const DuelState& root, Player player, Action core_action,
                         std::mt19937_64& rng) {
  DuelState base_child = root;
  base_child.ApplyAction(core_action);

  if (!base_child.IsChanceNode()) {
    resolve_midturn_subnodes(base_child, player, rng);
    return evaluate_state_raw(base_child, player, true);
  }

  // Average over 3 independent chance samples when uncovering face-down cards or drawing
  // conspiracies so a single lucky/unlucky hidden reveal doesn't distort move evaluation.
  constexpr int kChanceSamples = 3;
  double total = 0.0;
  for (int k = 0; k < kChanceSamples; ++k) {
    DuelState sample = base_child;
    resolve_chance_with_rng(sample, rng);
    resolve_midturn_subnodes(sample, player, rng);
    total += evaluate_state_raw(sample, player, true);
  }
  return total / static_cast<double>(kChanceSamples);
}

}  // namespace

HeuristicResult SevenWondersDuelRuleHeuristic::pick(IGameState& masked_state,
                                                    const IBeliefTracker* tracker,
                                                    const IGameRules& rules,
                                                    std::uint64_t rng_seed) const {
  HeuristicResult out;
  out.actions = rules.legal_actions(masked_state);
  if (out.actions.empty()) return out;
  if (out.actions.size() == 1) {
    out.scores = {1.0};
    return out;
  }

  auto& st = checked_cast<SevenWondersDuelState>(masked_state);
  const int me = st.current_player();
  std::mt19937_64 rng(rng_seed ^ 0x5357444845555231ULL);

  if (tracker) {
    tracker->randomize_unseen(st, me, rng);
  }

  const DuelState& cs = st.synced_core();
  const Decision dec = current_decision(cs);

  std::unordered_map<ActionId, double> best_for_atom;
  best_for_atom.reserve(out.actions.size());
  for (ActionId a : out.actions) {
    best_for_atom[a] = -std::numeric_limits<double>::infinity();
  }

  const std::size_t depth = st.prefix.size();
  for (std::size_t i = 0; i < dec.options.size(); ++i) {
    const auto& seq = dec.atoms[i];
    if (!atom_prefix_matches(seq, st.prefix)) continue;
    if (depth >= seq.size()) continue;
    const ActionId next_atom = seq[depth];
    auto it = best_for_atom.find(next_atom);
    if (it == best_for_atom.end()) continue;

    const double sc = score_core_action(cs, me, dec.options[i], rng);
    if (sc > it->second) it->second = sc;
  }

  out.scores.reserve(out.actions.size());
  for (ActionId a : out.actions) {
    double s = best_for_atom[a];
    if (!std::isfinite(s)) s = 0.0;
    out.scores.push_back(s);
  }
  return out;
}

}  // namespace board_ai::sevenwondersduel
