#include <algorithm>
#include <any>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../heuristic/random_heuristic.h"
#include "brasslancashire_belief.h"
#include "brasslancashire_data.h"
#include "brasslancashire_encoder.h"
#include "brasslancashire_rules.h"
#include "brasslancashire_state.h"
#include "heuristic/brasslancashire_rule_heuristic.h"

namespace {

using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::brasslancashire;

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

template <int NPlayers>
board_ai::GameBundle make_brasslancashire(const std::string& game_id, std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<BrassLancashireState<NPlayers>>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<BrassLancashireRules<NPlayers>>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<BrassLancashireTokenEncoder<NPlayers>>();
  b.belief_tracker = std::make_unique<BrassLancashireBeliefTracker<NPlayers>>();
  b.belief_feature_extractor = std::make_unique<BrassLancashireBeliefFeatureExtractor<NPlayers>>();
  b.belief_label_extractor = std::make_unique<BrassLancashireBeliefLabelExtractor<NPlayers>>();

  b.install_event_protocol(
      extract_events_brasslancashire<NPlayers>,
      []() -> const board_ai::viz::VisibilitySchema& {
        return BrassLancashireState<NPlayers>::schema();
      });

  b.state_serializer = [](const IGameState& state) {
    static const std::string enc_layout = BrassLancashireTokenEncoder<NPlayers>::layout_json();
    AnyMap m = serialize_brasslancashire_state<NPlayers>(state);
    m["encoder_layout"] = std::any(enc_layout);
    return m;
  };
  b.action_descriptor = describe_brasslancashire_action<NPlayers>;

  b.heuristics.register_named(
      "rule_v1", std::make_unique<BrassLancashireRuleHeuristic<NPlayers>>("rule_v1"));
  b.heuristics.register_named(
      "random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = board_ai::checked_cast<BrassLancashireState<NPlayers>>(state).data;
    if (d.game_over) return d.winner;
    float best_v = -std::numeric_limits<float>::infinity();
    float second_v = -std::numeric_limits<float>::infinity();
    int best_p = -1;
    for (int p = 0; p < NPlayers; ++p) {
      const float v = evaluate_brasslancashire_position<NPlayers>(d, p);
      if (v > best_v) {
        second_v = best_v;
        best_v = v;
        best_p = p;
      } else if (v > second_v) {
        second_v = v;
      }
    }
    return (best_v - second_v > 1e-4f) ? best_p : -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<BrassLancashireState<NPlayers>>(state).data;
    std::vector<float> out(static_cast<std::size_t>(NPlayers));
    for (int p = 0; p < NPlayers; ++p) {
      out[at(p)] = static_cast<float>(d.vp[at(p)]);
    }
    return out;
  };

  // 5-category score breakdown per seat: Canal Link, Canal Ind, Rail Link, Rail Ind, Cash - Shortfall.
  b.score_breakdown_categories = kNumScoreCategories;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<BrassLancashireState<NPlayers>>(state).data;
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(NPlayers * kNumScoreCategories));
    for (int p = 0; p < NPlayers; ++p) {
      for (int c = 0; c < kNumScoreCategories; ++c) {
        out.push_back(static_cast<float>(d.score_breakdown[at(p)][at(c)]));
      }
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state,
                                 const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = board_ai::checked_cast<BrassLancashireState<NPlayers>>(final_state).data;
    int max_vp = d.vp[0], min_vp = d.vp[0];
    double sum_vp = 0.0, sum_canal = 0.0, sum_rail = 0.0, sum_cash = 0.0;
    for (int p = 0; p < NPlayers; ++p) {
      max_vp = std::max(max_vp, d.vp[at(p)]);
      min_vp = std::min(min_vp, d.vp[at(p)]);
      sum_vp += static_cast<double>(d.vp[at(p)]);
      sum_canal += static_cast<double>(d.score_breakdown[at(p)][kScoreCanalLink] +
                                       d.score_breakdown[at(p)][kScoreCanalInd]);
      sum_rail += static_cast<double>(d.score_breakdown[at(p)][kScoreRailLink] +
                                      d.score_breakdown[at(p)][kScoreRailInd]);
      sum_cash += static_cast<double>(d.score_breakdown[at(p)][kScoreMoneyMinusShortfall]);
    }
    const double inv_n = 1.0 / static_cast<double>(NPlayers);
    return {
        {"max_vp", static_cast<double>(max_vp)},
        {"min_vp", static_cast<double>(min_vp)},
        {"mean_vp", sum_vp * inv_n},
        {"canal_vp", sum_canal * inv_n},
        {"rail_vp", sum_rail * inv_n},
        {"cash_vp", sum_cash * inv_n},
        {"plies", static_cast<double>(d.ply)},
    };
  };

  b.external_state_loader = load_external_state_brasslancashire<NPlayers>;
  return b;
}

board_ai::GameRegistrar reg_brasslancashire("brasslancashire", [](std::uint64_t seed) {
  return make_brasslancashire<2>("brasslancashire", seed);
});
board_ai::GameRegistrar reg_brasslancashire_2p("brasslancashire_2p", [](std::uint64_t seed) {
  return make_brasslancashire<2>("brasslancashire_2p", seed);
});
board_ai::GameRegistrar reg_brasslancashire_3p("brasslancashire_3p", [](std::uint64_t seed) {
  return make_brasslancashire<3>("brasslancashire_3p", seed);
});
board_ai::GameRegistrar reg_brasslancashire_4p("brasslancashire_4p", [](std::uint64_t seed) {
  return make_brasslancashire<4>("brasslancashire_4p", seed);
});

}  // namespace
