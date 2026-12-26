#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/game_registry.h"
#include "engine/core/snapshot_io.h"
#include "games/arnak/arnak_belief.h"
#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_encoder.h"
#include "games/arnak/arnak_rules.h"
#include "games/arnak/arnak_state.h"
#include "games/arnak/heuristic/arnak_heuristic.h"
#include "heuristic/random_heuristic.h"

namespace {

using board_ai::IGameState;
using namespace board_ai::arnak;

board_ai::GameBundle make_arnak(const std::string& game_id, std::uint64_t seed, TempleMode mode) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<ArnakState>(mode, seed);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<ArnakRules>();
  b.value_model = std::make_unique<ArnakValueModel>();
  b.encoder = std::make_unique<ArnakEncoder>();
  b.state_serializer = ArnakStateSerializer{};
  b.action_descriptor = ArnakActionDescriptor{};
  b.belief_tracker = std::make_unique<ArnakBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<ArnakBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<ArnakBeliefLabelExtractor>();

  b.install_event_protocol(extract_arnak_public_events,
                           []() -> const board_ai::viz::VisibilitySchema& {
                             return arnak_visibility_schema();
                           });

  b.heuristics.register_named("rule_v1", std::make_unique<ArnakRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("rule", std::make_unique<ArnakRuleHeuristic>("rule"));
  b.heuristics.register_named("random",
                              std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& st = board_ai::checked_cast<ArnakState>(state);
    if (st.is_terminal()) return st.winner();
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = board_ai::checked_cast<ArnakState>(state);
    return {static_cast<float>(st.compute_total_score(0)),
            static_cast<float>(st.compute_total_score(1))};
  };

  b.score_breakdown_categories = kNumScoreCategories;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = board_ai::checked_cast<ArnakState>(state);
    std::vector<float> out;
    out.reserve(kNumPlayers * kNumScoreCategories);
    for (int p = 0; p < kNumPlayers; ++p) {
      const auto bd = st.compute_score_breakdown(p);
      out.push_back(static_cast<float>(bd.research_vp));
      out.push_back(static_cast<float>(bd.temple_tiles_vp));
      out.push_back(static_cast<float>(bd.idols_vp));
      out.push_back(static_cast<float>(bd.guardians_vp));
      out.push_back(static_cast<float>(bd.items_artifacts_vp));
      out.push_back(static_cast<float>(bd.fear_penalty_vp));
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state,
                                 const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& st = board_ai::checked_cast<ArnakState>(final_state);
    const auto& d = st.data();
    const int s0 = st.compute_total_score(0);
    const int s1 = st.compute_total_score(1);
    return {
        {"temple_is_snake", static_cast<double>(d.temple_id)},
        {"rounds", static_cast<double>(d.round + 1)},
        {"max_score", static_cast<double>(std::max(s0, s1))},
        {"min_score", static_cast<double>(std::min(s0, s1))},
        {"score_diff", static_cast<double>(std::abs(s0 - s1))},
        {"lost_temple_reached",
         (d.lost_temple_rank[0] > 0 || d.lost_temple_rank[1] > 0) ? 1.0 : 0.0},
    };
  };

  return b;
}

board_ai::GameRegistrar reg_arnak("arnak", [](std::uint64_t seed) {
  return make_arnak("arnak", seed, TempleMode::kMixBoth);
});
board_ai::GameRegistrar reg_arnak_bird("arnak_bird", [](std::uint64_t seed) {
  return make_arnak("arnak_bird", seed, TempleMode::kFixedBird);
});
board_ai::GameRegistrar reg_arnak_snake("arnak_snake", [](std::uint64_t seed) {
  return make_arnak("arnak_snake", seed, TempleMode::kFixedSnake);
});

}  // namespace
