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
    const ScoreBreakdown b0 = st.compute_score_breakdown(0);
    const ScoreBreakdown b1 = st.compute_score_breakdown(1);
    const int s0 = b0.total_vp;
    const int s1 = b1.total_vp;
    const int w = st.winner();

    double win_draw = 0.0;
    double win_arch_temple = 0.0;
    double win_arch_explore = 0.0;
    double win_arch_cards = 0.0;
    double win_arch_research = 0.0;
    double win_arch_balanced = 0.0;

    if (w < 0 || w >= kNumPlayers) {
      win_draw = 1.0;
    } else {
      const ScoreBreakdown& bw = (w == 0) ? b0 : b1;
      const int temple_v = bw.temple_tiles_vp;
      const int explore_v = bw.guardians_vp + std::max(0, bw.idols_vp - 10);
      const int cards_v = bw.items_artifacts_vp;
      if (temple_v >= 11 && temple_v >= explore_v && temple_v >= cards_v) {
        win_arch_temple = 1.0;
      } else if (explore_v >= 18 && explore_v >= temple_v && explore_v >= cards_v) {
        win_arch_explore = 1.0;
      } else if (cards_v >= 16 && cards_v >= temple_v && cards_v >= explore_v) {
        win_arch_cards = 1.0;
      } else if (bw.research_vp >= 33) {
        win_arch_research = 1.0;
      } else {
        win_arch_balanced = 1.0;
      }
    }

    const double tiles_bought = 0.5 * static_cast<double>(
        d.player_temple_tiles[0][0] + d.player_temple_tiles[0][1] + d.player_temple_tiles[0][2] +
        d.player_temple_tiles[1][0] + d.player_temple_tiles[1][1] + d.player_temple_tiles[1][2]);
    const double guardians_slain = 0.5 * static_cast<double>(
        std::max<int>(0, d.player_guardian_count[0]) + std::max<int>(0, d.player_guardian_count[1]));

    int l1_discovered = 0;
    for (int s = kL1SiteFirst; s < kL2SiteFirst; ++s) {
      if (d.site_discovered[s] != 0) ++l1_discovered;
    }
    int l2_discovered = 0;
    for (int s = kL2SiteFirst; s < kNumBoardSites; ++s) {
      if (d.site_discovered[s] != 0) ++l2_discovered;
    }
    const double idol_slots_used = 0.5 * static_cast<double>(
        std::max<int>(0, d.idol_slots_used[0]) + std::max<int>(0, d.idol_slots_used[1]));

    int items_total = 0;
    int artifacts_total = 0;
    auto tally_cards = [&](const std::int8_t* arr, int cnt, int cap) {
      const int n = std::clamp(cnt, 0, cap);
      for (int i = 0; i < n; ++i) {
        const int cid = arr[i];
        if (cid < 0 || cid >= kNumCardInstances) continue;
        const CardKind kind = card_instance_spec(cid).kind;
        if (kind == CardKind::kItem) ++items_total;
        else if (kind == CardKind::kArtifact) ++artifacts_total;
      }
    };
    for (int p = 0; p < kNumPlayers; ++p) {
      tally_cards(d.hand[p], d.hand_count[p], kMaxHandSize);
      tally_cards(d.play_area[p], d.play_area_count[p], kMaxPlayAreaSize);
      tally_cards(d.deck[p], d.deck_count[p], kMaxPlayerDeckSize);
    }

    const TempleTrackSpec& track = temple_track(static_cast<TempleId>(d.temple_id));
    auto note_at_top = [&](int p) -> double {
      const int idx = d.note_node[p];
      if (idx < 0 || idx >= track.num_nodes) return 0.0;
      return track.nodes[idx].row >= 7 ? 1.0 : 0.0;
    };
    const double note_top_rate = 0.5 * (note_at_top(0) + note_at_top(1));

    int assistants_total = 0;
    int assistants_gold_total = 0;
    for (int p = 0; p < kNumPlayers; ++p) {
      const int cnt = std::clamp<int>(d.player_assistant_count[p], 0, kMaxOwnedAssistants);
      assistants_total += cnt;
      for (int i = 0; i < cnt; ++i) {
        if (d.player_assistant_gold[p][i] != 0) ++assistants_gold_total;
      }
    }

    return {
        {"temple_is_snake", static_cast<double>(d.temple_id)},
        {"rounds", static_cast<double>(d.round + 1)},
        {"mean_vp", 0.5 * static_cast<double>(s0 + s1)},
        {"max_score", static_cast<double>(std::max(s0, s1))},
        {"min_score", static_cast<double>(std::min(s0, s1))},
        {"score_diff", static_cast<double>(std::abs(s0 - s1))},
        {"lost_temple_reached",
         (d.lost_temple_rank[0] > 0 || d.lost_temple_rank[1] > 0) ? 1.0 : 0.0},
        {"vp_research", 0.5 * static_cast<double>(b0.research_vp + b1.research_vp)},
        {"vp_temple", 0.5 * static_cast<double>(b0.temple_tiles_vp + b1.temple_tiles_vp)},
        {"vp_idols", 0.5 * static_cast<double>(b0.idols_vp + b1.idols_vp)},
        {"vp_guardians", 0.5 * static_cast<double>(b0.guardians_vp + b1.guardians_vp)},
        {"vp_cards", 0.5 * static_cast<double>(b0.items_artifacts_vp + b1.items_artifacts_vp)},
        {"vp_fear", 0.5 * static_cast<double>(b0.fear_penalty_vp + b1.fear_penalty_vp)},
        {"temple_tiles_bought", tiles_bought},
        {"guardians_slain", guardians_slain},
        {"l1_discovered", static_cast<double>(l1_discovered)},
        {"l2_discovered", static_cast<double>(l2_discovered)},
        {"idol_slots_used", idol_slots_used},
        {"items_bought", 0.5 * static_cast<double>(items_total)},
        {"artifacts_bought", 0.5 * static_cast<double>(artifacts_total)},
        {"cards_exiled", static_cast<double>(d.exile_count)},
        {"note_top_rate", note_top_rate},
        {"assistants_hired", 0.5 * static_cast<double>(assistants_total)},
        {"assistants_gold", 0.5 * static_cast<double>(assistants_gold_total)},
        {"win_arch_temple", win_arch_temple},
        {"win_arch_explore", win_arch_explore},
        {"win_arch_cards", win_arch_cards},
        {"win_arch_research", win_arch_research},
        {"win_arch_balanced", win_arch_balanced},
        {"win_draw", win_draw},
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
