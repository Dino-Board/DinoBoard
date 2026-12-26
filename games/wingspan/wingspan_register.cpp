#include <any>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "../../engine/core/game_registry.h"
#include "../../heuristic/random_heuristic.h"
#include "heuristic/wingspan_heuristic.h"
#include "wingspan_belief.h"
#include "wingspan_data.h"
#include "wingspan_encoder.h"
#include "wingspan_external_loader.h"
#include "wingspan_rules.h"
#include "wingspan_state.h"

namespace board_ai::wingspan {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

AnyMap serialize_wingspan(const IGameState& state) {
  const auto& st = checked_cast<WingspanState>(state);
  const auto& d = st.data;
  AnyMap out;
  out["game"] = std::any(std::string("wingspan"));
  out["current_player"] = std::any(st.current_player());
  out["terminal"] = std::any(d.terminal);
  out["is_terminal"] = std::any(d.terminal);
  out["winner"] = std::any(static_cast<int>(d.winner));
  out["num_players"] = std::any(kNumPlayers);
  out["ply"] = std::any(d.ply);
  out["phase"] = std::any(static_cast<int>(d.phase));
  out["round"] = std::any(static_cast<int>(d.round));
  out["deck_mode"] = std::any(static_cast<int>(d.deck_mode));
  out["goal_board_type"] = std::any(static_cast<int>(d.goal_board_type));
  out["include_lang_bonuses"] = std::any(static_cast<int>(d.include_lang_bonuses));
  out["powerful_birds_mode"] = std::any(static_cast<int>(d.powerful_birds_mode));
  out["include_swift_start"] = std::any(static_cast<int>(d.include_swift_start));
  out["public_vp"] = std::any(std::vector<int>{d.public_vp[0], d.public_vp[1]});
  out["final_vp"] = std::any(std::vector<int>{d.final_vp[0], d.final_vp[1]});
  out["cubes_left"] = std::any(std::vector<int>{d.cubes_left[0], d.cubes_left[1]});
  out["hand_counts"] = std::any(std::vector<int>{d.hand_count[0], d.hand_count[1]});
  out["bonus_counts"] = std::any(std::vector<int>{d.bonus_count[0], d.bonus_count[1]});
  out["bird_deck_size"] = std::any(static_cast<int>(d.bird_deck_size));
  out["bird_discard_size"] = std::any(static_cast<int>(d.bird_discard_size));
  out["bonus_deck_size"] = std::any(static_cast<int>(d.bonus_deck_size));
  out["bonus_discard_size"] = std::any(static_cast<int>(d.bonus_discard_size));
  out["tray_birds"] = std::any(std::vector<int>{d.tray_birds[0], d.tray_birds[1], d.tray_birds[2]});
  out["display_birds"] = std::any(std::vector<int>{d.display_birds[0], d.display_birds[1], d.display_birds[2]});
  out["pending_bird"] = std::any(static_cast<int>(d.pending_bird));

  std::vector<int> known_disc, known_tucked, bonus_known_disc;
  for (int b = 0; b < kNumBirds; ++b) {
    if (d.bird_known_discarded[at(b)] == 1) known_disc.push_back(b);
    if (d.bird_known_tucked[at(b)] == 1) known_tucked.push_back(b);
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_known_discarded[at(bn)] == 1) bonus_known_disc.push_back(bn);
  }
  out["bird_known_discarded"] = std::any(std::move(known_disc));
  out["bird_known_tucked"] = std::any(std::move(known_tucked));
  out["bonus_known_discarded"] = std::any(std::move(bonus_known_disc));

  std::vector<AnyMap> players;
  players.reserve(kNumPlayers);
  for (int p = 0; p < kNumPlayers; ++p) {
    AnyMap pm;
    pm["hand_count"] = std::any(static_cast<int>(d.hand_count[at(p)]));
    pm["bonus_count"] = std::any(static_cast<int>(d.bonus_count[at(p)]));
    pm["food"] = std::any(std::vector<int>(d.food[at(p)].begin(), d.food[at(p)].end()));
    pm["hab_count"] = std::any(std::vector<int>(d.hab_count[at(p)].begin(), d.hab_count[at(p)].end()));
    std::vector<int> hand, hand_known, hand_maybe, bonuses, seen_disc_bn, setup_birds, setup_bonuses, pending_bn, board_birds;
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_has_bird[at(p)][at(b)] == 1) hand.push_back(b);
      if (d.hand_known_public[at(p)][at(b)] == 1) hand_known.push_back(b);
      if (d.hand_maybe_public[at(p)][at(b)] == 1) hand_maybe.push_back(b);
    }
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (d.bonus_has_card[at(p)][at(bn)] == 1) bonuses.push_back(bn);
      if (d.seen_discarded_bonuses[at(p)][at(bn)] == 1) seen_disc_bn.push_back(bn);
    }
    for (int i = 0; i < kStartDealBirds; ++i) {
      if (d.setup_dealt_birds[at(p)][at(i)] >= 0) setup_birds.push_back(d.setup_dealt_birds[at(p)][at(i)]);
    }
    for (int i = 0; i < kStartDealBonuses; ++i) {
      if (d.setup_dealt_bonuses[at(p)][at(i)] >= 0) setup_bonuses.push_back(d.setup_dealt_bonuses[at(p)][at(i)]);
    }
    for (int i = 0; i < kMaxBonusDrawChoices; ++i) {
      if (d.pending_bonus_choices[at(p)][at(i)] >= 0) pending_bn.push_back(d.pending_bonus_choices[at(p)][at(i)]);
    }
    int tucked_sum = 0;
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
        if (d.slot_bird[at(p)][at(h)][at(c)] >= 0) board_birds.push_back(d.slot_bird[at(p)][at(h)][at(c)]);
        tucked_sum += d.slot_tucked[at(p)][at(h)][at(c)];
      }
    }
    pm["hand"] = std::any(std::move(hand));
    pm["hand_known_public"] = std::any(std::move(hand_known));
    pm["hand_maybe_public"] = std::any(std::move(hand_maybe));
    pm["bonuses"] = std::any(std::move(bonuses));
    pm["seen_discarded_bonuses"] = std::any(std::move(seen_disc_bn));
    pm["setup_dealt_birds"] = std::any(std::move(setup_birds));
    pm["setup_dealt_bonuses"] = std::any(std::move(setup_bonuses));
    pm["pending_bonus_choices"] = std::any(std::move(pending_bn));
    pm["board_birds"] = std::any(std::move(board_birds));
    pm["tucked_total"] = std::any(tucked_sum);
    players.push_back(std::move(pm));
  }
  out["players"] = std::any(std::move(players));

  // Test-only truth inspection keys (`_` prefix stripped from viewer state automatically).
  std::vector<int> t_bdeck, t_bdisc, t_bndeck, t_bndisc;
  for (int i = 0; i < d.bird_deck_size; ++i) {
    if (d.bird_deck[at(i)] >= 0) t_bdeck.push_back(d.bird_deck[at(i)]);
  }
  for (int i = 0; i < d.bird_discard_size; ++i) {
    if (d.bird_discard[at(i)] >= 0) t_bdisc.push_back(d.bird_discard[at(i)]);
  }
  for (int i = 0; i < d.bonus_deck_size; ++i) {
    if (d.bonus_deck[at(i)] >= 0) t_bndeck.push_back(d.bonus_deck[at(i)]);
  }
  for (int i = 0; i < d.bonus_discard_size; ++i) {
    if (d.bonus_discard[at(i)] >= 0) t_bndisc.push_back(d.bonus_discard[at(i)]);
  }
  out["_test_bird_deck"] = std::any(std::move(t_bdeck));
  out["_test_bird_discard"] = std::any(std::move(t_bdisc));
  out["_test_bonus_deck"] = std::any(std::move(t_bndeck));
  out["_test_bonus_discard"] = std::any(std::move(t_bndisc));
  return out;
}

AnyMap describe_wingspan(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  if (action >= kActBirdBase && action < kActBirdBase + kNumBirds) {
    m["type"] = std::any(std::string("bird"));
    m["bird_id"] = std::any(action - kActBirdBase);
  } else if (action >= kActTrayBase && action < kActTrayBase + kTraySize) {
    m["type"] = std::any(std::string("tray"));
    m["tray_slot"] = std::any(action - kActTrayBase);
  } else if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
    m["type"] = std::any(std::string("board_slot"));
    m["slot"] = std::any(action - kActSlotBase);
  } else if (action >= kActHabBase && action < kActHabBase + kNumHabitats) {
    m["type"] = std::any(std::string("habitat"));
    m["habitat"] = std::any(action - kActHabBase);
  } else if (action >= kActHabTradeBase && action < kActHabTradeBase + kNumHabitats) {
    m["type"] = std::any(std::string("habitat_trade"));
    m["habitat"] = std::any(action - kActHabTradeBase);
  } else if (action == kPublicHiddenSetupCommit || action == kPublicHiddenHandCard ||
             action == kPublicHiddenBonusPick) {
    m["type"] = std::any(std::string("hidden"));
    m["hidden"] = std::any(true);
  } else {
    m["type"] = std::any(std::string("control_or_resource"));
  }
  return m;
}

board_ai::GameBundle make_wingspan_bundle(const std::string& game_id, std::uint64_t seed,
                                          int goal_board, int lang_bonus, int powerful_mode,
                                          int swift_start, bool randomize_on_reset) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<WingspanState>(
      goal_board, lang_bonus, powerful_mode, swift_start, randomize_on_reset);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<WingspanRules>();
  b.value_model = std::make_unique<WingspanValueModel>();
  b.encoder = std::make_unique<WingspanEncoder>();
  b.belief_tracker = std::make_unique<WingspanBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<WingspanBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<WingspanBeliefLabelExtractor>();
  {
    const std::string bpath = "games/wingspan/model/wingspan_belief_2p.onnx";
    if (std::ifstream(bpath).good()) {
      b.belief_model_path = bpath;
    }
  }
  b.state_serializer = serialize_wingspan;
  b.action_descriptor = describe_wingspan;
  b.external_state_loader = load_wingspan_external;
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  b.heuristics.register_named("rule_v1", std::make_unique<WingspanRuleHeuristic>("rule_v1"));
  b.install_event_protocol(
      extract_events_wingspan,
      []() -> const board_ai::viz::VisibilitySchema& { return WingspanState::schema(); });
  b.adjudicator = [](const IGameState& state) -> int {
    const auto& st = checked_cast<WingspanState>(state);
    if (st.data.terminal) return st.data.winner;
    const auto s0 = st.compute_score(0);
    const auto s1 = st.compute_score(1);
    if (s0.total_vp != s1.total_vp) return s0.total_vp > s1.total_vp ? 0 : 1;
    if (s0.unused_food != s1.unused_food) return s0.unused_food > s1.unused_food ? 0 : 1;
    return -1;
  };
  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto scores = checked_cast<WingspanState>(state).final_scores();
    return {scores[0], scores[1]};
  };
  b.score_breakdown_categories = 6;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = checked_cast<WingspanState>(state);
    std::vector<float> out;
    out.reserve(kNumPlayers * 6);
    for (int p = 0; p < kNumPlayers; ++p) {
      const auto sb = st.compute_score(p);
      out.push_back(static_cast<float>(sb.birds_vp));
      out.push_back(static_cast<float>(sb.bonus_vp));
      out.push_back(static_cast<float>(sb.goals_vp));
      out.push_back(static_cast<float>(sb.eggs_vp));
      out.push_back(static_cast<float>(sb.cached_vp));
      out.push_back(static_cast<float>(sb.tucked_vp));
    }
    return out;
  };
  return b;
}

board_ai::GameRegistrar g_wingspan_registrar(
    "wingspan", [](std::uint64_t seed) {
      return make_wingspan_bundle("wingspan", seed, kGoalBoardGreen, 1, kPowerfulRemovePlusDuck, 1,
                                  /*randomize_on_reset=*/true);
    });
board_ai::GameRegistrar g_wingspan_bga_registrar(
    "wingspan_bga", [](std::uint64_t seed) {
      return make_wingspan_bundle("wingspan_bga", seed, kGoalBoardGreen, 1, kPowerfulRemovePlusDuck,
                                  1, /*randomize_on_reset=*/false);
    });
board_ai::GameRegistrar g_wingspan_full180_registrar(
    "wingspan_full180", [](std::uint64_t seed) {
      return make_wingspan_bundle("wingspan_full180", seed, kGoalBoardGreen, 1, kPowerfulIncludeAll,
                                  1, /*randomize_on_reset=*/false);
    });

}  // namespace
}  // namespace board_ai::wingspan
