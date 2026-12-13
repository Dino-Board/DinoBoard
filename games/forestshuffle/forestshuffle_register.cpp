#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../heuristic/heuristic_config.h"
#include "../../heuristic/mcts_pv_heuristic.h"
#include "../../heuristic/random_heuristic.h"
#include "forestshuffle_belief.h"
#include "forestshuffle_data.h"
#include "forestshuffle_encoder.h"
#include "forestshuffle_rules.h"
#include "forestshuffle_state.h"
#include "heuristic/forestshuffle_rule_heuristic.h"

namespace board_ai::forestshuffle {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

AnyMap serialize_forestshuffle(const IGameState& state) {
  const auto& d = checked_cast<ForestShuffleState>(state).data;
  AnyMap out;
  out["game"] = std::any(std::string("forestshuffle"));
  out["current_player"] = std::any(static_cast<int>(d.current_player));
  out["terminal"] = std::any(d.terminal);
  out["is_terminal"] = std::any(d.terminal);
  out["winner"] = std::any(static_cast<int>(d.winner));
  out["num_players"] = std::any(kNumPlayers);
  out["turn_number"] = std::any(static_cast<int>(d.turn_number));
  out["ply"] = std::any(static_cast<int>(d.ply));
  out["phase"] = std::any(static_cast<int>(d.phase));
  out["deck_size"] = std::any(static_cast<int>(d.deck_size));
  out["winter_revealed"] = std::any(static_cast<int>(d.winter_revealed));
  out["clearing_count"] = std::any(static_cast<int>(d.clearing_count));
  out["pending_card_kind"] = std::any(static_cast<int>(d.pending_card_kind));
  out["pending_side"] = std::any(static_cast<int>(d.pending_side));
  out["pending_pay_left"] = std::any(static_cast<int>(d.pending_pay_left));
  out["pending_free_arg"] = std::any(static_cast<int>(d.pending_free_arg));
  out["pending_take_left"] = std::any(static_cast<int>(d.pending_take_left));
  out["pending_take_dest"] = std::any(static_cast<int>(d.pending_take_dest));
  out["pending_take_filter"] = std::any(static_cast<int>(d.pending_take_filter));

  out["scores"] = std::any(std::vector<int>{d.scores[0], d.scores[1]});
  out["score_tree"] = std::any(std::vector<int>{d.score_tree[0], d.score_tree[1]});
  out["score_top_bot"] = std::any(std::vector<int>{d.score_top_bot[0], d.score_top_bot[1]});
  out["score_left_right"] = std::any(std::vector<int>{d.score_left_right[0], d.score_left_right[1]});
  out["score_cave"] = std::any(std::vector<int>{d.score_cave[0], d.score_cave[1]});
  out["hand_counts"] = std::any(std::vector<int>{d.hand_count[0], d.hand_count[1]});
  out["cave_counts"] = std::any(std::vector<int>{d.cave_count[0], d.cave_count[1]});
  out["tree_counts"] = std::any(std::vector<int>{d.tree_count[0], d.tree_count[1]});

  std::vector<int> clearing_cids;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.clearing[at(c)] == 1) clearing_cids.push_back(c);
  }
  out["clearing"] = std::any(std::move(clearing_cids));

  for (int p = 0; p < kNumPlayers; ++p) {
    const std::string pfx = "p" + std::to_string(p) + "_";
    std::vector<int> h;
    for (int c = 0; c < kNumCards; ++c) {
      if (d.hand_cards[at(p)][at(c)] == 1) h.push_back(c);
    }
    out[pfx + "hand"] = std::any(std::move(h));

    std::vector<AnyMap> trees;
    for (int t = 0; t < d.tree_count[at(p)]; ++t) {
      AnyMap tm;
      tm["species"] = std::any(static_cast<int>(d.tree_species[at(p)][at(t)]));
      tm["faceup_card"] = std::any(static_cast<int>(d.tree_faceup_card[at(p)][at(t)]));
      std::vector<int> top, bot, left, right;
      for (int i = 0; i < d.slot_top_count[at(p)][at(t)]; ++i) top.push_back(d.slot_top_cards[at(p)][at(t)][at(i)]);
      for (int i = 0; i < d.slot_bot_count[at(p)][at(t)]; ++i) bot.push_back(d.slot_bot_cards[at(p)][at(t)][at(i)]);
      for (int i = 0; i < d.slot_left_count[at(p)][at(t)]; ++i) left.push_back(d.slot_left_cards[at(p)][at(t)][at(i)]);
      for (int i = 0; i < d.slot_right_count[at(p)][at(t)]; ++i) right.push_back(d.slot_right_cards[at(p)][at(t)][at(i)]);
      tm["top"] = std::any(std::move(top));
      tm["bot"] = std::any(std::move(bot));
      tm["left"] = std::any(std::move(left));
      tm["right"] = std::any(std::move(right));
      trees.push_back(std::move(tm));
    }
    out[pfx + "trees"] = std::any(std::move(trees));
  }
  static const std::string layout_v2 = ForestShuffleEncoder::layout_json();
  out["encoder_layout"] = std::any(layout_v2);
  return out;
}

AnyMap serialize_forestshuffle_v1(const IGameState& state) {
  AnyMap out = serialize_forestshuffle(state);
  static const std::string layout_v1 = ForestShuffleEncoderV1::layout_json();
  out["encoder_layout"] = std::any(layout_v1);
  return out;
}

AnyMap describe_forestshuffle(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  if (action == kActDrawDeck) {
    m["type"] = std::any(std::string("draw_deck"));
  } else if (action == kActDone) {
    m["type"] = std::any(std::string("done"));
  } else if (action == kActHiddenStandIn) {
    m["type"] = std::any(std::string("facedown"));
    m["hidden"] = std::any(true);
  } else if (action >= kActClearingBase && action < kActClearingBase + kNumCardKinds) {
    m["type"] = std::any(std::string("take_clearing"));
    m["card_kind"] = std::any(action - kActClearingBase);
  } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
    m["type"] = std::any(std::string("play_side0_or_pay"));
    m["card_kind"] = std::any(action - kActHandSide0Base);
  } else if (action >= kActHandSide1Base && action < kActHandSide1Base + kNumCardKinds) {
    m["type"] = std::any(std::string("play_side1"));
    m["card_kind"] = std::any(action - kActHandSide1Base);
  } else if (action >= kActHandSaplingBase && action < kActHandSaplingBase + kNumCardKinds) {
    m["type"] = std::any(std::string("play_sapling"));
    m["card_kind"] = std::any(action - kActHandSaplingBase);
  } else if (action >= kActPickTreeBase && action < kActPickTreeBase + kMaxTreesPerPlayer) {
    m["type"] = std::any(std::string("pick_tree"));
    m["tree_idx"] = std::any(action - kActPickTreeBase);
  } else {
    m["type"] = std::any(std::string("invalid"));
  }
  return m;
}

board_ai::GameBundle make_forestshuffle(const std::string& game_id, std::uint64_t seed,
                                        bool use_v1_encoder = false) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<ForestShuffleState>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<ForestShuffleRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  if (use_v1_encoder) {
    b.encoder = std::make_unique<ForestShuffleEncoderV1>();
  } else {
    b.encoder = std::make_unique<ForestShuffleEncoder>();
  }
  b.belief_tracker = std::make_unique<ForestShuffleBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<ForestShuffleBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<ForestShuffleBeliefLabelExtractor>();
  b.state_serializer = use_v1_encoder ? serialize_forestshuffle_v1 : serialize_forestshuffle;
  b.action_descriptor = describe_forestshuffle;
  b.heuristics.register_named("rule_v1", std::make_unique<ForestShuffleRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  {
    const auto hc_v1 = board_ai::heuristic::load_mcts_pv_heuristic_config(
        "forestshuffle", "v1_teacher_mcts", /*require_model_path=*/true);
    if (std::ifstream(hc_v1.model_path).good()) {
      static const ForestShuffleEncoderV1 v1_encoder;
      b.heuristics.register_named(
          "v1_teacher_mcts",
          board_ai::heuristic::MctsPVHeuristic::make_from_onnx(
              "v1_teacher_mcts", hc_v1.model_path, &v1_encoder, b.value_model.get(),
              hc_v1.simulations, hc_v1.c_puct, hc_v1.world_cap, hc_v1.leaf_batch_size));
    }
  }

  b.install_event_protocol(
      extract_events_forestshuffle,
      []() -> const board_ai::viz::VisibilitySchema& { return ForestShuffleState::schema(); });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = checked_cast<ForestShuffleState>(state).data;
    if (d.terminal) return d.winner;
    if (d.scores[0] > d.scores[1]) return 0;
    if (d.scores[1] > d.scores[0]) return 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = checked_cast<ForestShuffleState>(state).data;
    return {static_cast<float>(d.scores[0]), static_cast<float>(d.scores[1])};
  };

  b.score_breakdown_categories = 4;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = checked_cast<ForestShuffleState>(state).data;
    std::vector<float> out;
    out.reserve(kNumPlayers * 4);
    for (int p = 0; p < kNumPlayers; ++p) {
      out.push_back(static_cast<float>(d.score_tree[at(p)]));
      out.push_back(static_cast<float>(d.score_top_bot[at(p)]));
      out.push_back(static_cast<float>(d.score_left_right[at(p)]));
      out.push_back(static_cast<float>(d.score_cave[at(p)]));
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = checked_cast<ForestShuffleState>(final_state).data;
    return {
        {"avg_score", 0.5 * static_cast<double>(d.scores[0] + d.scores[1])},
        {"score_diff", static_cast<double>(std::abs(d.scores[0] - d.scores[1]))},
        {"turns", static_cast<double>(d.turn_number)},
        {"avg_trees", 0.5 * static_cast<double>(d.tree_count[0] + d.tree_count[1])},
        {"avg_cave", 0.5 * static_cast<double>(d.cave_count[0] + d.cave_count[1])},
        {"winters", static_cast<double>(d.winter_revealed)},
    };
  };

  return b;
}

board_ai::GameRegistrar g_forestshuffle_registrar(
    "forestshuffle",
    [](std::uint64_t seed) { return make_forestshuffle("forestshuffle", seed, /*use_v1_encoder=*/false); });

board_ai::GameRegistrar g_forestshuffle_v1_registrar(
    "forestshuffle_v1",
    [](std::uint64_t seed) { return make_forestshuffle("forestshuffle_v1", seed, /*use_v1_encoder=*/true); });

}  // namespace

}  // namespace board_ai::forestshuffle
