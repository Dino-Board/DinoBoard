#include <algorithm>
#include <any>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../heuristic/random_heuristic.h"
#include "brass_belief.h"
#include "brass_data.h"
#include "brass_encoder.h"
#include "brass_rules.h"
#include "brass_state.h"
#include "heuristic/brass_rule_heuristic.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::brass;

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

AnyMap serialize_brass(const IGameState& state) {
  const auto& d = board_ai::checked_cast<BrassState>(state).data;
  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(kNumPlayers);
  m["era"] = std::any(static_cast<int>(d.era));
  m["round"] = std::any(static_cast<int>(d.round));
  m["turn_order"] = std::any(std::vector<int>{d.turn_order[0], d.turn_order[1]});
  m["turn_pos"] = std::any(static_cast<int>(d.turn_pos));
  m["actions_left"] = std::any(static_cast<int>(d.actions_left));
  m["phase"] = std::any(static_cast<int>(d.phase));
  m["ply"] = std::any(d.ply);
  m["coal_market"] = std::any(static_cast<int>(d.coal_market));
  m["iron_market"] = std::any(static_cast<int>(d.iron_market));
  m["wild_loc_pool"] = std::any(static_cast<int>(d.wild_loc_pool));
  m["wild_ind_pool"] = std::any(static_cast<int>(d.wild_ind_pool));
  m["deck_size"] = std::any(static_cast<int>(d.deck_size));
  m["has_face_down_discard"] = std::any(static_cast<int>(d.has_face_down_discard));

  std::vector<int> pub_disc;
  for (int c = 0; c < kDeckSize; ++c) {
    if (d.public_discard[at(c)] == 1) pub_disc.push_back(c);
  }
  m["public_discard"] = std::any(std::move(pub_disc));

  std::vector<AnyMap> players;
  for (int p = 0; p < kNumPlayers; ++p) {
    AnyMap pm;
    pm["money"] = std::any(d.money[at(p)]);
    pm["spent"] = std::any(d.spent[at(p)]);
    pm["income_space"] = std::any(static_cast<int>(d.income_space[at(p)]));
    pm["income"] = std::any(income_level(d.income_space[at(p)]));
    pm["vp"] = std::any(d.vp[at(p)]);
    pm["links_left"] = std::any(static_cast<int>(d.links_left[at(p)]));
    pm["hand_count"] = std::any(static_cast<int>(d.hand_count[at(p)]));
    pm["wild_loc_in_hand"] = std::any(static_cast<int>(d.wild_loc_in_hand[at(p)]));
    pm["wild_ind_in_hand"] = std::any(static_cast<int>(d.wild_ind_in_hand[at(p)]));
    std::vector<int> hand;
    for (int c = 0; c < kDeckSize; ++c) {
      if (d.hand_cards[at(p)][at(c)] == 1) hand.push_back(c);
    }
    pm["hand"] = std::any(std::move(hand));
    std::vector<std::vector<int>> mat;
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      std::vector<int> row;
      const int max_lv = kIndustryMaxLevel[at(ind)];
      for (int lv = 0; lv < max_lv; ++lv) row.push_back(static_cast<int>(d.mat_counts[at(p)][at(ind)][at(lv)]));
      mat.push_back(std::move(row));
    }
    pm["mat"] = std::any(std::move(mat));
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(std::move(players));

  std::vector<AnyMap> slots;
  slots.reserve(kNumBoardSlots);
  for (int s = 0; s < kNumBoardSlots; ++s) {
    AnyMap sm;
    sm["town"] = std::any(std::string(kLocationNames[at(kBoardSlots[at(s)].town)]));
    sm["local_idx"] = std::any(static_cast<int>(kBoardSlots[at(s)].local_idx));
    sm["owner"] = std::any(static_cast<int>(d.slot_owner[at(s)]));
    sm["industry"] = std::any(static_cast<int>(d.slot_industry[at(s)]));
    sm["level"] = std::any(static_cast<int>(d.slot_level[at(s)]));
    sm["flipped"] = std::any(static_cast<int>(d.slot_flipped[at(s)]));
    sm["resources"] = std::any(static_cast<int>(d.slot_resources[at(s)]));
    slots.push_back(std::move(sm));
  }
  m["slots"] = std::any(std::move(slots));

  std::vector<int> links;
  links.reserve(kNumLinks);
  for (int l = 0; l < kNumLinks; ++l) links.push_back(static_cast<int>(d.link_owner[at(l)]));
  m["links"] = std::any(std::move(links));

  std::vector<AnyMap> merchants;
  for (int ms = 0; ms < kNumMerchantSlots; ++ms) {
    AnyMap mm;
    mm["merchant"] = std::any(std::string(kLocationNames[at(kMerchantSlotSpecs[at(ms)].merchant_loc)]));
    mm["local_idx"] = std::any(static_cast<int>(kMerchantSlotSpecs[at(ms)].local_idx));
    mm["kind"] = std::any(static_cast<int>(d.merchant_kind[at(ms)]));
    mm["beer"] = std::any(static_cast<int>(d.merchant_beer[at(ms)]));
    merchants.push_back(std::move(mm));
  }
  m["merchants"] = std::any(std::move(merchants));
  m["scores"] = std::any(std::vector<int>{d.vp[0], d.vp[1]});

  static const std::string enc_layout = BrassTokenEncoder::layout_json();
  m["encoder_layout"] = std::any(enc_layout);
  return m;
}

AnyMap describe_brass(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  static constexpr const char* kTopNames[7] = {"build", "network", "develop", "sell", "loan", "scout", "pass"};
  if (action >= 0 && action < 7) {
    m["type"] = std::any(std::string("action"));
    m["name"] = std::any(std::string(kTopNames[action]));
  } else if (action >= kActCardBase && action < kActCardBase + kNumCardKinds) {
    m["type"] = std::any(std::string("card"));
    m["card_kind"] = std::any(action - kActCardBase);
    m["name"] = std::any(std::string(kCardKindNames[at(action - kActCardBase)]));
  } else if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
    const int s = action - kActSlotBase;
    m["type"] = std::any(std::string("slot"));
    m["slot"] = std::any(s);
    m["town"] = std::any(std::string(kLocationNames[at(kBoardSlots[at(s)].town)]));
    m["local_idx"] = std::any(static_cast<int>(kBoardSlots[at(s)].local_idx));
  } else if (action >= kActIndBase && action < kActIndBase + kNumIndustries) {
    m["type"] = std::any(std::string("industry"));
    m["industry"] = std::any(action - kActIndBase);
    m["name"] = std::any(std::string(kIndustryNames[at(action - kActIndBase)]));
  } else if (action >= kActLinkBase && action < kActLinkBase + kNumLinks) {
    const int l = action - kActLinkBase;
    m["type"] = std::any(std::string("link"));
    m["link"] = std::any(l);
    m["name"] = std::any(std::string(kLinks[at(l)].id));
  } else if (action >= kActMerchBase && action < kActMerchBase + kNumMerchantSlots) {
    const int ms = action - kActMerchBase;
    m["type"] = std::any(std::string("merchant"));
    m["mslot"] = std::any(ms);
    m["merchant"] = std::any(std::string(kLocationNames[at(kMerchantSlotSpecs[at(ms)].merchant_loc)]));
  } else if (action == kActUseMerchantBeer) {
    m["type"] = std::any(std::string("use_merchant_beer"));
  } else if (action == kActDone) {
    m["type"] = std::any(std::string("done"));
  } else {
    m["type"] = std::any(std::string("invalid"));
  }
  return m;
}

// External setup / rail-deck injector for exact differential testing against BrassBot.
// Formats:
//   "setup <40 deck card ids> <5 merchant kinds> <2 turn_order> <reshuffle_seed>"
//   "rail_deck <40 card ids>"  (replaces Rail Era dealt hands & deck right after era transition)
void load_brass_external(IGameState& state, const std::string& spec) {
  auto& st = board_ai::checked_cast<BrassState>(state);
  std::istringstream iss(spec);
  std::string cmd;
  iss >> cmd;
  if (cmd == "setup") {
    std::array<std::int8_t, kDeckSize> deck_order{};
    std::array<std::int8_t, kNumMerchantSlots> mk{};
    std::array<std::int8_t, kNumPlayers> order{};
    std::uint64_t rseed = 1;
    for (int i = 0; i < kDeckSize; ++i) { int v = 0; iss >> v; deck_order[at(i)] = static_cast<std::int8_t>(v); }
    for (int i = 0; i < kNumMerchantSlots; ++i) { int v = 0; iss >> v; mk[at(i)] = static_cast<std::int8_t>(v); }
    for (int i = 0; i < kNumPlayers; ++i) { int v = 0; iss >> v; order[at(i)] = static_cast<std::int8_t>(v); }
    iss >> rseed;
    st.reset_from_setup(deck_order, mk, order, rseed);
    return;
  }
  if (cmd == "rail_deck") {
    // Re-deal Rail Era hands & deck from exact external deck order (popped from back, matching BrassBot).
    std::array<std::int8_t, kDeckSize> deck_order{};
    for (int i = 0; i < kDeckSize; ++i) { int v = 0; iss >> v; deck_order[at(i)] = static_cast<std::int8_t>(v); }
    auto& d = st.data;
    for (int p = 0; p < kNumPlayers; ++p) {
      d.hand_cards[at(p)].fill(0);
      d.hand_count[at(p)] = 0;
    }
    int top = kDeckSize;
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int k = 0; k < kHandSize; ++k) {
        const int c = deck_order[at(--top)];
        d.hand_cards[at(p)][at(c)] = 1;
      }
      d.hand_count[at(p)] = kHandSize;
    }
    d.deck_size = static_cast<std::int8_t>(top);
    d.deck.fill(-1);
    for (int i = 0; i < top; ++i) d.deck[at(i)] = deck_order[at(i)];
    return;
  }
  throw std::invalid_argument("brass external_state_loader: unknown command '" + cmd + "'");
}

board_ai::GameBundle make_brass(const std::string& game_id, std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<BrassState>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<BrassRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<BrassTokenEncoder>();
  b.belief_tracker = std::make_unique<BrassBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<BrassBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<BrassBeliefLabelExtractor>();
  b.state_serializer = serialize_brass;
  b.action_descriptor = describe_brass;
  b.heuristics.register_named("rule_v1", std::make_unique<BrassRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.install_event_protocol(extract_events_brass,
                           []() -> const board_ai::viz::VisibilitySchema& { return BrassState::schema(); });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = board_ai::checked_cast<BrassState>(state).data;
    if (d.terminal) return d.winner;
    const float v0 = evaluate_brass_position(d, 0);
    if (v0 > 1e-4f) return 0;
    if (v0 < -1e-4f) return 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<BrassState>(state).data;
    return {static_cast<float>(d.vp[0]), static_cast<float>(d.vp[1])};
  };

  // 5-category score breakdown per seat: Canal Link, Canal Ind, Rail Link, Rail Ind, Merchant VP - Debt Penalty.
  b.score_breakdown_categories = 5;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<BrassState>(state).data;
    std::vector<float> out;
    out.reserve(kNumPlayers * 5);
    for (int p = 0; p < kNumPlayers; ++p) {
      out.push_back(static_cast<float>(d.score_canal_link[at(p)]));
      out.push_back(static_cast<float>(d.score_canal_ind[at(p)]));
      out.push_back(static_cast<float>(d.score_rail_link[at(p)]));
      out.push_back(static_cast<float>(d.score_rail_ind[at(p)]));
      out.push_back(static_cast<float>(d.score_merchant_vp[at(p)] - d.score_debt_penalty[at(p)]));
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = board_ai::checked_cast<BrassState>(final_state).data;
    return {
        {"max_vp", static_cast<double>(std::max(d.vp[0], d.vp[1]))},
        {"min_vp", static_cast<double>(std::min(d.vp[0], d.vp[1]))},
        {"mean_vp", 0.5 * static_cast<double>(d.vp[0] + d.vp[1])},
        {"canal_vp", 0.5 * static_cast<double>(d.score_canal_link[0] + d.score_canal_ind[0] +
                                               d.score_canal_link[1] + d.score_canal_ind[1])},
        {"rail_vp", 0.5 * static_cast<double>(d.score_rail_link[0] + d.score_rail_ind[0] +
                                              d.score_rail_link[1] + d.score_rail_ind[1])},
    };
  };

  b.external_state_loader = load_brass_external;
  return b;
}

board_ai::GameRegistrar reg_brass("brass", [](std::uint64_t seed) { return make_brass("brass", seed); });

}  // namespace
