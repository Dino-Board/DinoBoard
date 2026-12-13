#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../heuristic/random_heuristic.h"
#include "heuristic/seasalt_rule_heuristic.h"
#include "seasalt_belief.h"
#include "seasalt_data.h"
#include "seasalt_net_adapter.h"
#include "seasalt_rules.h"
#include "seasalt_state.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::seasalt;

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

AnyMap serialize_seasalt(const IGameState& state) {
  const auto& d = board_ai::checked_cast<SeaSaltState>(state).data;
  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(kNumPlayers);
  m["ply"] = std::any(d.ply);
  m["round"] = std::any(d.round);
  m["phase"] = std::any(static_cast<int>(d.phase));
  m["turn_player"] = std::any(static_cast<int>(d.turn_player));
  m["caller"] = std::any(static_cast<int>(d.caller));
  m["announcement"] = std::any(static_cast<int>(d.announcement));
  m["pending_effect"] = std::any(static_cast<int>(d.pending_effect));
  m["pending_end_action"] = std::any(static_cast<int>(d.pending_end_action));
  m["pending_pile"] = std::any(static_cast<int>(d.pending_pile));
  m["pending_piles_mask"] = std::any(static_cast<int>(d.pending_piles_mask));
  m["pending_drawn_count"] = std::any(static_cast<int>(d.pending_drawn_count));
  m["scores"] = std::any(std::vector<int>{d.scores[0], d.scores[1]});
  m["last_round_scores"] =
      std::any(std::vector<int>{d.last_round_scores[0], d.last_round_scores[1]});
  m["table_event"] = std::any(static_cast<int>(d.table_event));
  m["player_event"] =
      std::any(std::vector<int>{d.player_event[0], d.player_event[1]});
  m["event_deck_size"] = std::any(static_cast<int>(d.event_deck_size));
  m["event_discard_mask"] = std::any(d.event_discard_mask);
  m["deck_size"] = std::any(static_cast<int>(d.deck_size));
  m["discard_size"] =
      std::any(std::vector<int>{d.discard_size[0], d.discard_size[1]});
  m["discard_top"] =
      std::any(std::vector<int>{d.discard_top[0], d.discard_top[1]});

  std::vector<std::vector<int>> buried(2, std::vector<int>(kNumArchetypes, 0));
  for (int pile = 0; pile < 2; ++pile) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      buried[at(pile)][at(a)] = static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]);
    }
  }
  m["discard_buried_counts"] = std::any(std::move(buried));

  std::vector<AnyMap> players;
  players.reserve(kNumPlayers);
  for (int p = 0; p < kNumPlayers; ++p) {
    AnyMap pm;
    pm["score"] = std::any(d.scores[at(p)]);
    pm["last_round_score"] = std::any(d.last_round_scores[at(p)]);
    pm["hand_size"] = std::any(static_cast<int>(d.hand_size[at(p)]));
    pm["has_shield"] = std::any(static_cast<int>(d.has_shield[at(p)]));
    pm["stunned"] = std::any(static_cast<int>(d.stunned[at(p)]));
    pm["revealed"] = std::any(static_cast<int>(d.revealed[at(p)]));
    pm["event"] = std::any(static_cast<int>(d.player_event[at(p)]));
    pm["private_pending_arch"] = std::any(static_cast<int>(d.private_pending_arch[at(p)]));
    pm["shield_arch"] = std::any(static_cast<int>(d.shield_arch[at(p)]));
    pm["played_trio_count"] = std::any(static_cast<int>(d.played_trio_count[at(p)]));

    std::vector<int> hc(kNumArchetypes, 0);
    std::vector<int> dc(kNumArchetypes, 0);
    std::vector<int> tc(kNumArchetypes, 0);
    for (int a = 0; a < kNumArchetypes; ++a) {
      hc[at(a)] = static_cast<int>(d.hand_counts[at(p)][at(a)]);
      dc[at(a)] = static_cast<int>(d.drawn_counts[at(p)][at(a)]);
      tc[at(a)] = static_cast<int>(d.played_trio_card_counts[at(p)][at(a)]);
    }
    pm["hand_counts"] = std::any(std::move(hc));
    pm["drawn_counts"] = std::any(std::move(dc));
    pm["played_trio_card_counts"] = std::any(std::move(tc));

    std::vector<int> duoc(kNumDuos, 0);
    for (int i = 0; i < kNumDuos; ++i) {
      duoc[at(i)] = static_cast<int>(d.played_duo_counts[at(p)][at(i)]);
    }
    pm["played_duo_counts"] = std::any(std::move(duoc));

    const auto bd = compute_score_breakdown(d, p);
    pm["card_points"] = std::any(bd.total);
    pm["color_bonus"] = std::any(bd.color_bonus);
    pm["pairs_pts"] = std::any(bd.pairs);
    pm["collection_pts"] = std::any(bd.collection);
    pm["seahorse_pts"] = std::any(bd.seahorse);
    pm["multiplier_pts"] = std::any(bd.multiplier);
    pm["mermaid_pts"] = std::any(bd.mermaid);
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(std::move(players));
  return m;
}

AnyMap describe_seasalt(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  auto set_arch = [&](const char* type, int a) {
    m["type"] = std::any(std::string(type));
    m["arch"] = std::any(a);
    if (a >= 0 && a < kNumArchetypes) {
      m["card_name"] = std::any(std::string(kArchetypes[at(a)].name));
    }
  };
  auto set_duo = [&](const char* type, int duo_id) {
    const auto& duo = all_duos()[at(duo_id)];
    m["type"] = std::any(std::string(type));
    m["duo_id"] = std::any(duo_id);
    m["arch1"] = std::any(static_cast<int>(duo.arch1));
    m["arch2"] = std::any(static_cast<int>(duo.arch2));
  };

  if (action == kActDrawDeck) {
    m["type"] = std::any(std::string("draw_deck"));
  } else if (action == kActTakeDiscard0 || action == kActTakeDiscard1) {
    m["type"] = std::any(std::string("take_discard"));
    m["pile"] = std::any(static_cast<int>(action - kActTakeDiscard0));
  } else if (action >= kActKeepDrawnBase && action < kActKeepDrawnBase + kNumArchetypes) {
    set_arch("keep_drawn", action - kActKeepDrawnBase);
  } else if (action == kActDiscardPile0 || action == kActDiscardPile1) {
    m["type"] = std::any(std::string("discard_drawn"));
    m["pile"] = std::any(static_cast<int>(action - kActDiscardPile0));
  } else if (action >= kActPlayDuoBase && action < kActPlayDuoBase + kNumDuos) {
    set_duo("play_duo", action - kActPlayDuoBase);
  } else if (action >= kActStartTrioBase && action < kActStartTrioBase + kNumStarfishArchs) {
    set_arch("start_trio", kFirstStarfishArch + (action - kActStartTrioBase));
  } else if (action >= kActPlaceShieldBase && action < kActPlaceShieldBase + kNumShellArchs) {
    set_arch("place_shield", kFirstShellArch + (action - kActPlaceShieldBase));
  } else if (action == kActEndTurn) {
    m["type"] = std::any(std::string("end_turn"));
  } else if (action == kActCallStop) {
    m["type"] = std::any(std::string("call_stop"));
  } else if (action == kActCallLastChance) {
    m["type"] = std::any(std::string("call_last_chance"));
  } else if (action == kActWinMermaids) {
    m["type"] = std::any(std::string("win_mermaids"));
  } else if (action >= kActPlayTrioDuoBase && action < kActPlayTrioDuoBase + kNumDuos) {
    set_duo("play_trio_duo", action - kActPlayTrioDuoBase);
  } else if (action == kActCrabPile0 || action == kActCrabPile1) {
    m["type"] = std::any(std::string("crab_select_pile"));
    m["pile"] = std::any(static_cast<int>(action - kActCrabPile0));
  } else if (action >= kActCrabTakeArchBase && action < kActCrabTakeArchBase + kNumArchetypes) {
    set_arch("crab_take_card", action - kActCrabTakeArchBase);
  } else if (action == kActSwapPass) {
    m["type"] = std::any(std::string("swap_pass"));
  } else if (action >= kActSwapTakeArchBase && action < kActSwapTakeArchBase + kNumArchetypes) {
    set_arch("swap_take", action - kActSwapTakeArchBase);
  } else if (action >= kActSwapGiveArchBase && action < kActSwapGiveArchBase + kNumArchetypes) {
    set_arch("swap_give", action - kActSwapGiveArchBase);
  } else if (action >= kActStealDuoBase && action < kActStealDuoBase + kNumDuos) {
    set_duo("steal_duo", action - kActStealDuoBase);
  } else if (action == kActAngelfishPile0 || action == kActAngelfishPile1) {
    m["type"] = std::any(std::string("angelfish_take"));
    m["pile"] = std::any(static_cast<int>(action - kActAngelfishPile0));
  } else if (action >= kActKeepEventBase && action < kActKeepEventBase + kNumEvents) {
    const int ev = (action - kActKeepEventBase) + 1;
    m["type"] = std::any(std::string("keep_event"));
    m["event_id"] = std::any(ev);
    m["event_name"] = std::any(std::string(kEvents[at(ev)].name));
  } else {
    m["type"] = std::any(std::string("unknown"));
  }
  return m;
}

void load_seasalt_external(IGameState& state, const std::string& spec) {
  auto& st = board_ai::checked_cast<SeaSaltState>(state);
  std::istringstream iss(spec);
  std::string cmd;
  iss >> cmd;
  if (cmd == "setup") {
    int first_p = 0;
    if (!(iss >> first_p)) throw std::invalid_argument("seasalt setup: missing first_player");
    std::vector<int> deck(kNumCards, 0);
    std::vector<int> ev_deck(kNumEvents, 0);
    for (int i = 0; i < kNumCards; ++i) {
      if (!(iss >> deck[at(i)])) throw std::invalid_argument("seasalt setup: truncated deck");
    }
    for (int i = 0; i < kNumEvents; ++i) {
      if (!(iss >> ev_deck[at(i)])) throw std::invalid_argument("seasalt setup: truncated events");
    }
    st.reset_from_setup(deck, ev_deck, first_p);
    return;
  }
  if (cmd == "sync_new_round") {
    int top0 = -1;
    int top1 = -1;
    int table_ev = 0;
    int dlen = 0;
    if (!(iss >> top0 >> top1 >> table_ev >> dlen)) {
      throw std::invalid_argument("seasalt sync_new_round: missing header");
    }
    std::vector<int> deck(at(dlen), 0);
    for (int i = 0; i < dlen; ++i) iss >> deck[at(i)];
    int elen = 0;
    iss >> elen;
    std::vector<int> ev_deck(at(elen), 0);
    for (int i = 0; i < elen; ++i) iss >> ev_deck[at(i)];

    auto& d = st.data;
    for (int pile = 0; pile < 2; ++pile) {
      d.discard_size[at(pile)] = 0;
      d.discard_top[at(pile)] = -1;
      d.discard_buried_counts[at(pile)].fill(0);
      d.discard_pile[at(pile)].fill(-1);
    }
    push_discard(d, 0, top0);
    push_discard(d, 1, top1);
    d.deck_size = static_cast<std::int8_t>(dlen);
    for (int i = 0; i < dlen; ++i) {
      d.deck[at(dlen - 1 - i)] = static_cast<std::int8_t>(deck[at(i)]);
    }
    d.table_event = static_cast<std::int8_t>(table_ev);
    d.event_deck_size = static_cast<std::int8_t>(elen);
    for (int i = 0; i < elen; ++i) {
      d.event_deck[at(elen - 1 - i)] = static_cast<std::int8_t>(ev_deck[at(i)]);
    }
    int mask = 0;
    for (int ev = 1; ev <= kNumEvents; ++ev) {
      if (ev == table_ev || ev == d.player_event[0] || ev == d.player_event[1]) continue;
      if (std::find(ev_deck.begin(), ev_deck.end(), ev) != ev_deck.end()) continue;
      mask |= (1 << (ev - 1));
    }
    d.event_discard_mask = mask;
    return;
  }
  if (cmd == "sync_decks") {
    int dlen = 0;
    if (!(iss >> dlen)) throw std::invalid_argument("seasalt sync_decks: missing dlen");
    std::vector<int> deck(at(dlen), 0);
    for (int i = 0; i < dlen; ++i) iss >> deck[at(i)];
    int elen = 0;
    iss >> elen;
    std::vector<int> ev_deck(at(elen), 0);
    for (int i = 0; i < elen; ++i) iss >> ev_deck[at(i)];
    st.sync_hidden_decks(deck, ev_deck);
    return;
  }
  if (cmd == "sync_steal") {
    int actor = 0;
    int opp = 1;
    int actual_arch = -1;
    int expected_arch = -1;
    if (!(iss >> actor >> opp >> actual_arch >> expected_arch)) {
      throw std::invalid_argument("seasalt sync_steal: bad args");
    }
    if (actual_arch != expected_arch) {
      auto& d = st.data;
      if (d.hand_counts[at(actor)][at(actual_arch)] <= 0 ||
          d.hand_counts[at(opp)][at(expected_arch)] <= 0) {
        throw std::runtime_error("seasalt sync_steal: card counts inconsistent");
      }
      --d.hand_counts[at(actor)][at(actual_arch)];
      ++d.hand_counts[at(opp)][at(actual_arch)];
      --d.hand_counts[at(opp)][at(expected_arch)];
      ++d.hand_counts[at(actor)][at(expected_arch)];
    }
    return;
  }
  throw std::invalid_argument("seasalt external_state_loader: unknown command '" + cmd + "'");
}

board_ai::GameBundle make_seasalt(const std::string& game_id, std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<SeaSaltState>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<SeaSaltRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<SeaSaltFeatureEncoder>();
  b.belief_tracker = std::make_unique<SeaSaltBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<SeaSaltBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<SeaSaltBeliefLabelExtractor>();
  b.state_serializer = serialize_seasalt;
  b.action_descriptor = describe_seasalt;
  b.heuristics.register_named("rule_v1", std::make_unique<SeaSaltRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("rule", std::make_unique<SeaSaltRuleHeuristic>("rule"));
  b.heuristics.register_named("random",
                              std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.install_event_protocol(extract_events_seasalt,
                           []() -> const board_ai::viz::VisibilitySchema& {
                             return SeaSaltState::schema();
                           });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = board_ai::checked_cast<SeaSaltState>(state).data;
    if (d.terminal) return d.winner;
    return -1;  // Anti-stall signal on truncation at max_game_plies
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<SeaSaltState>(state).data;
    return {static_cast<float>(d.scores[0]), static_cast<float>(d.scores[1])};
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = board_ai::checked_cast<SeaSaltState>(final_state).data;
    return {
        {"rounds", static_cast<double>(d.round)},
        {"max_score", static_cast<double>(std::max(d.scores[0], d.scores[1]))},
        {"min_score", static_cast<double>(std::min(d.scores[0], d.scores[1]))},
        {"mermaid_win", d.announcement == kAnnMermaids ? 1.0 : 0.0},
    };
  };

  b.external_state_loader = load_seasalt_external;
  return b;
}

board_ai::GameRegistrar reg_seasalt("seasalt", [](std::uint64_t seed) {
  return make_seasalt("seasalt", seed);
});

}  // namespace
