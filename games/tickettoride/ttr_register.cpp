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
#include "heuristic/ttr_rule_heuristic.h"
#include "ttr_belief.h"
#include "ttr_data.h"
#include "ttr_encoder.h"
#include "ttr_rules.h"
#include "ttr_state.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::tickettoride;

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

AnyMap serialize_ttr(const IGameState& state) {
  const auto& d = board_ai::checked_cast<TicketToRideState>(state).data;
  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(kNumPlayers);
  m["phase"] = std::any(static_cast<int>(d.phase));
  m["first_player"] = std::any(static_cast<int>(d.first_player));
  m["ply"] = std::any(d.ply);
  m["pending_route"] = std::any(static_cast<int>(d.pending_route));
  m["pending_ticket_count"] = std::any(static_cast<int>(d.pending_ticket_count));
  m["final_turns_left"] = std::any(static_cast<int>(d.final_turns_left));
  m["train_deck_size"] = std::any(static_cast<int>(d.train_deck_size));
  m["ticket_deck_size"] = std::any(static_cast<int>(d.ticket_deck_size));
  m["acts_mask"] = std::any(std::vector<int>{d.acts_mask[0], d.acts_mask[1]});

  std::vector<int> face_up(kNumCardTypes, 0);
  std::vector<int> discard(kNumCardTypes, 0);
  for (int c = 0; c < kNumCardTypes; ++c) {
    face_up[at(c)] = static_cast<int>(d.face_up_counts[at(c)]);
    discard[at(c)] = static_cast<int>(d.discard_counts[at(c)]);
  }
  m["face_up_counts"] = std::any(std::move(face_up));
  m["discard_counts"] = std::any(std::move(discard));

  std::vector<int> route_owner(kNumRoutes, -1);
  for (int r = 0; r < kNumRoutes; ++r) {
    route_owner[at(r)] = static_cast<int>(d.route_owner[at(r)]);
  }
  m["route_owner"] = std::any(std::move(route_owner));

  std::vector<AnyMap> players;
  players.reserve(kNumPlayers);
  for (int p = 0; p < kNumPlayers; ++p) {
    AnyMap pm;
    pm["trains_left"] = std::any(static_cast<int>(d.trains_left[at(p)]));
    pm["route_vp"] = std::any(d.route_vp[at(p)]);
    pm["final_vp"] = std::any(d.final_vp[at(p)]);
    pm["ticket_vp"] = std::any(d.ticket_vp[at(p)]);
    pm["longest_bonus_vp"] = std::any(d.longest_bonus_vp[at(p)]);
    pm["hand_count"] = std::any(static_cast<int>(d.hand_count[at(p)]));
    pm["ticket_count"] = std::any(static_cast<int>(d.ticket_count[at(p)]));
    pm["longest_path"] = std::any(compute_longest_path(d, p));

    std::vector<int> hc(kNumCardTypes, 0);
    for (int c = 0; c < kNumCardTypes; ++c) hc[at(c)] = static_cast<int>(d.hand_counts[at(p)][at(c)]);
    pm["hand_counts"] = std::any(std::move(hc));

    std::vector<int> tks;
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.player_tickets[at(p)][at(t)] == 1) tks.push_back(t);
    }
    pm["tickets"] = std::any(std::move(tks));

    std::vector<int> off;
    for (int i = 0; i < 3; ++i) {
      if (d.offered_tickets[at(p)][at(i)] >= 0) off.push_back(static_cast<int>(d.offered_tickets[at(p)][at(i)]));
    }
    pm["offered_tickets"] = std::any(std::move(off));

    std::vector<int> buried(kNumTickets, -1);
    for (int t = 0; t < kNumTickets; ++t) {
      buried[at(t)] = static_cast<int>(d.buried_above[at(p)][at(t)]);
    }
    pm["buried_above"] = std::any(std::move(buried));
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(std::move(players));
  m["scores"] = std::any(std::vector<int>{d.final_vp[0], d.final_vp[1]});

  static const std::string enc_layout = TicketToRideTokenEncoder::layout_json();
  m["encoder_layout"] = std::any(enc_layout);
  return m;
}

AnyMap describe_ttr(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  if (action >= kActDrawFaceUpBase && action < kActDrawFaceUpBase + kNumCardTypes) {
    const int c = action - kActDrawFaceUpBase;
    m["type"] = std::any(std::string("draw_face_up"));
    m["color"] = std::any(c);
    m["color_name"] = std::any(std::string(kColorNames[at(c)]));
  } else if (action == kActDrawBlind) {
    m["type"] = std::any(std::string("draw_blind"));
  } else if (action == kActDrawTickets) {
    m["type"] = std::any(std::string("draw_tickets"));
  } else if (action >= kActClaimRouteBase && action < kActClaimRouteBase + kNumRoutes) {
    const int r = action - kActClaimRouteBase;
    const auto& rd = kRoutes[at(r)];
    m["type"] = std::any(std::string("claim_route"));
    m["route"] = std::any(r);
    m["city_a"] = std::any(std::string(kCities[at(rd.city_a)].name));
    m["city_b"] = std::any(std::string(kCities[at(rd.city_b)].name));
    m["length"] = std::any(rd.length);
    m["color"] = std::any(std::string(kColorNames[at(rd.color)]));
  } else if (action >= kActPayColorWildBase && action < kActPayAllWild) {
    const int off = action - kActPayColorWildBase;
    const int c = off / 6;
    const int w = off % 6;
    m["type"] = std::any(std::string("pay_color_wild"));
    m["color"] = std::any(c);
    m["color_name"] = std::any(std::string(kColorNames[at(c)]));
    m["wilds"] = std::any(w);
  } else if (action == kActPayAllWild) {
    m["type"] = std::any(std::string("pay_all_wild"));
  } else if (action >= kActKeepMaskBase && action < kActKeepMaskBase + 7) {
    const int mask = (action - kActKeepMaskBase) + 1;
    m["type"] = std::any(std::string("keep_tickets"));
    m["mask"] = std::any(mask);
  } else if (action == kActPass) {
    m["type"] = std::any(std::string("pass"));
  } else {
    m["type"] = std::any(std::string("invalid"));
  }
  return m;
}

// External setup injector for exact differential testing:
//   "setup <110 train_deck bottom->top> <30 ticket_deck bottom->top> <forced_first_player> <reshuffle_seed>"
void load_ttr_external(IGameState& state, const std::string& spec) {
  auto& st = board_ai::checked_cast<TicketToRideState>(state);
  std::istringstream iss(spec);
  std::string cmd;
  iss >> cmd;
  if (cmd == "setup") {
    std::array<std::int8_t, kTrainDeckSize> tdeck{};
    std::array<std::int8_t, kNumTickets> ddeck{};
    int forced_fp = -1;
    std::uint64_t rseed = 1;
    for (int i = 0; i < kTrainDeckSize; ++i) {
      int v = 0;
      if (!(iss >> v)) throw std::invalid_argument("tickettoride setup: truncated train deck");
      tdeck[at(i)] = static_cast<std::int8_t>(v);
    }
    for (int i = 0; i < kNumTickets; ++i) {
      int v = 0;
      if (!(iss >> v)) throw std::invalid_argument("tickettoride setup: truncated ticket deck");
      ddeck[at(i)] = static_cast<std::int8_t>(v);
    }
    if (!(iss >> forced_fp >> rseed)) {
      throw std::invalid_argument("tickettoride setup: missing forced_first_player or seed");
    }
    st.reset_from_setup(tdeck, ddeck, forced_fp, rseed);
    return;
  }
  throw std::invalid_argument("tickettoride external_state_loader: unknown command '" + cmd + "'");
}

board_ai::GameBundle make_ttr(const std::string& game_id, std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<TicketToRideState>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<TicketToRideRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<TicketToRideTokenEncoder>();
  b.belief_tracker = std::make_unique<TicketToRideBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<TicketToRideBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<TicketToRideBeliefLabelExtractor>();
  b.state_serializer = serialize_ttr;
  b.action_descriptor = describe_ttr;
  b.heuristics.register_named("rule_v1", std::make_unique<TicketToRideRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("random",
                              std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.install_event_protocol(extract_events_ttr, []() -> const board_ai::viz::VisibilitySchema& {
    return TicketToRideState::schema();
  });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = board_ai::checked_cast<TicketToRideState>(state).data;
    if (d.terminal) return d.winner;
    const float v0 = evaluate_ttr_position(d, 0);
    if (v0 > 1e-4f) return 0;
    if (v0 < -1e-4f) return 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<TicketToRideState>(state).data;
    return {static_cast<float>(d.final_vp[0]), static_cast<float>(d.final_vp[1])};
  };

  // 3-category score breakdown per seat: Route VP, Ticket VP (signed), Longest Path Bonus VP.
  b.score_breakdown_categories = 3;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<TicketToRideState>(state).data;
    std::vector<float> out;
    out.reserve(kNumPlayers * 3);
    for (int p = 0; p < kNumPlayers; ++p) {
      out.push_back(static_cast<float>(d.route_vp[at(p)]));
      out.push_back(static_cast<float>(d.ticket_vp[at(p)]));
      out.push_back(static_cast<float>(d.longest_bonus_vp[at(p)]));
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = board_ai::checked_cast<TicketToRideState>(final_state).data;
    int completed_total = 0;
    int failed_total = 0;
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int t = 0; t < kNumTickets; ++t) {
        if (d.player_tickets[at(p)][at(t)] == 1) {
          const auto& td = kTickets[at(t)];
          if (are_cities_connected(d, p, td.city_a, td.city_b)) {
            ++completed_total;
          } else {
            ++failed_total;
          }
        }
      }
    }
    return {
        {"max_vp", static_cast<double>(std::max(d.final_vp[0], d.final_vp[1]))},
        {"min_vp", static_cast<double>(std::min(d.final_vp[0], d.final_vp[1]))},
        {"mean_vp", 0.5 * static_cast<double>(d.final_vp[0] + d.final_vp[1])},
        {"mean_route_vp", 0.5 * static_cast<double>(d.route_vp[0] + d.route_vp[1])},
        {"mean_ticket_vp", 0.5 * static_cast<double>(d.ticket_vp[0] + d.ticket_vp[1])},
        {"completed_tickets", static_cast<double>(completed_total)},
        {"failed_tickets", static_cast<double>(failed_total)},
        {"first_player_won", (d.winner >= 0 && d.winner == d.first_player) ? 1.0 : 0.0},
    };
  };

  b.external_state_loader = load_ttr_external;
  return b;
}

board_ai::GameRegistrar reg_ttr("tickettoride", [](std::uint64_t seed) {
  return make_ttr("tickettoride", seed);
});

}  // namespace
