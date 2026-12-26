#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/search/tail_solver.h"
#include "../../heuristic/heuristic_config.h"
#include "../../heuristic/mcts_pv_heuristic.h"
#include "heuristic/splendor_v2_rule_heuristic.h"
#include "splendor_v2_belief.h"
#include "splendor_v2_net_adapter.h"
#include "splendor_v2_rules.h"
#include "splendor_v2_state.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using board_ai::PublicEvent;

template <int NPlayers>
AnyMap serialize_splendor_v2(const IGameState& state) {
  const auto& s =
      board_ai::checked_cast<board_ai::splendor_v2::SplendorV2State<NPlayers>>(state);
  const auto& d = s.persistent.data();

  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(NPlayers);
  m["plies"] = std::any(d.plies);
  m["stage"] = std::any(static_cast<int>(d.stage));
  m["pending_returns"] = std::any(d.pending_returns);
  m["final_round_remaining"] = std::any(d.final_round_remaining);
  m["pending_buy_source"] = std::any(static_cast<int>(d.pending_buy_source));
  m["pending_buy_cid"] = std::any(static_cast<int>(d.pending_buy_cid));

  std::vector<int> scores(NPlayers);
  for (int i = 0; i < NPlayers; ++i) scores[i] = d.scores[static_cast<size_t>(i)];
  m["scores"] = std::any(scores);

  std::vector<int> bank(board_ai::splendor_v2::kTokenTypes);
  for (int i = 0; i < board_ai::splendor_v2::kTokenTypes; ++i) {
    bank[static_cast<size_t>(i)] = d.bank[static_cast<size_t>(i)];
  }
  m["bank"] = std::any(bank);

  const auto& pool = board_ai::splendor_v2::splendor_card_pool();
  std::vector<AnyMap> players;
  for (int p = 0; p < NPlayers; ++p) {
    const auto pu = static_cast<size_t>(p);
    AnyMap pm;
    std::vector<int> gems(board_ai::splendor_v2::kTokenTypes);
    for (int j = 0; j < board_ai::splendor_v2::kTokenTypes; ++j) {
      gems[static_cast<size_t>(j)] = d.player_gems[pu][static_cast<size_t>(j)];
    }
    pm["gems"] = std::any(gems);
    std::vector<int> bonuses(board_ai::splendor_v2::kColorCount);
    for (int j = 0; j < board_ai::splendor_v2::kColorCount; ++j) {
      bonuses[static_cast<size_t>(j)] = d.player_bonuses[pu][static_cast<size_t>(j)];
    }
    pm["bonuses"] = std::any(bonuses);
    pm["points"] = std::any(static_cast<int>(d.player_points[pu]));
    pm["cards_count"] = std::any(static_cast<int>(d.player_cards_count[pu]));
    pm["nobles_count"] = std::any(static_cast<int>(d.player_nobles_count[pu]));

    const int rs = d.reserved_size[pu];
    std::vector<AnyMap> reserved;
    for (int ri = 0; ri < rs; ++ri) {
      const auto riu = static_cast<size_t>(ri);
      AnyMap rc;
      const int card_id = d.reserved[pu][riu];
      const bool visible = d.reserved_visible[pu][riu] != 0;
      rc["visible"] = std::any(visible);
      if (card_id >= 0 && card_id < static_cast<int>(pool.size())) {
        const auto& card = pool[static_cast<size_t>(card_id)];
        rc["tier"] = std::any(static_cast<int>(card.tier));
        rc["bonus"] = std::any(static_cast<int>(card.bonus));
        rc["points"] = std::any(static_cast<int>(card.points));
        std::vector<int> cost(board_ai::splendor_v2::kColorCount);
        for (int j = 0; j < board_ai::splendor_v2::kColorCount; ++j) {
          cost[static_cast<size_t>(j)] = card.cost[static_cast<size_t>(j)];
        }
        rc["cost"] = std::any(cost);
      } else {
        const int rt = d.reserved_tier[pu][riu];
        rc["tier"] = std::any(rt >= 0 && rt < 3 ? rt + 1 : -1);
      }
      reserved.push_back(std::move(rc));
    }
    pm["reserved"] = std::any(reserved);
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(players);

  std::vector<std::vector<AnyMap>> tableau(3);
  for (int tier = 0; tier < 3; ++tier) {
    const auto tu = static_cast<size_t>(tier);
    const int ts = d.tableau_size[tu];
    for (int slot = 0; slot < ts; ++slot) {
      const int card_id = d.tableau[tu][static_cast<size_t>(slot)];
      AnyMap cm;
      cm["card_id"] = std::any(card_id);
      if (card_id >= 0 && card_id < static_cast<int>(pool.size())) {
        const auto& card = pool[static_cast<size_t>(card_id)];
        cm["tier"] = std::any(static_cast<int>(card.tier));
        cm["bonus"] = std::any(static_cast<int>(card.bonus));
        cm["points"] = std::any(static_cast<int>(card.points));
        std::vector<int> cost(board_ai::splendor_v2::kColorCount);
        for (int j = 0; j < board_ai::splendor_v2::kColorCount; ++j) {
          cost[static_cast<size_t>(j)] = card.cost[static_cast<size_t>(j)];
        }
        cm["cost"] = std::any(cost);
      }
      tableau[tu].push_back(std::move(cm));
    }
  }
  std::vector<std::any> tableau_any;
  for (auto& t : tableau) tableau_any.push_back(std::any(std::move(t)));
  m["tableau"] = std::any(tableau_any);

  std::vector<int> deck_sizes(3);
  for (int i = 0; i < 3; ++i) {
    deck_sizes[static_cast<size_t>(i)] = static_cast<int>(d.deck_sizes[static_cast<size_t>(i)]);
  }
  m["deck_sizes"] = std::any(deck_sizes);

  std::vector<int> all_deck_ids;
  for (int t = 0; t < 3; ++t) {
    for (auto cid : d.decks[static_cast<size_t>(t)]) all_deck_ids.push_back(static_cast<int>(cid));
  }
  m["_test_all_deck_ids"] = std::any(all_deck_ids);

  std::vector<int> tableau_ids;
  for (int t = 0; t < 3; ++t) {
    for (int slot = 0; slot < d.tableau_size[static_cast<size_t>(t)]; ++slot) {
      tableau_ids.push_back(static_cast<int>(d.tableau[static_cast<size_t>(t)][static_cast<size_t>(slot)]));
    }
  }
  m["_test_tableau_ids"] = std::any(tableau_ids);

  const auto& noble_reqs = board_ai::splendor_v2::splendor_nobles();
  std::vector<AnyMap> nobles;
  for (int ni = 0; ni < d.nobles_size; ++ni) {
    AnyMap nm;
    const int noble_id = d.nobles[static_cast<size_t>(ni)];
    nm["noble_id"] = std::any(noble_id);
    if (noble_id >= 0 && noble_id < static_cast<int>(noble_reqs.size())) {
      std::vector<int> req(board_ai::splendor_v2::kColorCount);
      for (int j = 0; j < board_ai::splendor_v2::kColorCount; ++j) {
        req[static_cast<size_t>(j)] = noble_reqs[static_cast<size_t>(noble_id)][static_cast<size_t>(j)];
      }
      nm["requirements"] = std::any(req);
    }
    nobles.push_back(std::move(nm));
  }
  m["nobles"] = std::any(nobles);
  return m;
}

template <int NPlayers>
AnyMap describe_splendor_v2(ActionId action) {
  using Cfg = board_ai::splendor_v2::SplendorV2Config<NPlayers>;
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));

  if (action == Cfg::kPassAction) {
    m["type"] = std::any(std::string("pass"));
  } else if (action >= Cfg::kPayOffset && action < Cfg::kPayOffset + Cfg::kPayCount) {
    const int pay_mode = action - Cfg::kPayOffset;
    const int replace_color = (pay_mode == 0) ? -1 : (pay_mode - 1);
    m["type"] = std::any(std::string("choose_payment"));
    m["pay_mode"] = std::any(pay_mode);
    m["replace_color"] = std::any(replace_color);
  } else if (action >= Cfg::kReturnTokenOffset &&
             action < Cfg::kReturnTokenOffset + Cfg::kReturnTokenCount) {
    std::vector<int> tokens;
    if (action >= Cfg::kReturn1Offset && action < Cfg::kReturn1Offset + Cfg::kReturn1Count) {
      tokens = {action - Cfg::kReturn1Offset};
    } else if (action >= Cfg::kReturn2Offset &&
               action < Cfg::kReturn2Offset + Cfg::kReturn2Count) {
      const auto& c = board_ai::splendor_v2::return_two_combos()
          [static_cast<size_t>(action - Cfg::kReturn2Offset)];
      tokens = {c[0], c[1]};
    } else {
      const auto& c = board_ai::splendor_v2::return_three_combos()
          [static_cast<size_t>(action - Cfg::kReturn3Offset)];
      tokens = {c[0], c[1], c[2]};
    }
    m["type"] = std::any(std::string("return_tokens"));
    m["tokens"] = std::any(tokens);
  } else if (action >= Cfg::kChooseNobleOffset &&
             action < Cfg::kChooseNobleOffset + Cfg::kChooseNobleCount) {
    m["type"] = std::any(std::string("choose_noble"));
    m["noble_slot"] = std::any(action - Cfg::kChooseNobleOffset);
  } else if (action >= Cfg::kBuyFaceupOffset &&
             action < Cfg::kBuyFaceupOffset + Cfg::kBuyFaceupCount) {
    const int idx = action - Cfg::kBuyFaceupOffset;
    m["type"] = std::any(std::string("buy_faceup"));
    m["tier"] = std::any(idx / 4);
    m["slot"] = std::any(idx % 4);
  } else if (action >= Cfg::kReserveFaceupOffset &&
             action < Cfg::kReserveFaceupOffset + Cfg::kReserveFaceupCount) {
    const int idx = action - Cfg::kReserveFaceupOffset;
    m["type"] = std::any(std::string("reserve_faceup"));
    m["tier"] = std::any(idx / 4);
    m["slot"] = std::any(idx % 4);
  } else if (action >= Cfg::kReserveDeckOffset &&
             action < Cfg::kReserveDeckOffset + Cfg::kReserveDeckCount) {
    m["type"] = std::any(std::string("reserve_deck"));
    m["tier"] = std::any(action - Cfg::kReserveDeckOffset);
  } else if (action >= Cfg::kBuyReservedOffset &&
             action < Cfg::kBuyReservedOffset + Cfg::kBuyReservedCount) {
    m["type"] = std::any(std::string("buy_reserved"));
    m["slot"] = std::any(action - Cfg::kBuyReservedOffset);
  } else if (action >= Cfg::kTakeThreeOffset &&
             action < Cfg::kTakeThreeOffset + Cfg::kTakeThreeCount) {
    m["type"] = std::any(std::string("take_three"));
    const int combo = action - Cfg::kTakeThreeOffset;
    int idx = 0;
    std::vector<int> colors;
    for (int a = 0; a < 5; ++a) {
      for (int b = a + 1; b < 5; ++b) {
        for (int c = b + 1; c < 5; ++c) {
          if (idx == combo) {
            colors = {a, b, c};
            goto done_t3;
          }
          ++idx;
        }
      }
    }
  done_t3:
    m["colors"] = std::any(colors);
  } else if (action >= Cfg::kTakeTwoDifferentOffset &&
             action < Cfg::kTakeTwoDifferentOffset + Cfg::kTakeTwoDifferentCount) {
    m["type"] = std::any(std::string("take_two_different"));
    const int combo = action - Cfg::kTakeTwoDifferentOffset;
    int idx = 0;
    std::vector<int> colors;
    for (int a = 0; a < 5; ++a) {
      for (int b = a + 1; b < 5; ++b) {
        if (idx == combo) {
          colors = {a, b};
          goto done_t2d;
        }
        ++idx;
      }
    }
  done_t2d:
    m["colors"] = std::any(colors);
  } else if (action >= Cfg::kTakeOneOffset &&
             action < Cfg::kTakeOneOffset + Cfg::kTakeOneCount) {
    m["type"] = std::any(std::string("take_one"));
    m["color"] = std::any(action - Cfg::kTakeOneOffset);
  } else if (action >= Cfg::kTakeTwoSameOffset &&
             action < Cfg::kTakeTwoSameOffset + Cfg::kTakeTwoSameCount) {
    m["type"] = std::any(std::string("take_two_same"));
    m["color"] = std::any(action - Cfg::kTakeTwoSameOffset);
  }
  return m;
}

namespace splendor_v2_events {

using board_ai::splendor_v2::SplendorV2Config;
using board_ai::splendor_v2::SplendorV2State;
using board_ai::splendor_v2::SplendorV2TurnStage;

template <int NPlayers>
std::vector<PublicEvent> extract_events_only(
    const IGameState& before,
    ActionId action,
    const IGameState& after,
    int perspective) {
  using Cfg = SplendorV2Config<NPlayers>;
  const auto& sb = board_ai::checked_cast<SplendorV2State<NPlayers>>(before);
  const auto& sa = board_ai::checked_cast<SplendorV2State<NPlayers>>(after);
  const auto& db = sb.persistent.data();
  const auto& da = sa.persistent.data();
  std::vector<PublicEvent> events;

  const int actor = db.current_player;
  const bool is_normal =
      (db.stage == static_cast<std::int8_t>(SplendorV2TurnStage::kNormal));

  if (is_normal && action >= Cfg::kBuyReservedOffset &&
      action < Cfg::kBuyReservedOffset + Cfg::kBuyReservedCount &&
      actor >= 0 && actor < NPlayers) {
    const auto au = static_cast<size_t>(actor);
    const int idx = action - Cfg::kBuyReservedOffset;
    if (idx < db.reserved_size[au]) {
      const int cid = static_cast<int>(db.reserved[au][static_cast<size_t>(idx)]);
      if (actor != perspective &&
          db.reserved_visible[au][static_cast<size_t>(idx)] == 0) {
        AnyMap payload;
        payload["player"] = std::any(actor);
        payload["slot"] = std::any(idx);
        payload["card_id"] = std::any(cid);
        events.emplace_back("opp_buy_reserved_reveal", std::move(payload));
      }
      AnyMap payload;
      payload["player"] = std::any(actor);
      payload["slot"] = std::any(idx);
      payload["card_id"] = std::any(cid);
      events.emplace_back("reserved_card_bought", std::move(payload));
    }
  }

  for (int t = 0; t < 3; ++t) {
    const auto tu = static_cast<size_t>(t);
    const int max_slot = std::max<int>(db.tableau_size[tu], da.tableau_size[tu]);
    for (int slot = 0; slot < max_slot; ++slot) {
      const auto su = static_cast<size_t>(slot);
      const int before_id =
          (slot < db.tableau_size[tu]) ? static_cast<int>(db.tableau[tu][su]) : -1;
      const int after_id =
          (slot < da.tableau_size[tu]) ? static_cast<int>(da.tableau[tu][su]) : -1;
      if (before_id != after_id) {
        AnyMap payload;
        payload["tier"] = std::any(t);
        payload["slot"] = std::any(slot);
        payload["card_id"] = std::any(after_id);
        events.emplace_back("deck_flip", std::move(payload));
      }
    }
  }

  const bool is_reserve_deck = is_normal && action >= Cfg::kReserveDeckOffset &&
      action < Cfg::kReserveDeckOffset + Cfg::kReserveDeckCount;
  if (is_reserve_deck && actor == perspective && actor >= 0 && actor < NPlayers) {
    const auto au = static_cast<size_t>(actor);
    for (int slot = 0; slot < 3; ++slot) {
      const auto su = static_cast<size_t>(slot);
      const int before_id =
          (slot < db.reserved_size[au]) ? static_cast<int>(db.reserved[au][su]) : -1;
      const int after_id =
          (slot < da.reserved_size[au]) ? static_cast<int>(da.reserved[au][su]) : -1;
      if (before_id != after_id) {
        AnyMap payload;
        payload["player"] = std::any(actor);
        payload["slot"] = std::any(slot);
        payload["card_id"] = std::any(after_id);
        events.emplace_back("self_reserve_deck", std::move(payload));
      }
    }
  }

  // Perspective-invariant public action summary for tracker memory.
  if (actor >= 0 && actor < NPlayers) {
    const auto au = static_cast<size_t>(actor);
    std::vector<int> gems_gained(board_ai::splendor_v2::kTokenTypes, 0);
    std::vector<int> gems_lost(board_ai::splendor_v2::kTokenTypes, 0);
    std::vector<int> bank_before(board_ai::splendor_v2::kTokenTypes, 0);
    for (int t = 0; t < board_ai::splendor_v2::kTokenTypes; ++t) {
      const auto tu = static_cast<size_t>(t);
      const int diff = static_cast<int>(da.player_gems[au][tu]) -
                       static_cast<int>(db.player_gems[au][tu]);
      if (diff > 0) gems_gained[tu] = diff;
      if (diff < 0) gems_lost[tu] = -diff;
      bank_before[tu] = static_cast<int>(db.bank[tu]);
    }

    int bought_cid = -1;
    int bought_from_reserve_slot = -1;
    int voluntary_gold_saved_color = -1;
    const bool is_choose_payment =
        (db.stage == static_cast<std::int8_t>(SplendorV2TurnStage::kChoosePayment));
    if (is_choose_payment && da.player_cards_count[au] > db.player_cards_count[au]) {
      bought_cid = static_cast<int>(db.pending_buy_cid);
      if (db.pending_buy_source >= 12 && db.pending_buy_source < 15) {
        bought_from_reserve_slot = static_cast<int>(db.pending_buy_source) - 12;
      }
      if (action >= Cfg::kPayOffset && action < Cfg::kPayOffset + Cfg::kPayCount) {
        const int pay_mode = action - Cfg::kPayOffset;
        voluntary_gold_saved_color =
            board_ai::splendor_v2::compute_voluntary_gold_saved_color<NPlayers>(
                db, actor, bought_cid, pay_mode);
      }
    }

    int reserve_faceup_cid = -1;
    int reserve_deck_tier = -1;
    int new_reserve_slot = -1;
    if (is_normal && da.reserved_size[au] > db.reserved_size[au]) {
      new_reserve_slot = static_cast<int>(da.reserved_size[au]) - 1;
      if (action >= Cfg::kReserveFaceupOffset &&
          action < Cfg::kReserveFaceupOffset + Cfg::kReserveFaceupCount) {
        const int local = action - Cfg::kReserveFaceupOffset;
        const int tier = local / 4;
        const int slot = local % 4;
        if (tier >= 0 && tier < 3 && slot >= 0 &&
            slot < db.tableau_size[static_cast<size_t>(tier)]) {
          reserve_faceup_cid =
              static_cast<int>(db.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)]);
        }
      } else if (action >= Cfg::kReserveDeckOffset &&
                 action < Cfg::kReserveDeckOffset + Cfg::kReserveDeckCount) {
        reserve_deck_tier = action - Cfg::kReserveDeckOffset;
      }
    }

    AnyMap pub;
    pub["actor"] = std::any(actor);
    pub["stage_before"] = std::any(static_cast<int>(db.stage));
    pub["stage_after"] = std::any(static_cast<int>(da.stage));
    pub["action"] = std::any(static_cast<int>(action));
    pub["plies"] = std::any(db.plies);
    pub["gems_gained"] = std::any(std::move(gems_gained));
    pub["gems_lost"] = std::any(std::move(gems_lost));
    pub["bank_before"] = std::any(std::move(bank_before));
    pub["bought_cid"] = std::any(bought_cid);
    pub["bought_from_reserve_slot"] = std::any(bought_from_reserve_slot);
    pub["voluntary_gold_saved_color"] = std::any(voluntary_gold_saved_color);
    pub["reserve_faceup_cid"] = std::any(reserve_faceup_cid);
    pub["reserve_deck_tier"] = std::any(reserve_deck_tier);
    pub["new_reserve_slot"] = std::any(new_reserve_slot);
    events.emplace_back("public_action", std::move(pub));
  }

  return events;
}

}  // namespace splendor_v2_events

class SplendorV2Team2v2ValueModel final : public board_ai::IStateValueModel {
 public:
  float terminal_value_for_player(const IGameState& state, int player) const override {
    if (!state.is_terminal()) return 0.0f;
    const auto w = state.winners();
    if (w.empty()) return 0.0f;
    for (int x : w) {
      if (x == player) return 1.0f;
    }
    const auto l = state.losers();
    for (int x : l) {
      if (x == player) return -1.0f;
    }
    return 0.0f;
  }
};

template <int NPlayers, bool Team2v2 = false>
board_ai::GameBundle make_splendor_v2(const std::string& game_id, std::uint64_t seed,
                                      bool token_encoder = false) {
  static_assert(!Team2v2 || NPlayers == 4);
  using Cfg = board_ai::splendor_v2::SplendorV2Config<NPlayers>;
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<board_ai::splendor_v2::SplendorV2State<NPlayers>>(Team2v2);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<board_ai::splendor_v2::SplendorV2Rules<NPlayers, Team2v2>>();
  if constexpr (Team2v2) {
    b.value_model = std::make_unique<SplendorV2Team2v2ValueModel>();
  } else {
    b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  }
  if (token_encoder) {
    b.encoder = std::make_unique<board_ai::splendor_v2::SplendorV2TokenEncoder<NPlayers>>();
    b.heuristic_encoders.push_back(
        std::make_unique<board_ai::splendor_v2::SplendorV2FeatureEncoder<NPlayers>>());
  } else {
    b.encoder = std::make_unique<board_ai::splendor_v2::SplendorV2FeatureEncoder<NPlayers>>();
  }
  b.belief_tracker =
      std::make_unique<board_ai::splendor_v2::SplendorV2BeliefTracker<NPlayers>>();
  b.state_serializer = serialize_splendor_v2<NPlayers>;
  b.action_descriptor = describe_splendor_v2<NPlayers>;
  b.heuristics.register_named(
      "rule_v1",
      std::make_unique<board_ai::splendor_v2::SplendorV2RuleHeuristic<NPlayers, Team2v2>>(
          "rule_v1"));

  if (token_encoder) {
    b.belief_feature_extractor =
        std::make_unique<board_ai::splendor_v2::SplendorV2BeliefFeatureExtractor<NPlayers>>();
    b.belief_label_extractor =
        std::make_unique<board_ai::splendor_v2::SplendorV2BeliefLabelExtractor<NPlayers>>();
    if constexpr (NPlayers == 2) {
      for (const char* hname : {"tok_v1_teacher", "tok_v1_bench"}) {
        try {
          const auto hc = board_ai::heuristic::load_mcts_pv_heuristic_config(
              game_id, hname, /*require_model_path=*/true);
          if (board_ai::heuristic::detail::file_exists(hc.model_path)) {
            b.heuristics.register_named(
                hname,
                board_ai::heuristic::MctsPVHeuristic::make_from_onnx(
                    hname, hc.model_path, b.encoder.get(), b.value_model.get(),
                    hc.simulations, hc.c_puct, hc.world_cap, hc.leaf_batch_size));
          }
        } catch (const std::exception&) {
          // Optional if not yet configured in heuristic.json during isolated tests.
        }
      }
    }
  }

  b.install_event_protocol(
      splendor_v2_events::extract_events_only<NPlayers>,
      []() -> const board_ai::viz::VisibilitySchema& {
        return board_ai::splendor_v2::SplendorV2State<NPlayers>::schema();
      });

  b.tail_solver = std::make_unique<board_ai::search::AlphaBetaTailSolver>();
  b.stochastic_tail_solve_safe = true;

  b.tail_solve_trigger = [](const board_ai::IGameState& state, int /*ply*/) -> bool {
    const auto& st =
        board_ai::checked_cast<board_ai::splendor_v2::SplendorV2State<NPlayers>>(state);
    const auto& d = st.persistent.data();
    for (int p = 0; p < NPlayers; ++p) {
      if (d.player_points[static_cast<size_t>(p)] >= 10) return true;
    }
    return false;
  };

  b.auxiliary_scorer = [](const board_ai::IGameState& state, int player,
                          int depth_remaining) -> float {
    const auto& st =
        board_ai::checked_cast<board_ai::splendor_v2::SplendorV2State<NPlayers>>(state);
    const auto& d = st.persistent.data();
    if constexpr (Team2v2) {
      const int my_team_max = std::max(
          static_cast<int>(d.player_points[static_cast<size_t>(player & 1)]),
          static_cast<int>(d.player_points[static_cast<size_t>((player & 1) + 2)]));
      const int opp_parity = 1 - (player & 1);
      const int opp_team_max = std::max(
          static_cast<int>(d.player_points[static_cast<size_t>(opp_parity)]),
          static_cast<int>(d.player_points[static_cast<size_t>(opp_parity + 2)]));
      const float margin = static_cast<float>(my_team_max - opp_team_max) / 15.0f;
      return static_cast<float>(depth_remaining) + 0.1f * margin;
    }
    const int my = static_cast<int>(d.player_points[static_cast<size_t>(player)]);
    int max_opp = 0;
    for (int p = 0; p < NPlayers; ++p) {
      if (p == player) continue;
      const int op = static_cast<int>(d.player_points[static_cast<size_t>(p)]);
      if (op > max_opp) max_opp = op;
    }
    const float margin = static_cast<float>(my - max_opp) / 15.0f;
    return static_cast<float>(depth_remaining) + 0.1f * margin;
  };

  b.episode_stats_extractor = [](
      const board_ai::IGameState& /*final_state*/,
      const board_ai::IGameState& /*initial_state*/,
      const std::vector<board_ai::SelfplaySampleView>& samples)
      -> std::map<std::string, double> {
    int main_actions = 0;
    for (const auto& sample : samples) {
      if (sample.action_id < Cfg::kChooseNobleOffset ||
          sample.action_id == Cfg::kPassAction) {
        ++main_actions;
      }
    }
    return {{"turns", static_cast<double>(main_actions) / NPlayers}};
  };

  b.final_score_extractor = [](const board_ai::IGameState& state) -> std::vector<float> {
    const auto& d =
        board_ai::checked_cast<board_ai::splendor_v2::SplendorV2State<NPlayers>>(state)
            .persistent.data();
    if constexpr (Team2v2) {
      const float team0_max = static_cast<float>(
          std::max(d.player_points[0], d.player_points[2]));
      const float team1_max = static_cast<float>(
          std::max(d.player_points[1], d.player_points[3]));
      return {team0_max, team1_max, team0_max, team1_max};
    }
    std::vector<float> points(NPlayers);
    for (int p = 0; p < NPlayers; ++p) {
      points[static_cast<size_t>(p)] =
          static_cast<float>(d.player_points[static_cast<size_t>(p)]);
    }
    return points;
  };

  return b;
}

board_ai::GameRegistrar reg_splendor_v2("splendor_v2", [](std::uint64_t seed) {
  return make_splendor_v2<2>("splendor_v2", seed);
});
board_ai::GameRegistrar reg_splendor_v2_2p("splendor_v2_2p", [](std::uint64_t seed) {
  return make_splendor_v2<2>("splendor_v2_2p", seed);
});
board_ai::GameRegistrar reg_splendor_v2_3p("splendor_v2_3p", [](std::uint64_t seed) {
  return make_splendor_v2<3>("splendor_v2_3p", seed);
});
board_ai::GameRegistrar reg_splendor_v2_4p("splendor_v2_4p", [](std::uint64_t seed) {
  return make_splendor_v2<4>("splendor_v2_4p", seed);
});
board_ai::GameRegistrar reg_splendor_v2_4p_2v2("splendor_v2_4p_2v2", [](std::uint64_t seed) {
  return make_splendor_v2<4, true>("splendor_v2_4p_2v2", seed);
});
board_ai::GameRegistrar reg_splendor_tok_v2("splendor_tok_v2", [](std::uint64_t seed) {
  return make_splendor_v2<2>("splendor_tok_v2", seed, /*token_encoder=*/true);
});
board_ai::GameRegistrar reg_splendor_tok_v2_3p("splendor_tok_v2_3p", [](std::uint64_t seed) {
  return make_splendor_v2<3>("splendor_tok_v2_3p", seed, /*token_encoder=*/true);
});
board_ai::GameRegistrar reg_splendor_tok_v2_4p("splendor_tok_v2_4p", [](std::uint64_t seed) {
  return make_splendor_v2<4>("splendor_tok_v2_4p", seed, /*token_encoder=*/true);
});
board_ai::GameRegistrar reg_splendor_tok_v2_4p_2v2("splendor_tok_v2_4p_2v2", [](std::uint64_t seed) {
  return make_splendor_v2<4, true>("splendor_tok_v2_4p_2v2", seed, /*token_encoder=*/true);
});

}  // namespace
