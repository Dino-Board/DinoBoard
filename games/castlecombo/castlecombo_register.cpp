#include "castlecombo_register.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/core/viz_runtime.h"
#include "../../heuristic/castlecombo_heuristic.h"
#include "../../heuristic/random_heuristic.h"
#include "castlecombo_data.h"
#include "castlecombo_encoder.h"
#include "castlecombo_rules.h"
#include "castlecombo_state.h"

namespace board_ai::castlecombo {

namespace {

inline std::size_t uz(int i) noexcept { return static_cast<std::size_t>(i); }

std::string pos_slot_label(int pos_slot) {
  if (pos_slot >= 0 && pos_slot < kGridCells) {
    const int r = pos_slot / kGridCols;
    const int c = pos_slot % kGridCols;
    return "cell(" + std::to_string(r) + "," + std::to_string(c) + ")";
  }
  if (pos_slot >= kPosPushTopBase && pos_slot < kPosPushLeftBase) {
    return "push_top(c=" + std::to_string(pos_slot - kPosPushTopBase) + ")";
  }
  if (pos_slot >= kPosPushLeftBase && pos_slot < kNumPosSlots) {
    return "push_left(r=" + std::to_string(pos_slot - kPosPushLeftBase) + ")";
  }
  return "pos(" + std::to_string(pos_slot) + ")";
}

}  // namespace

std::string action_to_string(ActionId action) {
  if (action >= kActRecruitFaceUpBase &&
      action < kActRecruitFaceUpBase + kActRecruitFaceUpCount) {
    const int rel = action - kActRecruitFaceUpBase;
    const int slot = rel / kNumPosSlots;
    const int pos = rel % kNumPosSlots;
    return "RecruitFaceUp[river=" + std::to_string(slot) + ", " +
           pos_slot_label(pos) + "]";
  }
  if (action >= kActRecruitFaceDownBase &&
      action < kActRecruitFaceDownBase + kActRecruitFaceDownCount) {
    const int rel = action - kActRecruitFaceDownBase;
    const int slot = rel / kNumPosSlots;
    const int pos = rel % kNumPosSlots;
    return "RecruitFaceDown[river=" + std::to_string(slot) + ", " +
           pos_slot_label(pos) + "]";
  }
  if (action == kActMoveMessenger) return "MoveMessenger";
  if (action == kActRefreshRow) return "RefreshRow";
  if (action >= kActUnlockBase && action < kActUnlockBase + kActUnlockCount) {
    const int cell = action - kActUnlockBase;
    return "UnlockPadlock[cell=(" + std::to_string(cell / kGridCols) + "," +
           std::to_string(cell % kGridCols) + ")]";
  }
  if (action == kActPassEndLock) return "PassEndTurnLock";
  if (action == kActChooseOptionA) return "ChooseOption[A]";
  if (action == kActChooseOptionB) return "ChooseOption[B]";
  if (action >= kActDiscardFromRowBase &&
      action < kActDiscardFromRowBase + kActDiscardFromRowCount) {
    return "DiscardFromRow[river=" +
           std::to_string(action - kActDiscardFromRowBase) + "]";
  }
  if (action == kActRefreshCastle) return "RefreshMarketRow[castle]";
  if (action == kActRefreshVillage) return "RefreshMarketRow[village]";
  if (action >= kActActivateAdjacentBase &&
      action < kActActivateAdjacentBase + kActActivateAdjacentCount) {
    const int cell = action - kActActivateAdjacentBase;
    return "ActivateAdjacent[cell=(" + std::to_string(cell / kGridCols) + "," +
           std::to_string(cell % kGridCols) + ")]";
  }
  return "UnknownAction(" + std::to_string(action) + ")";
}

AnyMap describe_castlecombo_action(ActionId action) {
  AnyMap m;
  const std::string label = action_to_string(action);
  m["action_id"] = std::any(static_cast<int>(action));
  m["name"] = std::any(label);
  m["label"] = std::any(label);

  if (action >= kActRecruitFaceUpBase &&
      action < kActRecruitFaceUpBase + kActRecruitFaceUpCount) {
    const int rel = action - kActRecruitFaceUpBase;
    m["type"] = std::any(std::string("recruit_face_up"));
    m["river_slot"] = std::any(rel / kNumPosSlots);
    m["pos_slot"] = std::any(rel % kNumPosSlots);
  } else if (action >= kActRecruitFaceDownBase &&
             action < kActRecruitFaceDownBase + kActRecruitFaceDownCount) {
    const int rel = action - kActRecruitFaceDownBase;
    m["type"] = std::any(std::string("recruit_face_down"));
    m["river_slot"] = std::any(rel / kNumPosSlots);
    m["pos_slot"] = std::any(rel % kNumPosSlots);
  } else if (action == kActMoveMessenger) {
    m["type"] = std::any(std::string("move_messenger"));
  } else if (action == kActRefreshRow) {
    m["type"] = std::any(std::string("refresh_row"));
  } else if (action >= kActUnlockBase &&
             action < kActUnlockBase + kActUnlockCount) {
    m["type"] = std::any(std::string("unlock_padlock"));
    m["cell"] = std::any(static_cast<int>(action - kActUnlockBase));
  } else if (action == kActPassEndLock) {
    m["type"] = std::any(std::string("pass_end_lock"));
  } else if (action == kActChooseOptionA || action == kActChooseOptionB) {
    m["type"] = std::any(std::string("choose_option"));
    m["option"] = std::any(static_cast<int>(action - kActChooseOptionBase));
  } else if (action >= kActDiscardFromRowBase &&
             action < kActDiscardFromRowBase + kActDiscardFromRowCount) {
    m["type"] = std::any(std::string("discard_from_row"));
    m["river_slot"] = std::any(static_cast<int>(action - kActDiscardFromRowBase));
  } else if (action == kActRefreshCastle || action == kActRefreshVillage) {
    m["type"] = std::any(std::string("refresh_row_choice"));
    m["deck"] = std::any(
        std::string(action == kActRefreshCastle ? "castle" : "village"));
  } else if (action >= kActActivateAdjacentBase &&
             action < kActActivateAdjacentBase + kActActivateAdjacentCount) {
    m["type"] = std::any(std::string("activate_adjacent"));
    m["cell"] = std::any(static_cast<int>(action - kActActivateAdjacentBase));
  } else {
    m["type"] = std::any(std::string("unknown"));
  }
  return m;
}

AnyMap serialize_castlecombo_state(const IGameState& state) {
  const auto& s = checked_cast<CastleComboState>(state);
  static const std::string kLayoutJson = CastleComboEncoder::layout_json();

  AnyMap m;
  m["current_player"] = std::any(s.current_player());
  m["first_player"] = std::any(s.first_player());
  m["is_terminal"] = std::any(s.is_terminal());
  m["winner"] = std::any(s.winner());
  m["num_players"] = std::any(s.num_players());
  m["has_expansion"] = std::any(static_cast<int>(s.has_expansion));
  m["phase"] = std::any(static_cast<int>(s.phase));
  m["phase_name"] = std::any(std::string(phase_name(s.phase)));
  m["messenger"] = std::any(static_cast<int>(s.messenger));
  m["messenger_name"] = std::any(std::string(deck_name(s.messenger)));
  m["key_spent_this_turn"] = std::any(static_cast<int>(s.key_spent_this_turn));
  m["lock_used_this_turn"] = std::any(static_cast<int>(s.lock_used_this_turn));
  m["active_source_card"] = std::any(static_cast<int>(s.active_source_card));
  m["active_cell"] = std::any(static_cast<int>(s.active_cell));
  m["bought_cell"] = std::any(static_cast<int>(s.bought_cell));
  m["return_step"] = std::any(static_cast<int>(s.return_step));

  m["castle_river_len"] = std::any(s.castle_river_len);
  m["village_river_len"] = std::any(s.village_river_len);
  m["castle_deck_len"] = std::any(s.castle_deck_len);
  m["village_deck_len"] = std::any(s.village_deck_len);
  m["castle_discard_len"] = std::any(s.castle_discard_len);
  m["village_discard_len"] = std::any(s.village_discard_len);

  std::vector<int> c_river(uz(s.castle_river_len));
  for (int i = 0; i < s.castle_river_len; ++i) {
    c_river[uz(i)] = s.castle_river[uz(i)];
  }
  m["castle_river"] = std::any(std::move(c_river));

  std::vector<int> v_river(uz(s.village_river_len));
  for (int i = 0; i < s.village_river_len; ++i) {
    v_river[uz(i)] = s.village_river[uz(i)];
  }
  m["village_river"] = std::any(std::move(v_river));

  std::vector<int> c_disc(uz(s.castle_discard_len));
  for (int i = 0; i < s.castle_discard_len; ++i) {
    c_disc[uz(i)] = s.castle_discard[uz(i)];
  }
  m["castle_discard"] = std::any(std::move(c_disc));

  std::vector<int> v_disc(uz(s.village_discard_len));
  for (int i = 0; i < s.village_discard_len; ++i) {
    v_disc[uz(i)] = s.village_discard[uz(i)];
  }
  m["village_discard"] = std::any(std::move(v_disc));

  m["known_buried_len"] = std::any(s.known_buried_len);
  const int blen = std::clamp(s.known_buried_len, 0, CastleComboState::kMaxFaceDownCards);
  std::vector<int> buried(uz(blen));
  for (int i = 0; i < blen; ++i) {
    buried[uz(i)] = s.known_buried_cards[uz(i)];
  }
  m["known_buried_cards"] = std::any(std::move(buried));

  m["score_breakdown_categories"] = std::any(std::vector<std::any>{
      std::any(std::string("purse")),
      std::any(std::string("keys")),
      std::any(std::string("shields")),
      std::any(std::string("grid_banners")),
      std::any(std::string("cost_special")),
  });
  m["encoder_layout"] = std::any(kLayoutJson);

  std::vector<AnyMap> players;
  players.reserve(uz(s.num_players()));
  std::vector<int> test_tableau_ids;
  for (int p = 0; p < s.num_players(); ++p) {
    const auto pu = uz(p);
    AnyMap pm;
    pm["gold"] = std::any(s.gold[pu]);
    pm["keys"] = std::any(s.keys[pu]);
    pm["tableau_count"] = std::any(static_cast<int>(s.tableau_count[pu]));
    pm["grid_h"] = std::any(static_cast<int>(s.grid_h[pu]));
    pm["grid_w"] = std::any(static_cast<int>(s.grid_w[pu]));
    pm["final_vp"] = std::any(s.final_vp[pu]);
    pm["leftover_gold"] = std::any(s.leftover_gold[pu]);

    const ScoreBreakdown bd = s.compute_score_breakdown(p);
    std::vector<int> bd_vec(kNumScoreCategories);
    int live_vp = 0;
    for (int c = 0; c < kNumScoreCategories; ++c) {
      bd_vec[uz(c)] = bd[uz(c)];
      live_vp += bd[uz(c)];
    }
    pm["live_vp"] = std::any(live_vp);
    pm["score_breakdown"] = std::any(std::move(bd_vec));

    std::vector<int> gs(kGridCells), gc(kGridCells), gp(kGridCells),
        gl(kGridCells), go(kGridCells);
    for (int c = 0; c < kGridCells; ++c) {
      const auto cu = uz(c);
      gs[cu] = s.grid_state[pu][cu];
      gc[cu] = s.grid_card[pu][cu];
      gp[cu] = s.grid_purse_gold[pu][cu];
      gl[cu] = s.grid_lock_key[pu][cu];
      go[cu] = s.grid_order[pu][cu];
      if (s.grid_state[pu][cu] != static_cast<std::int8_t>(CellState::kCellEmpty) &&
          s.grid_card[pu][cu] >= 0) {
        test_tableau_ids.push_back(s.grid_card[pu][cu]);
      }
    }
    pm["grid_state"] = std::any(std::move(gs));
    pm["grid_card"] = std::any(std::move(gc));
    pm["grid_purse_gold"] = std::any(std::move(gp));
    pm["grid_lock_key"] = std::any(std::move(gl));
    pm["grid_order"] = std::any(std::move(go));
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(std::move(players));

  // Include sorted known_buried_cards in _test_tableau_ids for 78/90 card conservation checks.
  for (int i = 0; i < blen; ++i) {
    const int bcid = s.known_buried_cards[uz(i)];
    if (bcid >= 0 &&
        std::find(test_tableau_ids.begin(), test_tableau_ids.end(), bcid) ==
            test_tableau_ids.end()) {
      test_tableau_ids.push_back(bcid);
    }
  }

  // Truth-only inspection keys (stripped automatically by get_public_state_dict).
  std::vector<int> test_deck_ids;
  for (int i = 0; i < s.castle_deck_len; ++i) {
    if (s.castle_deck[uz(i)] >= 0) test_deck_ids.push_back(s.castle_deck[uz(i)]);
  }
  for (int i = 0; i < s.village_deck_len; ++i) {
    if (s.village_deck[uz(i)] >= 0) test_deck_ids.push_back(s.village_deck[uz(i)]);
  }
  m["_test_all_deck_ids"] = std::any(std::move(test_deck_ids));
  m["_test_tableau_ids"] = std::any(std::move(test_tableau_ids));
  return m;
}

namespace {

GameBundle make_castlecombo(const std::string& game_id, MixMode mode,
                            std::uint64_t seed) {
  GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<CastleComboState>(mode, kDefaultPlayers);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<CastleComboRules>();
  b.value_model = std::make_unique<DefaultStateValueModel>();
  b.encoder = std::make_unique<CastleComboEncoder>();
  b.belief_tracker = std::make_unique<CastleComboBeliefTracker>();
  b.state_serializer = serialize_castlecombo_state;
  b.action_descriptor = describe_castlecombo_action;

  b.heuristics.register_named(
      "rule_v1", std::make_unique<CastleComboRuleHeuristic>("rule_v1"));
  b.heuristics.register_named(
      "random", std::make_unique<heuristic::RandomHeuristic>("random"));

  b.install_event_protocol(
      viz::no_events_extractor,
      []() -> const viz::VisibilitySchema& {
        return CastleComboState::schema();
      });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& st = checked_cast<CastleComboState>(state);
    if (st.is_terminal()) return st.winner();
    const double v0 = evaluate_castlecombo_position(st, 0);
    if (v0 > 1e-4) return 0;
    if (v0 < -1e-4) return 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = checked_cast<CastleComboState>(state);
    const int n = st.num_players();
    std::vector<float> out(uz(n), 0.0f);
    const auto computed = st.compute_final_scores();
    for (int p = 0; p < n; ++p) {
      const int vp = st.is_terminal() ? st.final_vp[uz(p)] : computed[uz(p)];
      out[uz(p)] = static_cast<float>(vp);
    }
    return out;
  };

  // 5-category score breakdown: {"purse", "keys", "shields", "grid_banners", "cost_special"}.
  b.score_breakdown_categories = kNumScoreCategories;
  b.final_score_breakdown_extractor =
      [](const IGameState& state) -> std::vector<float> {
    const auto& st = checked_cast<CastleComboState>(state);
    const int n = st.num_players();
    std::vector<float> out;
    out.reserve(uz(n * kNumScoreCategories));
    for (int p = 0; p < n; ++p) {
      const ScoreBreakdown bd = st.compute_score_breakdown(p);
      for (int c = 0; c < kNumScoreCategories; ++c) {
        out.push_back(static_cast<float>(bd[uz(c)]));
      }
    }
    return out;
  };

  b.episode_stats_extractor =
      [](const IGameState& final_state, const IGameState& /*initial_state*/,
         const std::vector<SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& st = checked_cast<CastleComboState>(final_state);
    const int n = st.num_players();
    const double inv_n = 1.0 / static_cast<double>(std::max(1, n));
    double sum_vp = 0.0;
    int max_vp = -999999;
    int min_vp = 999999;
    std::array<double, kNumScoreCategories> cat_sum{};
    double facedown_sum = 0.0;
    double leftover_sum = 0.0;
    for (int p = 0; p < n; ++p) {
      const ScoreBreakdown bd = st.compute_score_breakdown(p);
      int vp = 0;
      for (int c = 0; c < kNumScoreCategories; ++c) {
        vp += bd[uz(c)];
        cat_sum[uz(c)] += static_cast<double>(bd[uz(c)]);
      }
      if (st.is_terminal()) vp = st.final_vp[uz(p)];
      sum_vp += static_cast<double>(vp);
      max_vp = std::max(max_vp, vp);
      min_vp = std::min(min_vp, vp);
      leftover_sum += static_cast<double>(
          st.is_terminal() ? st.leftover_gold[uz(p)] : st.gold[uz(p)]);
      for (int c = 0; c < kGridCells; ++c) {
        if (st.cell_state_enum(p, c) == CellState::kCellFaceDown) {
          facedown_sum += 1.0;
        }
      }
    }
    return {
        {"max_vp", static_cast<double>(max_vp)},
        {"min_vp", static_cast<double>(min_vp)},
        {"mean_vp", sum_vp * inv_n},
        {"purse_vp", cat_sum[0] * inv_n},
        {"keys_vp", cat_sum[1] * inv_n},
        {"shields_vp", cat_sum[2] * inv_n},
        {"grid_banners_vp", cat_sum[3] * inv_n},
        {"cost_special_vp", cat_sum[4] * inv_n},
        {"facedown_cards", facedown_sum * inv_n},
        {"leftover_gold", leftover_sum * inv_n},
        {"expansion_rate", st.is_expansion() ? 1.0 : 0.0},
    };
  };

  return b;
}

GameRegistrar reg_castlecombo("castlecombo", [](std::uint64_t seed) {
  return make_castlecombo("castlecombo", MixMode::kMixAll, seed);
});

GameRegistrar reg_castlecombo_base("castlecombo_base", [](std::uint64_t seed) {
  return make_castlecombo("castlecombo_base", MixMode::kFixedBase, seed);
});

GameRegistrar reg_castlecombo_e("castlecombo_e", [](std::uint64_t seed) {
  return make_castlecombo("castlecombo_e", MixMode::kFixedExp, seed);
});

}  // namespace

}  // namespace board_ai::castlecombo
