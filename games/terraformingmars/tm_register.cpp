#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../heuristic/random_heuristic.h"
#include "tm_belief.h"
#include "tm_data.h"
#include "tm_encoder.h"
#include "tm_heuristic.h"
#include "tm_rules.h"
#include "tm_state.h"

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline int safe_map_id(const TMStateData& d) noexcept {
  return (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
}

const char* map_name_str(int mid) noexcept {
  switch (mid) {
    case kMapTharsis:  return "Tharsis";
    case kMapElysium:  return "Elysium";
    case kMapHellas:   return "Hellas";
    case kMapVastitas: return "Vastitas Borealis";
    default:           return "Tharsis";
  }
}

std::string slugify_name(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  bool prev_us = false;
  for (unsigned char ch : s) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) {
      out.push_back(static_cast<char>(ch));
      prev_us = false;
    } else if (ch >= 'A' && ch <= 'Z') {
      out.push_back(static_cast<char>(ch - 'A' + 'a'));
      prev_us = false;
    } else if (!out.empty() && !prev_us) {
      out.push_back('_');
      prev_us = true;
    }
  }
  if (!out.empty() && out.back() == '_') out.pop_back();
  return out;
}

AnyMap serialize_tm(const IGameState& state) {
  const auto& st = board_ai::checked_cast<TMState>(state);
  const auto& d = st.data;
  const int mid = safe_map_id(d);
  AnyMap out;

  out["game"] = std::any(std::string("terraformingmars"));
  out["num_players"] = std::any(static_cast<int>(d.num_players));
  out["map_id"] = std::any(mid);
  out["map_name"] = std::any(std::string(map_name_str(mid)));
  out["corporate_era"] = std::any(d.opt_corporate_era != 0);
  out["draft"] = std::any(d.opt_draft != 0);
  out["beginner_corp"] = std::any(d.opt_beginner_corp != 0);
  out["prelude"] = std::any(d.opt_prelude != 0);
  out["opt_prelude"] = std::any(static_cast<int>(d.opt_prelude));
  out["gen"] = std::any(static_cast<int>(d.gen));
  out["temp"] = std::any(static_cast<int>(d.temp));
  out["oxy"] = std::any(static_cast<int>(d.oxy));
  out["oceans"] = std::any(static_cast<int>(d.oceans));
  out["phase"] = std::any(static_cast<int>(d.phase));
  out["terminal"] = std::any(st.is_terminal());
  out["is_terminal"] = std::any(st.is_terminal());
  out["winner"] = std::any(st.winner());
  out["current_player"] = std::any(static_cast<int>(d.current_player));
  out["first_player"] = std::any(static_cast<int>(d.first_player));
  out["action_step"] = std::any(static_cast<int>(d.action_step));
  out["draft_round"] = std::any(static_cast<int>(d.draft_round));
  out["draft_dir"] = std::any(static_cast<int>(d.draft_dir));
  out["deck_size"] = std::any(static_cast<int>(d.deck_size));
  out["discard_size"] = std::any(static_cast<int>(d.discard_size));
  out["prelude_deck_size"] = std::any(static_cast<int>(d.prelude_deck_size));
  out["free_card_play_flag"] = std::any(static_cast<int>(d.free_card_play_flag));
  out["milestones_claimed_count"] = std::any(static_cast<int>(d.milestones_claimed_count));
  out["awards_funded_count"] = std::any(static_cast<int>(d.awards_funded_count));

  if (d.phase == kPhasePay) {
    AnyMap pay;
    pay["rem"] = std::any(static_cast<int>(d.pay_rem));
    pay["min_res"] = std::any(static_cast<int>(d.pay_min_res));
    pay["allow_steel"] = std::any(d.pay_allow_steel != 0);
    pay["allow_titanium"] = std::any(d.pay_allow_titanium != 0);
    pay["allow_heat"] = std::any(d.pay_allow_heat != 0);
    pay["allow_microbe"] = std::any(d.pay_allow_microbe != 0);
    pay["steel_used"] = std::any(static_cast<int>(d.pay_steel_used));
    pay["titanium_used"] = std::any(static_cast<int>(d.pay_titanium_used));
    pay["heat_used"] = std::any(static_cast<int>(d.pay_heat_used));
    pay["microbe_used"] = std::any(static_cast<int>(d.pay_microbe_used));
    out["payment"] = std::any(std::move(pay));
  }

  std::vector<AnyMap> pending_ops;
  for (int i = 0; i < d.op_top && i < kMaxPendingOps; ++i) {
    AnyMap op;
    op["kind"] = std::any(static_cast<int>(d.op_kind[at(i)]));
    op["player"] = std::any(static_cast<int>(d.op_player[at(i)]));
    op["card_id"] = std::any(static_cast<int>(d.op_card_id[at(i)]));
    op["param0"] = std::any(static_cast<int>(d.op_param0[at(i)]));
    op["param1"] = std::any(static_cast<int>(d.op_param1[at(i)]));
    op["flags"] = std::any(static_cast<int>(d.op_flags[at(i)]));
    pending_ops.push_back(std::move(op));
  }
  out["pending_ops"] = std::any(std::move(pending_ops));

  std::vector<int> hex_tiles, hex_owners, land_claims;
  hex_tiles.reserve(kNumTharsisHexes);
  hex_owners.reserve(kNumTharsisHexes);
  land_claims.reserve(kNumTharsisHexes);
  for (int h = 0; h < kNumTharsisHexes; ++h) {
    hex_tiles.push_back(static_cast<int>(d.hex_tile[at(h)]));
    hex_owners.push_back(static_cast<int>(d.hex_owner[at(h)]));
    land_claims.push_back(static_cast<int>(d.land_claim[at(h)]));
  }
  out["hex_tile"] = std::any(std::move(hex_tiles));
  out["hex_owner"] = std::any(std::move(hex_owners));
  out["land_claim"] = std::any(std::move(land_claims));

  std::vector<int> ms_owners, aw_funders;
  std::vector<std::any> ms_names, aw_names;
  for (int m = 0; m < kMilestonesCount; ++m) {
    ms_owners.push_back(static_cast<int>(d.milestone_owner[at(m)]));
    ms_names.emplace_back(std::string(kMapMilestones[at(mid)][at(m)].name));
  }
  for (int a = 0; a < kAwardsCount; ++a) {
    aw_funders.push_back(static_cast<int>(d.award_funded_by[at(a)]));
    aw_names.emplace_back(std::string(kMapAwards[at(mid)][at(a)].name));
  }
  out["milestone_owner"] = std::any(std::move(ms_owners));
  out["milestone_names"] = std::any(std::move(ms_names));
  out["award_funded_by"] = std::any(std::move(aw_funders));
  out["award_names"] = std::any(std::move(aw_names));

  std::vector<int> scores;
  std::vector<AnyMap> players;
  for (int p = 0; p < d.num_players; ++p) {
    const VPBreakdown bd = st.compute_vp_breakdown(p);
    scores.push_back(bd.total());

    AnyMap pm;
    const int corp = static_cast<int>(d.corp_of[at(p)]);
    pm["corp_id"] = std::any(corp);
    pm["corp_name"] = std::any(
        (corp >= 0 && corp < kNumCorporations) ? std::string(kCorps[corp].name) : std::string(""));
    pm["corp_active"] = std::any(
        (corp >= 0 && corp < kNumCorporations) ? (d.corp_active[at(corp)] != 0) : false);
    pm["tr"] = std::any(static_cast<int>(d.tr[at(p)]));
    pm["passed"] = std::any(d.passed[at(p)] != 0);
    pm["hand_count"] = std::any(static_cast<int>(d.hand_count[at(p)]));
    pm["event_count"] = std::any(static_cast<int>(d.event_count[at(p)]));
    pm["played_prelude_count"] = std::any(static_cast<int>(d.played_prelude_count[at(p)]));
    pm["vp_total"] = std::any(bd.total());

    AnyMap vpm;
    vpm["tr"] = std::any(bd.tr);
    vpm["milestones"] = std::any(bd.milestones);
    vpm["awards"] = std::any(bd.awards);
    vpm["greeneries"] = std::any(bd.greeneries);
    vpm["cities"] = std::any(bd.cities);
    vpm["static_cards"] = std::any(bd.static_cards);
    vpm["dynamic_cards"] = std::any(bd.dynamic_cards);
    vpm["potential_greeneries"] = std::any(bd.potential_greeneries);
    vpm["tiebreak_mc"] = std::any(bd.tiebreak_mc);
    pm["vp_breakdown"] = std::any(std::move(vpm));

    std::vector<int> res_v(kNumStdRes), prod_v(kNumStdRes), tags_v(kNumTags);
    for (int r = 0; r < kNumStdRes; ++r) {
      res_v[at(r)] = static_cast<int>(d.res[at(p)][at(r)]);
      prod_v[at(r)] = static_cast<int>(d.prod[at(p)][at(r)]);
    }
    for (int t = 0; t < kNumTags; ++t) tags_v[at(t)] = static_cast<int>(d.tags[at(p)][at(t)]);
    pm["res"] = std::any(std::move(res_v));
    pm["prod"] = std::any(std::move(prod_v));
    pm["tags"] = std::any(std::move(tags_v));

    std::vector<int> played;
    AnyMap card_res_m, active_used_m;
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d.played_by[at(c)] == p) {
        played.push_back(c);
        if (d.card_res[at(c)] > 0) {
          card_res_m[std::to_string(c)] = std::any(static_cast<int>(d.card_res[at(c)]));
        }
        if (kCards[c].has_action) {
          active_used_m[std::to_string(c)] = std::any(d.active_used[at(c)] != 0);
        }
      }
    }
    pm["played_cards"] = std::any(std::move(played));
    pm["card_res"] = std::any(std::move(card_res_m));
    pm["active_used"] = std::any(std::move(active_used_m));

    std::vector<int> played_preludes_v;
    for (int i = 0; i < d.played_prelude_count[at(p)] && i < kMaxPreludeHand; ++i) {
      const int pid = static_cast<int>(d.played_preludes[at(p)][at(i)]);
      if (pid >= 0 && pid < kNumPreludes) played_preludes_v.push_back(pid);
    }
    pm["played_preludes"] = std::any(std::move(played_preludes_v));

    // Private per-player slots: emit only valid revealed entries (safe under ViewerProbes;
    // masked slots hold kPlaceholderInt8/-128 or kPlaceholderInt16/-32768 so >= 0 filters them).
    std::vector<int> hand_v;
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d.hand[at(p)][at(c)] == 1) hand_v.push_back(c);
    }
    pm["hand"] = std::any(std::move(hand_v));

    std::vector<int> prelude_deal_v, prelude_hand_v, prelude_peek_v;
    for (int i = 0; i < kMaxPreludeDeal; ++i) {
      const int pid = static_cast<int>(d.prelude_deal[at(p)][at(i)]);
      if (pid >= 0 && pid < kNumPreludes) prelude_deal_v.push_back(pid);
    }
    for (int i = 0; i < kMaxPreludeHand; ++i) {
      const int pid = static_cast<int>(d.prelude_hand[at(p)][at(i)]);
      if (pid >= 0 && pid < kNumPreludes) prelude_hand_v.push_back(pid);
    }
    for (int i = 0; i < kMaxPreludePeek; ++i) {
      const int pid = static_cast<int>(d.prelude_peek[at(p)][at(i)]);
      if (pid >= 0 && pid < kNumPreludes) prelude_peek_v.push_back(pid);
    }
    pm["prelude_deal"] = std::any(std::move(prelude_deal_v));
    pm["prelude_hand"] = std::any(std::move(prelude_hand_v));
    pm["prelude_peek"] = std::any(std::move(prelude_peek_v));

    std::vector<int> setup_corps_v, setup_deal_v, setup_kept_v, draft_pool_v, draft_kept_v, peek_v;
    for (int i = 0; i < kMaxSetupCorps; ++i) {
      const int cid = static_cast<int>(d.setup_corps[at(p)][at(i)]);
      if (cid >= 0 && cid < kNumCorporations) setup_corps_v.push_back(cid);
    }
    for (int i = 0; i < kMaxSetupDeal; ++i) {
      const int dc = static_cast<int>(d.setup_deal[at(p)][at(i)]);
      if (dc >= 0 && dc < kNumProjectCards) setup_deal_v.push_back(dc);
      const int kc = static_cast<int>(d.setup_kept[at(p)][at(i)]);
      if (kc >= 0 && kc < kNumProjectCards) setup_kept_v.push_back(kc);
    }
    for (int i = 0; i < kMaxDraftCards; ++i) {
      const int dp = static_cast<int>(d.draft_pool[at(p)][at(i)]);
      if (dp >= 0 && dp < kNumProjectCards) draft_pool_v.push_back(dp);
      const int dk = static_cast<int>(d.draft_kept[at(p)][at(i)]);
      if (dk >= 0 && dk < kNumProjectCards) draft_kept_v.push_back(dk);
    }
    for (int i = 0; i < kMaxPeekCards; ++i) {
      const int pk = static_cast<int>(d.draw_peek[at(p)][at(i)]);
      if (pk >= 0 && pk < kNumProjectCards) peek_v.push_back(pk);
    }
    const int sc_choice = static_cast<int>(d.setup_corp_choice[at(p)]);
    const int sk_count = static_cast<int>(d.setup_kept_count[at(p)]);
    pm["setup_corp_choice"] = std::any((sc_choice >= 0 && sc_choice < kNumCorporations) ? sc_choice : -1);
    pm["setup_kept_count"] = std::any((sk_count >= 0 && sk_count <= kMaxSetupDeal) ? sk_count : -1);
    pm["setup_corps"] = std::any(std::move(setup_corps_v));
    pm["setup_deal"] = std::any(std::move(setup_deal_v));
    pm["setup_kept"] = std::any(std::move(setup_kept_v));
    pm["draft_pool"] = std::any(std::move(draft_pool_v));
    pm["draft_kept"] = std::any(std::move(draft_kept_v));
    pm["draw_peek"] = std::any(std::move(peek_v));

    players.push_back(std::move(pm));
  }
  out["scores"] = std::any(std::move(scores));
  out["players"] = std::any(std::move(players));

  static const std::string enc_layout = TMTokenEncoder::layout_json();
  out["encoder_layout"] = std::any(enc_layout);
  return out;
}

AnyMap describe_tm(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  auto set_card_fields = [&](const char* verb, int cid) {
    m["type"] = std::any(std::string(verb));
    m["card_id"] = std::any(cid);
    if (cid >= 0 && cid < kNumProjectCards) {
      m["bga_id"] = std::any(static_cast<int>(kCards[cid].bga_id));
      m["card_name"] = std::any(std::string(kCards[cid].name));
      m["name"] = std::any(std::string(verb) + ":card_main_" +
                           std::to_string(kCards[cid].bga_id) + ":" + kCards[cid].name);
    } else {
      m["name"] = std::any(std::string(verb) + ":invalid");
    }
  };

  if (action == kActPass) {
    m["type"] = std::any(std::string("pass"));
    m["name"] = std::any(std::string("pass"));
  } else if (action == kActSkipSecond) {
    m["type"] = std::any(std::string("skip_second"));
    m["name"] = std::any(std::string("skip_second"));
  } else if (action == kActDone) {
    m["type"] = std::any(std::string("done"));
    m["name"] = std::any(std::string("done"));
  } else if (action == kActDecline) {
    m["type"] = std::any(std::string("decline"));
    m["name"] = std::any(std::string("decline"));
  } else if (action == kActHeatToTemp) {
    m["type"] = std::any(std::string("heat_to_temp"));
    m["name"] = std::any(std::string("heat_to_temp"));
  } else if (action == kActPlantToGreenery) {
    m["type"] = std::any(std::string("plant_to_greenery"));
    m["name"] = std::any(std::string("plant_to_greenery"));
  } else if (action >= kActStanProjBase && action < kActStanProjBase + kNumStanProj) {
    static constexpr const char* kStanNames[kNumStanProj] = {
        "sell_patents", "power_plant", "asteroid", "aquifer",
        "greenery", "city", "buffer_gas", "build_colony"};
    const int idx = action - kActStanProjBase;
    m["type"] = std::any(std::string("standard_project"));
    m["project"] = std::any(std::string(kStanNames[idx]));
    m["name"] = std::any(std::string("std:") + kStanNames[idx]);
  } else if (action == kActPaySteel) {
    m["type"] = std::any(std::string("pay_steel"));
    m["name"] = std::any(std::string("pay:steel"));
  } else if (action == kActPayTitanium) {
    m["type"] = std::any(std::string("pay_titanium"));
    m["name"] = std::any(std::string("pay:titanium"));
  } else if (action == kActPayHeat) {
    m["type"] = std::any(std::string("pay_heat"));
    m["name"] = std::any(std::string("pay:heat"));
  } else if (action == kActPayMicrobe) {
    m["type"] = std::any(std::string("pay_microbe"));
    m["name"] = std::any(std::string("pay_microbe"));
  } else if (action == kActPayConfirmMC) {
    m["type"] = std::any(std::string("pay_confirm_mc"));
    m["name"] = std::any(std::string("pay:confirm_mc"));
  } else if (action == kActHiddenPick) {
    m["type"] = std::any(std::string("hidden_pick"));
    m["name"] = std::any(std::string("hidden_pick"));
    m["hidden"] = std::any(true);
  } else if (action == kActHiddenDiscard) {
    m["type"] = std::any(std::string("hidden_discard"));
    m["name"] = std::any(std::string("hidden_discard"));
    m["hidden"] = std::any(true);
  } else if (action >= kActMilestoneBase && action < kActAwardBase) {
    const int ms = action - kActMilestoneBase;
    m["type"] = std::any(std::string("claim_milestone"));
    m["milestone_id"] = std::any(ms);
    m["name"] = std::any("milestone:" + std::to_string(ms) + ":" +
                         kMapMilestones[0][at(ms)].name);
  } else if (action >= kActAwardBase && action < kActBranchBase) {
    const int aw = action - kActAwardBase;
    m["type"] = std::any(std::string("fund_award"));
    m["award_id"] = std::any(aw);
    m["name"] = std::any("award:" + std::to_string(aw) + ":" +
                         kMapAwards[0][at(aw)].name);
  } else if (action >= kActBranchBase && action < kActTargetPlayerBase) {
    const int b = action - kActBranchBase;
    m["type"] = std::any(std::string("choose_branch"));
    m["branch"] = std::any(b);
    m["name"] = std::any("branch:" + std::to_string(b));
  } else if (action >= kActTargetPlayerBase && action < kActSelectAmountBase) {
    const int tp = action - kActTargetPlayerBase;
    m["type"] = std::any(std::string("target_player"));
    m["target_player"] = std::any(tp);
    m["name"] = std::any("target_player:" + std::to_string(tp));
  } else if (action >= kActSelectAmountBase && action < kActHexBase) {
    const int amt = action - kActSelectAmountBase;
    m["type"] = std::any(std::string("select_amount"));
    m["amount"] = std::any(amt);
    m["name"] = std::any("amount:" + std::to_string(amt));
  } else if (action >= kActHexBase && action < kActCorpBase) {
    const int h = action - kActHexBase;
    m["type"] = std::any(std::string("select_hex"));
    m["hex_id"] = std::any(h);
    if (h >= 0 && h < kNumMapHexes) {
      m["bga_hex"] = std::any(std::string(kMaps[0][at(h)].bga_hex));
      m["oss_space_id"] = std::any(std::string(kMaps[0][at(h)].oss_space_id));
      m["name"] = std::any("hex:" + std::to_string(h) + ":" + kMaps[0][at(h)].bga_hex);
    } else {
      m["name"] = std::any(std::string("hex:invalid"));
    }
  } else if (action >= kActCorpBase && action < kActPreludeBase) {
    const int corp = action - kActCorpBase;
    m["type"] = std::any(std::string("choose_corp"));
    m["corp_id"] = std::any(corp);
    if (corp >= 0 && corp < kNumCorporations) {
      m["bga_id"] = std::any(static_cast<int>(kCorps[corp].bga_id));
      m["corp_name"] = std::any(std::string(kCorps[corp].name));
      m["name"] = std::any("corp:" + std::to_string(corp) + ":" +
                           slugify_name(kCorps[corp].name));
    } else {
      m["name"] = std::any(std::string("corp:invalid"));
    }
  } else if (action >= kActPreludeBase && action < kActAcquireCardBase) {
    const int pid = action - kActPreludeBase;
    m["type"] = std::any(std::string("prelude"));
    m["prelude_id"] = std::any(pid);
    if (pid >= 0 && pid < kNumPreludes) {
      m["bga_code"] = std::any(std::string(kPreludes[pid].bga_code));
      m["prelude_name"] = std::any(std::string(kPreludes[pid].name));
      m["name"] = std::any("prelude:" + std::to_string(pid) + ":" +
                           slugify_name(kPreludes[pid].name));
    } else {
      m["name"] = std::any(std::string("prelude:invalid"));
    }
  } else if (action >= kActAcquireCardBase && action < kActPlayCardBase) {
    set_card_fields("acquire", action - kActAcquireCardBase);
  } else if (action >= kActPlayCardBase && action < kActDiscardCardBase) {
    set_card_fields("play", action - kActPlayCardBase);
  } else if (action >= kActDiscardCardBase && action < kActTargetCardBase) {
    set_card_fields("discard", action - kActDiscardCardBase);
  } else if (action >= kActTargetCardBase && action < kActActivateCardBase) {
    set_card_fields("target_card", action - kActTargetCardBase);
  } else if (action >= kActActivateCardBase && action < kActActivateCorpBase) {
    set_card_fields("activate", action - kActActivateCardBase);
  } else if (action >= kActActivateCorpBase && action < kActActivateCorpBase + kNumCorporations) {
    const int corp = action - kActActivateCorpBase;
    m["type"] = std::any(std::string("activate_corp"));
    m["corp_id"] = std::any(corp);
    m["corp_name"] = std::any(std::string(kCorps[corp].name));
    m["name"] = std::any("activate_corp:" + std::to_string(corp) + ":" +
                         slugify_name(kCorps[corp].name));
  } else if (action >= kActActivateCorpBase + kNumCorporations && action < kNumActions) {
    m["type"] = std::any(std::string("reserved"));
    m["name"] = std::any("reserved:" + std::to_string(static_cast<int>(action)));
  } else {
    m["type"] = std::any(std::string("invalid"));
    m["name"] = std::any(std::string("invalid"));
  }
  return m;
}

board_ai::GameBundle make_terraformingmars(const std::string& game_id, TMConfig cfg,
                                           std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<TMState>(cfg);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<TMRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<TMTokenEncoder>();
  b.belief_tracker = std::make_unique<TMBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<TMBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<TMBeliefLabelExtractor>();

  b.install_event_protocol(extract_events_tm, &TMState::schema);

  b.state_serializer = serialize_tm;
  b.action_descriptor = describe_tm;

  b.heuristics.register_named("rule_v1", std::make_unique<TMHeuristic>("rule_v1"));
  b.heuristics.register_named(
      "beam_3x8",
      std::make_unique<TMBeamHeuristic>("beam_3x8", TMLookaheadConfig{3, 8, 3, 14, 8, 8, 5}));
  b.heuristics.register_named(
      "mc_beam",
      std::make_unique<TMMCHeuristic>(
          "mc_beam",
          TMMonteCarloConfig{TMLookaheadConfig{3, 8, 3, 14, 8, 8, 5}, 6, 24, 2, 0.25, 0.0}));
  b.heuristics.register_named(
      "mc_beam_5s",
      std::make_unique<TMMCHeuristic>(
          "mc_beam_5s",
          TMMonteCarloConfig{TMLookaheadConfig{3, 8, 3, 14, 8, 8, 5}, 6, 64, 2, 0.25, 4.5}));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& st = board_ai::checked_cast<TMState>(state);
    if (st.is_terminal()) return st.winner();
    const int vp0 = st.compute_final_vp(0);
    const int vp1 = st.compute_final_vp(1);
    if (vp0 != vp1) return vp0 > vp1 ? 0 : 1;
    const int mc0 = static_cast<int>(st.data.res[0][kStdMC]);
    const int mc1 = static_cast<int>(st.data.res[1][kStdMC]);
    if (mc0 != mc1) return mc0 > mc1 ? 0 : 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = board_ai::checked_cast<TMState>(state);
    return {static_cast<float>(st.compute_final_vp(0)),
            static_cast<float>(st.compute_final_vp(1))};
  };

  // 9 VP categories per seat (summing to compute_final_vp):
  // [0] TR, [1] Milestones, [2] Awards, [3] Greeneries, [4] Cities,
  // [5] Static Card VP, [6] Resource-Token Card VP, [7] Tag/Jovian Card VP, [8] Board-Adj Card VP.
  b.score_breakdown_categories = 9;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = board_ai::checked_cast<TMState>(state);
    const auto& d = st.data;
    std::vector<float> out;
    out.reserve(kNumPlayers * 9);
    for (int p = 0; p < kNumPlayers; ++p) {
      const VPBreakdown bd = st.compute_vp_breakdown(p);
      int res_vp = 0, tag_vp = 0, board_vp = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.played_by[at(c)] != p) continue;
        const TMCardVp& vp = kCards[c].vp;
        if (vp.type == TMVpType::kVpPerRes) {
          const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
          res_vp += (static_cast<int>(d.card_res[at(c)]) / per) * static_cast<int>(vp.value);
        } else if (vp.type == TMVpType::kVpSpecial) {
          if (d.card_res[at(c)] >= 1) res_vp += static_cast<int>(vp.value);
        } else if (vp.type == TMVpType::kVpPerJovian || vp.type == TMVpType::kVpPerTag) {
          const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
          tag_vp += (static_cast<int>(d.tags[at(p)][vp.tag]) / per) * static_cast<int>(vp.value);
        }
      }
      board_vp = bd.dynamic_cards - res_vp - tag_vp;
      out.push_back(static_cast<float>(bd.tr));
      out.push_back(static_cast<float>(bd.milestones));
      out.push_back(static_cast<float>(bd.awards));
      out.push_back(static_cast<float>(bd.greeneries));
      out.push_back(static_cast<float>(bd.cities));
      out.push_back(static_cast<float>(bd.static_cards));
      out.push_back(static_cast<float>(res_vp));
      out.push_back(static_cast<float>(tag_vp));
      out.push_back(static_cast<float>(board_vp));
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& st = board_ai::checked_cast<TMState>(final_state);
    const auto& d = st.data;
    const int vp0 = st.compute_final_vp(0);
    const int vp1 = st.compute_final_vp(1);
    return {
        {"avg_vp", 0.5 * static_cast<double>(vp0 + vp1)},
        {"vp_diff", static_cast<double>(std::abs(vp0 - vp1))},
        {"generations", static_cast<double>(d.gen)},
        {"avg_tr", 0.5 * static_cast<double>(d.tr[0] + d.tr[1])},
        {"temp", static_cast<double>(d.temp)},
        {"oxy", static_cast<double>(d.oxy)},
        {"oceans", static_cast<double>(d.oceans)},
        {"milestones_claimed", static_cast<double>(d.milestones_claimed_count)},
        {"awards_funded", static_cast<double>(d.awards_funded_count)},
        {"avg_greeneries", 0.5 * static_cast<double>(count_all_greeneries(d))},
        {"avg_cities", 0.5 * static_cast<double>(count_all_cities(d))},
        {"map_id", static_cast<double>(d.map_id)},
        {"prelude_enabled", static_cast<double>(d.opt_prelude)},
    };
  };

  return b;
}

// Primary training & online variant: 4-map uniform mix + Corporate Era + Draft + 85% Prelude / 15% Classic mix.
board_ai::GameRegistrar g_tm_registrar(
    "terraformingmars", [](std::uint64_t seed) {
      return make_terraformingmars(
          "terraformingmars",
          TMConfig{/*num_players=*/2, /*map_id=*/-1, /*corporate_era=*/true,
                   /*draft=*/true, /*beginner_corp=*/false, /*prelude=*/true,
                   /*mix_prelude_prob_pct=*/85},
          seed);
    });
board_ai::GameRegistrar g_tm_2p_registrar(
    "terraformingmars_2p", [](std::uint64_t seed) {
      return make_terraformingmars(
          "terraformingmars_2p",
          TMConfig{/*num_players=*/2, /*map_id=*/-1, /*corporate_era=*/true,
                   /*draft=*/true, /*beginner_corp=*/false, /*prelude=*/true,
                   /*mix_prelude_prob_pct=*/85},
          seed);
    });
// Pure BGA Arena Standard: 4-map uniform mix + Corporate Era + Draft + 100% Prelude.
board_ai::GameRegistrar g_tm_arena_registrar(
    "terraformingmars_arena", [](std::uint64_t seed) {
      return make_terraformingmars(
          "terraformingmars_arena",
          TMConfig{/*num_players=*/2, /*map_id=*/-1, /*corporate_era=*/true,
                   /*draft=*/true, /*beginner_corp=*/false, /*prelude=*/true,
                   /*mix_prelude_prob_pct=*/100},
          seed);
    });
// Classic Base: Tharsis (map_id=0), no Corporate Era, no Draft, no Prelude.
board_ai::GameRegistrar g_tm_base_registrar(
    "terraformingmars_base", [](std::uint64_t seed) {
      return make_terraformingmars(
          "terraformingmars_base",
          TMConfig{/*num_players=*/2, /*map_id=*/0, /*corporate_era=*/false,
                   /*draft=*/false, /*beginner_corp=*/false, /*prelude=*/false,
                   /*mix_prelude_prob_pct=*/0},
          seed);
    });

}  // namespace

}  // namespace board_ai::terraformingmars
