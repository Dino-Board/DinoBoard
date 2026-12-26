#include "tm_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../engine/core/belief_sequence.h"
#include "tm_rules.h"

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

int any_to_int(const std::any& a, const char* ctx) {
  if (a.type() == typeid(int)) return std::any_cast<int>(a);
  if (a.type() == typeid(std::int64_t)) return static_cast<int>(std::any_cast<std::int64_t>(a));
  if (a.type() == typeid(std::int16_t)) return static_cast<int>(std::any_cast<std::int16_t>(a));
  if (a.type() == typeid(std::int8_t)) return static_cast<int>(std::any_cast<std::int8_t>(a));
  throw std::invalid_argument(std::string(ctx) + ": expected int");
}

bool is_card_active_in_mode(int cid, const TMStateData& d) noexcept {
  if (cid < 0 || cid >= kNumProjectCards) return false;
  return (d.opt_corporate_era != 0 || !kCards[cid].is_corporate_era) &&
         (d.opt_prelude != 0 || !kCards[cid].is_prelude_card);
}

bool is_corp_active_in_mode(int corp_id, const TMStateData& d) noexcept {
  if (corp_id <= 0 || corp_id >= kNumCorporations) return false;
  return (d.opt_corporate_era != 0 || !kCorps[corp_id].is_corporate_era) &&
         (d.opt_prelude != 0 || !kCorps[corp_id].is_prelude_corp);
}

struct UnseenPool {
  std::vector<int> known_opp_cards;
  std::vector<int> known_discard_cards;
  std::vector<int> pool;
  std::array<std::uint8_t, kNumProjectCards> active{};
  std::array<std::uint8_t, kNumProjectCards> accounted{};
  std::array<std::uint8_t, kNumProjectCards> in_pool{};
  std::array<std::uint8_t, kNumProjectCards> in_my_hand_or_peek{};
  std::array<std::uint8_t, kNumProjectCards> in_known_opp{};
  std::array<std::uint8_t, kNumProjectCards> in_known_discard{};
};

// Reads ONLY public fields + observer's own visible slots (never touches opponent hidden slots).
UnseenPool collect_unseen_pool(const TMState& st, int observer, bool by_viz,
                               const TMPublicMemory* mem) {
  const auto& d = st.data;
  const int opp = 1 - observer;
  UnseenPool u;

  auto is_valid_obs_card = [&](int v) -> bool {
    if (v < 0 || v >= kNumProjectCards) return false;
    if (!by_viz && (v == TMState::kPlaceholderInt16 || v == TMState::kPlaceholderInt8)) return false;
    return true;
  };

  for (int c = 0; c < kNumProjectCards; ++c) {
    if (is_card_active_in_mode(c, d)) {
      u.active[at(c)] = 1;
    } else {
      u.accounted[at(c)] = 1;
    }
  }

  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.played_by[at(c)] >= 0) u.accounted[at(c)] = 1;
  }

  if (observer >= 0 && observer < kNumPlayers) {
    for (int c = 0; c < kNumProjectCards; ++c) {
      const int hv = d.hand[at(observer)][at(c)];
      if ((by_viz || hv != TMState::kPlaceholderInt8) && hv == 1) {
        u.accounted[at(c)] = 1;
        u.in_my_hand_or_peek[at(c)] = 1;
      }
    }
    for (int i = 0; i < kMaxSetupDeal; ++i) {
      const int c = d.setup_deal[at(observer)][at(i)];
      if (is_valid_obs_card(c)) u.accounted[at(c)] = 1;
    }
    for (int i = 0; i < kMaxDraftCards; ++i) {
      const int cp = d.draft_pool[at(observer)][at(i)];
      if (is_valid_obs_card(cp)) {
        u.accounted[at(cp)] = 1;
        u.in_my_hand_or_peek[at(cp)] = 1;
      }
      const int ck = d.draft_kept[at(observer)][at(i)];
      if (is_valid_obs_card(ck)) {
        u.accounted[at(ck)] = 1;
        u.in_my_hand_or_peek[at(ck)] = 1;
      }
    }
    for (int i = 0; i < kMaxPeekCards; ++i) {
      const int pk = d.draw_peek[at(observer)][at(i)];
      if (is_valid_obs_card(pk)) {
        u.accounted[at(pk)] = 1;
        u.in_my_hand_or_peek[at(pk)] = 1;
      }
    }
  }

  if (mem && opp >= 0 && opp < kNumPlayers) {
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (mem->known_hand[at(opp)][at(c)] != 0 && u.accounted[at(c)] == 0) {
        u.accounted[at(c)] = 1;
        u.in_known_opp[at(c)] = 1;
        u.known_opp_cards.push_back(c);
      }
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (mem->known_discard[at(c)] != 0 && u.accounted[at(c)] == 0) {
        u.accounted[at(c)] = 1;
        u.in_known_discard[at(c)] = 1;
        u.known_discard_cards.push_back(c);
      }
    }
  }

  for (int c = 0; c < kNumProjectCards; ++c) {
    if (u.accounted[at(c)] == 0) {
      u.in_pool[at(c)] = 1;
      u.pool.push_back(c);
    }
  }
  return u;
}

int card_req_steps_away(const TMStateData& d, int player, int cid) noexcept {
  if (cid < 0 || cid >= kNumProjectCards) return 0;
  if (check_card_req(d, player, cid)) return 0;
  const auto& req = kCards[cid].req;
  int leeway = static_cast<int>(d.req_leeway_next[at(player)]);
  if (d.free_card_play_flag == 1 && d.current_player == player) leeway += 50;
  if (d.corp_of[at(player)] == 5) leeway += 2;
  if (is_card_in_play(d, player, 152)) leeway += 2;
  switch (req.type) {
    case TMReqType::kReqMinTemp:
      return std::max(1, (req.value - static_cast<int>(d.temp) + 1) / 2 - leeway);
    case TMReqType::kReqMaxTemp:
      return std::max(1, (static_cast<int>(d.temp) - req.value + 1) / 2 - leeway);
    case TMReqType::kReqMinOxy:
      return std::max(1, req.value - static_cast<int>(d.oxy) - leeway);
    case TMReqType::kReqMaxOxy:
      return std::max(1, static_cast<int>(d.oxy) - req.value - leeway);
    case TMReqType::kReqMinOcean:
      return std::max(1, req.value - static_cast<int>(d.oceans) - leeway);
    case TMReqType::kReqMaxOcean:
      return std::max(1, static_cast<int>(d.oceans) - req.value - leeway);
    case TMReqType::kReqMinTag:
      return req.sub_type < kTagEvent
                 ? std::max(1, req.value - effective_tag_count(d, player, req.sub_type, true))
                 : 1;
    case TMReqType::kReqMinProd:
      return req.sub_type < kNumStdRes
                 ? std::max(1, req.value - static_cast<int>(d.prod[at(player)][req.sub_type]))
                 : 1;
    case TMReqType::kReqMinResource:
      return req.sub_type < kNumStdRes
                 ? std::max(1, req.value - static_cast<int>(d.res[at(player)][req.sub_type]))
                 : 1;
    default:
      return 1;
  }
}

bool is_plant_threat_card(int cid) noexcept {
  const auto& c = kCards[cid];
  return (c.opp_delta_res_type == kStdPlant && c.opp_delta_res_amt < 0) || cid == 49;
}

bool is_attack_threat_card(int cid) noexcept {
  const auto& c = kCards[cid];
  return c.opp_delta_prod_amt < 0 || c.opp_delta_res_amt < 0 ||
         cid == 49 || cid == 120 || cid == 123 || cid == 187;
}

bool is_multiplier_card(int cid) noexcept {
  const auto& c = kCards[cid];
  return c.vp.type == TMVpType::kVpPerJovian || c.vp.type == TMVpType::kVpPerTag ||
         c.vp.type == TMVpType::kVpPerRes || c.vp.type == TMVpType::kVpPerCity ||
         c.vp.type == TMVpType::kVpPerCityOnMars || c.discount_all > 0 ||
         c.discount_space > 0 || c.discount_earth > 0 || c.discount_science > 0;
}

GenBehaviorRecord& ensure_gen_record(TMPublicMemory& m, int p, int gen) {
  auto& hist = m.behavior_history[at(p)];
  int& cnt = m.behavior_count[at(p)];
  if (cnt > 0 && hist[0].gen == gen) return hist[0];
  for (int i = std::min(cnt, kMaxHistoryGens - 1); i > 0; --i) {
    hist[at(i)] = hist[at(i - 1)];
  }
  hist[0] = GenBehaviorRecord{};
  hist[0].gen = static_cast<std::int16_t>(gen);
  hist[0].valid = 1;
  if (cnt < kMaxHistoryGens) ++cnt;
  return hist[0];
}

void save_memory_to_map(AnyMap& out, const TMPublicMemory& m) {
  out["reshuffle_count"] = std::any(m.reshuffle_count);
  out["current_gen"] = std::any(m.current_gen);
  out["current_phase"] = std::any(m.current_phase);
  out["research_active"] = std::any(m.research_active ? 1 : 0);
  out["prelude_hand_tracked"] = std::any(m.prelude_hand_tracked ? 1 : 0);
  out["preludes_used_from_hand"] =
      std::any(std::vector<int>{m.preludes_used_from_hand[0], m.preludes_used_from_hand[1]});
  out["research_pack_size"] = std::any(std::vector<int>{m.research_pack_size[0], m.research_pack_size[1]});
  out["research_hand_before"] = std::any(std::vector<int>{m.research_hand_before[0], m.research_hand_before[1]});
  out["setup_kept_count"] = std::any(std::vector<int>{m.setup_kept_count[0], m.setup_kept_count[1]});
  out["total_cards_bought"] = std::any(std::vector<int>{m.total_cards_bought[0], m.total_cards_bought[1]});
  out["total_patents_sold"] = std::any(std::vector<int>{m.total_patents_sold[0], m.total_patents_sold[1]});
  out["total_blind_draws"] = std::any(std::vector<int>{m.total_blind_draws[0], m.total_blind_draws[1]});
  out["total_blind_discards"] = std::any(std::vector<int>{m.total_blind_discards[0], m.total_blind_discards[1]});
  out["total_cards_played"] = std::any(std::vector<int>{m.total_cards_played[0], m.total_cards_played[1]});

  std::vector<int> kh;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (m.known_hand[at(p)][at(c)] != 0) kh.push_back(p * kNumProjectCards + c);
    }
  }
  out["known_hand"] = std::any(std::move(kh));

  std::vector<int> kd;
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (m.known_discard[at(c)] != 0) kd.push_back(c);
  }
  out["known_discard"] = std::any(std::move(kd));

  std::vector<int> coh_flat;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (const auto& ch : m.cohorts[at(p)]) {
      coh_flat.push_back(p);
      coh_flat.push_back(ch.gen);
      coh_flat.push_back(ch.rem_k);
      coh_flat.push_back(ch.rem_m);
      coh_flat.push_back(ch.has_blind_u);
      coh_flat.push_back(ch.unbought_in_discard);
      std::vector<int> cids;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (ch.cards[at(c)] != 0) cids.push_back(c);
      }
      coh_flat.push_back(static_cast<int>(cids.size()));
      for (int c : cids) coh_flat.push_back(c);
    }
  }
  out["cohorts"] = std::any(std::move(coh_flat));

  std::vector<int> bh;
  bh.reserve(kNumPlayers * (1 + kMaxHistoryGens * 14));
  for (int p = 0; p < kNumPlayers; ++p) {
    bh.push_back(m.behavior_count[at(p)]);
    for (int i = 0; i < kMaxHistoryGens; ++i) {
      const auto& r = m.behavior_history[at(p)][at(i)];
      bh.push_back(r.valid);
      bh.push_back(r.gen);
      bh.push_back(r.cards_bought);
      bh.push_back(r.patents_sold);
      bh.push_back(r.cards_played);
      bh.push_back(r.cards_drawn);
      bh.push_back(r.passed_mc);
      bh.push_back(r.passed_steel);
      bh.push_back(r.passed_titanium);
      bh.push_back(r.passed_plants);
      bh.push_back(r.passed_heat);
      bh.push_back(r.milestones_claimed);
      bh.push_back(r.awards_funded);
      bh.push_back(r.terraform_steps);
    }
  }
  out["behavior_history"] = std::any(std::move(bh));
}

void load_memory_from_map(const AnyMap& payload, TMPublicMemory& m) {
  m = TMPublicMemory{};
  if (auto it = payload.find("reshuffle_count"); it != payload.end()) {
    m.reshuffle_count = any_to_int(it->second, "tm reshuffle_count");
  }
  if (auto it = payload.find("current_gen"); it != payload.end()) {
    m.current_gen = any_to_int(it->second, "tm current_gen");
  }
  if (auto it = payload.find("current_phase"); it != payload.end()) {
    m.current_phase = any_to_int(it->second, "tm current_phase");
  }
  if (auto it = payload.find("research_active"); it != payload.end()) {
    m.research_active = any_to_int(it->second, "tm research_active") != 0;
  }
  if (auto it = payload.find("prelude_hand_tracked"); it != payload.end()) {
    m.prelude_hand_tracked = any_to_int(it->second, "tm prelude_hand_tracked") != 0;
  }
  auto load_pair = [&](const char* key, std::array<int, kNumPlayers>& dst) {
    if (auto it = payload.find(key); it != payload.end()) {
      const auto v = any_int_list(it->second, key);
      for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) dst[at(p)] = v[at(p)];
    }
  };
  load_pair("preludes_used_from_hand", m.preludes_used_from_hand);
  load_pair("research_pack_size", m.research_pack_size);
  load_pair("research_hand_before", m.research_hand_before);
  load_pair("setup_kept_count", m.setup_kept_count);
  load_pair("total_cards_bought", m.total_cards_bought);
  load_pair("total_patents_sold", m.total_patents_sold);
  load_pair("total_blind_draws", m.total_blind_draws);
  load_pair("total_blind_discards", m.total_blind_discards);
  load_pair("total_cards_played", m.total_cards_played);

  if (auto it = payload.find("known_hand"); it != payload.end()) {
    for (int code : any_int_list(it->second, "tm known_hand")) {
      const int p = code / kNumProjectCards;
      const int c = code % kNumProjectCards;
      if (p >= 0 && p < kNumPlayers && c >= 0 && c < kNumProjectCards) {
        m.known_hand[at(p)][at(c)] = 1;
      }
    }
  }
  if (auto it = payload.find("known_discard"); it != payload.end()) {
    for (int c : any_int_list(it->second, "tm known_discard")) {
      if (c >= 0 && c < kNumProjectCards) m.known_discard[at(c)] = 1;
    }
  }
  if (auto it = payload.find("cohorts"); it != payload.end()) {
    const auto v = any_int_list(it->second, "tm cohorts");
    std::size_t idx = 0;
    while (idx + 7 <= v.size()) {
      const int p = v[idx++];
      TMCardCohort ch;
      ch.gen = static_cast<std::int16_t>(v[idx++]);
      ch.rem_k = static_cast<std::int16_t>(v[idx++]);
      ch.rem_m = static_cast<std::int16_t>(v[idx++]);
      ch.has_blind_u = static_cast<std::int8_t>(v[idx++]);
      ch.unbought_in_discard = static_cast<std::int8_t>(v[idx++]);
      const int n = v[idx++];
      for (int i = 0; i < n && idx < v.size(); ++i) {
        const int c = v[idx++];
        if (c >= 0 && c < kNumProjectCards) ch.cards[at(c)] = 1;
      }
      if (p >= 0 && p < kNumPlayers) m.cohorts[at(p)].push_back(ch);
    }
  }
  if (auto it = payload.find("behavior_history"); it != payload.end()) {
    const auto v = any_int_list(it->second, "tm behavior_history");
    std::size_t idx = 0;
    for (int p = 0; p < kNumPlayers && idx < v.size(); ++p) {
      m.behavior_count[at(p)] = std::clamp(v[idx++], 0, kMaxHistoryGens);
      for (int i = 0; i < kMaxHistoryGens && idx + 14 <= v.size(); ++i) {
        auto& r = m.behavior_history[at(p)][at(i)];
        r.valid = static_cast<std::int8_t>(v[idx++]);
        r.gen = static_cast<std::int16_t>(v[idx++]);
        r.cards_bought = static_cast<std::int16_t>(v[idx++]);
        r.patents_sold = static_cast<std::int16_t>(v[idx++]);
        r.cards_played = static_cast<std::int16_t>(v[idx++]);
        r.cards_drawn = static_cast<std::int16_t>(v[idx++]);
        r.passed_mc = static_cast<std::int16_t>(v[idx++]);
        r.passed_steel = static_cast<std::int16_t>(v[idx++]);
        r.passed_titanium = static_cast<std::int16_t>(v[idx++]);
        r.passed_plants = static_cast<std::int16_t>(v[idx++]);
        r.passed_heat = static_cast<std::int16_t>(v[idx++]);
        r.milestones_claimed = static_cast<std::int16_t>(v[idx++]);
        r.awards_funded = static_cast<std::int16_t>(v[idx++]);
        r.terraform_steps = static_cast<std::int16_t>(v[idx++]);
      }
    }
  }
}

}  // namespace

std::vector<PublicEvent> extract_events_tm(const IGameState& before, ActionId action,
                                           const IGameState& after, int /*perspective*/) {
  const auto& st_b = checked_cast<TMState>(before);
  const auto& st_a = checked_cast<TMState>(after);
  const auto& db = st_b.data;
  const auto& da = st_a.data;
  std::vector<PublicEvent> out;

  auto in_research_cycle = [](const TMStateData& d) noexcept -> bool {
    if (d.phase == kPhaseDraftPick || d.phase == kPhaseBuyCards) return true;
    if (d.phase == kPhasePay && d.op_top > 0 &&
        (d.op_flags[at(d.op_top - 1)] & op_flag::kResearchAfterPay) != 0) {
      return true;
    }
    return false;
  };

  if (da.gen > db.gen) {
    AnyMap m;
    m["gen"] = std::any(static_cast<int>(da.gen));
    out.emplace_back("gen_advance", std::move(m));
  }
  if (da.phase != db.phase) {
    AnyMap m;
    m["phase"] = std::any(static_cast<int>(da.phase));
    out.emplace_back("phase_change", std::move(m));
  }

  const bool setup_b = (db.phase == kPhaseSetupCorp || db.phase == kPhaseSetupKeep ||
                        db.phase == kPhaseSetupPrelude);
  const bool setup_a = (da.phase == kPhaseSetupCorp || da.phase == kPhaseSetupKeep ||
                        da.phase == kPhaseSetupPrelude);
  const int hand_gain = (static_cast<int>(da.hand_count[0]) - static_cast<int>(db.hand_count[0])) +
                        (static_cast<int>(da.hand_count[1]) - static_cast<int>(db.hand_count[1]));
  const bool reshuffled =
      (da.deck_size > db.deck_size) ||
      (db.discard_size > 0 && da.discard_size < db.discard_size && da.phase != kPhaseGameOver) ||
      (db.discard_size > 0 && !setup_b && !in_research_cycle(db) &&
       hand_gain > static_cast<int>(db.deck_size) && da.phase != kPhaseGameOver);
  if (reshuffled) {
    AnyMap m;
    m["deck_size"] = std::any(static_cast<int>(da.deck_size));
    out.emplace_back("reshuffle", std::move(m));
  }

  if (setup_b && !setup_a && da.phase != kPhaseGameOver) {
    AnyMap m;
    m["kept_counts"] = std::any(std::vector<int>{da.hand_count[0], da.hand_count[1]});
    m["discard_size"] = std::any(static_cast<int>(da.discard_size));
    m["prelude_active"] = std::any((da.opt_prelude != 0 && da.opt_beginner_corp == 0) ? 1 : 0);
    out.emplace_back("setup_sealed", std::move(m));
  }

  if (db.phase == kPhasePlayPrelude) {
    AnyMap m;
    m["actor"] = std::any(static_cast<int>(db.current_player));
    out.emplace_back("prelude_hand_play", std::move(m));
  }

  const bool res_b = in_research_cycle(db);
  const bool res_a = in_research_cycle(da);
  if (!res_b && res_a) {
    const int avail = static_cast<int>(db.deck_size) + static_cast<int>(db.discard_size);
    const int p0 = std::min<int>(kMaxDraftCards, avail);
    const int p1 = std::min<int>(kMaxDraftCards, std::max(0, avail - p0));
    AnyMap m;
    m["gen"] = std::any(static_cast<int>(da.gen));
    m["pack_sizes"] = std::any(std::vector<int>{p0, p1});
    m["hand_before"] = std::any(std::vector<int>{da.hand_count[0], da.hand_count[1]});
    out.emplace_back("research_start", std::move(m));
  }

  if (db.phase == kPhaseBuyCards) {
    const int actor = db.current_player;
    if (action == kActDone) {
      AnyMap m;
      m["actor"] = std::any(actor);
      m["gen"] = std::any(static_cast<int>(db.gen));
      m["discard_delta"] = std::any(std::max(0, static_cast<int>(da.discard_size) - static_cast<int>(db.discard_size)));
      out.emplace_back("buy_cards_done", std::move(m));
    } else if (actor >= 0 && actor < kNumPlayers && da.hand_count[at(actor)] > db.hand_count[at(actor)]) {
      AnyMap m;
      m["actor"] = std::any(actor);
      m["gen"] = std::any(static_cast<int>(db.gen));
      out.emplace_back("buy_card_pick", std::move(m));
    }
  }

  if (res_b && !res_a) {
    out.emplace_back("research_end", AnyMap{});
  }

  std::array<int, kNumPlayers> played_delta{};
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (db.played_by[at(c)] < 0 && da.played_by[at(c)] >= 0) {
      const int p = da.played_by[at(c)];
      if (p >= 0 && p < kNumPlayers) ++played_delta[at(p)];
      AnyMap m;
      m["actor"] = std::any(p);
      m["card_id"] = std::any(c);
      m["gen"] = std::any(static_cast<int>(da.gen));
      out.emplace_back("card_played", std::move(m));
    }
  }

  for (int p = 0; p < kNumPlayers; ++p) {
    if (!setup_b && !res_b && da.hand_count[at(p)] > db.hand_count[at(p)]) {
      AnyMap m;
      m["actor"] = std::any(p);
      m["count"] = std::any(static_cast<int>(da.hand_count[at(p)] - db.hand_count[at(p)]));
      m["gen"] = std::any(static_cast<int>(da.gen));
      out.emplace_back("hand_draw_blind", std::move(m));
    }
    const int expected_after = static_cast<int>(db.hand_count[at(p)]) - played_delta[at(p)];
    if (!setup_b && da.hand_count[at(p)] < expected_after) {
      AnyMap m;
      m["actor"] = std::any(p);
      m["count"] = std::any(expected_after - static_cast<int>(da.hand_count[at(p)]));
      m["is_sell_patents"] = std::any(db.phase == kPhaseSellPatents ? 1 : 0);
      m["gen"] = std::any(static_cast<int>(db.gen));
      out.emplace_back("hand_discard", std::move(m));
    }
  }

  if (db.phase == kPhaseMain && action == kActPass) {
    const int p = db.current_player;
    AnyMap m;
    m["actor"] = std::any(p);
    m["gen"] = std::any(static_cast<int>(db.gen));
    m["mc"] = std::any(static_cast<int>(db.res[at(p)][kStdMC]));
    m["steel"] = std::any(static_cast<int>(db.res[at(p)][kStdSteel]));
    m["titanium"] = std::any(static_cast<int>(db.res[at(p)][kStdTitanium]));
    m["plants"] = std::any(static_cast<int>(db.res[at(p)][kStdPlant]));
    m["heat"] = std::any(static_cast<int>(db.res[at(p)][kStdHeat]));
    out.emplace_back("player_pass", std::move(m));
  }

  if (da.milestones_claimed_count > db.milestones_claimed_count) {
    AnyMap m;
    m["actor"] = std::any(static_cast<int>(db.current_player));
    m["gen"] = std::any(static_cast<int>(db.gen));
    out.emplace_back("milestone_claimed", std::move(m));
  }
  if (da.awards_funded_count > db.awards_funded_count) {
    AnyMap m;
    m["actor"] = std::any(static_cast<int>(db.current_player));
    m["gen"] = std::any(static_cast<int>(db.gen));
    out.emplace_back("award_funded", std::move(m));
  }

  const int tf_steps =
      (static_cast<int>(da.temp) - static_cast<int>(db.temp)) / kTempStep +
      (static_cast<int>(da.oxy) - static_cast<int>(db.oxy)) +
      (static_cast<int>(da.oceans) - static_cast<int>(db.oceans));
  if (tf_steps > 0) {
    AnyMap m;
    m["actor"] = std::any(static_cast<int>(db.current_player));
    m["steps"] = std::any(tf_steps);
    m["gen"] = std::any(static_cast<int>(db.gen));
    out.emplace_back("terraform_step", std::move(m));
  }
  return out;
}

void TMBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto* st = dynamic_cast<TMState*>(&state);
  if (payload.find("current_gen") != payload.end()) {
    load_memory_from_map(payload, mem_);
    if (payload.find("current_phase") == payload.end() && st) {
      mem_.current_phase = st->data.phase;
    }
  } else {
    mem_ = TMPublicMemory{};
    if (st) {
      mem_.current_gen = st->data.gen;
      mem_.current_phase = st->data.phase;
      if (st->data.opt_beginner_corp != 0 && st->data.phase == kPhaseMain) {
        mem_.setup_kept_count[0] = st->data.hand_count[0];
        mem_.setup_kept_count[1] = st->data.hand_count[1];
      }
    }
  }

  if (!st || perspective < 0 || perspective >= kNumPlayers) return;
  auto& d = st->data;

  if (auto it = payload.find("own_hand"); it != payload.end()) {
    d.hand[at(perspective)].fill(0);
    for (int c : any_int_list(it->second, "tm own_hand")) {
      if (c >= 0 && c < kNumProjectCards) d.hand[at(perspective)][at(c)] = 1;
    }
  }
  auto load_arr = [&](const char* key, auto& dst, int n) {
    if (auto it = payload.find(key); it != payload.end()) {
      const auto v = any_int_list(it->second, key);
      for (int i = 0; i < n && i < static_cast<int>(v.size()); ++i) {
        dst[at(i)] = static_cast<std::int16_t>(v[at(i)]);
      }
    }
  };
  auto load_arr8 = [&](const char* key, auto& dst, int n) {
    if (auto it = payload.find(key); it != payload.end()) {
      const auto v = any_int_list(it->second, key);
      for (int i = 0; i < n && i < static_cast<int>(v.size()); ++i) {
        dst[at(i)] = static_cast<std::int8_t>(v[at(i)]);
      }
    }
  };
  load_arr("own_setup_corps", d.setup_corps[at(perspective)], kMaxSetupCorps);
  load_arr("own_setup_deal", d.setup_deal[at(perspective)], kMaxSetupDeal);
  load_arr("own_setup_kept", d.setup_kept[at(perspective)], kMaxSetupDeal);
  load_arr8("own_prelude_deal", d.prelude_deal[at(perspective)], kMaxPreludeDeal);
  load_arr8("own_prelude_hand", d.prelude_hand[at(perspective)], kMaxPreludeHand);
  load_arr8("own_prelude_peek", d.prelude_peek[at(perspective)], kMaxPreludePeek);
  load_arr("own_draft_pool", d.draft_pool[at(perspective)], kMaxDraftCards);
  load_arr("own_draft_kept", d.draft_kept[at(perspective)], kMaxDraftCards);
  load_arr("own_draw_peek", d.draw_peek[at(perspective)], kMaxPeekCards);
  if (auto it = payload.find("own_setup_corp_choice"); it != payload.end()) {
    d.setup_corp_choice[at(perspective)] = static_cast<std::int8_t>(any_to_int(it->second, "tm own_setup_corp_choice"));
  }
  if (auto it = payload.find("own_setup_kept_count"); it != payload.end()) {
    d.setup_kept_count[at(perspective)] = static_cast<std::int8_t>(any_to_int(it->second, "tm own_setup_kept_count"));
  }
}

AnyMap TMBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out;
  save_memory_to_map(out, mem_);
  if (perspective < 0 || perspective >= kNumPlayers) return out;
  const auto& d = checked_cast<TMState>(gt_state).data;

  std::vector<int> own_hand;
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.hand[at(perspective)][at(c)] == 1) own_hand.push_back(c);
  }
  out["own_hand"] = std::any(std::move(own_hand));

  auto pack_arr = [&](const char* key, const auto& src, int n) {
    std::vector<int> v;
    v.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) v.push_back(src[at(i)]);
    out[key] = std::any(std::move(v));
  };
  pack_arr("own_setup_corps", d.setup_corps[at(perspective)], kMaxSetupCorps);
  pack_arr("own_setup_deal", d.setup_deal[at(perspective)], kMaxSetupDeal);
  pack_arr("own_setup_kept", d.setup_kept[at(perspective)], kMaxSetupDeal);
  pack_arr("own_prelude_deal", d.prelude_deal[at(perspective)], kMaxPreludeDeal);
  pack_arr("own_prelude_hand", d.prelude_hand[at(perspective)], kMaxPreludeHand);
  pack_arr("own_prelude_peek", d.prelude_peek[at(perspective)], kMaxPreludePeek);
  pack_arr("own_draft_pool", d.draft_pool[at(perspective)], kMaxDraftCards);
  pack_arr("own_draft_kept", d.draft_kept[at(perspective)], kMaxDraftCards);
  pack_arr("own_draw_peek", d.draw_peek[at(perspective)], kMaxPeekCards);
  out["own_setup_corp_choice"] = std::any(static_cast<int>(d.setup_corp_choice[at(perspective)]));
  out["own_setup_kept_count"] = std::any(static_cast<int>(d.setup_kept_count[at(perspective)]));
  return out;
}

void TMBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                           const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  for (const auto& [kind, payload] : events) {
    if (kind == "gen_advance") {
      if (auto it = payload.find("gen"); it != payload.end()) {
        mem_.current_gen = any_to_int(it->second, "tm gen_advance");
      }
    } else if (kind == "phase_change") {
      if (auto it = payload.find("phase"); it != payload.end()) {
        mem_.current_phase = any_to_int(it->second, "tm phase_change");
      }
    } else if (kind == "reshuffle") {
      ++mem_.reshuffle_count;
      mem_.known_discard.fill(0);
      for (int p = 0; p < kNumPlayers; ++p) {
        auto& coh = mem_.cohorts[at(p)];
        for (auto& ch : coh) ch.unbought_in_discard = 0;
        coh.erase(std::remove_if(coh.begin(), coh.end(),
                                 [](const TMCardCohort& c) { return c.rem_k <= 0; }),
                  coh.end());
      }
    } else if (kind == "setup_sealed") {
      if (auto it = payload.find("prelude_active"); it != payload.end()) {
        if (any_to_int(it->second, "tm prelude_active") != 0) {
          mem_.prelude_hand_tracked = true;
          mem_.preludes_used_from_hand = {0, 0};
        }
      }
      if (auto it = payload.find("kept_counts"); it != payload.end()) {
        const auto kc = any_int_list(it->second, "tm kept_counts");
        for (int p = 0; p < kNumPlayers && p < static_cast<int>(kc.size()); ++p) {
          mem_.setup_kept_count[at(p)] = kc[at(p)];
          mem_.total_cards_bought[at(p)] += kc[at(p)];
          ensure_gen_record(mem_, p, mem_.current_gen).cards_bought =
              static_cast<std::int16_t>(kc[at(p)]);
        }
      }
    } else if (kind == "prelude_hand_play") {
      if (auto it = payload.find("actor"); it != payload.end()) {
        const int p = any_to_int(it->second, "tm prelude_hand_play actor");
        if (p >= 0 && p < kNumPlayers) ++mem_.preludes_used_from_hand[at(p)];
      }
    } else if (kind == "research_start") {
      mem_.research_active = true;
      if (auto it = payload.find("gen"); it != payload.end()) {
        mem_.current_gen = any_to_int(it->second, "tm research_start gen");
      }
      if (auto it = payload.find("pack_sizes"); it != payload.end()) {
        const auto ps = any_int_list(it->second, "tm pack_sizes");
        for (int p = 0; p < kNumPlayers && p < static_cast<int>(ps.size()); ++p) {
          mem_.research_pack_size[at(p)] = ps[at(p)];
        }
      }
      if (auto it = payload.find("hand_before"); it != payload.end()) {
        const auto hb = any_int_list(it->second, "tm hand_before");
        for (int p = 0; p < kNumPlayers && p < static_cast<int>(hb.size()); ++p) {
          mem_.research_hand_before[at(p)] = hb[at(p)];
        }
      }
    } else if (kind == "buy_card_pick") {
      if (auto it = payload.find("actor"); it != payload.end()) {
        const int p = any_to_int(it->second, "tm buy_card_pick actor");
        if (p >= 0 && p < kNumPlayers) {
          ++mem_.total_cards_bought[at(p)];
          const int g = payload.count("gen") ? any_to_int(payload.at("gen"), "tm gen") : mem_.current_gen;
          ++ensure_gen_record(mem_, p, g).cards_bought;
        }
      }
    } else if (kind == "research_end") {
      mem_.research_active = false;
    } else if (kind == "card_played") {
      const int p = any_to_int(payload.at("actor"), "tm card_played actor");
      const int cid = any_to_int(payload.at("card_id"), "tm card_played card_id");
      const int g = payload.count("gen") ? any_to_int(payload.at("gen"), "tm gen") : mem_.current_gen;
      if (p >= 0 && p < kNumPlayers && cid >= 0 && cid < kNumProjectCards) {
        ++mem_.total_cards_played[at(p)];
        ++ensure_gen_record(mem_, p, g).cards_played;
        mem_.known_hand[at(p)][at(cid)] = 0;
        mem_.known_discard[at(cid)] = 0;
        for (auto& ch : mem_.cohorts[at(p)]) {
          if (ch.cards[at(cid)] != 0) {
            ch.cards[at(cid)] = 0;
            if (ch.rem_k > 0) --ch.rem_k;
            if (ch.rem_m > 0) --ch.rem_m;
          }
        }
        mem_.cohorts[at(p)].erase(
            std::remove_if(mem_.cohorts[at(p)].begin(), mem_.cohorts[at(p)].end(),
                           [](const TMCardCohort& c) { return c.rem_m <= 0; }),
            mem_.cohorts[at(p)].end());
      }
    } else if (kind == "hand_draw_blind") {
      const int p = any_to_int(payload.at("actor"), "tm hand_draw_blind actor");
      const int cnt = any_to_int(payload.at("count"), "tm hand_draw_blind count");
      const int g = payload.count("gen") ? any_to_int(payload.at("gen"), "tm gen") : mem_.current_gen;
      if (p >= 0 && p < kNumPlayers && cnt > 0) {
        mem_.total_blind_draws[at(p)] += cnt;
        ensure_gen_record(mem_, p, g).cards_drawn =
            static_cast<std::int16_t>(ensure_gen_record(mem_, p, g).cards_drawn + cnt);
      }
    } else if (kind == "hand_discard") {
      const int p = any_to_int(payload.at("actor"), "tm hand_discard actor");
      const int cnt = any_to_int(payload.at("count"), "tm hand_discard count");
      const int is_sell = any_to_int(payload.at("is_sell_patents"), "tm hand_discard sell");
      const int g = payload.count("gen") ? any_to_int(payload.at("gen"), "tm gen") : mem_.current_gen;
      if (p >= 0 && p < kNumPlayers && cnt > 0) {
        mem_.total_blind_discards[at(p)] += cnt;
        if (is_sell) {
          mem_.total_patents_sold[at(p)] += cnt;
          ensure_gen_record(mem_, p, g).patents_sold =
              static_cast<std::int16_t>(ensure_gen_record(mem_, p, g).patents_sold + cnt);
        }
        // Conservative: an unrevealed discard could have come from known_hand[p].
        mem_.known_hand[at(p)].fill(0);
      }
    } else if (kind == "player_pass") {
      const int p = any_to_int(payload.at("actor"), "tm pass actor");
      const int g = any_to_int(payload.at("gen"), "tm pass gen");
      if (p >= 0 && p < kNumPlayers) {
        auto& rec = ensure_gen_record(mem_, p, g);
        rec.passed_mc = static_cast<std::int16_t>(any_to_int(payload.at("mc"), "tm pass mc"));
        rec.passed_steel = static_cast<std::int16_t>(any_to_int(payload.at("steel"), "tm pass steel"));
        rec.passed_titanium = static_cast<std::int16_t>(any_to_int(payload.at("titanium"), "tm pass ti"));
        rec.passed_plants = static_cast<std::int16_t>(any_to_int(payload.at("plants"), "tm pass pl"));
        rec.passed_heat = static_cast<std::int16_t>(any_to_int(payload.at("heat"), "tm pass ht"));
      }
    } else if (kind == "milestone_claimed") {
      const int p = any_to_int(payload.at("actor"), "tm ms actor");
      const int g = any_to_int(payload.at("gen"), "tm ms gen");
      if (p >= 0 && p < kNumPlayers) ++ensure_gen_record(mem_, p, g).milestones_claimed;
    } else if (kind == "award_funded") {
      const int p = any_to_int(payload.at("actor"), "tm aw actor");
      const int g = any_to_int(payload.at("gen"), "tm aw gen");
      if (p >= 0 && p < kNumPlayers) ++ensure_gen_record(mem_, p, g).awards_funded;
    } else if (kind == "terraform_step") {
      const int p = any_to_int(payload.at("actor"), "tm tf actor");
      const int steps = any_to_int(payload.at("steps"), "tm tf steps");
      const int g = any_to_int(payload.at("gen"), "tm tf gen");
      if (p >= 0 && p < kNumPlayers && steps > 0) {
        ensure_gen_record(mem_, p, g).terraform_steps =
            static_cast<std::int16_t>(ensure_gen_record(mem_, p, g).terraform_steps + steps);
      }
    }
  }
}

AnyMap TMBeliefTracker::serialize() const {
  AnyMap out;
  save_memory_to_map(out, mem_);
  return out;
}

void TMBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                       const IBeliefFeatureExtractor* extractor,
                                       const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumProjectCards || layout.segments != 1) {
    throw std::logic_error("tm tracker: unexpected belief sequence layout");
  }

  const auto& st = checked_cast<TMState>(root_state);
  const auto& d = st.data;
  if (root_player < 0 || root_player >= kNumPlayers || d.phase == kPhaseGameOver || d.game_over != 0) {
    return;
  }
  const int opp = 1 - root_player;
  const UnseenPool u = collect_unseen_pool(st, root_player, /*by_viz=*/true, &mem_);
  const int need_unknown =
      std::max(0, static_cast<int>(d.hand_count[at(opp)]) - static_cast<int>(u.known_opp_cards.size()));
  if (need_unknown == 0 || need_unknown > static_cast<int>(u.pool.size())) return;

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumProjectCards), 0);
  for (int c : u.pool) problem.pool[at(c)] = 1;
  problem.sizes = {need_unknown};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("tm tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x544d42454c494546ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void TMBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                       std::mt19937_64& rng) const {
  auto* st = dynamic_cast<TMState*>(&state);
  if (!st || observer < 0 || observer >= kNumPlayers) return;
  auto& d = st->data;
  if (d.phase == kPhaseGameOver || d.game_over != 0) return;

  const int opp = 1 - observer;
  const UnseenPool u = collect_unseen_pool(*st, observer, /*by_viz=*/true, &mem_);

  const int need_opp_unknown =
      std::max(0, static_cast<int>(d.hand_count[at(opp)]) - static_cast<int>(u.known_opp_cards.size()));
  const int need_unknown_discard =
      std::max(0, static_cast<int>(d.discard_size) - static_cast<int>(u.known_discard_cards.size()));

  std::vector<int> opp_unknown;
  const bool use_samples = samples_ && !samples_->empty() && samples_observer_ == observer &&
                           samples_state_ == state.state_hash_for_perspective(observer);
  if (use_samples && need_opp_unknown > 0) {
    std::uniform_int_distribution<std::size_t> pick(0, samples_->size() - 1);
    const auto& sampled = (*samples_)[pick(rng)][0];
    if (static_cast<int>(sampled.size()) == need_opp_unknown) {
      bool valid = true;
      for (int c : sampled) {
        if (c < 0 || c >= kNumProjectCards || u.in_pool[at(c)] == 0) {
          valid = false;
          break;
        }
      }
      if (valid) opp_unknown = sampled;
    }
  }

  std::vector<int> rem_pool;
  if (static_cast<int>(opp_unknown.size()) == need_opp_unknown && need_opp_unknown > 0) {
    std::array<std::uint8_t, kNumProjectCards> used{};
    for (int c : opp_unknown) used[at(c)] = 1;
    rem_pool.reserve(u.pool.size() - opp_unknown.size());
    for (int c : u.pool) {
      if (used[at(c)] == 0) rem_pool.push_back(c);
    }
    std::shuffle(rem_pool.begin(), rem_pool.end(), rng);
  } else {
    rem_pool = u.pool;
    std::shuffle(rem_pool.begin(), rem_pool.end(), rng);
    const int take = std::min<int>(need_opp_unknown, static_cast<int>(rem_pool.size()));
    opp_unknown.assign(rem_pool.begin(), rem_pool.begin() + take);
    rem_pool.erase(rem_pool.begin(), rem_pool.begin() + take);
  }

  // Cohort cardinality projection repair (only active when cohorts carry card IDs).
  if (!mem_.cohorts[at(opp)].empty() && !opp_unknown.empty()) {
    std::array<std::uint8_t, kNumProjectCards> in_hand_u{};
    for (int c : opp_unknown) in_hand_u[at(c)] = 1;
    std::array<std::uint8_t, kNumProjectCards> locked_in{};
    std::array<std::uint8_t, kNumProjectCards> locked_out{};

    for (const auto& ch : mem_.cohorts[at(opp)]) {
      int pool_cnt = 0;
      int hand_cnt = 0;
      for (int c : u.pool) {
        if (ch.cards[at(c)] != 0) {
          ++pool_cnt;
          if (in_hand_u[at(c)] != 0) ++hand_cnt;
        }
      }
      if (pool_cnt == 0) continue;
      const int min_h = std::max(0, static_cast<int>(ch.rem_k) - (ch.has_blind_u ? 1 : 0));
      const int max_h = std::min<int>(ch.rem_k, pool_cnt);
      while (hand_cnt > max_h) {
        int out_idx = -1, in_idx = -1;
        for (int i = 0; i < static_cast<int>(opp_unknown.size()); ++i) {
          const int c = opp_unknown[at(i)];
          if (ch.cards[at(c)] != 0 && !locked_in[at(c)]) { out_idx = i; break; }
        }
        for (int j = 0; j < static_cast<int>(rem_pool.size()); ++j) {
          const int c = rem_pool[at(j)];
          if (ch.cards[at(c)] == 0 && !locked_out[at(c)]) { in_idx = j; break; }
        }
        if (out_idx < 0 || in_idx < 0) break;
        in_hand_u[at(opp_unknown[at(out_idx)])] = 0;
        in_hand_u[at(rem_pool[at(in_idx)])] = 1;
        std::swap(opp_unknown[at(out_idx)], rem_pool[at(in_idx)]);
        --hand_cnt;
      }
      while (hand_cnt < min_h) {
        int out_idx = -1, in_idx = -1;
        for (int i = 0; i < static_cast<int>(opp_unknown.size()); ++i) {
          const int c = opp_unknown[at(i)];
          if (ch.cards[at(c)] == 0 && !locked_in[at(c)]) { out_idx = i; break; }
        }
        for (int j = 0; j < static_cast<int>(rem_pool.size()); ++j) {
          const int c = rem_pool[at(j)];
          if (ch.cards[at(c)] != 0 && !locked_out[at(c)]) { in_idx = j; break; }
        }
        if (out_idx < 0 || in_idx < 0) break;
        in_hand_u[at(opp_unknown[at(out_idx)])] = 0;
        in_hand_u[at(rem_pool[at(in_idx)])] = 1;
        std::swap(opp_unknown[at(out_idx)], rem_pool[at(in_idx)]);
        ++hand_cnt;
      }
      for (int c : u.pool) {
        if (ch.cards[at(c)] != 0) {
          if (in_hand_u[at(c)] != 0) locked_in[at(c)] = 1;
          else locked_out[at(c)] = 1;
        }
      }
    }
  }

  // If a pending P10 Ecology Experts / P11 Eccentric Sponsor op publicly proves opp holds >=1
  // playable card, condition opp_unknown so determinized legal_actions is never empty.
  bool opp_must_have_playable = false;
  for (int i = 0; i < d.op_top; ++i) {
    if (static_cast<PendingOpKind>(d.op_kind[at(i)]) == PendingOpKind::kPlayPrelude &&
        d.op_player[at(i)] == opp && d.op_param0[at(i)] == 2) {
      opp_must_have_playable = true;
      break;
    }
  }
  if (opp_must_have_playable && !opp_unknown.empty()) {
    auto is_opp_playable = [&](int cid) noexcept {
      return check_card_req(d, opp, cid) && can_afford_card(*st, opp, cid);
    };
    bool has_playable = false;
    for (int c : u.known_opp_cards) {
      if (is_opp_playable(c)) { has_playable = true; break; }
    }
    if (!has_playable) {
      for (int c : opp_unknown) {
        if (is_opp_playable(c)) { has_playable = true; break; }
      }
    }
    if (!has_playable) {
      for (std::size_t j = 0; j < rem_pool.size(); ++j) {
        if (is_opp_playable(rem_pool[j])) {
          std::swap(opp_unknown[0], rem_pool[j]);
          break;
        }
      }
    }
  }

  // 1. Rebuild opponent hand.
  d.hand[at(opp)].fill(0);
  for (int c : u.known_opp_cards) d.hand[at(opp)][at(c)] = 1;
  for (int c : opp_unknown) d.hand[at(opp)][at(c)] = 1;

  // 2. Clear opponent hidden transient slots before reconstructing active ones.
  d.setup_corps[at(opp)].fill(-1);
  d.setup_deal[at(opp)].fill(-1);
  d.setup_kept[at(opp)].fill(-1);
  d.setup_corp_choice[at(opp)] = -1;
  d.setup_kept_count[at(opp)] = 0;
  d.prelude_deal[at(opp)].fill(-1);
  d.prelude_hand[at(opp)].fill(-1);
  d.prelude_peek[at(opp)].fill(-1);
  d.draft_pool[at(opp)].fill(-1);
  d.draft_kept[at(opp)].fill(-1);
  d.draw_peek[at(opp)].fill(-1);

  std::size_t cursor = 0;
  auto pop_one = [&]() -> int {
    return (cursor < rem_pool.size()) ? rem_pool[cursor++] : -1;
  };

  const bool in_setup = (d.phase == kPhaseSetupCorp || d.phase == kPhaseSetupKeep ||
                         d.phase == kPhaseSetupPrelude);
  const bool in_buy =
      (d.phase == kPhaseBuyCards) ||
      (d.phase == kPhasePay && d.op_top > 0 &&
       (d.op_flags[at(d.op_top - 1)] & op_flag::kResearchAfterPay) != 0);

  if (in_setup && d.opt_beginner_corp == 0) {
    std::vector<int> corps;
    for (int c = 1; c < kNumCorporations; ++c) {
      if (!is_corp_active_in_mode(c, d)) continue;
      if (c == d.setup_corps[at(observer)][0] || c == d.setup_corps[at(observer)][1]) continue;
      corps.push_back(c);
    }
    std::shuffle(corps.begin(), corps.end(), rng);
    if (corps.size() >= 2) {
      std::array<std::int16_t, kMaxSetupCorps> sc{
          static_cast<std::int16_t>(corps[0]),
          static_cast<std::int16_t>(corps[1]),
      };
      std::sort(sc.begin(), sc.end());
      d.setup_corps[at(opp)] = sc;
    }

    std::array<std::int16_t, kMaxSetupDeal> deal{};
    deal.fill(-1);
    int dn = 0;
    for (int i = 0; i < kMaxSetupDeal; ++i) {
      const int c = pop_one();
      if (c >= 0) deal[at(dn++)] = static_cast<std::int16_t>(c);
    }
    std::sort(deal.begin(), deal.begin() + dn);
    d.setup_deal[at(opp)] = deal;

    const bool opp_picked_corp =
        (d.setup_done[at(opp)] != 0) ||
        (d.current_player == opp && (d.phase == kPhaseSetupKeep || d.phase == kPhaseSetupPrelude));
    const bool opp_picked_keep =
        (d.setup_done[at(opp)] != 0) ||
        (d.current_player == opp && d.phase == kPhaseSetupPrelude);
    if (opp_picked_corp) {
      const int pick_idx = std::uniform_int_distribution<int>(0, 1)(rng);
      const int corp = d.setup_corps[at(opp)][at(pick_idx)];
      d.setup_corp_choice[at(opp)] = static_cast<std::int8_t>(corp);
      if (opp_picked_keep && corp >= 0 && corp < kNumCorporations && dn > 0) {
        const int card_cost = (corp == 0) ? 0 : 3;
        const int max_k = (card_cost == 0)
                              ? dn
                              : std::min<int>(dn, static_cast<int>(kCorps[corp].starting_mc) / card_cost);
        const int k = std::uniform_int_distribution<int>(0, max_k)(rng);
        std::vector<int> idxs(static_cast<std::size_t>(dn));
        for (int i = 0; i < dn; ++i) idxs[at(i)] = i;
        std::shuffle(idxs.begin(), idxs.end(), rng);
        idxs.resize(static_cast<std::size_t>(k));
        std::sort(idxs.begin(), idxs.end());
        for (int i = 0; i < k; ++i) {
          d.setup_kept[at(opp)][at(i)] = deal[at(idxs[at(i)])];
        }
        d.setup_kept_count[at(opp)] = static_cast<std::int8_t>(k);
      }
    }
  } else if (d.phase == kPhaseDraftPick) {
    int obs_pool_n = 0;
    int obs_kept_n = 0;
    for (int i = 0; i < kMaxDraftCards; ++i) {
      if (d.draft_pool[at(observer)][at(i)] >= 0) ++obs_pool_n;
      if (d.draft_kept[at(observer)][at(i)] >= 0) ++obs_kept_n;
    }
    const int pack_n = std::clamp(obs_pool_n + obs_kept_n, 0, kMaxDraftCards);
    const int done_opp = (d.draft_done[at(opp)] != 0) ? 1 : 0;
    const int kept_opp_n = std::min(pack_n, static_cast<int>(d.draft_round) + done_opp);
    const int pool_opp_n = std::max(0, pack_n - kept_opp_n);

    std::vector<int> pool_cards;
    for (int i = 0; i < pool_opp_n; ++i) {
      const int c = pop_one();
      if (c >= 0) pool_cards.push_back(c);
    }
    std::sort(pool_cards.begin(), pool_cards.end());
    for (int i = 0; i < static_cast<int>(pool_cards.size()) && i < kMaxDraftCards; ++i) {
      d.draft_pool[at(opp)][at(i)] = static_cast<std::int16_t>(pool_cards[at(i)]);
    }

    std::vector<int> kept_cards;
    for (int i = 0; i < kept_opp_n; ++i) {
      const int c = pop_one();
      if (c >= 0) kept_cards.push_back(c);
    }
    std::sort(kept_cards.begin(), kept_cards.end());
    for (int i = 0; i < static_cast<int>(kept_cards.size()) && i < kMaxDraftCards; ++i) {
      d.draft_kept[at(opp)][at(i)] = static_cast<std::int16_t>(kept_cards[at(i)]);
    }
  } else if (in_buy && d.draft_done[at(opp)] == 0) {
    const int rem_left = static_cast<int>(rem_pool.size() - cursor);
    const int opp_unbought = std::clamp(
        rem_left - need_unknown_discard - static_cast<int>(d.deck_size) -
            static_cast<int>(d.draw_peek_count[at(opp)]),
        0, kMaxDraftCards);
    int already_bought = 0;
    if (mem_.research_active) {
      const int opp_mc = static_cast<int>(d.res[at(opp)][kStdMC]) +
                         (d.corp_of[at(opp)] == 3 ? static_cast<int>(d.res[at(opp)][kStdHeat]) : 0);
      already_bought = std::clamp(
          static_cast<int>(d.hand_count[at(opp)]) - mem_.research_hand_before[at(opp)],
          0, std::min<int>({static_cast<int>(d.hand_count[at(opp)]),
                            kMaxDraftCards - opp_unbought, opp_mc / 3}));
    }
    std::vector<int> kept_cards;
    for (int i = 0; i < opp_unbought; ++i) {
      const int c = pop_one();
      if (c >= 0) kept_cards.push_back(c);
    }
    for (int i = 0; i < already_bought && i < static_cast<int>(opp_unknown.size()); ++i) {
      kept_cards.push_back(opp_unknown[at(i)]);
    }
    for (int i = static_cast<int>(opp_unknown.size());
         static_cast<int>(kept_cards.size()) < opp_unbought + already_bought &&
         i - static_cast<int>(opp_unknown.size()) < static_cast<int>(u.known_opp_cards.size());
         ++i) {
      kept_cards.push_back(u.known_opp_cards[at(i - static_cast<int>(opp_unknown.size()))]);
    }
    std::sort(kept_cards.begin(), kept_cards.end());
    for (int i = 0; i < static_cast<int>(kept_cards.size()) && i < kMaxDraftCards; ++i) {
      d.draft_kept[at(opp)][at(i)] = static_cast<std::int16_t>(kept_cards[at(i)]);
    }
  }

  for (int i = 0; i < d.draw_peek_count[at(opp)] && i < kMaxPeekCards; ++i) {
    const int c = pop_one();
    if (c >= 0) d.draw_peek[at(opp)][at(i)] = static_cast<std::int16_t>(c);
  }

  // 3. Rebuild discard pile.
  d.discard.fill(0);
  for (int c : u.known_discard_cards) d.discard[at(c)] = 1;
  for (int i = 0; i < need_unknown_discard; ++i) {
    const int c = pop_one();
    if (c >= 0) d.discard[at(c)] = 1;
  }

  // 4. Rebuild deck.
  d.deck.fill(-1);
  const int ds = std::min<int>(d.deck_size, static_cast<int>(rem_pool.size() - cursor));
  for (int i = 0; i < ds; ++i) {
    d.deck[at(i)] = static_cast<std::int16_t>(rem_pool[cursor++]);
  }

  // 5. Rebuild prelude slots (prelude_deal[opp], prelude_hand[opp], prelude_peek[opp], prelude_deck).
  d.prelude_deck.fill(-1);
  if (d.opt_prelude != 0) {
    std::array<std::uint8_t, kNumPreludes> pre_acc{};
    auto mark_pre = [&](int pid) {
      if (pid >= 0 && pid < kNumPreludes) pre_acc[at(pid)] = 1;
    };
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int i = 0; i < d.played_prelude_count[at(p)] && i < kMaxPreludeHand; ++i) {
        mark_pre(d.played_preludes[at(p)][at(i)]);
      }
    }
    for (int i = 0; i < kMaxPreludeDeal; ++i) mark_pre(d.prelude_deal[at(observer)][at(i)]);
    for (int i = 0; i < kMaxPreludeHand; ++i) mark_pre(d.prelude_hand[at(observer)][at(i)]);
    for (int i = 0; i < kMaxPreludePeek; ++i) mark_pre(d.prelude_peek[at(observer)][at(i)]);

    std::vector<int> pre_pool;
    pre_pool.reserve(kNumPreludes);
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (pre_acc[at(pid)] == 0) pre_pool.push_back(pid);
    }
    std::shuffle(pre_pool.begin(), pre_pool.end(), rng);
    std::size_t pcur = 0;

    if (in_setup && d.opt_beginner_corp == 0) {
      std::array<std::int8_t, kMaxPreludeDeal> pdeal{};
      pdeal.fill(-1);
      int pdn = 0;
      for (int i = 0; i < kMaxPreludeDeal && pcur < pre_pool.size(); ++i) {
        pdeal[at(pdn++)] = static_cast<std::int8_t>(pre_pool[pcur++]);
      }
      std::sort(pdeal.begin(), pdeal.begin() + pdn);
      d.prelude_deal[at(opp)] = pdeal;
      if (d.setup_done[at(opp)] != 0 && pdn >= 2) {
        std::vector<int> idxs(static_cast<std::size_t>(pdn));
        for (int i = 0; i < pdn; ++i) idxs[at(i)] = i;
        std::shuffle(idxs.begin(), idxs.end(), rng);
        idxs.resize(2);
        std::sort(idxs.begin(), idxs.end());
        d.prelude_hand[at(opp)][0] = pdeal[at(idxs[0])];
        d.prelude_hand[at(opp)][1] = pdeal[at(idxs[1])];
      } else if (d.current_player == opp && d.phase == kPhaseSetupPrelude && pdn >= 2) {
        const int picked = std::uniform_int_distribution<int>(0, 1)(rng);
        if (picked == 1) {
          const int pick_i = std::uniform_int_distribution<int>(0, pdn - 2)(rng);
          d.prelude_hand[at(opp)][0] = pdeal[at(pick_i)];
        }
      }
    } else if (!in_setup && d.opt_beginner_corp == 0) {
      int opp_pre_hand_n = 0;
      if (mem_.prelude_hand_tracked) {
        opp_pre_hand_n = std::clamp(2 - mem_.preludes_used_from_hand[at(opp)], 0, 2);
      } else if (d.phase == kPhasePlayPrelude || (d.action_step == 2 && d.op_top > 0)) {
        if (opp != d.first_player && d.current_player == d.first_player) {
          opp_pre_hand_n = 2;
        } else if (d.current_player == opp) {
          const int base_rem = std::max(0, 2 - static_cast<int>(d.played_prelude_count[at(opp)]));
          opp_pre_hand_n = (d.phase == kPhasePlayPrelude) ? std::max(1, base_rem) : base_rem;
          opp_pre_hand_n = std::min(2, opp_pre_hand_n);
        }
      }
      std::vector<int> ph;
      for (int i = 0; i < opp_pre_hand_n && pcur < pre_pool.size(); ++i) {
        ph.push_back(pre_pool[pcur++]);
      }
      std::sort(ph.begin(), ph.end());
      for (int i = 0; i < static_cast<int>(ph.size()) && i < kMaxPreludeHand; ++i) {
        d.prelude_hand[at(opp)][at(i)] = static_cast<std::int8_t>(ph[at(i)]);
      }
      if (d.phase == kPhaseSelectCardRes && st->has_pending_op() &&
          st->top_op().kind == PendingOpKind::kValleyTrustPick && st->top_op().player == opp) {
        const int avail_peek = std::max(
            0, static_cast<int>(pre_pool.size() - pcur) - static_cast<int>(d.prelude_deck_size));
        const int peek_n = std::min<int>(kMaxPreludePeek, avail_peek);
        for (int i = 0; i < peek_n && pcur < pre_pool.size(); ++i) {
          d.prelude_peek[at(opp)][at(i)] = static_cast<std::int8_t>(pre_pool[pcur++]);
        }
      }
    }

    const int pds = std::min<int>(d.prelude_deck_size, static_cast<int>(pre_pool.size() - pcur));
    for (int i = 0; i < pds; ++i) {
      d.prelude_deck[at(i)] = static_cast<std::int8_t>(pre_pool[pcur++]);
    }
  }
}

void TMBeliefTracker::get_opp_suspect_cards(const TMState& masked_state, int observer,
                                            std::vector<SuspectCardInfo>* out) const {
  if (!out) return;
  out->clear();
  if (observer < 0 || observer >= kNumPlayers) return;
  const int opp = 1 - observer;
  const auto& d = masked_state.data;
  const UnseenPool u = collect_unseen_pool(masked_state, observer, /*by_viz=*/false, &mem_);

  std::array<float, kNumProjectCards> max_prob{};
  std::array<int, kNumProjectCards> min_age{};
  min_age.fill(999);

  for (int c : u.known_opp_cards) {
    max_prob[at(c)] = 1.0f;
    min_age[at(c)] = 0;
  }
  for (const auto& ch : mem_.cohorts[at(opp)]) {
    if (ch.rem_m <= 0 || ch.rem_k <= 0) continue;
    const float p = std::clamp(static_cast<float>(ch.rem_k) / static_cast<float>(ch.rem_m), 0.0f, 1.0f);
    if (p < 0.25f) continue;
    const int age = std::max(0, static_cast<int>(d.gen) - static_cast<int>(ch.gen));
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (ch.cards[at(c)] != 0 && u.in_pool[at(c)] != 0) {
        if (p > max_prob[at(c)]) {
          max_prob[at(c)] = p;
          min_age[at(c)] = age;
        }
      }
    }
  }

  for (int c = 0; c < kNumProjectCards; ++c) {
    if (max_prob[at(c)] < 0.25f) continue;
    SuspectCardInfo info;
    info.card_id = c;
    info.prob = max_prob[at(c)];
    info.age_gens = (min_age[at(c)] == 999) ? 0 : min_age[at(c)];
    info.known_exact = info.prob >= 0.999f;
    info.req_met_now = check_card_req(d, opp, c);
    info.req_steps_away = card_req_steps_away(d, opp, c);
    info.can_play_now = info.req_met_now && can_afford_card(masked_state, opp, c);
    info.threat_plant = is_plant_threat_card(c);
    info.threat_attack = is_attack_threat_card(c);
    info.threat_tile = kCards[c].places_city || kCards[c].places_greenery ||
                       kCards[c].places_special_tile || kCards[c].delta_ocean > 0;
    info.threat_mult = is_multiplier_card(c);
    info.threat_clock = kCards[c].delta_temp > 0 || kCards[c].delta_oxy > 0 || kCards[c].delta_ocean > 0;
    out->push_back(info);
  }

  std::sort(out->begin(), out->end(), [](const SuspectCardInfo& a, const SuspectCardInfo& b) {
    if (a.prob != b.prob) return a.prob > b.prob;
    return a.card_id < b.card_id;
  });
  if (static_cast<int>(out->size()) > kMaxSuspectCards) {
    out->resize(static_cast<std::size_t>(kMaxSuspectCards));
  }
}

void TMBeliefTracker::get_unseen_pool_summary(const TMState& masked_state, int observer,
                                             UnseenPoolSummary* out) const {
  if (!out) return;
  *out = UnseenPoolSummary{};
  const auto& d = masked_state.data;
  const UnseenPool u = collect_unseen_pool(masked_state, observer, /*by_viz=*/false, &mem_);

  out->unseen_total_size = static_cast<int>(u.pool.size());
  out->unseen_deck_size = static_cast<int>(d.deck_size);
  out->known_discard_size = static_cast<int>(u.known_discard_cards.size());

  for (int c : u.pool) {
    const auto& card = kCards[c];
    if (card.type == TMCardType::kEvent) ++out->unseen_events;
    else if (card.type == TMCardType::kActive) ++out->unseen_active;
    else ++out->unseen_automated;

    if (card.delta_temp > 0) ++out->unseen_temp_cards;
    if (card.delta_oxy > 0) ++out->unseen_oxy_cards;
    if (card.delta_ocean > 0) ++out->unseen_ocean_cards;
    if (card.places_city) ++out->unseen_city_cards;
    if (is_plant_threat_card(c)) ++out->unseen_plant_attack_cards;
    if (card.tag_counts[kTagSpace] > 0 && card.cost >= 20) ++out->unseen_high_space_cards;

    for (int t = 0; t < kNumTags; ++t) {
      out->unseen_tag_counts[at(t)] += static_cast<int>(card.tag_counts[at(t)]);
    }
  }
  const float denom = static_cast<float>(std::max(1, out->unseen_total_size));
  for (int t = 0; t < kNumTags; ++t) {
    out->unseen_tag_density[at(t)] = static_cast<float>(out->unseen_tag_counts[at(t)]) / denom;
  }
}

void TMBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                       int perspective_player,
                                       const IBeliefTracker* tracker,
                                       std::vector<float>* out) const {
  out->assign(at(kFeatureDim), 0.0f);
  float* base = out->data();

  const auto& st = checked_cast<TMState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;

  TMBeliefTracker fallback_tracker;
  const auto* tr = dynamic_cast<const TMBeliefTracker*>(tracker);
  const auto& mem = (tr ? tr : &fallback_tracker)->memory();

  const UnseenPool u = collect_unseen_pool(st, me, /*by_viz=*/false, &mem);
  UnseenPoolSummary pool_sum;
  (tr ? tr : &fallback_tracker)->get_unseen_pool_summary(st, me, &pool_sum);

  std::array<float, kNumProjectCards> card_cohort_prob{};
  std::array<float, kNumProjectCards> card_cohort_age{};
  std::array<std::uint8_t, kNumProjectCards> card_in_cohort{};
  if (opp >= 0 && opp < kNumPlayers) {
    for (const auto& ch : mem.cohorts[at(opp)]) {
      if (ch.rem_m <= 0 || ch.rem_k <= 0) continue;
      const float p = std::clamp(static_cast<float>(ch.rem_k) / static_cast<float>(ch.rem_m), 0.0f, 1.0f);
      const float age = static_cast<float>(std::max(0, static_cast<int>(d.gen) - static_cast<int>(ch.gen))) / 12.0f;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (ch.cards[at(c)] != 0 && u.in_pool[at(c)] != 0) {
          card_in_cohort[at(c)] = 1;
          if (p > card_cohort_prob[at(c)]) {
            card_cohort_prob[at(c)] = p;
            card_cohort_age[at(c)] = age;
          }
        }
      }
    }
  }

  for (int c = 0; c < kNumProjectCards; ++c) {
    float* f = base + static_cast<std::size_t>(c) * kTokenDim;
    const auto& card = kCards[c];
    f[0] = u.active[at(c)] ? 1.0f : 0.0f;
    f[1] = u.in_pool[at(c)] ? 1.0f : 0.0f;
    f[2] = u.in_my_hand_or_peek[at(c)] ? 1.0f : 0.0f;
    f[3] = (d.played_by[at(c)] == me) ? 1.0f : 0.0f;
    f[4] = (d.played_by[at(c)] == opp) ? 1.0f : 0.0f;
    f[5] = u.in_known_discard[at(c)] ? 1.0f : 0.0f;
    f[6] = u.in_known_opp[at(c)] ? 1.0f : 0.0f;
    f[7] = card_in_cohort[at(c)] ? 1.0f : 0.0f;
    f[8] = card_cohort_prob[at(c)];
    f[9] = card_cohort_age[at(c)];

    if (card.type == TMCardType::kAutomated) f[10] = 1.0f;
    else if (card.type == TMCardType::kActive) f[11] = 1.0f;
    else f[12] = 1.0f;

    const int disc = (opp >= 0 && opp < kNumPlayers) ? compute_card_discount(d, opp, c) : 0;
    const int eff_cost = std::max(0, static_cast<int>(card.cost) - disc);
    f[13] = static_cast<float>(card.cost) / 40.0f;
    f[14] = static_cast<float>(eff_cost) / 40.0f;
    f[15] = (opp >= 0 && opp < kNumPlayers && can_afford_card(st, opp, c)) ? 1.0f : 0.0f;

    for (int t = 0; t < kNumTags; ++t) {
      f[16 + t] = static_cast<float>(card.tag_counts[at(t)]);
    }
    f[28] = (card.req.type != TMReqType::kReqNone) ? 1.0f : 0.0f;
    f[29] = (opp >= 0 && opp < kNumPlayers && check_card_req(d, opp, c)) ? 1.0f : 0.0f;
    f[30] = (opp >= 0 && opp < kNumPlayers)
                ? std::min(1.5f, static_cast<float>(card_req_steps_away(d, opp, c)) / 10.0f)
                : 0.0f;

    for (int r = 0; r < kNumStdRes; ++r) {
      f[31 + r] = static_cast<float>(card.delta_prod[at(r)]) / 4.0f;
      f[37 + r] = static_cast<float>(card.delta_res[at(r)]) / 8.0f;
    }
    f[43] = static_cast<float>(card.delta_tr) / 3.0f;
    f[44] = static_cast<float>(card.delta_temp) / 3.0f;
    f[45] = static_cast<float>(card.delta_oxy) / 3.0f;
    f[46] = static_cast<float>(card.delta_ocean) / 3.0f;
    f[47] = static_cast<float>(card.draw_cards) / 4.0f;
    f[48] = card.has_action ? 1.0f : 0.0f;
    f[49] = (card.vp.type == TMVpType::kVpStatic) ? static_cast<float>(card.vp.value) / 5.0f : 0.0f;
    f[50] = is_multiplier_card(c) ? 1.0f : 0.0f;
    f[51] = is_plant_threat_card(c) ? 1.0f : 0.0f;
    f[52] = is_attack_threat_card(c) ? 1.0f : 0.0f;
    f[53] = (card.places_city || card.places_greenery || card.places_special_tile) ? 1.0f : 0.0f;
    f[54] = static_cast<float>(disc) / 5.0f;

    int syn = 0;
    if (opp >= 0 && opp < kNumPlayers) {
      for (int t = 0; t < kTagEvent; ++t) {
        if (card.tag_counts[at(t)] > 0) syn += std::min<int>(3, d.tags[at(opp)][at(t)]);
      }
    }
    f[55] = std::min(2.0f, static_cast<float>(syn) / 5.0f);
    f[56] = card.is_corporate_era ? 1.0f : 0.0f;
    f[57] = card.is_prelude_card ? 1.0f : 0.0f;
  }

  // Context token 0 (idx 215): Global clock, map, options & unseen pool summary
  {
    float* g = base + static_cast<std::size_t>(kCardTokens + 0) * kTokenDim;
    const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
    const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
    const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
    const float sum_heat_prod = static_cast<float>(d.prod[0][kStdHeat] + d.prod[1][kStdHeat]);
    const float sum_plant_prod = static_cast<float>(d.prod[0][kStdPlant] + d.prod[1][kStdPlant]);
    const float est_gens_left = std::clamp(
        std::max(static_cast<float>(temp_left) / std::max(sum_heat_prod / 8.0f, 0.8f),
                 static_cast<float>(oxy_left + ocean_left) / std::max(sum_plant_prod / 8.0f + 1.0f, 1.2f)),
        0.5f, 14.0f);

    g[0] = static_cast<float>(d.gen) / 14.0f;
    g[1] = static_cast<float>(d.temp - kMinTemp) / 38.0f;
    g[2] = static_cast<float>(d.oxy) / 14.0f;
    g[3] = static_cast<float>(d.oceans) / 9.0f;
    g[4] = static_cast<float>(temp_left) / 19.0f;
    g[5] = static_cast<float>(oxy_left) / 14.0f;
    g[6] = static_cast<float>(ocean_left) / 9.0f;
    g[7] = est_gens_left / 14.0f;
    g[8] = static_cast<float>(d.deck_size) / static_cast<float>(kNumProjectCards);
    g[9] = static_cast<float>(d.discard_size) / static_cast<float>(kNumProjectCards);
    g[10] = static_cast<float>(pool_sum.unseen_total_size) / static_cast<float>(kNumProjectCards);
    g[11] = static_cast<float>(pool_sum.known_discard_size) / static_cast<float>(kNumProjectCards);
    g[12] = static_cast<float>(mem.reshuffle_count) / 4.0f;
    if (d.phase >= 0 && d.phase < 18) g[13 + d.phase] = 1.0f;
    for (int t = 0; t < kNumTags; ++t) g[31 + t] = pool_sum.unseen_tag_density[at(t)];
    g[43] = static_cast<float>(pool_sum.unseen_events) / 100.0f;
    g[44] = static_cast<float>(pool_sum.unseen_active) / 100.0f;
    g[45] = static_cast<float>(pool_sum.unseen_temp_cards) / 40.0f;
    g[46] = static_cast<float>(pool_sum.unseen_oxy_cards) / 40.0f;
    g[47] = static_cast<float>(pool_sum.unseen_ocean_cards) / 40.0f;
    g[48] = static_cast<float>(pool_sum.unseen_city_cards) / 30.0f;
    g[49] = static_cast<float>(pool_sum.unseen_plant_attack_cards) / 20.0f;
    g[50] = static_cast<float>(pool_sum.unseen_high_space_cards) / 30.0f;
    g[51] = static_cast<float>(d.milestones_claimed_count) / 3.0f;
    g[52] = static_cast<float>(d.awards_funded_count) / 3.0f;
    g[53] = d.opt_corporate_era ? 1.0f : 0.0f;
    g[54] = d.opt_draft ? 1.0f : 0.0f;
    if (d.map_id >= 0 && d.map_id < kNumMaps) g[55 + d.map_id] = 1.0f;
    g[59] = d.opt_prelude ? 1.0f : 0.0f;
    g[60] = static_cast<float>(d.prelude_deck_size) / static_cast<float>(kNumPreludes);
  }

  // Context tokens 1..2 (idx 209..210): me and opp macro state
  auto write_player_ctx = [&](int tok_idx, int p) {
    if (p < 0 || p >= kNumPlayers) return;
    float* pf = base + static_cast<std::size_t>(tok_idx) * kTokenDim;
    pf[0] = static_cast<float>(d.tr[at(p)]) / 60.0f;
    for (int r = 0; r < kNumStdRes; ++r) {
      pf[1 + r] = static_cast<float>(d.res[at(p)][at(r)]) / (r == kStdMC ? 50.0f : 15.0f);
      pf[7 + r] = static_cast<float>(d.prod[at(p)][at(r)]) / (r == kStdMC ? 20.0f : 8.0f);
    }
    for (int t = 0; t < kNumTags; ++t) {
      pf[13 + t] = static_cast<float>(d.tags[at(p)][at(t)]) / 10.0f;
    }
    pf[25] = static_cast<float>(d.hand_count[at(p)]) / 15.0f;
    pf[26] = static_cast<float>(d.event_count[at(p)]) / 15.0f;
    pf[27] = d.passed[at(p)] ? 1.0f : 0.0f;
    if (d.corp_of[at(p)] >= 0 && d.corp_of[at(p)] < kNumCorporations) {
      pf[28 + d.corp_of[at(p)]] = 1.0f;
    }
    pf[46] = static_cast<float>(st.compute_vp_breakdown(p).total()) / 120.0f;
    if (p == opp) {
      const int unk = std::max(0, static_cast<int>(d.hand_count[at(opp)]) - static_cast<int>(u.known_opp_cards.size()));
      pf[47] = static_cast<float>(unk) / 15.0f;
      pf[48] = static_cast<float>(u.known_opp_cards.size()) / 15.0f;
    }
    pf[49] = (d.first_player == p) ? 1.0f : 0.0f;
    pf[50] = d.terraformed_this_gen[at(p)] ? 1.0f : 0.0f;
    pf[51] = static_cast<float>(d.played_prelude_count[at(p)]) / 3.0f;
  };
  write_player_ctx(kCardTokens + 1, me);
  write_player_ctx(kCardTokens + 2, opp);

  // Context tokens 3..10 (idx 211..218): opponent recent 8 generations behavior history
  if (opp >= 0 && opp < kNumPlayers) {
    for (int h = 0; h < kMaxHistoryGens; ++h) {
      float* hf = base + static_cast<std::size_t>(kCardTokens + 3 + h) * kTokenDim;
      const auto& rec = mem.behavior_history[at(opp)][at(h)];
      if (rec.valid == 0) continue;
      hf[0] = 1.0f;
      hf[1] = static_cast<float>(rec.gen) / 14.0f;
      hf[2] = static_cast<float>(rec.cards_bought) / 4.0f;
      hf[3] = static_cast<float>(rec.patents_sold) / 6.0f;
      hf[4] = static_cast<float>(rec.cards_played) / 8.0f;
      hf[5] = static_cast<float>(rec.cards_drawn) / 6.0f;
      hf[6] = static_cast<float>(rec.passed_mc) / 30.0f;
      hf[7] = static_cast<float>(rec.passed_steel) / 10.0f;
      hf[8] = static_cast<float>(rec.passed_titanium) / 10.0f;
      hf[9] = static_cast<float>(rec.passed_plants) / 12.0f;
      hf[10] = static_cast<float>(rec.passed_heat) / 12.0f;
      hf[11] = static_cast<float>(rec.milestones_claimed) / 2.0f;
      hf[12] = static_cast<float>(rec.awards_funded) / 2.0f;
      hf[13] = static_cast<float>(rec.terraform_steps) / 6.0f;
      hf[14] = (rec.passed_titanium >= 3) ? 1.0f : 0.0f;
      hf[15] = (rec.passed_plants >= 5) ? 1.0f : 0.0f;
      hf[16] = (rec.passed_mc >= 15) ? 1.0f : 0.0f;
      hf[17] = (rec.cards_bought >= 3) ? 1.0f : 0.0f;
    }

    // Context token 11 (idx 219): aggregate draft/discard/economic tells
    float* af = base + static_cast<std::size_t>(kCardTokens + 11) * kTokenDim;
    af[0] = static_cast<float>(mem.setup_kept_count[at(opp)]) / 10.0f;
    af[1] = (me >= 0 && me < kNumPlayers) ? static_cast<float>(mem.setup_kept_count[at(me)]) / 10.0f : 0.0f;
    af[2] = static_cast<float>(mem.total_cards_bought[at(opp)]) / 30.0f;
    af[3] = static_cast<float>(mem.total_patents_sold[at(opp)]) / 15.0f;
    af[4] = static_cast<float>(mem.total_blind_draws[at(opp)]) / 20.0f;
    af[5] = static_cast<float>(mem.total_blind_discards[at(opp)]) / 15.0f;
    af[6] = static_cast<float>(mem.total_cards_played[at(opp)]) / 40.0f;
    af[7] = static_cast<float>(mem.cohorts[at(opp)].size()) / 10.0f;
    af[8] = static_cast<float>(steel_value(d, opp)) / 4.0f;
    af[9] = static_cast<float>(titanium_value(d, opp)) / 5.0f;
    af[10] = static_cast<float>(st.greenery_plant_cost(opp)) / 8.0f;
    af[11] = has_protected_habitats(d, opp) ? 1.0f : 0.0f;

    int disc_all = 0, disc_space = 0, disc_earth = 0, disc_build = 0, disc_sci = 0, disc_pow = 0;
    const int opp_corp = d.corp_of[at(opp)];
    if (opp_corp >= 0 && opp_corp < kNumCorporations) {
      disc_earth += static_cast<int>(kCorps[opp_corp].discount_earth);
      disc_pow += static_cast<int>(kCorps[opp_corp].discount_power);
      disc_build += static_cast<int>(kCorps[opp_corp].discount_building);
      disc_sci += static_cast<int>(kCorps[opp_corp].discount_science);
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d.played_by[at(c)] != opp) continue;
      disc_all += static_cast<int>(kCards[c].discount_all);
      disc_space += static_cast<int>(kCards[c].discount_space);
      disc_earth += static_cast<int>(kCards[c].discount_earth);
      disc_build += static_cast<int>(kCards[c].discount_building);
      disc_sci += static_cast<int>(kCards[c].discount_science);
      disc_pow += static_cast<int>(kCards[c].discount_power);
    }
    af[12] = static_cast<float>(disc_all) / 4.0f;
    af[13] = static_cast<float>(disc_space) / 4.0f;
    af[14] = static_cast<float>(disc_earth) / 4.0f;
    af[15] = static_cast<float>(disc_build) / 4.0f;
    af[16] = static_cast<float>(disc_sci) / 4.0f;
    af[17] = static_cast<float>(disc_pow) / 4.0f;
  }

  // Context token 12 (idx 227): map_id, opt_prelude, played & known preludes
  {
    float* pf = base + static_cast<std::size_t>(kCardTokens + 12) * kTokenDim;
    auto is_valid_pre = [](int v) -> bool {
      return v >= 0 && v < kNumPreludes && v != TMState::kPlaceholderInt8;
    };
    if (me >= 0 && me < kNumPlayers) {
      for (int i = 0; i < kMaxPreludeDeal; ++i) {
        const int pid = d.prelude_deal[at(me)][at(i)];
        if (is_valid_pre(pid)) pf[pid] = 0.5f;
      }
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        const int pid = d.prelude_hand[at(me)][at(i)];
        if (is_valid_pre(pid)) pf[pid] = 0.5f;
      }
      for (int i = 0; i < kMaxPreludePeek; ++i) {
        const int pid = d.prelude_peek[at(me)][at(i)];
        if (is_valid_pre(pid)) pf[pid] = 0.5f;
      }
      for (int i = 0; i < d.played_prelude_count[at(me)] && i < kMaxPreludeHand; ++i) {
        const int pid = d.played_preludes[at(me)][at(i)];
        if (pid >= 0 && pid < kNumPreludes) pf[pid] = 1.0f;
      }
    }
    if (opp >= 0 && opp < kNumPlayers) {
      for (int i = 0; i < d.played_prelude_count[at(opp)] && i < kMaxPreludeHand; ++i) {
        const int pid = d.played_preludes[at(opp)][at(i)];
        if (pid >= 0 && pid < kNumPreludes) pf[pid] = -1.0f;
      }
    }
    if (d.map_id >= 0 && d.map_id < kNumMaps) pf[35 + d.map_id] = 1.0f;
    pf[39] = d.opt_prelude ? 1.0f : 0.0f;
    pf[40] = static_cast<float>(d.prelude_deck_size) / static_cast<float>(kNumPreludes);
    if (me >= 0 && me < kNumPlayers) {
      pf[41] = static_cast<float>(d.played_prelude_count[at(me)]) / 3.0f;
    }
    if (opp >= 0 && opp < kNumPlayers) {
      pf[42] = static_cast<float>(d.played_prelude_count[at(opp)]) / 3.0f;
    }
  }
}

void TMBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                     std::vector<std::vector<int>>* out_hand_counts,
                                     std::vector<int>* out_remaining,
                                     std::vector<int>* out_alive) const {
  const auto& st = checked_cast<TMState>(truth_state);
  const auto& d = st.data;
  const int opp = 1 - observer;
  const UnseenPool u = collect_unseen_pool(st, observer, /*by_viz=*/true, /*mem=*/nullptr);

  out_hand_counts->assign(1, std::vector<int>(at(kNumProjectCards), 0));
  int held = 0;
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (opp >= 0 && opp < kNumPlayers && d.hand[at(opp)][at(c)] == 1 && u.in_pool[at(c)] == 1) {
      (*out_hand_counts)[0][at(c)] = 1;
      ++held;
    }
  }
  out_remaining->assign(at(kNumProjectCards), 0);
  for (int c : u.pool) (*out_remaining)[at(c)] = 1;
  out_alive->assign(1, held > 0 ? 1 : 0);
}

}  // namespace board_ai::terraformingmars
