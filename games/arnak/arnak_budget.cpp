#include "games/arnak/arnak_budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "games/arnak/arnak_belief.h"
#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_rules.h"

namespace board_ai::arnak {
namespace {

constexpr int kResCoin = static_cast<int>(Resource::kCoin);
constexpr int kResComp = static_cast<int>(Resource::kCompass);
constexpr int kResTab = static_cast<int>(Resource::kTablet);
constexpr int kResArr = static_cast<int>(Resource::kArrowhead);
constexpr int kResJew = static_cast<int>(Resource::kJewel);

inline float res_value_weight(int r) noexcept {
  switch (r) {
    case kResCoin: return 0.7f;
    case kResComp: return 0.85f;
    case kResTab: return 1.1f;
    case kResArr: return 1.6f;
    case kResJew: return 2.4f;
    default: return 0.0f;
  }
}

struct VirtualPool {
  int p = 0;
  const ArnakStateData* s = nullptr;
  const ArnakBeliefTracker* tracker = nullptr;
  TempleId temple = TempleId::kBird;

  std::array<int, kNumResources> res{};
  int free_workers = 0;
  int supply_idols = 0;
  int empty_idol_slots = 0;

  std::array<bool, kNumCardInstances> card_in_hand{};
  std::array<bool, kNumCardInstances> card_free{};
  std::vector<int> visible_hand_cids{};
  int unknown_hand_count = 0;

  std::array<bool, kMaxOwnedAssistants> asst_free{};
  std::array<bool, kNumGuardians> boon_free{};
  std::array<int, kNumTravelIcons> opp_expected_travel{};

  int remaining_main_actions = 0;
  int remaining_draws = 0;
  bool free_actions_ok = false;
  int pass_alt_used = 0;

  int avail_hand_cards() const noexcept {
    int cnt = unknown_hand_count;
    for (int cid : visible_hand_cids) {
      if (card_free[static_cast<std::size_t>(cid)]) ++cnt;
    }
    return cnt;
  }

  bool has_res(const ResourceVec& cost, int extra_coins = 0, int extra_comps = 0) const noexcept {
    for (int r = 0; r < kNumResources; ++r) {
      int need = cost[static_cast<std::size_t>(r)];
      if (r == kResCoin) need += extra_coins;
      if (r == kResComp) need += extra_comps;
      if (res[static_cast<std::size_t>(r)] < need) return false;
    }
    return true;
  }

  void spend_res(const ResourceVec& cost, int extra_coins = 0, int extra_comps = 0) noexcept {
    for (int r = 0; r < kNumResources; ++r) {
      int need = cost[static_cast<std::size_t>(r)];
      if (r == kResCoin) need += extra_coins;
      if (r == kResComp) need += extra_comps;
      res[static_cast<std::size_t>(r)] = std::max(0, res[static_cast<std::size_t>(r)] - need);
    }
  }

  void add_res(const ResourceVec& gain) noexcept {
    for (int r = 0; r < kNumResources; ++r) {
      res[static_cast<std::size_t>(r)] += std::max<int>(0, gain[static_cast<std::size_t>(r)]);
    }
  }
};

struct TravelCand {
  enum Kind : std::uint8_t { kBoon = 0, kCard = 1, kAsst = 2, kOppExp = 3 };
  Kind kind = kCard;
  int id = -1;       // cid, asst_slot, boon_slot, or travel_icon
  TravelVec vec{};
  float opp_cost = 0.0f;
};

float hand_card_fodder_cost(int cid) noexcept {
  const auto& spec = card_instance_spec(cid);
  if (spec.kind == CardKind::kFear) return 0.1f;
  float cost = 0.6f + 0.3f * static_cast<float>(spec.vp);
  if (spec.has_free_effect) cost += 1.2f;
  if (spec.has_main_effect) cost += 1.6f;
  if (spec.has_pass_alt_effect) cost += 0.8f;
  return cost;
}

bool solve_travel(VirtualPool& pool, bool commit, const TravelVec& raw_req, int reserved_coins,
                  int exclude_cid, bool reserve_fodder_after) noexcept {
  int need[4] = {std::max<int>(0, raw_req[0]), std::max<int>(0, raw_req[1]),
                 std::max<int>(0, raw_req[2]), std::max<int>(0, raw_req[3])};
  const int total_need = need[0] + need[1] + need[2] + need[3];
  if (total_need == 0) {
    if (!reserve_fodder_after) return true;
    const int excl_free =
        (exclude_cid >= 0 && exclude_cid < kNumCardInstances &&
         pool.card_free[static_cast<std::size_t>(exclude_cid)])
            ? 1
            : 0;
    return (pool.avail_hand_cards() - excl_free) >= 1;
  }

  std::vector<TravelCand> cands;
  cands.reserve(24);
  const auto& gspecs = guardians();
  const int gcnt = std::clamp<int>(pool.s->player_guardian_count[pool.p], 0, kNumGuardians);
  for (int i = 0; i < gcnt; ++i) {
    if (!pool.boon_free[static_cast<std::size_t>(i)]) continue;
    const int gid = pool.s->player_guardian_boon_used[pool.p][i] == 0
                        ? pool.s->player_guardians[pool.p][i]
                        : -1;
    if (gid < 0 || gid >= kNumGuardians) continue;
    const auto boon = gspecs[static_cast<std::size_t>(gid)].boon;
    TravelVec tv{};
    if (boon == GuardianBoon::kTravelPlane ||
        (pool.s->ocarina_active[pool.p] != 0 &&
         (boon == GuardianBoon::kTravelBoat || boon == GuardianBoon::kTravelCar))) {
      tv[3] = 1;
    } else if (boon == GuardianBoon::kTravelBoat) tv[2] = 1;
    else if (boon == GuardianBoon::kTravelCar) tv[1] = 1;
    else continue;
    cands.push_back({TravelCand::kBoon, i, tv, 0.25f});
  }

  const auto& aspecs = assistants();
  const int acnt = std::clamp<int>(pool.s->player_assistant_count[pool.p], 0, kMaxOwnedAssistants);
  for (int i = 0; i < acnt; ++i) {
    if (!pool.asst_free[static_cast<std::size_t>(i)]) continue;
    const int aid = pool.s->player_assistants[pool.p][i];
    if (aid < 0 || aid >= kNumAssistants) continue;
    const auto& side = (pool.s->player_assistant_gold[pool.p][i] != 0)
                           ? aspecs[static_cast<std::size_t>(aid)].gold
                           : aspecs[static_cast<std::size_t>(aid)].silver;
    if (side.effect == AssistantEffect::kResOrTravel) {
      cands.push_back({TravelCand::kAsst, i, side.travel_alt, 0.9f});
    }
  }

  for (int cid : pool.visible_hand_cids) {
    if (cid == exclude_cid || !pool.card_free[static_cast<std::size_t>(cid)]) continue;
    const TravelVec tv = rules_internal::card_travel_value(*pool.s, pool.p, cid);
    if (tv[0] + tv[1] + tv[2] + tv[3] <= 0) continue;
    cands.push_back({TravelCand::kCard, cid, tv, hand_card_fodder_cost(cid)});
  }

  int opp_exp[4] = {pool.opp_expected_travel[0], pool.opp_expected_travel[1],
                    pool.opp_expected_travel[2], pool.opp_expected_travel[3]};
  int opp_unk_left = pool.unknown_hand_count;

  std::sort(cands.begin(), cands.end(), [](const TravelCand& a, const TravelCand& b) {
    return a.opp_cost < b.opp_cost;
  });

  std::vector<bool> used(cands.size(), false);
  int cards_used_from_hand = 0;
  auto pick_for_icon = [&](int req_t) -> bool {
    int best_idx = -1;
    int best_tier = 99;
    for (std::size_t i = 0; i < cands.size(); ++i) {
      if (used[i]) continue;
      for (int prov = req_t; prov < 4; ++prov) {
        if (cands[i].vec[static_cast<std::size_t>(prov)] <= 0) continue;
        if (req_t > 0 && prov != req_t && prov != 3) continue;
        if (prov < best_tier) {
          best_tier = prov;
          best_idx = static_cast<int>(i);
        }
        break;
      }
    }
    if (best_idx >= 0) {
      used[static_cast<std::size_t>(best_idx)] = true;
      if (cands[static_cast<std::size_t>(best_idx)].kind == TravelCand::kCard) {
        ++cards_used_from_hand;
      }
      return true;
    }
    // Try conservative opponent unknown hand expected travel.
    if (opp_unk_left > 0) {
      for (int prov = req_t; prov < 4; ++prov) {
        if (req_t > 0 && prov != req_t && prov != 3) continue;
        if (opp_exp[prov] > 0) {
          --opp_exp[prov];
          --opp_unk_left;
          ++cards_used_from_hand;
          return true;
        }
      }
    }
    return false;
  };

  int coins_spent = 0;
  for (int t = 3; t >= 0; --t) {
    while (need[t] > 0) {
      if (pick_for_icon(t)) {
        --need[t];
      } else if (pool.res[kResCoin] - reserved_coins - coins_spent >= 2) {
        coins_spent += 2;
        --need[t];
      } else {
        return false;
      }
    }
  }

  const int excl_free =
      (exclude_cid >= 0 && exclude_cid < kNumCardInstances &&
       pool.card_free[static_cast<std::size_t>(exclude_cid)])
          ? 1
          : 0;
  if (reserve_fodder_after && (pool.avail_hand_cards() - excl_free - cards_used_from_hand) < 1) {
    return false;
  }

  if (!commit) return true;

  pool.res[kResCoin] -= coins_spent;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    if (!used[i]) continue;
    const auto& c = cands[i];
    if (c.kind == TravelCand::kBoon) pool.boon_free[static_cast<std::size_t>(c.id)] = false;
    else if (c.kind == TravelCand::kAsst) pool.asst_free[static_cast<std::size_t>(c.id)] = false;
    else if (c.kind == TravelCand::kCard) pool.card_free[static_cast<std::size_t>(c.id)] = false;
  }
  for (int t = 0; t < 4; ++t) pool.opp_expected_travel[t] = opp_exp[t];
  pool.unknown_hand_count = opp_unk_left;
  return true;
}

bool consume_fodder_card(VirtualPool& pool, int exclude_cid) noexcept {
  int best_cid = -1;
  float best_cost = 1e9f;
  for (int cid : pool.visible_hand_cids) {
    if (cid == exclude_cid || !pool.card_free[static_cast<std::size_t>(cid)]) continue;
    const float c = hand_card_fodder_cost(cid);
    if (c < best_cost) {
      best_cost = c;
      best_cid = cid;
    }
  }
  if (best_cid >= 0) {
    pool.card_free[static_cast<std::size_t>(best_cid)] = false;
    return true;
  }
  if (pool.unknown_hand_count > 0) {
    --pool.unknown_hand_count;
    return true;
  }
  return false;
}

struct CardPlayMeta {
  ResourceVec cost{};
  ResourceVec gain{};
  int draws = 0;
  int fear_cost = 0;
  bool needs_fodder = false;
  bool needs_worker = false;
  bool has_site_overcome = false;
  float direct_vp = 0.0f;
  bool feasible = true;
};

CardPlayMeta eval_card_meta(const ArnakStateData& s, int p, int cid) noexcept {
  CardPlayMeta m{};
  const auto& spec = card_instance_spec(cid);
  if (spec.kind == CardKind::kFear || (!spec.has_free_effect && !spec.has_main_effect)) {
    m.feasible = false;
    return m;
  }
  if (spec.kind == CardKind::kArtifact) m.cost[kResTab] += 1;

  int placed_workers = 0;
  int guard_total = s.player_guardian_count[p];
  bool has_occ_guard = false;
  bool has_any_guard = false;
  bool has_disc_l1 = false;
  bool has_unocc_camp = false;
  for (int site = 0; site < kNumBoardSites; ++site) {
    if (s.site_occupant[site] == p) {
      ++placed_workers;
      if (s.site_guardian[site] >= 0) {
        ++guard_total;
        has_occ_guard = true;
      }
    }
    if (s.site_guardian[site] >= 0 && (s.site_occupant[site] == -1 || s.site_occupant[site] == p)) {
      has_any_guard = true;
    }
    if (site >= kL1SiteFirst && site < kL2SiteFirst && s.site_discovered[site] != 0) {
      has_disc_l1 = true;
    }
    if (site < kNumCampsites && s.site_occupant[site] == -1) has_unocc_camp = true;
  }

  switch (spec.design_id) {
    case 0:
    case 1: m.gain[kResCoin] = 1; break;
    case 2:
    case 3: m.gain[kResComp] = 1; break;
    case 5: m.cost[kResComp] += 1; m.gain[kResTab] = 1; m.gain[kResArr] = 1; break;
    case 6: m.gain[kResComp] = static_cast<std::int8_t>(std::min(3, guard_total)); break;
    case 7:
    case 14: m.gain[kResCoin] = 1; m.gain[kResComp] = 1; break;
    case 8: m.cost[kResComp] += 1; m.gain[kResJew] = 1; break;
    case 9:
    case 21: m.gain[kResCoin] = 2; break;
    case 10: m.gain[kResComp] = 1; m.needs_worker = true; m.direct_vp = 2.0f; break;
    case 11:
      m.gain[kResComp] = static_cast<std::int8_t>(
          std::min(3, static_cast<int>(s.supply_idols[p]) + static_cast<int>(s.idol_slots_used[p])));
      break;
    case 12: m.gain[kResComp] = 1; m.direct_vp = 1.5f; break;
    case 13: m.direct_vp = 1.8f; m.feasible = (s.item_deck_count > 0); break;
    case 15: m.needs_worker = true; m.direct_vp = 3.0f; break;
    case 16:
      m.gain[kResCoin] = 1;
      m.gain[kResComp] = static_cast<std::int8_t>(placed_workers);
      break;
    case 17:
    case 65: m.gain[kResTab] = 2; break;
    case 18: m.gain[kResTab] = 1; m.direct_vp = 0.8f; break;
    case 19: m.gain[kResComp] = 1; m.direct_vp = 0.8f; break;
    case 20: m.needs_fodder = true; m.gain[kResJew] = 1; break;
    case 22: m.draws = 1; m.gain[kResCoin] = 1; m.gain[kResComp] = 1; m.direct_vp = 0.8f; break;
    case 23: m.direct_vp = 2.0f; m.feasible = (s.artifact_deck_count > 0); break;
    case 24:
      m.feasible = (placed_workers > 0);
      m.direct_vp = 2.0f;
      break;
    case 25: m.needs_fodder = true; m.draws = 2; m.direct_vp = 1.2f; break;
    case 26:
    case 27: m.gain[kResComp] = 2; break;
    case 28: m.gain[kResComp] = 2; m.direct_vp = 0.8f; break;
    case 29: m.feasible = has_disc_l1; m.direct_vp = 2.2f; break;
    case 30: m.gain[kResComp] = 3; break;
    case 31: m.draws = 2; m.direct_vp = 1.5f; break;
    case 32:
    case 33: m.draws = 1; m.needs_worker = true; m.direct_vp = 2.2f; break;
    case 34: m.direct_vp = 1.8f; break;
    case 35: m.gain[kResCoin] = 1; m.draws = 1; m.direct_vp = 0.8f; break;
    case 36: m.gain[kResComp] = 1; m.gain[kResTab] = 1; m.direct_vp = 0.5f; break;
    case 37:
      m.cost[kResComp] += 1;
      m.feasible = has_occ_guard;
      m.has_site_overcome = true;
      m.direct_vp = 5.5f;
      break;
    case 38: m.needs_fodder = true; m.draws = 1; m.direct_vp = 1.2f; break;
    case 39: m.direct_vp = 2.5f; break;
    case 40: m.draws = 3; m.direct_vp = 2.2f; break;
    case 41: m.needs_worker = true; m.direct_vp = 3.2f; break;
    case 42: m.direct_vp = 2.5f; break;
    case 43: m.feasible = has_any_guard; m.has_site_overcome = true; m.direct_vp = 5.0f; break;
    case 44: m.direct_vp = 3.5f; break;
    case 45:
      m.cost[kResComp] += 1;
      m.feasible = (s.l2_site_deck_count > 0);
      m.direct_vp = 2.8f;
      break;
    case 46: m.feasible = (placed_workers > 0); m.direct_vp = 2.2f; break;
    case 47: m.direct_vp = 1.5f; break;
    case 48: m.cost[kResCoin] += 1; m.direct_vp = 2.5f; break;
    case 49: m.feasible = has_occ_guard; m.has_site_overcome = true; m.direct_vp = 5.5f; break;
    case 50: m.feasible = (s.l1_site_deck_count > 0); m.direct_vp = 2.0f; break;
    case 51: m.fear_cost = 1; m.gain[kResArr] = 2; break;
    case 52: m.direct_vp = 3.0f; break;
    case 53: m.needs_worker = true; m.feasible = has_unocc_camp; m.direct_vp = 2.0f; break;
    case 54: m.direct_vp = 2.0f; break;
    case 55: m.gain[kResArr] = 1; m.direct_vp = 0.8f; break;
    case 56: m.gain[kResCoin] = 3; m.direct_vp = 1.2f; break;
    case 57: m.gain[kResCoin] = 1; m.direct_vp = 1.5f; break;
    case 58: m.gain[kResCoin] = 2; m.direct_vp = 1.5f; break;
    case 59: m.needs_fodder = true; m.direct_vp = 1.8f; break;
    case 60: m.fear_cost = 1; m.gain[kResCoin] = 1; m.gain[kResTab] = 3; break;
    case 61:
    case 74: m.feasible = (placed_workers > 0); m.direct_vp = 2.0f; break;
    case 62: m.direct_vp = 2.8f; break;
    case 63: m.direct_vp = 2.2f; break;
    case 64: m.direct_vp = 2.8f; break;
    case 66: m.gain[kResCoin] = 2; m.direct_vp = 0.8f; break;
    case 67: m.draws = 1; m.direct_vp = 1.5f; break;
    case 68: m.gain[kResCoin] = 2; m.direct_vp = 1.2f; break;
    case 69: m.feasible = (s.idol_slots_used[p] > 0); m.direct_vp = 1.5f; break;
    case 70: m.feasible = (s.player_assistant_count[p] > 0); m.direct_vp = 1.2f; break;
    case 71: m.fear_cost = 1; m.gain[kResJew] = 1; break;
    case 72: m.draws = 1; m.gain[kResCoin] = 1; m.direct_vp = 0.8f; break;
    case 73: m.gain[kResArr] = 1; m.direct_vp = 1.2f; break;
    case 75: m.direct_vp = 1.5f; break;
    case 76: m.fear_cost = 1; m.gain[kResCoin] = 4; break;
    case 77:
    case 78: m.draws = 1; m.direct_vp = 1.2f; break;
    case 79: m.draws = 1; m.direct_vp = 0.8f; break;
    default: break;
  }
  return m;
}

float score_market_card(const ArnakStateData& s, int p, int cid, int slot,
                        int draws_cap) noexcept {
  if (cid < 0 || cid >= kNumCardInstances) return -1.0f;
  const auto& spec = card_instance_spec(cid);
  const bool is_art = rules_internal::is_artifact_market_slot(s, slot);
  const float base_vp = static_cast<float>(spec.vp);
  if (s.round == kNumRounds - 1 && !is_art && draws_cap <= s.deck_count[p]) {
    return base_vp;  // R5 unreachable deck-bottom Item: printed VP only.
  }
  return base_vp + (is_art ? 2.5f : 1.5f);
}

int estimate_draws_cap(const VirtualPool& pool) noexcept {
  if (pool.s->passed[pool.p] != 0 || pool.s->game_over != 0) return 0;
  int draws = 0;
  int tab_avail = pool.res[kResTab];
  for (int cid : pool.visible_hand_cids) {
    if (!pool.card_free[static_cast<std::size_t>(cid)]) continue;
    const auto m = eval_card_meta(*pool.s, pool.p, cid);
    if (!m.feasible || m.draws <= 0) continue;
    if (m.needs_fodder && pool.avail_hand_cards() < 2) continue;
    if (m.cost[kResTab] > tab_avail) continue;
    tab_avail -= m.cost[kResTab];
    draws += m.draws;
  }
  const auto& aspecs = assistants();
  const int acnt = std::clamp<int>(pool.s->player_assistant_count[pool.p], 0, kMaxOwnedAssistants);
  for (int i = 0; i < acnt; ++i) {
    if (!pool.asst_free[static_cast<std::size_t>(i)]) continue;
    const int aid = pool.s->player_assistants[pool.p][i];
    if (aid < 0 || aid >= kNumAssistants) continue;
    const auto& side = (pool.s->player_assistant_gold[pool.p][i] != 0)
                           ? aspecs[static_cast<std::size_t>(aid)].gold
                           : aspecs[static_cast<std::size_t>(aid)].silver;
    if (side.effect == AssistantEffect::kLootOrDraw) ++draws;
  }
  const auto& gspecs = guardians();
  const int gcnt = std::clamp<int>(pool.s->player_guardian_count[pool.p], 0, kNumGuardians);
  for (int i = 0; i < gcnt; ++i) {
    if (!pool.boon_free[static_cast<std::size_t>(i)]) continue;
    const int gid = pool.s->player_guardians[pool.p][i];
    if (gid >= 0 && gid < kNumGuardians &&
        gspecs[static_cast<std::size_t>(gid)].boon == GuardianBoon::kFreeDraw) {
      ++draws;
    }
  }
  if (pool.empty_idol_slots > 0 && pool.supply_idols > 0) ++draws;
  if (pool.unknown_hand_count > 0) draws += std::min(2, pool.unknown_hand_count);
  return std::min<int>(draws, pool.s->deck_count[pool.p] + 4);
}

struct GreedyFlags {
  std::array<bool, kNumBoardSites> site_done{};
  std::array<bool, kNumBoardSites> guard_done{};
  std::array<bool, kMarketSlotsWithDeckTop> market_done{};
  std::array<int, kNumTempleStacks> temple_bought{};
  int sim_mag_node = 0;
  int sim_note_node = 0;
  bool mag_lit = false;
  bool note_lit = false;
  bool snake_r4_budgeted = false;
  float accum_vp = 0.0f;
};

void reserve_active_subphase(VirtualPool& pool, ArnakBudgetedRealizability& out,
                             GreedyFlags& gf) noexcept {
  const ArnakStateData& s = *pool.s;
  const int p = pool.p;
  if (s.sub_phase == kTurnAction || s.current_player != p) return;

  std::vector<ActionId> acts;
  acts.reserve(24);
  const auto m = static_cast<PendingMode>(s.pending_mode);

  if (s.sub_phase == kPayTravel) {
    rules_internal::legal_pay_travel_actions(s, &acts);
    int best_act = -1;
    float best_cost = 1e9f;
    for (ActionId a : acts) {
      if (a == kActPayCoinsForPlane && best_act < 0) {
        best_act = a;
        best_cost = 2.0f;
      } else if (decode_guardian_boon(a) >= 0 && 0.25f < best_cost) {
        best_cost = 0.25f;
        best_act = a;
      } else if (decode_assistant_secondary(a) >= 0 && 0.9f < best_cost) {
        best_cost = 0.9f;
        best_act = a;
      } else if (const int cid = decode_card_secondary(a); cid >= 0) {
        const float c = hand_card_fodder_cost(cid);
        if (c < best_cost) {
          best_cost = c;
          best_act = a;
        }
      }
    }
    if (const int gid = decode_guardian_boon(best_act); gid >= 0) {
      out.guardian_boon_realizable[gid] = 1.0f;
      for (int i = 0; i < s.player_guardian_count[p] && i < kNumGuardians; ++i) {
        if (s.player_guardians[p][i] == gid) pool.boon_free[static_cast<std::size_t>(i)] = false;
      }
    } else if (const int aid = decode_assistant_secondary(best_act); aid >= 0) {
      out.owned_assistant_secondary_realizable[aid] = 1.0f;
      for (int i = 0; i < s.player_assistant_count[p] && i < kMaxOwnedAssistants; ++i) {
        if (s.player_assistants[p][i] == aid) pool.asst_free[static_cast<std::size_t>(i)] = false;
      }
    } else if (const int cid = decode_card_secondary(best_act); cid >= 0) {
      out.card_secondary_realizable[cid] = 1.0f;
      pool.card_free[static_cast<std::size_t>(cid)] = false;
    } else if (best_act == kActPayCoinsForPlane && pool.res[kResCoin] >= 2) {
      pool.res[kResCoin] -= 2;
    }
    return;
  }

  if (s.sub_phase == kExileCard || s.sub_phase == kDiscardCard || s.sub_phase == kRoundEndKeep) {
    if (s.sub_phase == kExileCard) rules_internal::legal_exile_card_actions(s, &acts);
    else if (s.sub_phase == kDiscardCard) rules_internal::legal_discard_card_actions(s, &acts);
    else {
      rules_internal::legal_round_end_keep_actions(s, &acts);
      pool.free_actions_ok = false;
      pool.remaining_main_actions = 0;
      pool.remaining_draws = 0;
    }
    int best_cid = -1;
    float best_cost = 1e9f;
    for (ActionId a : acts) {
      const int cid = decode_card_secondary(a);
      if (cid >= 0 && cid < kNumCardInstances) {
        const float c = hand_card_fodder_cost(cid);
        if (c < best_cost) {
          best_cost = c;
          best_cid = cid;
        }
      }
    }
    if (best_cid >= 0) {
      out.card_secondary_realizable[best_cid] = 1.0f;
      pool.card_free[static_cast<std::size_t>(best_cid)] = false;
    }
    return;
  }

  if (s.sub_phase == kSelectMarketCard) {
    rules_internal::legal_select_market_actions(s, &acts);
    int best_slot = -1;
    float best_val = -1e9f;
    for (ActionId a : acts) {
      const int slot = decode_market_slot(a);
      if (slot < 0 || slot >= kMarketSlotsWithDeckTop) continue;
      int cid = kEmptyCard;
      if (slot < kMarketRowSize) cid = s.card_row[slot];
      else cid = (s.pending_private_cards[p][0] >= 0) ? s.pending_private_cards[p][0] : s.pending_target;
      const float val = score_market_card(s, p, cid, slot, pool.remaining_draws);
      if (val > best_val) {
        best_val = val;
        best_slot = slot;
      }
    }
    if (best_slot >= 0) {
      out.market_slot_realizable[best_slot] = 1.0f;
      gf.market_done[static_cast<std::size_t>(best_slot)] = true;
      int cid = (best_slot < kMarketRowSize)
                    ? s.card_row[best_slot]
                    : ((s.pending_private_cards[p][0] >= 0) ? s.pending_private_cards[p][0]
                                                            : s.pending_target);
      if (cid >= 0 && cid < kNumCardInstances) {
        const int eff = rules_internal::effective_market_card_cost(s, cid, m, s.pending_discount);
        const bool is_art = rules_internal::is_artifact_market_slot(s, best_slot);
        const int r_idx = is_art ? kResComp : kResCoin;
        pool.res[static_cast<std::size_t>(r_idx)] =
            std::max(0, pool.res[static_cast<std::size_t>(r_idx)] - eff);
        const float yield_vp = std::max(0.0f, best_val);
        gf.accum_vp += yield_vp;
        out.market_planned_yield[best_slot] = yield_vp;
      }
    }
    return;
  }

  if (s.sub_phase == kSelectExiledItem) {
    int best_cid = -1;
    int best_vp = -1;
    for (int i = 0; i < s.exile_count && i < kNumCardInstances; ++i) {
      const int cid = s.exile_cards[i];
      if (cid >= 0 && cid < kNumCardInstances && card_instance_spec(cid).kind == CardKind::kItem) {
        const int vp = card_instance_spec(cid).vp;
        if (vp > best_vp) {
          best_vp = vp;
          best_cid = cid;
        }
      }
    }
    if (best_cid >= 0) {
      out.card_play_realizable[best_cid] = 1.0f;
      out.card_realizable_scale[best_cid] = 1.0f;
      const float yield_vp = std::max(0.0f, static_cast<float>(best_vp) + 1.0f);
      gf.accum_vp += yield_vp;
      out.card_planned_yield[best_cid] = yield_vp;
    }
    return;
  }

  if (s.sub_phase == kSelectAssistant) {
    rules_internal::legal_select_assistant_actions(s, &acts);
    const bool is_supply = (m == kAsstRecruitSilver || m == kAsstSnakeRescue ||
                            m == kAsstSupplySilverUse || m == kAsstSupplyGoldUse ||
                            m == kAsstHornPickSupply);
    int best_aid = -1;
    bool best_sec = false;
    float best_score = -1e9f;
    const auto& aspecs = assistants();
    for (ActionId a : acts) {
      int aid = decode_assistant_primary(a);
      bool sec = false;
      if (aid < 0) {
        aid = decode_assistant_secondary(a);
        sec = true;
      }
      if (aid < 0 || aid >= kNumAssistants) continue;
      const auto& spec = aspecs[static_cast<std::size_t>(aid)];
      float sc = (m == kAsstSupplyGoldUse || m == kAsstUpgradeOwned) ? 2.5f : 1.5f;
      if (spec.is_main_action) sc -= 0.3f;
      if (sec) sc += 0.2f;
      if (sc > best_score) {
        best_score = sc;
        best_aid = aid;
        best_sec = sec;
      }
    }
    if (best_aid >= 0) {
      if (is_supply) out.supply_assistant_realizable[best_aid] = 1.0f;
      else if (best_sec) out.owned_assistant_secondary_realizable[best_aid] = 1.0f;
      else out.owned_assistant_realizable[best_aid] = 1.0f;
      gf.accum_vp += std::max(0.0f, best_score);
    }
    return;
  }

  if (s.sub_phase == kSelectSite) {
    if (m == kSiteFreeOvercomeGuardian || m == kSiteBearTrap) {
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_guardian[site] < 0) continue;
        if (m == kSiteFreeOvercomeGuardian && s.site_occupant[site] != p) continue;
        if (m == kSiteBearTrap && s.site_occupant[site] != -1 && s.site_occupant[site] != p) continue;
        out.site_overcome_realizable[site] = 1.0f;
        out.site_planned_yield[site] = 5.0f;
        gf.guard_done[static_cast<std::size_t>(site)] = true;
        gf.accum_vp += 5.0f;
        break;
      }
    } else if (m == kSiteCrownPickSource || m == kSiteOcarinaRecall || m == kSiteRelocatePickSource) {
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p) {
          out.site_overcome_realizable[site] = 1.0f;
          break;
        }
      }
    } else {
      int best_site = -1;
      for (int site = kNumBoardSites - 1; site >= 0; --site) {
        if (m == kSiteActivateOccupied && s.site_occupant[site] == p) { best_site = site; break; }
        if (m == kSiteActivateL1 && site >= kL1SiteFirst && site < kL2SiteFirst &&
            s.site_discovered[site] != 0) { best_site = site; break; }
        if ((m == kSiteActivateCampsite || m == kSiteStarChartsFirst || m == kSiteStarChartsSecond ||
             m == kSitePlaceWorkerFree) && site < kNumCampsites &&
            (m != kSitePlaceWorkerFree || s.site_occupant[site] == -1)) {
          best_site = site;
          break;
        }
        if (m == kPendNone && s.site_occupant[site] == -1) {
          best_site = site;
          break;
        }
      }
      if (best_site >= 0) {
        if (s.site_discovered[best_site] != 0) out.site_dig_realizable[best_site] = 1.0f;
        else out.site_discover_realizable[best_site] = 1.0f;
        out.site_planned_yield[best_site] = 2.0f;
        gf.site_done[static_cast<std::size_t>(best_site)] = true;
        gf.accum_vp += 2.0f;
      }
    }
    return;
  }

  if (s.sub_phase == kSelectResearchBonus && s.pending_source == -2) {
    const auto& track = temple_track(pool.temple);
    int best_n = -1;
    bool best_note = false;
    int best_vp = -999;
    ResourceVec best_cost{};
    bool best_idol = false;
    for (int e_idx = 0; e_idx < track.num_edges; ++e_idx) {
      const auto& e = track.edges[static_cast<std::size_t>(e_idx)];
      const ResourceVec dc = rules_internal::discounted_research_cost(e.res_cost, s.pending_flags);
      if (!pool.has_res(dc)) continue;
      if (e.sacrifice_supply_idol && pool.supply_idols <= 0) continue;
      const auto& to = track.nodes[static_cast<std::size_t>(e.to_node)];
      if (e.from_node == gf.sim_mag_node && to.mag_vp > best_vp) {
        best_vp = to.mag_vp;
        best_n = e.to_node;
        best_note = false;
        best_cost = dc;
        best_idol = e.sacrifice_supply_idol;
      }
      if (e.from_node == gf.sim_note_node && to.allow_notebook &&
          to.row <= track.nodes[static_cast<std::size_t>(gf.sim_mag_node)].row &&
          to.note_vp > best_vp) {
        best_vp = to.note_vp;
        best_n = e.to_node;
        best_note = true;
        best_cost = dc;
        best_idol = e.sacrifice_supply_idol;
      }
    }
    if (best_n >= 0) {
      pool.spend_res(best_cost);
      if (best_idol) {
        --pool.supply_idols;
        gf.snake_r4_budgeted = true;
      }
      if (best_note) {
        out.research_note_realizable[best_n] = 1.0f;
        gf.note_lit = true;
        const float yield_vp = std::max(0.0f, static_cast<float>(
            track.nodes[static_cast<std::size_t>(best_n)].note_vp -
            track.nodes[static_cast<std::size_t>(gf.sim_note_node)].note_vp));
        gf.accum_vp += yield_vp;
        out.research_planned_yield[best_n] += yield_vp;
        gf.sim_note_node = best_n;
      } else {
        out.research_mag_realizable[best_n] = 1.0f;
        gf.mag_lit = true;
        const float yield_vp = std::max(0.0f, static_cast<float>(
            track.nodes[static_cast<std::size_t>(best_n)].mag_vp -
            track.nodes[static_cast<std::size_t>(gf.sim_mag_node)].mag_vp));
        gf.accum_vp += yield_vp;
        out.research_planned_yield[best_n] += yield_vp;
        gf.sim_mag_node = best_n;
      }
    }
    return;
  }

  if (s.sub_phase == kEarringKeep || s.sub_phase == kEarringTop) {
    int best_cid = -1;
    int best_val = -999;
    for (int i = 0; i < kMaxPendingPrivate; ++i) {
      const int cid = s.pending_private_cards[p][i];
      if (cid >= 0 && cid < kNumCardInstances) {
        const int v = card_instance_spec(cid).vp * 2 + (card_instance_spec(cid).kind == CardKind::kFear ? -5 : 2);
        if (v > best_val) {
          best_val = v;
          best_cid = cid;
        }
      }
    }
    if (best_cid >= 0) {
      if (s.sub_phase == kEarringKeep) {
        out.card_play_realizable[best_cid] = 1.0f;
        out.card_realizable_scale[best_cid] = 1.0f;
      } else {
        out.card_secondary_realizable[best_cid] = 1.0f;
      }
    }
  }
}

void allocate_free_actions(VirtualPool& pool, ArnakBudgetedRealizability& out,
                           GreedyFlags& gf) noexcept {
  if (!pool.free_actions_ok) return;
  const ArnakStateData& s = *pool.s;
  const int p = pool.p;

  // 1. Free lightning-bolt hand cards (iterative so resource generators unlock Artifact plays).
  for (int iter = 0; iter < 16; ++iter) {
    int best_cid = -1;
    float best_score = -1e9f;
    CardPlayMeta best_meta{};
    for (int cid : pool.visible_hand_cids) {
      if (!pool.card_free[static_cast<std::size_t>(cid)]) continue;
      const auto& spec = card_instance_spec(cid);
      if (!spec.has_free_effect) continue;
      const auto m = eval_card_meta(s, p, cid);
      if (!m.feasible || !pool.has_res(m.cost)) continue;
      if (m.needs_fodder && pool.avail_hand_cards() < 2) continue;
      if (m.needs_worker && pool.free_workers < 1) continue;
      float sc = m.direct_vp - static_cast<float>(m.fear_cost);
      for (int r = 0; r < kNumResources; ++r) {
        sc += static_cast<float>(m.gain[static_cast<std::size_t>(r)]) * res_value_weight(r);
        sc -= static_cast<float>(m.cost[static_cast<std::size_t>(r)]) * res_value_weight(r);
      }
      if (sc > best_score) {
        best_score = sc;
        best_cid = cid;
        best_meta = m;
      }
    }
    if (best_cid < 0 || best_score <= 0.0f) break;
    pool.card_free[static_cast<std::size_t>(best_cid)] = false;
    pool.spend_res(best_meta.cost);
    if (best_meta.needs_fodder) consume_fodder_card(pool, best_cid);
    if (best_meta.needs_worker) --pool.free_workers;
    if (best_meta.has_site_overcome) {
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (s.site_occupant[site] == p && s.site_guardian[site] >= 0 &&
            !gf.guard_done[static_cast<std::size_t>(site)]) {
          gf.guard_done[static_cast<std::size_t>(site)] = true;
          break;
        }
      }
    }
    pool.add_res(best_meta.gain);
    out.card_play_realizable[best_cid] = 1.0f;
    out.card_realizable_scale[best_cid] = 1.0f;
    const float yield_vp = best_meta.direct_vp - static_cast<float>(best_meta.fear_cost);
    gf.accum_vp += yield_vp;
    out.card_planned_yield[best_cid] = std::max(0.0f, yield_vp);
  }

  // 2. Ready free owned assistants (0..10; #11 Outfitter is main action).
  const auto& aspecs = assistants();
  const int acnt = std::clamp<int>(s.player_assistant_count[p], 0, kMaxOwnedAssistants);
  for (int i = 0; i < acnt; ++i) {
    if (!pool.asst_free[static_cast<std::size_t>(i)]) continue;
    const int aid = s.player_assistants[p][i];
    if (aid < 0 || aid >= kNumAssistants) continue;
    const auto& spec = aspecs[static_cast<std::size_t>(aid)];
    if (spec.is_main_action) continue;
    const bool gold = (s.player_assistant_gold[p][i] != 0);
    const auto& side = gold ? spec.gold : spec.silver;
    if (pool.res[kResCoin] < side.coin_cost) continue;

    if (side.effect == AssistantEffect::kResOrTravel && pool.free_workers > 0) {
      continue;  // Keep #9/#10 available for travel first; collect resources if unused later.
    }
    if (side.effect == AssistantEffect::kBootToArrowhead) {
      if (!solve_travel(pool, true, side.travel_alt, side.coin_cost, -1, false)) continue;
      pool.res[kResCoin] -= side.coin_cost;
      pool.res[kResArr] += 1;
      pool.asst_free[static_cast<std::size_t>(i)] = false;
      out.owned_assistant_realizable[aid] = 1.0f;
      continue;
    }
    if (side.effect == AssistantEffect::kCoinToArrowOrJewel) {
      pool.res[kResCoin] -= side.coin_cost;
      pool.res[kResJew] += 1;  // Secondary (Jewel) dominates Primary (Arrowhead).
      pool.asst_free[static_cast<std::size_t>(i)] = false;
      out.owned_assistant_secondary_realizable[aid] = 1.0f;
      continue;
    }
    pool.res[kResCoin] -= side.coin_cost;
    pool.add_res(side.res_gain);
    if (side.effect == AssistantEffect::kUpgradeResource) {
      if (pool.res[kResArr] > 0) { --pool.res[kResArr]; ++pool.res[kResJew]; }
      else if (pool.res[kResTab] > 0) { --pool.res[kResTab]; ++pool.res[kResArr]; }
    } else if (side.effect == AssistantEffect::kExileCard) {
      gf.accum_vp += 0.9f;
    } else if (side.effect == AssistantEffect::kLootOrDraw) {
      gf.accum_vp += gold ? 1.0f : 0.5f;
    }
    pool.asst_free[static_cast<std::size_t>(i)] = false;
    out.owned_assistant_realizable[aid] = 1.0f;
  }

  // 3. Unused non-travel guardian boons.
  const auto& gspecs = guardians();
  const int gcnt = std::clamp<int>(s.player_guardian_count[p], 0, kNumGuardians);
  for (int i = 0; i < gcnt; ++i) {
    if (!pool.boon_free[static_cast<std::size_t>(i)]) continue;
    const int gid = s.player_guardians[p][i];
    if (gid < 0 || gid >= kNumGuardians) continue;
    const auto boon = gspecs[static_cast<std::size_t>(gid)].boon;
    if (boon == GuardianBoon::kFreeDraw || boon == GuardianBoon::kFreeExile) {
      pool.boon_free[static_cast<std::size_t>(i)] = false;
      out.guardian_boon_realizable[gid] = 1.0f;
      gf.accum_vp += 1.0f;
    } else if (boon == GuardianBoon::kFreeUpgrade) {
      if (pool.res[kResArr] > 0) { --pool.res[kResArr]; ++pool.res[kResJew]; }
      else if (pool.res[kResTab] > 0) { --pool.res[kResTab]; ++pool.res[kResArr]; }
      pool.boon_free[static_cast<std::size_t>(i)] = false;
      out.guardian_boon_realizable[gid] = 1.0f;
    }
  }
}

void allocate_main_actions(VirtualPool& pool, ArnakBudgetedRealizability& out,
                           GreedyFlags& gf) noexcept {
  const ArnakStateData& s = *pool.s;
  const int p = pool.p;
  if (s.passed[p] != 0 || s.game_over != 0 || s.sub_phase == kRoundEndKeep) {
    out.remaining_main_actions_cap = 0;
    return;
  }

  const auto& track = temple_track(pool.temple);
  const auto& site_slots = board_site_slots();
  const auto& gspecs = guardians();
  const auto& aspecs = assistants();
  const std::uint8_t res_disc =
      (s.sub_phase == kSelectResearchBonus && s.pending_source == -2) ? s.pending_flags : 0U;
  const int lt_node = track.num_nodes - 1;
  const int max_steps = (s.round == kNumRounds - 1) ? 16 : 12;

  enum CandKind : std::uint8_t {
    kTemple = 0, kResMag = 1, kResNote = 2, kGuard = 3, kCardMain = 4,
    kDiscover = 5, kDig = 6, kMarket = 7, kAsstOutfitter = 8, kPassAlt = 9
  };

  int allocated = 0;
  for (int step = 0; step < max_steps; ++step) {
    CandKind best_kind = kTemple;
    int best_id = -1;
    int best_aux = 0;
    float best_vp = 0.0f;

    // 1. Temple stacks (11 VP -> 6 VP -> 2 VP).
    if (s.lost_temple_rank[p] > 0 || gf.sim_mag_node == lt_node || gf.sim_note_node == lt_node) {
      for (int st = 0; st < kNumTempleStacks; ++st) {
        if (s.temple_stack_counts[st] <= gf.temple_bought[static_cast<std::size_t>(st)]) continue;
        const ResourceVec cost =
            rules_internal::discounted_research_cost(temple_stack_cost(pool.temple, st), res_disc);
        if (!pool.has_res(cost)) continue;
        const float vp = static_cast<float>(track.temple_stacks[static_cast<std::size_t>(st)].vp);
        if (vp > best_vp) {
          best_vp = vp;
          best_kind = kTemple;
          best_id = st;
        }
      }
    }

    // 2. Research Mag & Note (from current simulated node).
    const int sim_mag_row = track.nodes[static_cast<std::size_t>(gf.sim_mag_node)].row;
    for (int e_idx = 0; e_idx < track.num_edges; ++e_idx) {
      const auto& e = track.edges[static_cast<std::size_t>(e_idx)];
      const ResourceVec dc = rules_internal::discounted_research_cost(e.res_cost, res_disc);
      if (!pool.has_res(dc)) continue;
      if (e.sacrifice_supply_idol && pool.supply_idols <= 0) continue;
      const auto& to = track.nodes[static_cast<std::size_t>(e.to_node)];
      if (e.from_node == gf.sim_mag_node) {
        int cur_vp = track.nodes[static_cast<std::size_t>(gf.sim_mag_node)].mag_vp;
        int nxt_vp = to.mag_vp;
        if (e.to_node == lt_node) {
          nxt_vp = (s.lost_temple_rank[1 - p] > 0) ? track.lost_temple_rank_vp[1]
                                                   : track.lost_temple_rank_vp[0];
        }
        const float gain = static_cast<float>(nxt_vp - cur_vp - e.gain_fear) +
                           (s.node_bonus_count[e.to_node] > 0 ? 1.0f : 0.0f);
        if (gain > best_vp) {
          best_vp = gain;
          best_kind = kResMag;
          best_id = e.to_node;
          best_aux = e_idx;
        }
      }
      if (e.from_node == gf.sim_note_node && to.allow_notebook && to.row <= sim_mag_row) {
        const float gain = static_cast<float>(
            to.note_vp - track.nodes[static_cast<std::size_t>(gf.sim_note_node)].note_vp -
            e.gain_fear) + (s.node_bonus_count[e.to_node] > 0 ? 1.0f : 0.0f);
        if (gain > best_vp) {
          best_vp = gain;
          best_kind = kResNote;
          best_id = e.to_node;
          best_aux = e_idx;
        }
      }
    }

    // 3. Overcome Guardian on occupied site.
    for (int site = 0; site < kNumBoardSites; ++site) {
      if (gf.guard_done[static_cast<std::size_t>(site)] || s.site_occupant[site] != p) continue;
      const int gid = s.site_guardian[site];
      if (gid < 0 || gid >= kNumGuardians) continue;
      const auto& g = gspecs[static_cast<std::size_t>(gid)];
      if (!pool.has_res(g.res_cost)) continue;
      if (!solve_travel(pool, false, g.travel_cost, g.res_cost[kResCoin], -1, g.pay_card)) {
        continue;
      }
      const float vp = (s.war_mask_active[p] != 0) ? 5.5f : 6.5f;
      if (vp > best_vp) {
        best_vp = vp;
        best_kind = kGuard;
        best_id = site;
      }
    }

    // 4. Play Main-Action Hand Card.
    for (int cid : pool.visible_hand_cids) {
      if (!pool.card_free[static_cast<std::size_t>(cid)]) continue;
      const auto& spec = card_instance_spec(cid);
      if (!spec.has_main_effect) continue;
      const auto m = eval_card_meta(s, p, cid);
      if (!m.feasible || !pool.has_res(m.cost)) continue;
      if (m.needs_fodder && pool.avail_hand_cards() < 2) continue;
      if (m.needs_worker && pool.free_workers < 1) continue;
      float sc = m.direct_vp - static_cast<float>(m.fear_cost);
      for (int r = 0; r < kNumResources; ++r) {
        sc += static_cast<float>(m.gain[static_cast<std::size_t>(r)]) * res_value_weight(r);
        sc -= static_cast<float>(m.cost[static_cast<std::size_t>(r)]) * res_value_weight(r);
      }
      if (sc > best_vp) {
        best_vp = sc;
        best_kind = kCardMain;
        best_id = cid;
      }
    }

    // 5 & 6. Discover / Dig Board Sites (requires free_workers >= 1).
    if (pool.free_workers >= 1) {
      for (int site = 0; site < kNumBoardSites; ++site) {
        if (gf.site_done[static_cast<std::size_t>(site)] || s.site_occupant[site] != -1) continue;
        const auto& slot = site_slots[static_cast<std::size_t>(site)];
        const TravelVec& req = slot.travel_cost[static_cast<std::size_t>(pool.temple)];
        if (s.site_discovered[site] == 0) {
          if (pool.res[kResComp] < slot.discover_compass_cost) continue;
          if (!solve_travel(pool, false, req, 0, -1, false)) continue;
          const float vp = (slot.tier == 2) ? 6.0f : 5.0f;
          if (vp > best_vp) {
            best_vp = vp;
            best_kind = kDiscover;
            best_id = site;
          }
        } else {
          bool pay_card = false;
          if (slot.tier == 0 && s.site_tile[site] >= 0 && s.site_tile[site] < kNumCampsites) {
            pay_card = campsite_specs()[static_cast<std::size_t>(s.site_tile[site])].pay_card_for_jewel;
          }
          if (!solve_travel(pool, false, req, 0, -1, pay_card)) continue;
          float vp = (slot.tier == 2) ? 3.4f : ((slot.tier == 1) ? 2.4f : (pay_card ? 2.8f : 1.5f));
          if (slot.tier == 1 && s.site_tile[site] >= 0 && s.site_tile[site] < kNumL1SiteTiles &&
              l1_site_tiles()[static_cast<std::size_t>(s.site_tile[site])].or_buy_item_disc1) {
            bool has_item = false;
            for (int ms = 0; ms < kMarketRowSize; ++ms) {
              if (!rules_internal::is_artifact_market_slot(s, ms) && s.card_row[ms] >= 0) {
                has_item = true;
                break;
              }
            }
            vp = has_item ? 3.6f : 2.6f;
          }
          if (vp > best_vp) {
            best_vp = vp;
            best_kind = kDig;
            best_id = site;
            best_aux = pay_card ? 1 : 0;
          }
        }
      }
    }

    // 7. Buy Market Slot (0..5).
    for (int slot = 0; slot < kMarketRowSize; ++slot) {
      if (gf.market_done[static_cast<std::size_t>(slot)]) continue;
      const int cid = s.card_row[slot];
      if (cid < 0 || cid >= kNumCardInstances) continue;
      const bool is_art = rules_internal::is_artifact_market_slot(s, slot);
      const auto& spec = card_instance_spec(cid);
      const int r_idx = is_art ? kResComp : kResCoin;
      if (pool.res[static_cast<std::size_t>(r_idx)] < spec.buy_cost) continue;
      const float vp = score_market_card(s, p, cid, slot, pool.remaining_draws) -
                       0.1f * static_cast<float>(spec.buy_cost);
      if (vp > best_vp) {
        best_vp = vp;
        best_kind = kMarket;
        best_id = slot;
      }
    }

    // 8. Main-action Assistant #11 (Outfitter).
    const int acnt = std::clamp<int>(s.player_assistant_count[p], 0, kMaxOwnedAssistants);
    for (int i = 0; i < acnt; ++i) {
      if (!pool.asst_free[static_cast<std::size_t>(i)]) continue;
      const int aid = s.player_assistants[p][i];
      if (aid < 0 || aid >= kNumAssistants || !aspecs[static_cast<std::size_t>(aid)].is_main_action) {
        continue;
      }
      const auto& side = (s.player_assistant_gold[p][i] != 0)
                             ? aspecs[static_cast<std::size_t>(aid)].gold
                             : aspecs[static_cast<std::size_t>(aid)].silver;
      for (int slot = 0; slot < kMarketRowSize; ++slot) {
        if (gf.market_done[static_cast<std::size_t>(slot)]) continue;
        const int cid = s.card_row[slot];
        if (cid < 0 || cid >= kNumCardInstances) continue;
        const bool is_art = rules_internal::is_artifact_market_slot(s, slot);
        const int cost = std::max(0, static_cast<int>(card_instance_spec(cid).buy_cost) - side.buy_discount);
        const int r_idx = is_art ? kResComp : kResCoin;
        if (pool.res[static_cast<std::size_t>(r_idx)] < cost) continue;
        const float vp = score_market_card(s, p, cid, slot, pool.remaining_draws);
        if (vp > best_vp) {
          best_vp = vp;
          best_kind = kAsstOutfitter;
          best_id = i;
          best_aux = slot;
        }
      }
    }

    // 9. PassAlt (at most 1 per round, consumes last main action).
    if (pool.pass_alt_used == 0) {
      for (int cid : pool.visible_hand_cids) {
        if (!pool.card_free[static_cast<std::size_t>(cid)]) continue;
        if (card_instance_spec(cid).has_pass_alt_effect && 1.0f > best_vp) {
          best_vp = 1.0f;
          best_kind = kPassAlt;
          best_id = cid;
        }
      }
    }

    if (best_id < 0 || best_vp <= 0.0f) break;

    // Commit chosen main action.
    ++allocated;
    gf.accum_vp += (best_kind == kGuard) ? 5.0f : best_vp;
    switch (best_kind) {
      case kTemple: {
        const ResourceVec cost =
            rules_internal::discounted_research_cost(temple_stack_cost(pool.temple, best_id), res_disc);
        pool.spend_res(cost);
        ++gf.temple_bought[static_cast<std::size_t>(best_id)];
        out.temple_stack_realizable[best_id] = 1.0f;
        out.temple_planned_yield[best_id] += std::max(0.0f, best_vp);
        break;
      }
      case kResMag: {
        const auto& e = track.edges[static_cast<std::size_t>(best_aux)];
        pool.spend_res(rules_internal::discounted_research_cost(e.res_cost, res_disc));
        if (e.sacrifice_supply_idol) { --pool.supply_idols; gf.snake_r4_budgeted = true; }
        pool.add_res(track.nodes[static_cast<std::size_t>(best_id)].mag_res_gain);
        if (!gf.mag_lit) {
          out.research_mag_realizable[best_id] = 1.0f;
          out.research_planned_yield[best_id] += std::max(0.0f, best_vp);
          gf.mag_lit = true;
        }
        gf.sim_mag_node = best_id;
        break;
      }
      case kResNote: {
        const auto& e = track.edges[static_cast<std::size_t>(best_aux)];
        pool.spend_res(rules_internal::discounted_research_cost(e.res_cost, res_disc));
        if (e.sacrifice_supply_idol) { --pool.supply_idols; gf.snake_r4_budgeted = true; }
        pool.add_res(track.nodes[static_cast<std::size_t>(best_id)].note_res_gain);
        if (!gf.note_lit) {
          out.research_note_realizable[best_id] = 1.0f;
          out.research_planned_yield[best_id] += std::max(0.0f, best_vp);
          gf.note_lit = true;
        }
        gf.sim_note_node = best_id;
        break;
      }
      case kGuard: {
        const auto& g = gspecs[static_cast<std::size_t>(s.site_guardian[best_id])];
        pool.spend_res(g.res_cost);
        solve_travel(pool, true, g.travel_cost, 0, -1, g.pay_card);
        if (g.pay_card) consume_fodder_card(pool, -1);
        gf.guard_done[static_cast<std::size_t>(best_id)] = true;
        out.site_overcome_realizable[best_id] = 1.0f;
        out.site_planned_yield[best_id] = 5.0f;
        break;
      }
      case kCardMain: {
        const auto m = eval_card_meta(s, p, best_id);
        pool.card_free[static_cast<std::size_t>(best_id)] = false;
        pool.spend_res(m.cost);
        if (m.needs_fodder) consume_fodder_card(pool, best_id);
        if (m.needs_worker) --pool.free_workers;
        pool.add_res(m.gain);
        out.card_play_realizable[best_id] = 1.0f;
        out.card_realizable_scale[best_id] = 1.0f;
        out.card_planned_yield[best_id] = std::max(0.0f, best_vp);
        break;
      }
      case kDiscover: {
        const auto& slot = site_slots[static_cast<std::size_t>(best_id)];
        --pool.free_workers;
        pool.res[kResComp] -= slot.discover_compass_cost;
        solve_travel(pool, true, slot.travel_cost[static_cast<std::size_t>(pool.temple)], 0, -1, false);
        pool.supply_idols += 1;
        gf.site_done[static_cast<std::size_t>(best_id)] = true;
        out.site_discover_realizable[best_id] = 1.0f;
        out.site_planned_yield[best_id] = std::max(0.0f, best_vp);
        break;
      }
      case kDig: {
        const auto& slot = site_slots[static_cast<std::size_t>(best_id)];
        --pool.free_workers;
        solve_travel(pool, true, slot.travel_cost[static_cast<std::size_t>(pool.temple)], 0, -1, best_aux != 0);
        if (best_aux != 0) { consume_fodder_card(pool, -1); pool.res[kResJew] += 1; }
        gf.site_done[static_cast<std::size_t>(best_id)] = true;
        out.site_dig_realizable[best_id] = 1.0f;
        out.site_planned_yield[best_id] = std::max(0.0f, best_vp);
        break;
      }
      case kMarket: {
        const bool is_art = rules_internal::is_artifact_market_slot(s, best_id);
        const int r_idx = is_art ? kResComp : kResCoin;
        pool.res[static_cast<std::size_t>(r_idx)] -= card_instance_spec(s.card_row[best_id]).buy_cost;
        gf.market_done[static_cast<std::size_t>(best_id)] = true;
        out.market_slot_realizable[best_id] = 1.0f;
        out.market_planned_yield[best_id] = std::max(0.0f, best_vp);
        break;
      }
      case kAsstOutfitter: {
        const int aid = s.player_assistants[p][best_id];
        const auto& side = (s.player_assistant_gold[p][best_id] != 0)
                               ? aspecs[static_cast<std::size_t>(aid)].gold
                               : aspecs[static_cast<std::size_t>(aid)].silver;
        const bool is_art = rules_internal::is_artifact_market_slot(s, best_aux);
        const int cost = std::max(0, static_cast<int>(card_instance_spec(s.card_row[best_aux]).buy_cost) - side.buy_discount);
        pool.res[static_cast<std::size_t>(is_art ? kResComp : kResCoin)] -= cost;
        gf.market_done[static_cast<std::size_t>(best_aux)] = true;
        pool.asst_free[static_cast<std::size_t>(best_id)] = false;
        if (is_art) out.owned_assistant_secondary_realizable[aid] = 1.0f;
        else out.owned_assistant_realizable[aid] = 1.0f;
        break;
      }
      case kPassAlt: {
        pool.card_free[static_cast<std::size_t>(best_id)] = false;
        pool.pass_alt_used = 1;
        out.card_secondary_realizable[best_id] = 1.0f;
        out.card_realizable_scale[best_id] = 1.0f;
        step = max_steps;  // PassAlt ends the round for p.
        break;
      }
    }
  }
  out.remaining_main_actions_cap = allocated;
}

}  // namespace

ArnakBudgetedRealizability compute_budgeted_realizability(
    const ArnakStateData& s, int player, const ArnakBeliefTracker* tracker) {
  ArnakBudgetedRealizability out{};
  if (player < 0 || player >= kNumPlayers || s.game_over != 0) return out;

  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  VirtualPool pool{};
  pool.p = player;
  pool.s = &s;
  pool.tracker = tracker;
  pool.temple = static_cast<TempleId>(s.temple_id);
  for (int r = 0; r < kNumResources; ++r) {
    pool.res[static_cast<std::size_t>(r)] = std::max<int>(0, s.resources[player][r]);
  }
  pool.free_workers = std::max<int>(0, s.free_archaeologists[player]);
  pool.supply_idols = std::max<int>(0, s.supply_idols[player]);
  pool.empty_idol_slots =
      std::max(0, kIdolSlotsPerPlayer - static_cast<int>(s.idol_slots_used[player]));

  const int hcnt = std::clamp<int>(s.hand_count[player], 0, kMaxHandSize);
  for (int i = 0; i < hcnt; ++i) {
    const int cid = s.hand[player][i];
    if (cid >= 0 && cid < kNumCardInstances && !pool.card_in_hand[static_cast<std::size_t>(cid)]) {
      pool.card_in_hand[static_cast<std::size_t>(cid)] = true;
      pool.card_free[static_cast<std::size_t>(cid)] = true;
      pool.visible_hand_cids.push_back(cid);
    }
  }
  std::sort(pool.visible_hand_cids.begin(), pool.visible_hand_cids.end());
  pool.unknown_hand_count =
      std::max(0, static_cast<int>(s.hand_count[player]) -
                      static_cast<int>(pool.visible_hand_cids.size()));

  if (pool.unknown_hand_count > 0 && tracker != nullptr) {
    const int observer = 1 - player;
    float exp_t[kNumTravelIcons] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int cid = 0; cid < kNumCardInstances; ++cid) {
      const float pr = tracker->card_in_opp_hand_prior(observer, cid);
      if (pr <= 0.0f) continue;
      const auto& tv = card_instance_spec(cid).travel;
      for (int t = 0; t < kNumTravelIcons; ++t) {
        exp_t[t] += pr * static_cast<float>(tv[static_cast<std::size_t>(t)]);
      }
    }
    for (int t = 0; t < kNumTravelIcons; ++t) {
      pool.opp_expected_travel[static_cast<std::size_t>(t)] =
          static_cast<int>(std::lround(exp_t[t]));
    }
  }

  const int acnt = std::clamp<int>(s.player_assistant_count[player], 0, kMaxOwnedAssistants);
  for (int i = 0; i < acnt; ++i) {
    pool.asst_free[static_cast<std::size_t>(i)] = (s.player_assistant_exhausted[player][i] == 0);
  }
  const int gcnt = std::clamp<int>(s.player_guardian_count[player], 0, kNumGuardians);
  for (int i = 0; i < gcnt; ++i) {
    pool.boon_free[static_cast<std::size_t>(i)] = (s.player_guardian_boon_used[player][i] == 0);
  }

  pool.free_actions_ok = (s.passed[player] == 0 && s.sub_phase != kRoundEndKeep);
  pool.remaining_draws = estimate_draws_cap(pool);
  out.remaining_draws_cap = pool.remaining_draws;

  GreedyFlags gf{};
  gf.sim_mag_node = std::clamp<int>(s.mag_node[player], 0, track.num_nodes - 1);
  gf.sim_note_node = std::clamp<int>(s.note_node[player], 0, track.num_nodes - 1);

  reserve_active_subphase(pool, out, gf);
  allocate_free_actions(pool, out, gf);
  allocate_main_actions(pool, out, gf);

  // Collect unused kResOrTravel assistants if not passed.
  const auto& aspecs = assistants();
  if (pool.free_actions_ok) {
    for (int i = 0; i < acnt; ++i) {
      if (!pool.asst_free[static_cast<std::size_t>(i)]) continue;
      const int aid = s.player_assistants[player][i];
      if (aid < 0 || aid >= kNumAssistants) continue;
      const auto& side = (s.player_assistant_gold[player][i] != 0)
                             ? aspecs[static_cast<std::size_t>(aid)].gold
                             : aspecs[static_cast<std::size_t>(aid)].silver;
      if (side.effect == AssistantEffect::kResOrTravel && pool.res[kResCoin] >= side.coin_cost) {
        pool.res[kResCoin] -= side.coin_cost;
        pool.add_res(side.res_gain);
        pool.asst_free[static_cast<std::size_t>(i)] = false;
        out.owned_assistant_realizable[aid] = 1.0f;
      }
    }
  }

  // Market effect realizable scale (Round 5 bottom-decked Item cutoff).
  for (int slot = 0; slot < kMarketSlotsWithDeckTop; ++slot) {
    const bool is_art = rules_internal::is_artifact_market_slot(s, slot);
    if (s.round == kNumRounds - 1 && !is_art && out.remaining_draws_cap <= s.deck_count[player]) {
      out.market_effect_realizable_scale[slot] = 0.0f;
    } else {
      out.market_effect_realizable_scale[slot] = 1.0f;
    }
  }

  // Unovercome occupied guardian fear penalty.
  for (int site = 0; site < kNumBoardSites; ++site) {
    if (s.site_occupant[site] == player && s.site_guardian[site] >= 0 &&
        !gf.guard_done[static_cast<std::size_t>(site)] && s.war_mask_active[player] == 0) {
      gf.accum_vp += static_cast<float>(kFearCardVp);
    }
  }

  // Modest residual potential in R1..R4 (0 in R5 if nothing actionable left).
  int unused_boons = 0;
  const auto& gspecs = guardians();
  for (int i = 0; i < gcnt; ++i) {
    if (!pool.boon_free[static_cast<std::size_t>(i)]) continue;
    ++unused_boons;
    const int gid = s.player_guardians[player][i];
    if (gid >= 0 && gid < kNumGuardians) {
      const auto boon = gspecs[static_cast<std::size_t>(gid)].boon;
      if (boon == GuardianBoon::kTravelPlane ||
          (s.ocarina_active[player] != 0 &&
           (boon == GuardianBoon::kTravelBoat || boon == GuardianBoon::kTravelCar))) {
        ++out.remaining_virtual_travel[3];
      } else if (boon == GuardianBoon::kTravelBoat) ++out.remaining_virtual_travel[2];
      else if (boon == GuardianBoon::kTravelCar) ++out.remaining_virtual_travel[1];
    }
  }
  if (s.round < kNumRounds - 1) {
    if (s.passed[player] == 0) {
      gf.accum_vp += static_cast<float>(std::min(pool.empty_idol_slots, pool.supply_idols));
      gf.accum_vp += 0.4f * static_cast<float>(unused_boons);
    } else {
      gf.accum_vp += 0.6f * static_cast<float>(unused_boons);
    }
  }
  out.budgeted_unrealized_potential_vp = static_cast<int>(std::lround(gf.accum_vp));

  for (int r = 0; r < kNumResources; ++r) {
    out.remaining_virtual_resources[static_cast<std::size_t>(r)] =
        static_cast<std::int8_t>(std::clamp(pool.res[static_cast<std::size_t>(r)], 0, 127));
  }
  for (int cid : pool.visible_hand_cids) {
    if (!pool.card_free[static_cast<std::size_t>(cid)]) continue;
    const TravelVec tv = rules_internal::card_travel_value(s, player, cid);
    for (int t = 0; t < kNumTravelIcons; ++t) {
      out.remaining_virtual_travel[static_cast<std::size_t>(t)] = static_cast<std::int8_t>(
          std::min(127, out.remaining_virtual_travel[static_cast<std::size_t>(t)] +
                            tv[static_cast<std::size_t>(t)]));
    }
  }
  for (int t = 0; t < kNumTravelIcons; ++t) {
    out.remaining_virtual_travel[static_cast<std::size_t>(t)] = static_cast<std::int8_t>(
        std::min(127, out.remaining_virtual_travel[static_cast<std::size_t>(t)] +
                          pool.opp_expected_travel[static_cast<std::size_t>(t)]));
  }
  out.remaining_virtual_travel[3] = static_cast<std::int8_t>(
      std::min(127, out.remaining_virtual_travel[3] + pool.res[kResCoin] / 2));
  out.remaining_virtual_archaeologists = pool.free_workers;
  out.remaining_virtual_supply_idols = pool.supply_idols;
  out.pass_alt_allocated = pool.pass_alt_used;
  return out;
}

}  // namespace board_ai::arnak
