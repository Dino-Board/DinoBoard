#include "tm_heuristic.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "tm_belief.h"
#include "tm_data.h"
#include "tm_rules.h"
#include "tm_state.h"

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline int safe_map_id(const TMStateData& d) noexcept {
  return (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
}

inline int milestone_target(const TMStateData& d, int m) noexcept {
  const int mid = safe_map_id(d);
  const auto& def = kMapMilestones[at(mid)][at(m)];
  return (def.kind == TMMilestoneKind::kMsGeneralist) ? 6 : static_cast<int>(def.threshold);
}

bool has_open_milestone(const TMStateData& d, TMMilestoneKind kind, int* slot_out = nullptr) noexcept {
  if (d.milestones_claimed_count >= kMaxMilestonesClaimed) return false;
  const int mid = safe_map_id(d);
  for (int m = 0; m < kMilestonesCount; ++m) {
    if (d.milestone_owner[at(m)] < 0 && kMapMilestones[at(mid)][at(m)].kind == kind) {
      if (slot_out) *slot_out = m;
      return true;
    }
  }
  return false;
}

bool has_funded_or_open_award(const TMStateData& d, TMAwardKind kind, bool funded_only) noexcept {
  const int mid = safe_map_id(d);
  for (int a = 0; a < kAwardsCount; ++a) {
    if (kMapAwards[at(mid)][at(a)].kind != kind) continue;
    if (d.award_funded_by[at(a)] >= 0) return true;
    if (!funded_only && d.awards_funded_count < kMaxAwardsFunded) return true;
  }
  return false;
}

struct ValCtx {
  float est_gens = 6.0f;
  float prod_horizon = 5.5f;
  float tr_val = 8.3f;
  float vp_val = 5.0f;
  float card_val = 3.2f;
  int temp_left = 19;
  int oxy_left = 14;
  int ocean_left = 9;
  int total_left = 42;
  std::array<float, kNumStdRes> prod_unit{};
  std::array<float, kNumStdRes> res_unit{};
};

float estimate_gens_left(const TMStateData& d) noexcept {
  const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
  const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
  const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
  if (temp_left + oxy_left + ocean_left == 0) return 0.25f;
  float sum_heat = 5.0f;
  float sum_plant = 4.5f;
  for (int p = 0; p < d.num_players; ++p) {
    sum_heat += static_cast<float>(std::max<int>(0, d.prod[at(p)][kStdHeat]));
    sum_plant += static_cast<float>(std::max<int>(0, d.prod[at(p)][kStdPlant]));
  }
  const float t_est = static_cast<float>(temp_left) / std::max(sum_heat / 8.0f, 0.8f);
  const float p_est =
      static_cast<float>(oxy_left + ocean_left) / std::max(sum_plant / 8.0f + 1.1f, 1.2f);
  return std::clamp(std::max(t_est, p_est), 0.5f, 10.5f);
}

ValCtx make_val_ctx(const TMStateData& d, int player) noexcept {
  ValCtx ctx;
  ctx.temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
  ctx.oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
  ctx.ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
  ctx.total_left = ctx.temp_left + ctx.oxy_left + ctx.ocean_left;
  ctx.est_gens = estimate_gens_left(d);
  ctx.prod_horizon =
      (ctx.total_left == 0) ? 0.65f : (1.0f - std::pow(0.84f, ctx.est_gens)) / 0.16f;
  ctx.vp_val = std::clamp(5.7f - 0.09f * ctx.est_gens, 4.7f, 5.6f);
  ctx.tr_val = ctx.vp_val + (ctx.total_left == 0 ? 1.0f : ctx.prod_horizon * 0.95f);
  ctx.card_val = std::clamp(1.6f + 0.16f * ctx.est_gens, 1.8f, 3.3f);

  const float sv = static_cast<float>(steel_value(d, player));
  const float tv = static_cast<float>(titanium_value(d, player));
  const bool is_helion = (player >= 0 && player < d.num_players && d.corp_of[at(player)] == 3);
  const bool is_ecoline = (player >= 0 && player < d.num_players && d.corp_of[at(player)] == 2);

  ctx.res_unit[kStdMC] = 1.0f;
  ctx.res_unit[kStdSteel] = (ctx.total_left == 0) ? 0.15f : sv * 0.85f;
  ctx.res_unit[kStdTitanium] = (ctx.total_left == 0) ? 0.15f : tv * 0.90f;
  ctx.res_unit[kStdPlant] = is_ecoline ? 1.35f : 1.15f;
  ctx.res_unit[kStdEnergy] = (ctx.temp_left > 0 || is_helion) ? 0.70f : 0.12f;
  ctx.res_unit[kStdHeat] =
      (ctx.temp_left > 0) ? 0.70f : (is_helion ? 0.90f : 0.05f);

  ctx.prod_unit[kStdMC] = 1.0f;
  ctx.prod_unit[kStdSteel] = (ctx.total_left == 0) ? 0.10f : sv * 0.85f;
  ctx.prod_unit[kStdTitanium] = (ctx.total_left == 0) ? 0.10f : tv * 0.90f;
  ctx.prod_unit[kStdPlant] = is_ecoline ? 1.60f : 1.38f;
  ctx.prod_unit[kStdEnergy] =
      (ctx.temp_left > 0 || is_helion) ? 1.25f : 0.35f;
  ctx.prod_unit[kStdHeat] =
      (ctx.temp_left > 2) ? 0.72f : (is_helion ? 0.90f : (ctx.temp_left > 0 ? 0.35f : 0.05f));
  return ctx;
}

int global_leeway(const TMStateData& d, int player) noexcept {
  if (player < 0 || player >= d.num_players) return 0;
  int lw = static_cast<int>(d.req_leeway_next[at(player)]);
  if (d.corp_of[at(player)] == 5) lw += 2;
  if (is_card_in_play(d, player, 152)) lw += 2;
  return lw;
}

int req_gap(const TMStateData& d, int player, int cid, bool* unplayable_max = nullptr) noexcept {
  if (unplayable_max) *unplayable_max = false;
  if (cid < 0 || cid >= kNumProjectCards || player < 0 || player >= d.num_players) return 0;
  if (check_card_req(d, player, cid)) return 0;
  const auto& req = kCards[cid].req;
  const int lw = global_leeway(d, player);
  switch (req.type) {
    case TMReqType::kReqMinTemp:
      return std::max(1, (req.value - static_cast<int>(d.temp) + 1) / 2 - lw);
    case TMReqType::kReqMaxTemp:
      if (static_cast<int>(d.temp) > req.value + lw * 2) {
        if (unplayable_max) *unplayable_max = true;
        return 99;
      }
      return 1;
    case TMReqType::kReqMinOxy:
      return std::max(1, req.value - static_cast<int>(d.oxy) - lw);
    case TMReqType::kReqMaxOxy:
      if (static_cast<int>(d.oxy) > req.value + lw) {
        if (unplayable_max) *unplayable_max = true;
        return 99;
      }
      return 1;
    case TMReqType::kReqMinOcean:
      return std::max(1, req.value - static_cast<int>(d.oceans) - lw);
    case TMReqType::kReqMaxOcean:
      if (static_cast<int>(d.oceans) > req.value + lw) {
        if (unplayable_max) *unplayable_max = true;
        return 99;
      }
      return 1;
    case TMReqType::kReqMinTag:
      return (req.sub_type < kNumTags && req.sub_type != kTagEvent)
                 ? std::max(1, req.value - effective_tag_count(d, player, req.sub_type, true))
                 : 2;
    case TMReqType::kReqMinProd:
      return req.sub_type < kNumStdRes
                 ? std::max(1, req.value - static_cast<int>(d.prod[at(player)][req.sub_type]))
                 : 2;
    case TMReqType::kReqMinResource:
      return req.sub_type < kNumStdRes
                 ? std::max(1, req.value - static_cast<int>(d.res[at(player)][req.sub_type]))
                 : 1;
    case TMReqType::kReqMinCities:
      return std::max(1, req.value - (req.all_players ? count_all_cities(d)
                                                      : count_player_cities(d, player)));
    case TMReqType::kReqMinGreeneries:
      return std::max(1, req.value - (req.all_players ? count_all_greeneries(d)
                                                      : count_player_greeneries(d, player)));
    case TMReqType::kReqSpecial: {
      int miss = 0;
      if (d.tags[at(player)][kTagPlant] == 0) ++miss;
      if (d.tags[at(player)][kTagAnimal] == 0) ++miss;
      if (d.tags[at(player)][kTagMicrobe] == 0) ++miss;
      miss = std::max(0, miss - static_cast<int>(d.tags[at(player)][kTagWild]));
      return std::max(1, miss);
    }
    default:
      return 0;
  }
}

bool has_res_card(const TMStateData& d, int player, TMResType rt) noexcept {
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.played_by[at(c)] == player && kCards[c].holds_res == rt) return true;
  }
  return false;
}

float card_play_triggers_ev(const TMStateData& d, int player, int cid, const ValCtx& ctx) noexcept {
  if (player < 0 || player >= d.num_players) return 0.0f;
  const auto& card = kCards[cid];
  const int opp = 1 - player;
  float v = 0.0f;
  if (d.corp_of[at(player)] == 1 && card.cost >= 20) v += 4.0f;  // CrediCor
  if (d.corp_of[at(player)] == 17 &&
      (card.vp.type != TMVpType::kVpStatic || card.vp.value > 0)) {
    v += 3.0f;  // Vitor
  }
  if (d.corp_of[at(player)] == 13 && card.tag_counts[kTagEarth] > 0) {
    v += static_cast<float>(card.tag_counts[kTagEarth]) * ctx.card_val;  // Point Luna
  }
  if (card.type == TMCardType::kEvent) {
    if (d.corp_of[at(player)] == 4) v += 2.0f;                  // IC
    if (is_card_in_play(d, player, 108)) v += 3.0f;             // Media Group
    if (is_card_in_play(d, player, 30) && card.tag_counts[kTagSpace] > 0) v += 6.0f;  // Opt Aero
  } else {
    const int jov = static_cast<int>(card.tag_counts[kTagJovian]);
    if (jov > 0) {
      if (d.corp_of[at(player)] == 7) v += jov * ctx.prod_horizon;
      if (d.corp_of[at(opp)] == 7) v -= jov * ctx.prod_horizon * 0.85f;
      if (is_card_in_play(d, player, 91) || is_card_in_play(d, player, 80) ||
          is_card_in_play(d, player, 11) || is_card_in_play(d, player, 196)) {
        v += jov * ctx.vp_val;
      }
    }
  }
  if (card.places_city) {
    if (d.corp_of[at(player)] == 10) v += 3.0f + ctx.prod_horizon;
    if (d.corp_of[at(opp)] == 10) v -= ctx.prod_horizon * 0.85f;
    if (is_card_in_play(d, player, 37)) v += 2.0f;
    if (is_card_in_play(d, player, 171)) v += 0.5f * ctx.vp_val;
    if (is_card_in_play(d, player, 199)) v += ctx.prod_horizon;
  }
  if (card.delta_ocean > 0 && is_card_in_play(d, player, 22)) {
    v += 2.0f * ctx.res_unit[kStdPlant] * static_cast<float>(card.delta_ocean);
  }
  const int bio_pa = static_cast<int>(card.tag_counts[kTagPlant]) +
                     static_cast<int>(card.tag_counts[kTagAnimal]);
  const int bio_all = bio_pa + static_cast<int>(card.tag_counts[kTagMicrobe]);
  if (bio_all > 0) {
    if (is_card_in_play(d, player, 73)) v += 2.1f * static_cast<float>(bio_all);
    if (is_card_in_play(d, player, 130)) v += (ctx.vp_val / 3.0f) * static_cast<float>(bio_all);
  }
  if (bio_pa > 0 && is_card_in_play(d, player, 127)) {
    v += 0.5f * ctx.vp_val * static_cast<float>(bio_pa);
  }
  const int sci = static_cast<int>(card.tag_counts[kTagScience]);
  if (sci > 0) {
    if (is_card_in_play(d, player, 72)) v += 1.5f * static_cast<float>(sci);
    if (is_card_in_play(d, player, 184)) v += 2.2f * static_cast<float>(sci);
  }
  return v;
}

float eval_card_ev(const TMStateData& d, int player, int cid, const ValCtx& ctx,
                   bool for_draft_or_buy) noexcept {
  if (cid < 0 || cid >= kNumProjectCards || player < 0 || player >= d.num_players) return -10.0f;
  const auto& card = kCards[cid];
  const int opp = 1 - player;
  const int disc = compute_card_discount(d, player, cid);
  const float net_cost = static_cast<float>(std::max(0, static_cast<int>(card.cost) - disc));

  float gain = 0.0f;
  for (int r = 0; r < kNumStdRes; ++r) {
    gain += static_cast<float>(card.delta_prod[at(r)]) * ctx.prod_unit[at(r)] * ctx.prod_horizon;
    gain += static_cast<float>(card.delta_res[at(r)]) * ctx.res_unit[at(r)];
  }
  gain += static_cast<float>(card.delta_tr) * ctx.tr_val;
  if (card.delta_temp > 0 && ctx.temp_left > 0) {
    const int eff = std::min(static_cast<int>(card.delta_temp), ctx.temp_left);
    gain += static_cast<float>(eff) * ctx.tr_val;
    const int next_t = static_cast<int>(d.temp) + eff * kTempStep;
    if ((d.temp < -24 && next_t >= -24) || (d.temp < -20 && next_t >= -20)) {
      gain += ctx.prod_unit[kStdHeat] * ctx.prod_horizon;
    }
    if (d.temp < 0 && next_t >= 0 && ctx.ocean_left > 0) gain += ctx.tr_val + 2.0f;
  }
  if (card.delta_oxy > 0 && ctx.oxy_left > 0) {
    const int eff = std::min(static_cast<int>(card.delta_oxy), ctx.oxy_left);
    gain += static_cast<float>(eff) * ctx.tr_val;
    if (d.oxy < 8 && static_cast<int>(d.oxy) + eff >= 8 && ctx.temp_left > 0) gain += ctx.tr_val;
  }
  if (card.delta_ocean > 0 && ctx.ocean_left > 0) {
    const int eff = std::min(static_cast<int>(card.delta_ocean), ctx.ocean_left);
    gain += static_cast<float>(eff) * (ctx.tr_val + 2.2f);
  }
  if (card.draw_keep > 0) {
    gain += static_cast<float>(card.draw_keep) * ctx.card_val;
    if (card.draw_cards > card.draw_keep) gain += 1.2f;
  }

  // VP valuation
  switch (card.vp.type) {
    case TMVpType::kVpStatic:
      gain += static_cast<float>(card.vp.value) * ctx.vp_val;
      break;
    case TMVpType::kVpPerRes: {
      const float rate = card.has_action ? (card.holds_res == TMResType::kResScience ? 0.5f : 0.9f) : 0.55f;
      const float exp_res = std::min(ctx.est_gens, 6.5f) * rate;
      const float per = std::max(1.0f, static_cast<float>(card.vp.per));
      gain += (exp_res / per) * static_cast<float>(card.vp.value) * ctx.vp_val;
      break;
    }
    case TMVpType::kVpSpecial:
      gain += (ctx.oxy_left >= 8 ? 1.5f : 0.6f) * ctx.vp_val;
      break;
    case TMVpType::kVpPerJovian:
    case TMVpType::kVpPerTag: {
      const int cur = static_cast<int>(d.tags[at(player)][card.vp.tag]);
      const float exp_tags = static_cast<float>(cur + card.tag_counts[card.vp.tag]) +
                             std::min(1.5f, ctx.est_gens * 0.25f);
      gain += (exp_tags / std::max(1.0f, static_cast<float>(card.vp.per))) *
              static_cast<float>(card.vp.value) * ctx.vp_val;
      break;
    }
    case TMVpType::kVpPerCity:
    case TMVpType::kVpPerCityOnMars: {
      const int cur = card.vp.all_players ? count_all_cities(d) : count_player_cities(d, player);
      const float exp_c = static_cast<float>(cur) + std::min(2.5f, ctx.est_gens * 0.4f);
      gain += (exp_c / std::max(1.0f, static_cast<float>(card.vp.per))) *
              static_cast<float>(card.vp.value) * ctx.vp_val;
      break;
    }
    case TMVpType::kVpPerOceanAdj:
      gain += 2.2f * ctx.vp_val;
      break;
    case TMVpType::kVpAdjCity:
      gain += 1.6f * ctx.vp_val;
      break;
    default:
      break;
  }

  // Tile placements
  if (card.places_city) {
    gain += (1.6f + std::min(2.5f, 0.3f * ctx.est_gens)) * ctx.vp_val + 1.5f;
  }
  if (card.places_greenery) {
    gain += (ctx.oxy_left > 0 ? ctx.tr_val : 0.0f) + ctx.vp_val + 2.0f;
  }
  if (card.places_special_tile) {
    if (cid == 63 || cid == 66) {
      gain += 2.6f * ctx.prod_horizon + 1.8f;  // Mining Area / Mining Rights
    } else if (cid == 122) {
      gain += 1.5f;  // Industrial Center
    } else {
      gain += 2.0f;
    }
  }

  // Discounts & engine triggers
  gain += static_cast<float>(card.discount_all) * 2.2f * ctx.prod_horizon;
  gain += static_cast<float>(card.discount_space) * 0.85f * ctx.prod_horizon;
  gain += static_cast<float>(card.discount_earth) * 0.75f * ctx.prod_horizon;
  gain += static_cast<float>(card.discount_power + card.discount_building + card.discount_science) *
          0.55f * ctx.prod_horizon;
  if (card.has_action) {
    if (cid == 207) gain += (2.0f * ctx.card_val - 0.5f) * std::min(ctx.est_gens, 6.0f);  // AI Central
    else if (cid == 5 || cid == 109) gain += 1.8f * std::min(ctx.est_gens, 6.0f);
    else if (cid == 13 || cid == 198) gain += 1.6f * std::min(ctx.est_gens, 6.0f);
    else if (cid == 12) gain += 2.8f * std::min(ctx.est_gens, 6.0f);  // Space Elevator
    else if (cid == 153) gain += std::max(0.0f, static_cast<float>(d.prod[at(player)][kStdHeat])) * 0.6f;
    else if (cid == 11 || cid == 186) gain += 1.2f * std::min(ctx.est_gens, 5.0f);
  }
  switch (cid) {
    case 22: gain += std::min(static_cast<float>(ctx.ocean_left), 4.0f) * 3.0f; break;  // Arctic Algae
    case 30: gain += 2.2f * ctx.prod_horizon; break;  // Optimal Aerobraking
    case 37: gain += 1.4f * ctx.prod_horizon; break;  // Rover Construction
    case 70: gain += (static_cast<float>(d.prod[at(player)][kStdSteel] + d.prod[at(player)][kStdTitanium]) + 1.0f) * ctx.prod_horizon; break;
    case 72: gain += 1.6f * ctx.prod_horizon; break;  // Mars University
    case 73: gain += 2.2f * ctx.prod_horizon; break;  // Viral Enhancers
    case 108: gain += 1.6f * ctx.prod_horizon; break; // Media Group
    case 127: gain += 1.5f * ctx.prod_horizon; break; // Ecological Zone
    case 130: gain += 1.6f * ctx.prod_horizon; break; // Decomposers
    case 146: gain += 1.6f * ctx.prod_horizon; break; // Herbivores
    case 155: gain += 1.0f * ctx.prod_horizon; break; // Standard Technology
    case 171: gain += 1.2f * ctx.prod_horizon; break; // Pets
    case 184: gain += 1.8f * ctx.prod_horizon; break; // Olympus Conference
    case 199: gain += 1.4f * ctx.prod_horizon; break; // Immigrant City
    case 136: gain += static_cast<float>(effective_tag_count(d, player, kTagEarth, true) + 1) * ctx.prod_horizon; break;
    case 206: gain += (static_cast<float>(effective_tag_count(d, player, kTagBuilding, true) + 1) / 2.0f) * ctx.prod_horizon; break;
    case 196: gain += static_cast<float>(effective_tag_count(d, player, kTagJovian, true) + 1) * ctx.tr_val; break;
    case 95:  gain += static_cast<float>(count_all_cities(d)) * ctx.res_unit[kStdPlant]; break;
    case 106: gain += static_cast<float>(d.event_count[at(player)]) * 1.0f; break;
    case 128: gain += static_cast<float>(count_all_cities(d)) * ctx.prod_horizon; break;
    case 129: gain += static_cast<float>((effective_tag_count(d, player, kTagMicrobe, true) + 1) / 2) * ctx.res_unit[kStdPlant] * ctx.prod_horizon; break;
    case 101: gain += static_cast<float>(effective_tag_count(d, player, kTagPower, true) + 1) * ctx.prod_unit[kStdEnergy] * ctx.prod_horizon; break;
    case 98:  gain += static_cast<float>(effective_tag_count(d, opp, kTagSpace, true)) * ctx.prod_horizon; break;
    case 50:  gain += static_cast<float>(effective_tag_count(d, player, kTagEarth, true)) * ctx.prod_horizon; break;
    case 18: case 142: case 189: {
      const float plants_v = (cid == 142 ? 5.0f : (cid == 189 ? 4.0f : 3.0f)) * ctx.res_unit[kStdPlant];
      const float anim_v = has_res_card(d, player, TMResType::kResAnimal) ? (cid == 142 ? 4.0f : 2.0f) * ctx.vp_val : 0.0f;
      gain += std::max(plants_v, anim_v);
      break;
    }
    case 85: gain += 3.5f * ctx.prod_horizon; break;  // Robotic Workforce
    case 209: {  // #P37 Lava Tube Settlement (volcanic or normal city fallback on Hellas)
      gain += (safe_map_id(d) != kMapHellas) ? 1.5f : 0.5f;
      if (has_open_milestone(d, TMMilestoneKind::kMsGeologist)) gain += 2.0f;
      break;
    }
    case 210:  // #P38 Martian Survey (max 4% oxy window urgency)
      if (!for_draft_or_buy && d.oxy >= 2) gain += 1.8f;
      break;
    case 211: {  // #P39 Psychrophiles (+1 microbe/gen -> 2 MC each on Plant cards)
      int plant_cards = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.hand[at(player)][at(c)] == 1 && kCards[c].tag_counts[kTagPlant] > 0) ++plant_cards;
      }
      for (int i = 0; i < kMaxSetupDeal; ++i) {
        const int sc = d.setup_deal[at(player)][at(i)];
        if (sc >= 0 && sc < kNumProjectCards && kCards[sc].tag_counts[kTagPlant] > 0) ++plant_cards;
      }
      gain += 1.65f * std::min(ctx.est_gens, 6.5f) +
              std::min(3.3f, 1.1f * static_cast<float>(plant_cards));
      if (!for_draft_or_buy && d.temp >= -24) gain += 1.5f;
      break;
    }
    case 212: {  // #P40 Research Coordination (persistent Wild tag)
      gain += 3.6f + 0.45f * ctx.est_gens;
      if (has_open_milestone(d, TMMilestoneKind::kMsBuilder) ||
          has_open_milestone(d, TMMilestoneKind::kMsEcologist) ||
          has_open_milestone(d, TMMilestoneKind::kMsDiversifier) ||
          has_open_milestone(d, TMMilestoneKind::kMsRimSettler) ||
          has_open_milestone(d, TMMilestoneKind::kMsAgronomist) ||
          has_open_milestone(d, TMMilestoneKind::kMsSpacefarer)) {
        gain += 2.0f;
      }
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.hand[at(player)][at(c)] == 1 &&
            (kCards[c].req.type == TMReqType::kReqMinTag ||
             kCards[c].req.type == TMReqType::kReqSpecial)) {
          gain += 1.6f;
          break;
        }
      }
      break;
    }
    default: break;
  }

  // Opponent attacks
  if (card.opp_delta_prod_type != kStdNone &&
      can_reduce_prod(d, opp, card.opp_delta_prod_type, -card.opp_delta_prod_amt)) {
    gain += static_cast<float>(-card.opp_delta_prod_amt) * ctx.prod_unit[card.opp_delta_prod_type] *
            ctx.prod_horizon * 0.75f;
  }
  if (card.opp_delta_res_type != kStdNone) {
    const bool prot = (card.opp_delta_res_type == kStdPlant) && has_protected_habitats(d, opp);
    if (!prot && d.res[at(opp)][card.opp_delta_res_type] > 0) {
      const int hit = std::min<int>(d.res[at(opp)][card.opp_delta_res_type], -card.opp_delta_res_amt);
      gain += static_cast<float>(hit) * ctx.res_unit[card.opp_delta_res_type] * 0.75f;
    }
  }
  gain += card_play_triggers_ev(d, player, cid, ctx);

  // Mineral & Psychrophiles microbe liquidity bonus
  if (card.tag_counts[kTagBuilding] > 0 && d.res[at(player)][kStdSteel] > 0) gain += 0.6f;
  if (card.tag_counts[kTagSpace] > 0 && d.res[at(player)][kStdTitanium] > 0) gain += 0.8f;
  if (card.tag_counts[kTagPlant] > 0 && is_card_in_play(d, player, 211) && d.card_res[211] > 0) {
    gain += std::min<float>(static_cast<float>(d.card_res[211]), net_cost / 2.0f) * 0.45f;
  }

  // Dynamic 4-map Milestone synergies
  if (d.milestones_claimed_count < kMaxMilestonesClaimed) {
    if (card.type != TMCardType::kEvent) {
      if ((card.tag_counts[kTagBuilding] > 0 || card.tag_counts[kTagWild] > 0) &&
          has_open_milestone(d, TMMilestoneKind::kMsBuilder)) gain += 1.2f;
      if ((card.tag_counts[kTagPlant] + card.tag_counts[kTagMicrobe] +
           card.tag_counts[kTagAnimal] + card.tag_counts[kTagWild] > 0) &&
          has_open_milestone(d, TMMilestoneKind::kMsEcologist)) gain += 1.4f;
      if (has_open_milestone(d, TMMilestoneKind::kMsTycoon)) gain += 0.7f;
      if (card.req.type != TMReqType::kReqNone &&
          has_open_milestone(d, TMMilestoneKind::kMsTactician)) gain += 1.3f;
      if ((card.tag_counts[kTagJovian] > 0 || card.tag_counts[kTagWild] > 0) &&
          has_open_milestone(d, TMMilestoneKind::kMsRimSettler)) gain += 1.8f;
      if ((card.tag_counts[kTagPlant] > 0 || card.tag_counts[kTagWild] > 0) &&
          has_open_milestone(d, TMMilestoneKind::kMsAgronomist)) gain += 1.4f;
      if ((card.tag_counts[kTagSpace] > 0 || card.tag_counts[kTagWild] > 0) &&
          has_open_milestone(d, TMMilestoneKind::kMsSpacefarer)) gain += 1.4f;
      if (has_open_milestone(d, TMMilestoneKind::kMsDiversifier)) {
        for (int t = 0; t < kTagEvent; ++t) {
          if (card.tag_counts[at(t)] > 0 && d.tags[at(player)][at(t)] == 0) {
            gain += 1.3f;
            break;
          }
        }
      }
    } else if (has_open_milestone(d, TMMilestoneKind::kMsLegend)) {
      gain += 1.4f;
    }
    if (card.delta_prod[kStdEnergy] > 0 && has_open_milestone(d, TMMilestoneKind::kMsEnergizer)) {
      gain += 1.2f * static_cast<float>(card.delta_prod[kStdEnergy]);
    }
    if ((card.delta_prod[kStdEnergy] + card.delta_prod[kStdHeat] > 0) &&
        has_open_milestone(d, TMMilestoneKind::kMsEngineer)) {
      gain += 0.8f * static_cast<float>(std::max(0, card.delta_prod[kStdEnergy] + card.delta_prod[kStdHeat]));
    }
  }

  // P10 Ecology Experts: prioritize bypassing steep late-game global requirements
  if (!for_draft_or_buy && d.free_card_play_flag == 1 && d.current_player == player) {
    int raw_gap = 0;
    const int lw = (d.corp_of[at(player)] == 5 ? 2 : 0) + (is_card_in_play(d, player, 152) ? 2 : 0);
    if (card.req.type == TMReqType::kReqMinTemp) {
      raw_gap = std::max(0, (card.req.value - static_cast<int>(d.temp) + 1) / 2 - lw);
    } else if (card.req.type == TMReqType::kReqMinOxy) {
      raw_gap = std::max(0, card.req.value - static_cast<int>(d.oxy) - lw);
    } else if (card.req.type == TMReqType::kReqMinOcean) {
      raw_gap = std::max(0, card.req.value - static_cast<int>(d.oceans) - lw);
    }
    if (raw_gap >= 2) gain += std::min(8.0f, static_cast<float>(raw_gap) * 1.4f);
  }

  float ev = gain - net_cost;
  if (for_draft_or_buy) {
    bool dead_max = false;
    const int gap = req_gap(d, player, cid, &dead_max);
    if (dead_max) return -80.0f;
    if (gap > 0) {
      ev -= static_cast<float>(gap) * 2.4f;
      if (card.req.type == TMReqType::kReqMinTag && gap >= 2) ev -= 4.5f;
      if (card.req.type == TMReqType::kReqMinProd && gap >= 1) ev -= 3.5f;
    }
  }
  return ev;
}

float eval_corp_setup(const TMStateData& d, int player, int corp_id, const ValCtx& ctx) noexcept {
  if (corp_id < 0 || corp_id >= kNumCorporations) return -100.0f;
  const auto& c = kCorps[corp_id];
  float v = static_cast<float>(c.starting_mc);
  for (int r = 0; r < kNumStdRes; ++r) {
    v += static_cast<float>(c.starting_prod[at(r)]) * ctx.prod_unit[at(r)] * ctx.prod_horizon;
    if (r != kStdMC) v += static_cast<float>(c.starting_res[at(r)]) * ctx.res_unit[at(r)];
  }
  switch (corp_id) {
    case 1:  v += 7.0f; break;   // CrediCor
    case 2:  v += 11.0f; break;  // Ecoline
    case 3:  v += 4.5f; break;   // Helion
    case 4:  v += 4.0f; break;   // Interplanetary Cinematics
    case 5:  v += 9.5f; break;   // Inventrix
    case 6:  v += 9.0f; break;   // Mining Guild
    case 7:  v += 10.5f; break;  // Saturn Systems
    case 8:  v += 6.0f; break;   // PhoboLog
    case 9:  v += 9.0f; break;   // Teractor
    case 10: v += 13.0f; break;  // Tharsis Republic
    case 11: v += 6.5f; break;   // ThorGate
    case 12: v += 6.0f; break;   // UNMI
    case 13: v += ctx.card_val + 8.5f; break;  // Point Luna (1 immediate card + Earth draw engine)
    case 14: v += 9.5f; break;   // Robinson Industries (4 MC lowest-prod engine)
    case 15: v += 8.5f; break;   // Cheung Shing MARS (-2 Building discount)
    case 16: v += (d.opt_prelude != 0 && d.prelude_deck_size > 0 ? 25.5f : 5.5f); break;  // Valley Trust (+1 Prelude, -2 Science)
    case 17: v += 15.0f; break;  // Vitor (free initial award + 3 MC per non-neg VP card)
    default: break;
  }
  int affordable_good = 0;
  for (int i = 0; i < kMaxSetupDeal; ++i) {
    const int cid = d.setup_deal[at(player)][at(i)];
    if (cid < 0 || cid >= kNumProjectCards) continue;
    const auto& card = kCards[cid];
    float syn = eval_card_ev(d, player, cid, ctx, true) - 3.0f;
    if (corp_id == 1 && card.cost >= 20) syn += 4.0f;
    if (corp_id == 2 && (card.tag_counts[kTagPlant] > 0 || card.delta_ocean > 0)) syn += 2.0f;
    if (corp_id == 4 && card.type == TMCardType::kEvent) syn += 2.0f;
    if (corp_id == 6 && card.places_special_tile) syn += 2.0f;
    if (corp_id == 7 && card.tag_counts[kTagJovian] > 0) syn += 8.0f;
    if (corp_id == 8 && card.tag_counts[kTagSpace] > 0) syn += 2.5f;
    if (corp_id == 9 && card.tag_counts[kTagEarth] > 0) syn += 3.0f;
    if (corp_id == 10 && card.places_city) syn += 7.0f;
    if (corp_id == 11 && card.tag_counts[kTagPower] > 0) syn += 3.0f;
    if (corp_id == 13 && card.tag_counts[kTagEarth] > 0) syn += 3.2f * static_cast<float>(card.tag_counts[kTagEarth]);
    if (corp_id == 15 && card.tag_counts[kTagBuilding] > 0) syn += 2.2f + (cid == 85 ? 4.5f : 0.0f);
    if (corp_id == 16 && card.tag_counts[kTagScience] > 0) syn += 2.5f;
    if (corp_id == 17 && (card.vp.type != TMVpType::kVpStatic || card.vp.value > 0)) syn += 3.0f;
    if (syn > 1.0f) {
      v += std::min(syn, 8.0f) * 0.45f;
      if (card.cost <= static_cast<int>(c.starting_mc) + 10) ++affordable_good;
    }
  }
  for (int i = 0; i < kMaxPreludeDeal; ++i) {
    const int pid = d.prelude_deal[at(player)][at(i)];
    if (pid < 0 || pid >= kNumPreludes) continue;
    const auto& pre = kPreludes[pid];
    if (corp_id == 13 && pre.tag_counts[kTagEarth] > 0) v += 1.8f;
    if (corp_id == 7 && pre.tag_counts[kTagJovian] > 0) v += 2.5f;
    if (corp_id == 10 && (pid == 8 || pid == 28)) v += 3.5f;
    if (corp_id == 2 && (pre.delta_prod[kStdPlant] > 0 || pid == 11)) v += 2.0f;
    if (corp_id == 8 && pid == 34) v += 3.5f;
  }
  if (corp_id == 8 && affordable_good == 0) v -= 6.0f;  // PhoboLog low starting MC risk
  return v;
}

float eval_prelude_ev(const TMState& st, int player, int pid, int corp_id, int avail_mc,
                      const ValCtx& ctx) noexcept {
  if (pid < 0 || pid >= kNumPreludes || player < 0 || player >= st.data.num_players) return -50.0f;
  const auto& d = st.data;
  const auto& pre = kPreludes[pid];

  // Check MC cost preludes (fizzle -> +15 MC if unaffordable)
  const int mc_cost = (pre.delta_res[kStdMC] < 0) ? -static_cast<int>(pre.delta_res[kStdMC]) : 0;
  if (mc_cost > 0 && avail_mc + (pid == 1 && ctx.ocean_left > 0 ? 2 : 0) < mc_cost) {
    return 15.0f;
  }

  float v = 0.0f;
  for (int r = 0; r < kNumStdRes; ++r) {
    v += static_cast<float>(pre.delta_prod[at(r)]) * ctx.prod_unit[at(r)] * ctx.prod_horizon;
    v += static_cast<float>(pre.delta_res[at(r)]) *
         ((r == kStdTitanium && corp_id == 8) ? (ctx.res_unit[kStdTitanium] + 0.9f) : ctx.res_unit[at(r)]);
  }
  v += static_cast<float>(pre.delta_tr) * ctx.tr_val;
  if (pre.delta_temp > 0 && ctx.temp_left > 0) {
    const int eff = std::min<int>(pre.delta_temp, ctx.temp_left);
    v += static_cast<float>(eff) * ctx.tr_val;
    const int next_t = static_cast<int>(d.temp) + eff * kTempStep;
    if ((d.temp < -24 && next_t >= -24) || (d.temp < -20 && next_t >= -20)) {
      v += ctx.prod_unit[kStdHeat] * ctx.prod_horizon;
    }
  }
  if (pre.delta_oxy > 0 && ctx.oxy_left > 0) {
    v += static_cast<float>(std::min<int>(pre.delta_oxy, ctx.oxy_left)) * ctx.tr_val;
  }
  if (pre.delta_ocean > 0 && ctx.ocean_left > 0) {
    v += static_cast<float>(std::min<int>(pre.delta_ocean, ctx.ocean_left)) * (ctx.tr_val + 2.2f);
  }
  if (pre.draw_cards > 0) {
    v += static_cast<float>(pre.draw_cards) * ctx.card_val;
  }

  switch (pid) {
    case 8:   // P09 Early Settlement (places City)
    case 28:  // P29 Self-Sufficient Settlement (places City)
      v += (1.6f + std::min(2.5f, 0.3f * ctx.est_gens)) * ctx.vp_val + 1.8f;
      if (corp_id == 10) v += 3.0f + ctx.prod_horizon;
      if (has_open_milestone(d, TMMilestoneKind::kMsMayor)) v += 1.6f;
      break;
    case 9:   // P10 Ecology Experts (+1 Plant prod + play card ignoring global req)
    case 10: {  // P11 Eccentric Sponsor (play card at -25 MC)
      float best_boost = -100.0f;
      auto inspect_cid = [&](int cid) {
        if (cid < 0 || cid >= kNumProjectCards) return;
        const auto& card = kCards[cid];
        const int disc = compute_card_discount(d, player, cid) + (pid == 10 ? 25 : 0);
        const int net = std::max(0, static_cast<int>(card.cost) - disc);
        const int pay_cap = avail_mc +
                            (card.tag_counts[kTagBuilding] > 0 ? d.res[at(player)][kStdSteel] * 2 : 0) +
                            (card.tag_counts[kTagSpace] > 0 ? d.res[at(player)][kStdTitanium] * 3 : 0);
        if (net > pay_cap) return;
        if (pid == 10 && !check_card_req(d, player, cid)) return;
        if (pid == 9 && card.req.type == TMReqType::kReqMinTag && !check_card_req(d, player, cid)) return;
        const float base_ev = eval_card_ev(d, player, cid, ctx, false);
        float boost = (pid == 10)
                          ? (static_cast<float>(std::min<int>(25, card.cost)) + 0.35f * std::max(0.0f, base_ev))
                          : (std::max(0.0f, base_ev) + (check_card_req(d, player, cid) ? 1.0f : 6.0f));
        best_boost = std::max(best_boost, boost);
      };
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.hand[at(player)][at(c)] == 1) inspect_cid(c);
      }
      for (int i = 0; i < d.setup_kept_count[at(player)] && i < kMaxSetupDeal; ++i) {
        inspect_cid(d.setup_kept[at(player)][at(i)]);
      }
      if (best_boost < -50.0f) return 15.0f;  // Fizzles to 15 MC
      v += best_boost;
      break;
    }
    case 11:  // P12 Experimental Forest (Greenery + 2 Plant cards)
      v += (ctx.oxy_left > 0 ? ctx.tr_val : 0.0f) + ctx.vp_val + 3.2f;
      if (has_open_milestone(d, TMMilestoneKind::kMsGardener)) v += 1.8f;
      break;
    case 27:  // P28 Research Network (Wild tag)
      v += 4.2f;
      break;
    case 34:  // P35 Acquired Space Agency (6 Ti + 2 Space cards)
      v += 2.0f;
      break;
    default:
      break;
  }

  if (corp_id == 13 && pre.tag_counts[kTagEarth] > 0) v += ctx.card_val;  // Point Luna
  if (corp_id == 7 && pre.tag_counts[kTagJovian] > 0) v += ctx.prod_horizon;  // Saturn Systems
  if ((pre.tag_counts[kTagBuilding] > 0 || pre.tag_counts[kTagWild] > 0) &&
      has_open_milestone(d, TMMilestoneKind::kMsBuilder)) v += 1.2f;
  if ((pre.tag_counts[kTagPlant] + pre.tag_counts[kTagMicrobe] + pre.tag_counts[kTagWild] > 0) &&
      has_open_milestone(d, TMMilestoneKind::kMsEcologist)) v += 1.4f;
  if ((pre.tag_counts[kTagJovian] > 0 || pre.tag_counts[kTagWild] > 0) &&
      has_open_milestone(d, TMMilestoneKind::kMsRimSettler)) v += 1.8f;
  return v;
}

float eval_prelude_pair(const TMState& st, int player, int pid1, int pid2,
                        const ValCtx& ctx) noexcept {
  const auto& d = st.data;
  const int corp = (d.corp_of[at(player)] >= 0) ? static_cast<int>(d.corp_of[at(player)])
                                                : static_cast<int>(d.setup_corp_choice[at(player)]);
  const int card_tax = (corp == 0) ? 0 : 3;
  const int base_mc =
      (d.corp_of[at(player)] >= 0)
          ? static_cast<int>(d.res[at(player)][kStdMC])
          : ((corp >= 0 && corp < kNumCorporations)
                 ? std::max(0, static_cast<int>(kCorps[corp].starting_mc) -
                                   static_cast<int>(d.setup_kept_count[at(player)]) * card_tax)
                 : 20);
  const int gain1 = std::max(0, static_cast<int>(kPreludes[pid1].delta_res[kStdMC]));
  const int gain2 = std::max(0, static_cast<int>(kPreludes[pid2].delta_res[kStdMC]));
  const int cost1 = std::max(0, -static_cast<int>(kPreludes[pid1].delta_res[kStdMC]));
  const int cost2 = std::max(0, -static_cast<int>(kPreludes[pid2].delta_res[kStdMC]));
  // Assuming optimal play order (cash-positive prelude played first):
  const float v1 = eval_prelude_ev(st, player, pid1, corp, base_mc + gain2, ctx);
  const float v2 = eval_prelude_ev(st, player, pid2, corp, base_mc + gain1 - cost1, ctx);
  float syn = 0.0f;
  if (cost1 > 0 && cost2 > 0 && base_mc + gain1 + gain2 < cost1 + cost2) {
    syn -= 8.0f;  // Combined MC cost cannot cover both preludes
  }
  if ((pid1 == 9 || pid1 == 10) && kPreludes[pid2].draw_cards > 0) syn += 2.0f;
  if ((pid2 == 9 || pid2 == 10) && kPreludes[pid1].draw_cards > 0) syn += 2.0f;
  return v1 + v2 + syn;
}

float eval_play_prelude_order(const TMState& st, int player, int pid,
                              const ValCtx& ctx) noexcept {
  if (pid < 0 || pid >= kNumPreludes) return -50.0f;
  const auto& pre = kPreludes[pid];
  // Ecology Experts (9) and Eccentric Sponsor (10) benefit strongly from being played SECOND
  // after the other prelude grants cards, M€, minerals, tags, or global parameter steps.
  if (pid == 9) return -10.0f;
  if (pid == 10) return -9.0f;
  float prio = 0.0f;
  if (pre.delta_res[kStdMC] > 0) prio += 8.0f;
  if (pre.draw_cards > 0) prio += 6.0f;
  if (pre.delta_res[kStdSteel] > 0 || pre.delta_res[kStdTitanium] > 0) prio += 4.0f;
  if (pre.delta_ocean > 0) prio += 4.5f;  // Place oceans before cities/greeneries for +2 MC rebate
  if (pre.delta_temp > 0 || pre.delta_oxy > 0) prio += 3.0f;
  if (pid == 8 || pid == 28) prio += 2.0f;  // Place city before Experimental Forest greenery
  if (pre.delta_res[kStdMC] < 0 && pre.delta_ocean == 0) prio -= 2.0f;
  return prio + 0.05f * eval_prelude_ev(st, player, pid,
                                        static_cast<int>(st.data.corp_of[at(player)]),
                                        static_cast<int>(st.data.res[at(player)][kStdMC]), ctx);
}

float eval_main_action(const TMState& st, int p, ActionId action, const ValCtx& ctx) noexcept {
  const auto& d = st.data;
  const int opp = 1 - p;
  if (action == kActPass) return 0.0f;
  if (action == kActSkipSecond) {
    bool has_reason_to_wait = (d.res[at(p)][kStdPlant] >= 5 && d.res[at(p)][kStdPlant] < st.greenery_plant_cost(p));
    return has_reason_to_wait ? 0.15f : -0.35f;
  }
  if (action == kActHeatToTemp) {
    float v = (ctx.temp_left > 0) ? ctx.tr_val : -50.0f;
    if (d.temp == -26 || d.temp == -22) v += ctx.prod_unit[kStdHeat] * ctx.prod_horizon;
    if (d.temp == -2 && ctx.ocean_left > 0) v += ctx.tr_val + 2.0f;
    if (d.corp_of[at(p)] == 3 && d.res[at(p)][kStdMC] < 8) v -= 0.5f;
    return v + 1.0f;
  }
  if (action == kActPlantToGreenery) {
    float v = (ctx.oxy_left > 0 ? ctx.tr_val : 0.0f) + ctx.vp_val + 2.5f;
    if (!has_protected_habitats(d, p)) v += 3.5f;  // Convert plants before asteroid attack!
    if (has_open_milestone(d, TMMilestoneKind::kMsGardener) &&
        count_player_greeneries(d, p) == 2) v += 5.0f;
    if (d.oxy == 7 && ctx.temp_left > 0) v += ctx.tr_val;
    return v + 1.5f;
  }
  if (action >= kActMilestoneBase && action < kActAwardBase) {
    return 5.0f * ctx.vp_val - static_cast<float>(milestone_cost(d)) + 6.5f;
  }
  if (action >= kActAwardBase && action < kActBranchBase) {
    const int aw = action - kActAwardBase;
    const int cost = award_cost(d);
    const int my_s = st.compute_award_score(aw, p);
    const int opp_s = st.compute_award_score(aw, opp);
    const int diff = my_s - opp_s;
    const int req_margin = (ctx.est_gens > 5.5f) ? 4 : (ctx.est_gens > 2.5f ? 2 : 1);
    if (diff < req_margin || (cost >= 20 && ctx.est_gens > 2.0f)) return -40.0f;
    return 5.0f * ctx.vp_val - static_cast<float>(cost) + static_cast<float>(diff) * 0.6f -
           ctx.est_gens * 1.4f;
  }
  if (action >= kActActivateCorpBase && action < kNumActions) {
    const int corp = action - kActActivateCorpBase;
    if (corp == 16) return 38.0f;  // Valley Trust first action (extra Prelude)
    if (corp == 10) return 35.0f;  // Tharsis first action
    if (corp == 17) return 30.0f;  // Vitor first action (free award)
    if (corp == 5) return 15.0f;   // Inventrix first action (3 cards)
    if (corp == 12) return ctx.tr_val - 3.0f + 1.0f;  // UNMI
    if (corp == 14) {  // Robinson Industries: 4 MC -> +1 to best lowest prod
      int min_p = static_cast<int>(d.prod[at(p)][0]);
      for (int r = 1; r < kNumStdRes; ++r) min_p = std::min(min_p, static_cast<int>(d.prod[at(p)][at(r)]));
      float best_u = 0.0f;
      for (int r = 0; r < kNumStdRes; ++r) {
        if (static_cast<int>(d.prod[at(p)][at(r)]) == min_p) {
          best_u = std::max(best_u, ctx.prod_unit[at(r)]);
        }
      }
      return best_u * ctx.prod_horizon - 4.0f + 0.8f;
    }
    return 5.0f;
  }
  if (action >= kActActivateCardBase && action < kActActivateCorpBase) {
    const int cid = action - kActActivateCardBase;
    switch (cid) {
      case 4:   return (ctx.oxy_left >= 8 && d.card_res[4] == 0) ? 2.5f : -2.0f;  // Search For Life
      case 5:   return (d.res[at(p)][kStdMC] >= 5) ? 2.2f : -1.0f;
      case 109: return (d.res[at(p)][kStdMC] >= 5) ? 2.2f : -1.0f;
      case 6:   return static_cast<float>(count_all_cities(d)) - ctx.res_unit[kStdEnergy];
      case 11:  return (ctx.ocean_left > 0) ? (ctx.tr_val + 2.2f - 12.0f + 1.5f) : -20.0f;
      case 12:  return 5.0f - ctx.res_unit[kStdSteel];
      case 13:  return ctx.card_val - ctx.res_unit[kStdEnergy] + 1.5f;
      case 14:  return ctx.tr_val - ctx.prod_unit[kStdEnergy] * ctx.prod_horizon;
      case 23:  return (d.card_res[23] >= 0) ? (ctx.vp_val + 3.0f) : 4.0f;
      case 27:  return ctx.vp_val - ctx.res_unit[kStdTitanium];
      case 32:  return (ctx.oxy_left > 0 && d.card_res[32] >= 2) ? (ctx.tr_val + 1.0f) : 4.5f;
      case 33:  return (ctx.temp_left > 0 && d.card_res[33] >= 2) ? (ctx.tr_val + 1.0f) : 4.5f;
      case 34:  return 0.5f * ctx.vp_val + 3.0f;
      case 48:  return 0.25f * ctx.vp_val + 2.5f;
      case 51: case 71: case 183: return ctx.vp_val + 4.0f;
      case 53:  return 0.5f * ctx.vp_val + 3.0f;
      case 68:  return 7.0f - ctx.res_unit[kStdSteel];
      case 75:  return ctx.prod_unit[kStdEnergy] * ctx.prod_horizon - 7.0f;
      case 94:  return 2.0f * ctx.vp_val - 6.0f * ctx.res_unit[kStdEnergy];
      case 100: return (ctx.oxy_left > 0 ? ctx.tr_val : 0.0f) + ctx.res_unit[kStdSteel] - 4.0f * ctx.res_unit[kStdEnergy];
      case 102: return (ctx.oxy_left > 0 ? ctx.tr_val : 0.0f) + 2.0f * ctx.res_unit[kStdSteel] - 4.0f * ctx.res_unit[kStdEnergy];
      case 103: return (ctx.oxy_left > 0 ? ctx.tr_val : 0.0f) + ctx.res_unit[kStdTitanium] - 4.0f * ctx.res_unit[kStdEnergy];
      case 122: return ctx.prod_unit[kStdSteel] * ctx.prod_horizon - 7.0f;
      case 132: case 133: return 4.0f;
      case 153: return (ctx.temp_left > 0 || d.res[at(p)][kStdHeat] >= 8) ? (ctx.tr_val + 1.5f) : -5.0f;
      case 156: return (d.card_res[156] >= 3) ? (ctx.tr_val + 1.0f) : 4.5f;
      case 176: return (ctx.oxy_left > 0) ? (ctx.tr_val - 3.0f * ctx.res_unit[kStdEnergy]) : -10.0f;
      case 186: return (ctx.ocean_left > 0) ? (ctx.tr_val + 2.2f - 8.0f + 1.5f) : -20.0f;
      case 193: return (ctx.est_gens <= 1.2f || ctx.temp_left == 0) ? 3.0f : -1.5f;
      case 198: return ctx.card_val - 2.0f + 1.0f;
      case 201: return 2.0f * ctx.prod_unit[kStdHeat] * ctx.prod_horizon - 10.0f;
      case 207: return 2.0f * ctx.card_val + 5.0f;
      case 211: {  // #P39 Psychrophiles (+1 microbe -> 2 MC on Plant cards)
        for (int c = 0; c < kNumProjectCards; ++c) {
          if (d.hand[at(p)][at(c)] == 1 && kCards[c].tag_counts[kTagPlant] > 0) return 4.6f;
        }
        return 3.1f;
      }
      default:  return 2.0f;
    }
  }
  if (action >= kActPlayCardBase && action < kActDiscardCardBase) {
    const int cid = action - kActPlayCardBase;
    float ev = eval_card_ev(d, p, cid, ctx, false);
    if (has_open_milestone(d, TMMilestoneKind::kMsPlanner) &&
        d.hand_count[at(p)] >= 15 && d.hand_count[at(p)] <= 16) {
      ev -= 3.5f;
    }
    return ev;
  }
  if (action >= kActStanSellPatents && action <= kActStanCity) {
    const float std_tech = is_card_in_play(d, p, 155) ? 3.0f : 0.0f;
    const float credicor = (d.corp_of[at(p)] == 1 && (action == kActStanGreenery || action == kActStanCity)) ? 4.0f : 0.0f;
    const int cost = standard_project_cost(d, p, action);
    const bool ahead = st.compute_final_vp(p) > st.compute_final_vp(opp);
    const float close_bonus = (ctx.total_left <= 3 && ahead) ? 4.0f : 0.0f;
    const float surplus_flush =
        (d.res[at(p)][kStdMC] >= cost + 35 && (d.gen >= 12 || ctx.total_left <= 3)) ? 8.0f : 0.0f;
    const float late_close = (d.gen >= 14) ? 14.0f : 0.0f;
    const float tf_push = close_bonus + surplus_flush + late_close;
    switch (action) {
      case kActStanSellPatents:
        return (ctx.est_gens <= 1.5f && d.res[at(p)][kStdMC] < 25) ? 0.2f : -2.5f;
      case kActStanPowerPlant:
        return ctx.prod_unit[kStdEnergy] * ctx.prod_horizon - static_cast<float>(cost) + std_tech - 1.5f;
      case kActStanAsteroid:
        return (ctx.temp_left > 0 ? (ctx.tr_val + tf_push) : -30.0f) - static_cast<float>(cost) + std_tech;
      case kActStanAquifer:
        return (ctx.ocean_left > 0 ? (ctx.tr_val + 2.2f + tf_push) : -30.0f) - static_cast<float>(cost) + std_tech;
      case kActStanGreenery:
        return (ctx.oxy_left > 0 ? (ctx.tr_val + tf_push) : 0.0f) + ctx.vp_val + 2.8f -
               static_cast<float>(cost) + std_tech + credicor + close_bonus;
      case kActStanCity:
        return 2.0f * ctx.vp_val + (d.corp_of[at(p)] == 10 ? 3.0f + ctx.prod_horizon : 0.0f) -
               static_cast<float>(cost) + std_tech + credicor - 1.5f;
      default:
        return -10.0f;
    }
  }
  return -1.0f;
}

float eval_hex_action(const TMState& st, const PendingOp& op, int hex_id, const ValCtx& ctx) noexcept {
  if (hex_id < 0 || hex_id >= kNumMapHexes) return -50.0f;
  const auto& d = st.data;
  const int p = op.player;
  const auto& map_hexes = kMaps[at(safe_map_id(d))];
  const auto& hx = map_hexes[at(hex_id)];
  if (hx.is_space) return 0.0f;

  float bonus = static_cast<float>(hx.bonus_steel) * ctx.res_unit[kStdSteel] +
                static_cast<float>(hx.bonus_titanium) * ctx.res_unit[kStdTitanium] +
                static_cast<float>(hx.bonus_plant) * ctx.res_unit[kStdPlant] +
                static_cast<float>(hx.bonus_heat) * ctx.res_unit[kStdHeat] +
                static_cast<float>(hx.bonus_card) * ctx.card_val;
  if (hx.bonus_ocean > 0 && ctx.ocean_left > 0) {
    bonus += static_cast<float>(hx.bonus_ocean) * (ctx.tr_val + 2.2f) -
             static_cast<float>(hx.place_cost_mc);
  }
  if (hx.bonus_temp > 0 && ctx.temp_left > 0) {
    bonus += static_cast<float>(hx.bonus_temp) * ctx.tr_val -
             static_cast<float>(hx.place_cost_mc);
    if (d.temp == -26 || d.temp == -22) bonus += ctx.prod_unit[kStdHeat] * ctx.prod_horizon;
    if (d.temp == -2 && ctx.ocean_left > 0) bonus += ctx.tr_val + 2.0f;
  }
  if (d.corp_of[at(p)] == 6 && (hx.bonus_steel > 0 || hx.bonus_titanium > 0)) {
    bonus += ctx.prod_unit[kStdSteel] * ctx.prod_horizon;
  }

  int adj_oceans = 0, adj_own_cities = 0, adj_opp_cities = 0;
  int adj_greeneries = 0, adj_own_tiles = 0, adj_open_land = 0;
  bool adj_volcanic = hx.is_volcanic;
  for (int adj : hx.neighbors) {
    if (adj < 0) continue;
    if (map_hexes[at(adj)].is_volcanic) adj_volcanic = true;
    const auto t = static_cast<TMTileType>(d.hex_tile[at(adj)]);
    if (is_ocean_tile(t)) ++adj_oceans;
    else if (is_city_tile(t)) {
      if (d.hex_owner[at(adj)] == p) ++adj_own_cities;
      else ++adj_opp_cities;
    } else if (is_greenery_tile(t)) {
      ++adj_greeneries;
      if (d.hex_owner[at(adj)] == p) ++adj_own_tiles;
    } else if (is_real_tile(t) && d.hex_owner[at(adj)] == p) {
      ++adj_own_tiles;
    } else if (t == kTileEmpty && !map_hexes[at(adj)].is_ocean_reserved) {
      ++adj_open_land;
    }
  }
  bonus += static_cast<float>(adj_oceans) * 2.0f;

  // Map-specific spatial Milestones & Awards for non-ocean owned tiles
  if (op.kind != PendingOpKind::kPlaceOcean && op.kind != PendingOpKind::kLandClaim) {
    if (hx.r >= 3 && has_open_milestone(d, TMMilestoneKind::kMsPolarExplorer)) bonus += 2.8f;
    if (adj_volcanic && has_open_milestone(d, TMMilestoneKind::kMsGeologist)) bonus += 2.8f;
    if (hx.r >= 1 && has_funded_or_open_award(d, TMAwardKind::kAwDesertSettler, true)) bonus += 1.6f;
    if (adj_oceans > 0 && has_funded_or_open_award(d, TMAwardKind::kAwEstateDealer, true)) bonus += 1.6f;
    if (adj_oceans == 0 && has_funded_or_open_award(d, TMAwardKind::kAwHighlander, true)) bonus += 1.6f;
    if (adj_own_tiles > 0 && has_funded_or_open_award(d, TMAwardKind::kAwLandscaper, true)) bonus += 1.0f;
  }

  switch (op.kind) {
    case PendingOpKind::kPlaceOcean:
      return bonus + static_cast<float>(adj_own_cities) * 1.6f +
             static_cast<float>(adj_own_tiles) * 0.6f - static_cast<float>(adj_opp_cities) * 1.2f;
    case PendingOpKind::kPlaceGreenery:
      return bonus + static_cast<float>(adj_own_cities - adj_opp_cities) * ctx.vp_val +
             static_cast<float>(adj_own_tiles) * 0.4f;
    case PendingOpKind::kPlaceCity: {
      float cap_o = (static_cast<CityPlaceMode>(op.param0) == CityPlaceMode::kCapital)
                        ? static_cast<float>(adj_oceans) * ctx.vp_val
                        : 0.0f;
      return bonus + cap_o + static_cast<float>(adj_greeneries) * ctx.vp_val +
             static_cast<float>(adj_open_land) * 1.1f;
    }
    case PendingOpKind::kPlaceSpecialTile: {
      const auto tile = static_cast<TMTileType>(op.param0);
      if (tile == kTileMiningArea || tile == kTileMiningRights) {
        const float prod_v = (hx.bonus_titanium > 0) ? ctx.prod_unit[kStdTitanium]
                                                     : ctx.prod_unit[kStdSteel];
        return bonus + prod_v * ctx.prod_horizon;
      }
      if (tile == kTileCommercialDistrict) {
        return bonus + static_cast<float>(adj_own_cities + adj_opp_cities) * ctx.vp_val;
      }
      return bonus - static_cast<float>(adj_own_cities) * 0.8f;
    }
    case PendingOpKind::kLandClaim:
      return bonus + static_cast<float>(adj_own_cities) * 2.0f +
             static_cast<float>(adj_open_land) * 0.6f;
    default:
      return bonus;
  }
}

float eval_pay_action(const TMStateData& d, int p, ActionId action, const ValCtx& ctx) noexcept {
  const int mc = static_cast<int>(d.res[at(p)][kStdMC]);
  const int sv = steel_value(d, p);
  const int tv = titanium_value(d, p);
  const int rem = static_cast<int>(d.pay_rem);
  if (action == kActPayMicrobe) {
    return (rem >= 2 || mc < rem) ? 34.0f : 8.0f;  // #P39 Psychrophiles (always prefer over raw MC)
  }
  if (action == kActPaySteel) {
    return (rem >= sv || mc < rem) ? 30.0f : -5.0f;
  }
  if (action == kActPayTitanium) {
    return (rem >= tv || mc < rem) ? 25.0f : -5.0f;
  }
  if (action == kActPayHeat) {
    return (ctx.temp_left == 0 || ctx.est_gens <= 1.2f || mc < rem) ? 15.0f : -5.0f;
  }
  return 5.0f;  // kActPayConfirmMC
}

float eval_pending_action(const TMState& st, const PendingOp& op, ActionId action,
                          const ValCtx& ctx) noexcept {
  const auto& d = st.data;
  const int p = op.player;
  const int opp = 1 - p;
  if (action == kActDecline || action == kActDone) return 0.0f;

  switch (op.kind) {
    case PendingOpKind::kOppDeltaProd:
    case PendingOpKind::kOppDeltaRes:
    case PendingOpKind::kFloodingPenalty:
      return (action == kActTargetPlayerBase + opp) ? 20.0f : -40.0f;
    case PendingOpKind::kAddCardRes: {
      const int cid = action - kActTargetCardBase;
      if (cid < 0 || cid >= kNumProjectCards) return 0.0f;
      if (cid == 32 || cid == 33 || cid == 156) return 0.45f * ctx.tr_val;
      return (static_cast<float>(kCards[cid].vp.value) /
              std::max(1.0f, static_cast<float>(kCards[cid].vp.per))) * ctx.vp_val + 1.0f;
    }
    case PendingOpKind::kRemoveCardRes: {
      const int cid = action - kActTargetCardBase;
      if (cid < 0 || cid >= kNumProjectCards) return -5.0f;
      return (d.played_by[at(cid)] == opp) ? 20.0f : -40.0f;
    }
    case PendingOpKind::kBuyOrKeepPeek: {
      const int cid = action - kActAcquireCardBase;
      return eval_card_ev(d, p, cid, ctx, true) - (op.param1 == 1 ? 3.0f : 0.0f);
    }
    case PendingOpKind::kStealRes: {
      const float s_v = static_cast<float>(std::min<int>(2, d.res[at(opp)][kStdSteel])) * ctx.res_unit[kStdSteel];
      const float m_v = static_cast<float>(std::min<int>(3, d.res[at(opp)][kStdMC]));
      return (action == kActBranchBase + 0) ? (s_v + 1.0f) : (m_v + 1.0f);
    }
    case PendingOpKind::kCopyBuildingProd: {
      if (action == kActCorpBase + 6) return ctx.prod_unit[kStdSteel] * ctx.prod_horizon;
      if (action == kActCorpBase + 15) return 3.0f * ctx.prod_unit[kStdMC] * ctx.prod_horizon;
      if (action >= kActPreludeBase && action < kActAcquireCardBase) {
        const int pid = action - kActPreludeBase;
        if (pid < 0 || pid >= kNumPreludes) return 0.0f;
        float pv = 0.0f;
        for (int r = 0; r < kNumStdRes; ++r) {
          pv += static_cast<float>(kPreludes[pid].delta_prod[at(r)]) * ctx.prod_unit[at(r)] * ctx.prod_horizon;
        }
        return pv;
      }
      const int cid = action - kActTargetCardBase;
      if (cid < 0 || cid >= kNumProjectCards) return 0.0f;
      if (cid == 206) {
        return static_cast<float>(effective_tag_count(d, p, kTagBuilding, true) / 2) *
               ctx.prod_unit[kStdMC] * ctx.prod_horizon;
      }
      if (cid == 63 || cid == 66) return ctx.prod_unit[kStdTitanium] * ctx.prod_horizon;
      float pv = 0.0f;
      for (int r = 0; r < kNumStdRes; ++r) {
        pv += static_cast<float>(kCards[cid].delta_prod[at(r)]) * ctx.prod_unit[at(r)] * ctx.prod_horizon;
      }
      return pv;
    }
    case PendingOpKind::kChooseBranch: {
      if (op.card_id == -1 && op.param0 == 14) {  // Robinson Industries lowest prod
        const int r = action - kActBranchBase;
        if (r < 0 || r >= kNumStdRes) return -10.0f;
        float v = ctx.prod_unit[at(r)] * ctx.prod_horizon;
        if (d.prod[at(p)][at(r)] == 0 && has_open_milestone(d, TMMilestoneKind::kMsGeneralist)) v += 2.5f;
        if (r == kStdEnergy && has_open_milestone(d, TMMilestoneKind::kMsEnergizer)) v += 1.5f;
        return v;
      }
      if (op.card_id == -1 && op.param0 == 17) {  // Vitor free initial award
        const int aw = action - kActAwardBase;
        if (aw < 0 || aw >= kAwardsCount) return -10.0f;
        float v = static_cast<float>(st.compute_award_score(aw, p) - st.compute_award_score(aw, opp)) * 2.5f;
        const TMAwardKind kind = kMapAwards[at(safe_map_id(d))][at(aw)].kind;
        for (int c = 0; c < kNumProjectCards; ++c) {
          if (d.hand[at(p)][at(c)] != 1) continue;
          const auto& card = kCards[c];
          if (kind == TMAwardKind::kAwScientist && card.tag_counts[kTagScience] > 0) v += 1.6f;
          if (kind == TMAwardKind::kAwSpaceBaron && card.tag_counts[kTagSpace] > 0) v += 1.2f;
          if (kind == TMAwardKind::kAwContractor && card.tag_counts[kTagBuilding] > 0) v += 1.2f;
          if (kind == TMAwardKind::kAwCelebrity && card.cost >= 20 && card.type != TMCardType::kEvent) v += 1.8f;
          if (kind == TMAwardKind::kAwPromoter && card.type == TMCardType::kEvent) v += 1.3f;
          if (kind == TMAwardKind::kAwEccentric && card.holds_res != TMResType::kResNone) v += 2.2f;
          if (kind == TMAwardKind::kAwTraveller &&
              (card.tag_counts[kTagEarth] + card.tag_counts[kTagJovian] > 0)) v += 1.5f;
        }
        return v;
      }
      const int b = action - kActBranchBase;
      if (op.card_id == 49) {
        if (action == kActTargetPlayerBase + opp) return std::min<int>(5, d.res[at(opp)][kStdPlant]) * 2.2f;
        return 6.0f;
      }
      if (op.card_id == 18 || op.card_id == 142 || op.card_id == 189) {
        const float pv = (op.card_id == 142 ? 5.0f : (op.card_id == 189 ? 4.0f : 3.0f)) * ctx.res_unit[kStdPlant];
        if (b == 0) return pv;
        return (op.card_id == 142 ? 4.0f : 2.0f) * ctx.vp_val + 0.5f;
      }
      if (op.card_id == 114) return (b == 1) ? 2.0f * ctx.prod_unit[kStdEnergy] * ctx.prod_horizon : ctx.prod_unit[kStdPlant] * ctx.prod_horizon;
      if (op.card_id == 120) {
        if (b == 0) return std::min<int>(3, d.res[at(opp)][kStdTitanium]) * ctx.res_unit[kStdTitanium];
        if (b == 1) return std::min<int>(4, d.res[at(opp)][kStdSteel]) * ctx.res_unit[kStdSteel];
        return static_cast<float>(std::min<int>(7, d.res[at(opp)][kStdMC]));
      }
      if (op.card_id == 32 || op.card_id == 33 || op.card_id == 156) return (b == 0) ? 10.0f : 4.0f;
      if (op.card_id == 68) return (b == 1) ? 8.0f : 6.0f;
      if (op.card_id == 133) return (b == 1) ? 4.0f : 2.5f;
      return 1.0f;
    }
    case PendingOpKind::kSelectAmount: {
      const int amt = action - kActSelectAmountBase;
      if (op.card_id == 151) {
        return (ctx.temp_left == 0 || ctx.est_gens <= 2.5f) ? static_cast<float>(amt) : -static_cast<float>(amt);
      }
      return static_cast<float>(amt);
    }
    case PendingOpKind::kViralEnhancersTrigger:
      return (action == kActBranchBase + 0) ? ctx.res_unit[kStdPlant] : 0.8f * ctx.vp_val;
    case PendingOpKind::kOlympusConfTrigger:
      return (action == kActBranchBase + 1) ? ctx.card_val : 1.0f;
    case PendingOpKind::kDiscardHand: {
      const int cid = action - kActDiscardCardBase;
      const float draw_gain = (op.param1 > 0) ? (ctx.card_val - 0.5f) : 0.0f;
      return draw_gain - eval_card_ev(d, p, cid, ctx, true);
    }
    case PendingOpKind::kSellPatents: {
      const int cid = action - kActDiscardCardBase;
      return 1.0f - eval_card_ev(d, p, cid, ctx, true);
    }
    case PendingOpKind::kValleyTrustPick: {
      const int pid = action - kActPreludeBase;
      return eval_prelude_ev(st, p, pid, static_cast<int>(d.corp_of[at(p)]),
                             static_cast<int>(d.res[at(p)][kStdMC]), ctx);
    }
    case PendingOpKind::kPlayPrelude: {
      const int cid = action - kActPlayCardBase;
      return eval_card_ev(d, p, cid, ctx, false);
    }
    default:
      return 1.0f;
  }
}

std::vector<double> score_rule_v1(const TMState& st, const std::vector<ActionId>& legal) {
  const auto& d = st.data;
  const int p = d.current_player;
  std::vector<double> scores(legal.size(), 0.0);
  if (legal.empty() || p < 0 || p >= d.num_players) return scores;

  const ValCtx ctx = make_val_ctx(d, p);
  const ValCtx opp_ctx = make_val_ctx(d, 1 - p);

  for (std::size_t i = 0; i < legal.size(); ++i) {
    const ActionId a = legal[i];
    double s = 0.0;
    switch (d.phase) {
      case kPhaseSetupCorp:
        s = eval_corp_setup(d, p, a - kActCorpBase, ctx);
        break;
      case kPhaseSetupPrelude: {
        const int pid = a - kActPreludeBase;
        int picked_n = 0;
        for (int k = 0; k < kMaxPreludeHand; ++k) {
          if (d.prelude_hand[at(p)][at(k)] >= 0) ++picked_n;
        }
        if (picked_n == 1 && d.prelude_hand[at(p)][0] >= 0) {
          s = eval_prelude_pair(st, p, static_cast<int>(d.prelude_hand[at(p)][0]), pid, ctx);
        } else {
          float best_pair = -1e9f;
          for (int k = 0; k < kMaxPreludeDeal; ++k) {
            const int pid2 = static_cast<int>(d.prelude_deal[at(p)][at(k)]);
            if (pid2 > pid) {
              best_pair = std::max(best_pair, eval_prelude_pair(st, p, pid, pid2, ctx));
            }
          }
          if (best_pair > -1e8f) {
            s = best_pair;
          } else {
            const int corp = (d.corp_of[at(p)] >= 0) ? static_cast<int>(d.corp_of[at(p)])
                                                     : static_cast<int>(d.setup_corp_choice[at(p)]);
            s = eval_prelude_ev(st, p, pid, corp, static_cast<int>(d.res[at(p)][kStdMC]), ctx);
          }
        }
        break;
      }
      case kPhasePlayPrelude:
        s = eval_play_prelude_order(st, p, a - kActPreludeBase, ctx);
        break;
      case kPhaseSetupKeep:
        if (a == kActDone) {
          s = 0.0;
        } else {
          const int cid = a - kActAcquireCardBase;
          const int corp = d.setup_corp_choice[at(p)];
          const float tax = (corp == 0) ? 0.0f : 3.0f;
          const int rem_mc = (corp >= 0 && corp < kNumCorporations)
                                 ? static_cast<int>(kCorps[corp].starting_mc) -
                                       static_cast<int>(d.setup_kept_count[at(p)]) * static_cast<int>(tax)
                                 : 0;
          const float cash_pen = (rem_mc <= 15 && kCards[cid].cost > 12) ? 2.5f : 0.0f;
          s = eval_card_ev(d, p, cid, ctx, true) - tax - cash_pen;
        }
        break;
      case kPhaseDraftPick: {
        const int cid = a - kActAcquireCardBase;
        const float my_ev = eval_card_ev(d, p, cid, ctx, true);
        const float opp_ev = eval_card_ev(d, 1 - p, cid, opp_ctx, true);
        s = my_ev + 0.45f * std::max(0.0f, opp_ev);
        break;
      }
      case kPhaseBuyCards:
        if (a == kActDone) {
          s = 0.0;
        } else {
          const int cid = a - kActAcquireCardBase;
          int bought = 0;
          for (int k = 0; k < kMaxDraftCards; ++k) {
            const int kc = d.draft_kept[at(p)][at(k)];
            if (kc >= 0 && kc < kNumProjectCards && d.hand[at(p)][at(kc)] == 1) ++bought;
          }
          const int avail = static_cast<int>(d.res[at(p)][kStdMC]) +
                            (d.corp_of[at(p)] == 3 ? static_cast<int>(d.res[at(p)][kStdHeat]) : 0) -
                            3 * bought;
          const float tight_pen = (avail <= 9) ? 2.2f : 0.0f;
          s = eval_card_ev(d, p, cid, ctx, true) - 3.0f - tight_pen;
        }
        break;
      case kPhaseMain:
        s = eval_main_action(st, p, a, ctx);
        break;
      case kPhasePay:
        s = eval_pay_action(d, p, a, ctx);
        break;
      case kPhaseSelectHex:
        s = st.has_pending_op() ? eval_hex_action(st, st.top_op(), a - kActHexBase, ctx) : 0.0f;
        break;
      case kPhaseLastForest:
        s = (a == kActPlantToGreenery) ? 10.0 : 0.0;
        break;
      default:
        s = st.has_pending_op() ? eval_pending_action(st, st.top_op(), a, ctx) : 0.0f;
        break;
    }
    scores[i] = s;
  }
  return scores;
}

void finalize_sorted_result(HeuristicResult& res) {
  const std::size_t n = res.actions.size();
  if (n <= 1 || res.scores.size() != n) return;
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return res.scores[a] > res.scores[b];
  });
  std::vector<ActionId> sorted_actions(n);
  std::vector<double> sorted_scores(n);
  for (std::size_t i = 0; i < n; ++i) {
    sorted_actions[i] = res.actions[order[i]];
    sorted_scores[i] = res.scores[order[i]];
  }
  res.actions = std::move(sorted_actions);
  res.scores = std::move(sorted_scores);
}

std::unique_ptr<IGameState> determinize_world(const IGameState& masked_state,
                                              const IBeliefTracker* tracker,
                                              int observer,
                                              std::mt19937_64& rng) {
  auto world = masked_state.clone_state();
  if (tracker) {
    tracker->randomize_unseen(*world, observer, rng);
  } else {
    TMBeliefTracker fallback;
    fallback.randomize_unseen(*world, observer, rng);
  }
  return world;
}

ActionId pick_rule_argmax(const TMState& st, const std::vector<ActionId>& legal) {
  if (legal.size() <= 1) return legal.empty() ? kActPass : legal[0];
  const auto scores = score_rule_v1(st, legal);
  std::size_t best_i = 0;
  for (std::size_t i = 1; i < scores.size(); ++i) {
    if (scores[i] > scores[best_i]) best_i = i;
  }
  return legal[best_i];
}

std::vector<int> shortlist_actions(const TMState& st,
                                   const std::vector<ActionId>& legal,
                                   const std::vector<double>& rule_scores,
                                   int limit,
                                   bool include_second_skip) {
  const int n = static_cast<int>(legal.size());
  if (n <= limit) {
    std::vector<int> all(static_cast<std::size_t>(n));
    std::iota(all.begin(), all.end(), 0);
    std::stable_sort(all.begin(), all.end(), [&](int a, int b) {
      return rule_scores[static_cast<std::size_t>(a)] > rule_scores[static_cast<std::size_t>(b)];
    });
    return all;
  }

  std::vector<int> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return rule_scores[static_cast<std::size_t>(a)] > rule_scores[static_cast<std::size_t>(b)];
  });

  std::vector<int> kept;
  kept.reserve(static_cast<std::size_t>(limit));
  std::vector<std::uint8_t> used(static_cast<std::size_t>(n), 0);
  auto add_idx = [&](int idx) {
    if (idx >= 0 && idx < n && !used[static_cast<std::size_t>(idx)]) {
      used[static_cast<std::size_t>(idx)] = 1;
      kept.push_back(idx);
    }
  };

  if (st.data.phase == kPhaseMain) {
    for (int i = 0; i < n; ++i) {
      const ActionId a = legal[static_cast<std::size_t>(i)];
      if (a == kActPass || (include_second_skip && a == kActSkipSecond) ||
          a == kActPlantToGreenery || a == kActHeatToTemp ||
          (a >= kActMilestoneBase && a < kActAwardBase)) {
        add_idx(i);
      }
    }
  }
  for (int idx : order) {
    if (static_cast<int>(kept.size()) >= limit) break;
    add_idx(idx);
  }
  return kept;
}

void finish_op_stack(TMState& s, const IGameRules& rules, std::mt19937_64& rng) {
  for (int step = 0; step < 32 && !s.is_terminal(); ++step) {
    const auto ph = s.data.phase;
    if (ph == kPhaseMain || ph == kPhaseDraftPick || ph == kPhaseBuyCards ||
        ph == kPhaseLastForest || ph == kPhaseSetupCorp || ph == kPhaseSetupPrelude ||
        ph == kPhaseSetupKeep || ph == kPhasePlayPrelude) {
      break;
    }
    auto opts = rules.legal_actions(s);
    if (opts.empty()) break;
    const ActionId act = pick_rule_argmax(s, opts);
    rules.do_action_fast(s, act, rng);
  }
}

struct BeamLine {
  double value = 0.0;
  std::int64_t order = 0;
  TMState state;
  int root = 0;
};

void simulate_opp_replies(TMState& s,
                          int mover,
                          bool full_gen,
                          const IGameRules& rules,
                          std::mt19937_64& rng) {
  const int opp = 1 - mover;
  const int start_gen = s.data.gen;
  const int max_steps = full_gen ? 16 : 2;
  for (int step = 0; step < max_steps && !s.is_terminal(); ++step) {
    const auto& d = s.data;
    if (d.gen != start_gen || d.phase != kPhaseMain ||
        d.current_player != opp || d.passed[at(opp)] != 0) {
      break;
    }
    auto opts = rules.legal_actions(s);
    if (opts.empty()) break;
    const ActionId act = pick_rule_argmax(s, opts);
    // Stop before opp passes so on_both_passed does not advance generations prematurely.
    if (act == kActPass) break;
    rules.do_action_fast(s, act, rng);
    finish_op_stack(s, rules, rng);
  }
}

void expand_whole_turns(const TMState& base,
                        int mover,
                        const std::vector<ActionId>* explicit_roots,
                        const IGameRules& rules,
                        const TMLookaheadConfig& cfg,
                        std::int64_t base_order,
                        std::mt19937_64& rng,
                        std::vector<BeamLine>& out) {
  auto finalize_leaf = [&](TMState& s, int root_idx, std::int64_t ord) {
    const bool mover_passed = (!s.is_terminal() && s.data.phase == kPhaseMain &&
                               s.data.gen == base.data.gen && s.data.passed[at(mover)] != 0);
    simulate_opp_replies(s, mover, mover_passed, rules, rng);
    out.push_back({evaluate_position(s, mover), ord, std::move(s), root_idx});
  };

  auto finish_and_branch_a2 = [&](TMState& s1, int root_idx, std::int64_t sub_order) {
    finish_op_stack(s1, rules, rng);
    if (!s1.is_terminal() && s1.data.phase == kPhaseMain &&
        s1.data.current_player == mover && s1.data.action_step == 1) {
      auto opts2 = rules.legal_actions(s1);
      if (opts2.empty()) {
        finalize_leaf(s1, root_idx, sub_order);
        return;
      }
      auto scores2 = score_rule_v1(s1, opts2);
      auto keep2 = shortlist_actions(s1, opts2, scores2, cfg.follow_second, true);
      for (std::size_t j = 0; j < keep2.size(); ++j) {
        TMState s2 = s1;
        rules.do_action_fast(s2, opts2[static_cast<std::size_t>(keep2[j])], rng);
        finish_op_stack(s2, rules, rng);
        finalize_leaf(s2, root_idx, sub_order * 32 + static_cast<std::int64_t>(j));
      }
      return;
    }
    finalize_leaf(s1, root_idx, sub_order);
  };

  if (explicit_roots != nullptr) {
    for (int r = 0; r < static_cast<int>(explicit_roots->size()); ++r) {
      TMState s1 = base;
      rules.do_action_fast(s1, (*explicit_roots)[static_cast<std::size_t>(r)], rng);
      finish_and_branch_a2(s1, r, base_order * 64 + r);
    }
    return;
  }

  auto opts1 = rules.legal_actions(base);
  if (opts1.empty()) return;
  auto scores1 = score_rule_v1(base, opts1);
  auto keep1 = shortlist_actions(base, opts1, scores1, cfg.follow_first, false);
  for (std::size_t i = 0; i < keep1.size(); ++i) {
    TMState s1 = base;
    rules.do_action_fast(s1, opts1[static_cast<std::size_t>(keep1[i])], rng);
    finish_and_branch_a2(s1, 0, base_order * 64 + static_cast<std::int64_t>(i));
  }
}

void prune_beam(std::vector<BeamLine>& lines, int width, int max_per_root, int num_roots) {
  auto by_val = [](const BeamLine& a, const BeamLine& b) {
    return a.value != b.value ? a.value > b.value : a.order < b.order;
  };
  std::stable_sort(lines.begin(), lines.end(), by_val);
  if (static_cast<int>(lines.size()) <= width) return;

  const int cap = (max_per_root <= 0 || num_roots < 2) ? width : max_per_root;
  if (cap >= width) {
    lines.resize(static_cast<std::size_t>(width));
    return;
  }

  std::vector<int> counts(static_cast<std::size_t>(num_roots), 0);
  std::vector<BeamLine> kept;
  std::vector<BeamLine> overflow;
  kept.reserve(static_cast<std::size_t>(width));
  overflow.reserve(static_cast<std::size_t>(width));
  for (BeamLine& ln : lines) {
    if (static_cast<int>(kept.size()) < width &&
        counts[static_cast<std::size_t>(ln.root)] < cap) {
      ++counts[static_cast<std::size_t>(ln.root)];
      kept.push_back(std::move(ln));
    } else if (static_cast<int>(overflow.size()) < width) {
      overflow.push_back(std::move(ln));
    }
  }
  for (std::size_t i = 0;
       i < overflow.size() && static_cast<int>(kept.size()) < width; ++i) {
    kept.push_back(std::move(overflow[i]));
  }
  std::stable_sort(kept.begin(), kept.end(), by_val);
  lines = std::move(kept);
}

bool is_rule_only_phase(TMPhase ph) noexcept {
  return ph == kPhaseSetupCorp || ph == kPhaseSetupPrelude ||
         ph == kPhaseSetupKeep || ph == kPhasePlayPrelude ||
         ph == kPhaseDraftPick || ph == kPhaseBuyCards ||
         ph == kPhaseLastForest;
}

std::vector<double> run_beam_search(const TMState& world,
                                    int mover,
                                    const IGameRules& rules,
                                    const std::vector<ActionId>& legal,
                                    const TMLookaheadConfig& cfg,
                                    std::mt19937_64& rng) {
  auto rule_scores = score_rule_v1(world, legal);
  if (legal.size() <= 1 || is_rule_only_phase(static_cast<TMPhase>(world.data.phase))) {
    return rule_scores;
  }

  const int root_limit = (world.data.phase == kPhaseSelectHex) ? cfg.max_hex_roots : cfg.max_roots;
  std::vector<int> kept_idx = shortlist_actions(world, legal, rule_scores, root_limit, true);
  std::vector<ActionId> kept_roots;
  kept_roots.reserve(kept_idx.size());
  for (int idx : kept_idx) kept_roots.push_back(legal[static_cast<std::size_t>(idx)]);

  const int num_roots = static_cast<int>(kept_roots.size());
  std::vector<BeamLine> beam;
  expand_whole_turns(world, mover, &kept_roots, rules, cfg, 0, rng, beam);

  std::vector<double> d0_best(static_cast<std::size_t>(num_roots),
                              -std::numeric_limits<double>::infinity());
  for (const BeamLine& ln : beam) {
    auto& slot = d0_best[static_cast<std::size_t>(ln.root)];
    slot = std::max(slot, ln.value);
  }
  prune_beam(beam, cfg.width, cfg.max_per_root, num_roots);

  for (int d = 1; d < cfg.depth; ++d) {
    std::vector<BeamLine> reached;
    for (BeamLine& ln : beam) {
      if (ln.state.is_terminal() || ln.state.data.phase != kPhaseMain ||
          ln.state.data.passed[at(mover)] != 0) {
        reached.push_back(std::move(ln));
        continue;
      }
      TMState next_s = ln.state;
      next_s.data.current_player = static_cast<std::int8_t>(mover);
      next_s.data.action_step = 0;
      std::vector<BeamLine> children;
      expand_whole_turns(next_s, mover, nullptr, rules, cfg, ln.order, rng, children);
      if (children.empty()) {
        reached.push_back(std::move(ln));
        continue;
      }
      for (BeamLine& ch : children) {
        ch.root = ln.root;
        reached.push_back(std::move(ch));
      }
    }
    prune_beam(reached, cfg.width, cfg.max_per_root, num_roots);
    beam = std::move(reached);
  }

  std::vector<double> final_best(static_cast<std::size_t>(num_roots),
                                 -std::numeric_limits<double>::infinity());
  double min_surviving = std::numeric_limits<double>::infinity();
  for (const BeamLine& ln : beam) {
    auto& slot = final_best[static_cast<std::size_t>(ln.root)];
    slot = std::max(slot, ln.value);
  }
  for (double v : final_best) {
    if (std::isfinite(v)) min_surviving = std::min(min_surviving, v);
  }
  if (!std::isfinite(min_surviving)) min_surviving = 0.0;

  double max_pruned_d0 = -std::numeric_limits<double>::infinity();
  for (int r = 0; r < num_roots; ++r) {
    if (!std::isfinite(final_best[static_cast<std::size_t>(r)]) &&
        std::isfinite(d0_best[static_cast<std::size_t>(r)])) {
      max_pruned_d0 = std::max(max_pruned_d0, d0_best[static_cast<std::size_t>(r)]);
    }
  }

  double min_kept_score = min_surviving;
  std::vector<double> out(legal.size(), 0.0);
  std::vector<std::uint8_t> is_kept(legal.size(), 0);
  for (int r = 0; r < num_roots; ++r) {
    const std::size_t orig = static_cast<std::size_t>(kept_idx[static_cast<std::size_t>(r)]);
    is_kept[orig] = 1;
    double val = final_best[static_cast<std::size_t>(r)];
    if (!std::isfinite(val)) {
      const double d0 = std::isfinite(d0_best[static_cast<std::size_t>(r)])
                            ? d0_best[static_cast<std::size_t>(r)]
                            : rule_scores[orig];
      val = min_surviving - 1.0 - std::max(0.0, (std::isfinite(max_pruned_d0) ? max_pruned_d0 : d0) - d0);
    }
    out[orig] = val;
    min_kept_score = std::min(min_kept_score, val);
  }

  double max_dropped_rule = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < legal.size(); ++i) {
    if (!is_kept[i]) max_dropped_rule = std::max(max_dropped_rule, rule_scores[i]);
  }
  for (std::size_t i = 0; i < legal.size(); ++i) {
    if (!is_kept[i]) {
      out[i] = min_kept_score - 1.0 - 0.05 * std::max(0.0, max_dropped_rule - rule_scores[i]);
    }
  }
  return out;
}

double run_single_rollout(const TMState& world,
                          ActionId cand_action,
                          int mover,
                          int replies,
                          const IGameRules& rules,
                          std::mt19937_64& rng) {
  TMState line = world;
  rules.do_action_fast(line, cand_action, rng);

  int cycles_done = 0;
  int main_turns = 0;
  int prev_main_player = mover;
  bool was_in_main = (world.data.phase == kPhaseMain);
  const int start_gen = world.data.gen;

  for (int step = 0; step < 96 && !line.is_terminal(); ++step) {
    const auto& ld = line.data;
    if (ld.phase == kPhaseMain && ld.action_step == 0) {
      const int cur_p = ld.current_player;
      if (!was_in_main || cur_p != prev_main_player || ld.gen > start_gen) {
        ++main_turns;
        if (cur_p == mover && (prev_main_player != mover || ld.gen > start_gen)) {
          ++cycles_done;
          if (cycles_done >= replies) break;
        }
        prev_main_player = cur_p;
      }
      if (main_turns >= replies * 2 + 1 || ld.gen >= start_gen + 2) break;
      was_in_main = true;
    } else if (ld.phase != kPhaseMain) {
      was_in_main = false;
    }
    auto opts = rules.legal_actions(line);
    if (opts.empty()) break;
    const ActionId chosen = pick_rule_argmax(line, opts);
    rules.do_action_fast(line, chosen, rng);
  }
  return evaluate_position(line, mover);
}

}  // namespace

double evaluate_position(const TMState& st, int me) noexcept {
  const auto& d = st.data;
  if (me < 0 || me >= d.num_players) return 0.0;
  const int opp = 1 - me;

  if (st.is_terminal()) {
    const int vp_me = st.compute_final_vp(me);
    const int vp_opp = st.compute_final_vp(opp);
    const int mc_me = static_cast<int>(d.res[at(me)][kStdMC]);
    const int mc_opp = static_cast<int>(d.res[at(opp)][kStdMC]);
    const int diff = vp_me - vp_opp;
    double win_bonus = 0.0;
    if (diff > 0) win_bonus = 500.0;
    else if (diff < 0) win_bonus = -500.0;
    else if (mc_me > mc_opp) win_bonus = 500.0;
    else if (mc_me < mc_opp) win_bonus = -500.0;
    return static_cast<double>(diff) * 10.0 +
           static_cast<double>(mc_me - mc_opp) * 0.05 + win_bonus;
  }

  auto eval_side = [&](int p) -> double {
    const int other = 1 - p;
    const ValCtx ctx = make_val_ctx(d, p);
    const VPBreakdown bd = st.compute_vp_breakdown(p);

    // 1. Real-time 9-item VP breakdown
    double val = static_cast<double>(bd.tr) * ctx.tr_val;
    val += static_cast<double>(bd.milestones + bd.greeneries + bd.cities +
                               bd.static_cards + bd.dynamic_cards) * ctx.vp_val;
    if (bd.awards > 0) {
      double aw_cert = (ctx.est_gens <= 2.0f) ? 0.90 : (ctx.est_gens <= 4.5f ? 0.58 : 0.18);
      const double needed = std::max(3.0, static_cast<double>(ctx.est_gens) * 1.95);
      for (int a = 0; a < kAwardsCount; ++a) {
        if (d.award_funded_by[at(a)] < 0) continue;
        const int diff_aw = st.compute_award_score(a, p) - st.compute_award_score(a, other);
        if (diff_aw >= 2) {
          const double lead_cert =
              0.18 + 0.74 * std::min(1.0, static_cast<double>(diff_aw - 1) / needed);
          aw_cert = std::max(aw_cert, lead_cert);
        }
      }
      val += static_cast<double>(bd.awards) * ctx.vp_val * aw_cert;
    }
    val += static_cast<double>(bd.potential_greeneries) * 1.5;
    val += static_cast<double>(bd.tiebreak_mc) * 0.01;

    // 2. Horizon-scaled 6-resource production NPV
    for (int r = 0; r < kNumStdRes; ++r) {
      val += static_cast<double>(d.prod[at(p)][at(r)]) * ctx.prod_unit[at(r)] * ctx.prod_horizon;
    }

    // 3. 6 resources + Psychrophiles microbes converted to M€ (adjusting for in-flight payment)
    for (int r = 0; r < kNumStdRes; ++r) {
      int amt = static_cast<int>(d.res[at(p)][at(r)]);
      if (d.phase == kPhasePay && d.current_player == p) {
        if (r == kStdMC) amt -= static_cast<int>(d.pay_rem);
        else if (r == kStdSteel) amt -= static_cast<int>(d.pay_steel_used);
        else if (r == kStdTitanium) amt -= static_cast<int>(d.pay_titanium_used);
        else if (r == kStdHeat) amt -= static_cast<int>(d.pay_heat_used);
      }
      val += static_cast<double>(amt) * ctx.res_unit[at(r)];
    }
    if (is_card_in_play(d, p, 211)) {
      int mic = static_cast<int>(d.card_res[211]);
      if (d.phase == kPhasePay && d.current_player == p) {
        mic -= static_cast<int>(d.pay_microbe_used);
      }
      if (mic > 0) {
        val += static_cast<double>(mic) * (ctx.total_left > 0 ? 1.55 : 0.80);
      }
    }

    // 4. Best playable hand card NPV (visible cards or masked hand_count fallback)
    int visible_cnt = 0;
    std::array<std::pair<float, bool>, kMaxSetupDeal + 32> hand_evs{};
    int ev_n = 0;
    std::vector<std::pair<float, bool>> extra_evs;
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d.hand[at(p)][at(c)] == 1) {
        ++visible_cnt;
        const float ev = eval_card_ev(d, p, c, ctx, true);
        if (ev > 1.0f) {
          const bool ready = check_card_req(d, p, c) && can_afford_card(st, p, c);
          if (ev_n < static_cast<int>(hand_evs.size())) {
            hand_evs[at(ev_n++)] = {ev, ready};
          } else {
            extra_evs.emplace_back(ev, ready);
          }
        }
      }
    }
    if (visible_cnt > 0) {
      val += static_cast<double>(d.hand_count[at(p)]) * 1.0;
      auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
      auto add_hand_opts = [&](const std::pair<float, bool>* ptr, int n_ev) {
        const int cap = std::min(n_ev, 6);
        for (int i = 0; i < cap; ++i) {
          const float net_above_floor = std::max(0.0f, ptr[i].first - 1.0f);
          const float w = ptr[i].second ? (i < 3 ? 0.55f : 0.35f) : (i < 3 ? 0.28f : 0.15f);
          val += static_cast<double>(std::clamp(net_above_floor * w, 0.0f, 12.0f));
        }
      };
      if (extra_evs.empty()) {
        std::sort(hand_evs.begin(), hand_evs.begin() + ev_n, cmp);
        add_hand_opts(hand_evs.data(), ev_n);
      } else {
        for (int i = 0; i < ev_n; ++i) extra_evs.push_back(hand_evs[at(i)]);
        std::sort(extra_evs.begin(), extra_evs.end(), cmp);
        add_hand_opts(extra_evs.data(), static_cast<int>(extra_evs.size()));
      }
    } else if (d.hand_count[at(p)] > 0) {
      val += static_cast<double>(d.hand_count[at(p)]) * 2.4;
    }

    // 5. Unclaimed 4-map milestone race progress
    if (d.milestones_claimed_count < kMaxMilestonesClaimed) {
      for (int m = 0; m < kMilestonesCount; ++m) {
        if (d.milestone_owner[at(m)] >= 0) continue;
        const int target = std::max(1, milestone_target(d, m));
        const int prog = milestone_progress(d, p, m);
        const float frac = std::clamp(static_cast<float>(prog) / static_cast<float>(target),
                                      0.0f, 1.0f);
        val += static_cast<double>(frac * frac * 3.8f);
        if (prog >= target && d.res[at(p)][kStdMC] >= milestone_cost(d)) {
          val += 2.5;
        }
      }
    }

    // 6. Plant exposure risk penalty
    if (!has_protected_habitats(d, p) && d.res[at(p)][kStdPlant] >= 4 &&
        d.passed[at(other)] == 0) {
      const int opp_power = static_cast<int>(d.res[at(other)][kStdMC]) +
                            static_cast<int>(d.res[at(other)][kStdTitanium]) *
                                titanium_value(d, other);
      if (opp_power >= 12 || d.hand_count[at(other)] > 0) {
        const int exposed = std::min<int>(d.res[at(p)][kStdPlant], 8);
        val -= static_cast<double>(exposed) * ctx.res_unit[kStdPlant] * 0.24;
      }
    }

    // 7. Lasting engine, discount, and active-action cards ongoing value
    for (int cid = 0; cid < kNumProjectCards; ++cid) {
      if (d.played_by[at(cid)] != p) continue;
      const auto& card = kCards[cid];
      val += static_cast<double>(card.discount_all) * 2.0 * ctx.prod_horizon;
      val += static_cast<double>(card.discount_space) * 0.80 * ctx.prod_horizon;
      val += static_cast<double>(card.discount_earth) * 0.70 * ctx.prod_horizon;
      val += static_cast<double>(card.discount_power + card.discount_building +
                                 card.discount_science) * 0.50 * ctx.prod_horizon;
      if (card.has_action) {
        const double rem_gens = std::max(
            0.0, std::min<double>(ctx.est_gens, 5.5) - (d.active_used[at(cid)] ? 1.0 : 0.25));
        if (card.vp.type == TMVpType::kVpPerRes) {
          double rate = (card.holds_res == TMResType::kResScience) ? 0.50 : 0.85;
          double per_act_gain =
              (static_cast<double>(card.vp.value) / std::max(1, static_cast<int>(card.vp.per))) *
              ctx.vp_val;
          if (cid == 27) {  // Security Fleet: spends 1 Ti per activation
            const bool has_ti = d.prod[at(p)][kStdTitanium] > 0 || d.res[at(p)][kStdTitanium] > 0;
            rate = has_ti ? 0.85 : 0.25;
            per_act_gain = std::max(0.2, per_act_gain - 0.90 * ctx.res_unit[kStdTitanium]);
          } else if (cid == 94) {  // Physics Complex: spends 6 Energy
            per_act_gain = std::max(0.2, per_act_gain - 6.0 * ctx.res_unit[kStdEnergy]);
          }
          val += rem_gens * rate * per_act_gain;
        } else if (cid == 207) {
          val += rem_gens * (2.0 * ctx.card_val - 0.5);
        } else if (cid == 12) {
          val += rem_gens * 2.4;
        } else if (cid == 13 || cid == 198) {
          val += rem_gens * 1.4;
        } else if (cid == 5 || cid == 109) {
          val += rem_gens * 1.6;
        } else if (cid == 11 || cid == 186) {
          val += rem_gens * 1.1;
        } else if (cid == 32 || cid == 33 || cid == 156) {
          val += rem_gens * 0.35 * ctx.tr_val;
        } else if (cid == 211) {
          val += rem_gens * 1.45;
        } else {
          val += rem_gens * 0.9;
        }
      }
    }
    if (is_card_in_play(d, p, 22)) val += std::min(static_cast<double>(ctx.ocean_left), 4.0) * 1.5;
    if (is_card_in_play(d, p, 155)) val += 0.9 * ctx.prod_horizon;
    if (is_card_in_play(d, p, 171)) val += 0.8 * ctx.prod_horizon;
    static constexpr std::array<int, 10> kTriggerEngines = {30, 37, 72, 73, 108, 127, 130, 146, 184, 199};
    for (int cid : kTriggerEngines) {
      if (is_card_in_play(d, p, cid)) val += 0.9 * ctx.prod_horizon;
    }

    return val;
  };

  return eval_side(me) - eval_side(opp);
}

HeuristicResult TMHeuristic::pick(IGameState& masked_state,
                                  const IBeliefTracker* /*tracker*/,
                                  const IGameRules& rules,
                                  std::uint64_t /*rng_seed*/) const {
  const auto& st = checked_cast<TMState>(masked_state);
  HeuristicResult res;
  res.actions = rules.legal_actions(masked_state);
  res.scores = score_rule_v1(st, res.actions);
  finalize_sorted_result(res);
  return res;
}

HeuristicResult TMBeamHeuristic::pick(IGameState& masked_state,
                                      const IBeliefTracker* tracker,
                                      const IGameRules& rules,
                                      std::uint64_t rng_seed) const {
  const int p = masked_state.current_player();
  std::mt19937_64 rng(rng_seed ^ 0x4245414dULL);
  auto world_ptr = determinize_world(masked_state, tracker, p, rng);
  const auto& world = checked_cast<TMState>(*world_ptr);

  HeuristicResult res;
  res.actions = rules.legal_actions(world);
  if (res.actions.empty()) return res;
  res.scores = run_beam_search(world, p, rules, res.actions, cfg_, rng);
  finalize_sorted_result(res);
  return res;
}

HeuristicResult TMMCHeuristic::pick(IGameState& masked_state,
                                    const IBeliefTracker* tracker,
                                    const IGameRules& rules,
                                    std::uint64_t rng_seed) const {
  const auto started = std::chrono::steady_clock::now();
  const int p = masked_state.current_player();
  std::mt19937_64 rng(rng_seed ^ 0x4d43424dULL);

  auto beam_world_ptr = determinize_world(masked_state, tracker, p, rng);
  const auto& beam_world = checked_cast<TMState>(*beam_world_ptr);

  HeuristicResult res;
  res.actions = rules.legal_actions(beam_world);
  if (res.actions.empty()) return res;

  std::vector<double> beam_scores =
      run_beam_search(beam_world, p, rules, res.actions, cfg_.beam, rng);

  if (res.actions.size() < 2 ||
      is_rule_only_phase(static_cast<TMPhase>(beam_world.data.phase))) {
    res.scores = std::move(beam_scores);
    finalize_sorted_result(res);
    return res;
  }

  std::vector<std::size_t> order(res.actions.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return beam_scores[a] > beam_scores[b];
  });
  const std::size_t cand_n = std::min<std::size_t>(
      order.size(), static_cast<std::size_t>(std::max(2, cfg_.candidates)));
  order.resize(cand_n);

  std::vector<double> total(cand_n, 0.0);
  std::vector<int> counts(cand_n, 0);
  for (int r = 0; r < cfg_.rollouts; ++r) {
    if (r > 0 && cfg_.seconds > 0.0) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      if (elapsed >= cfg_.seconds) break;
    }
    const std::uint64_t rseed = rng();
    std::mt19937_64 world_rng(rseed);
    auto world_ptr = determinize_world(masked_state, tracker, p, world_rng);
    const auto& world = checked_cast<TMState>(*world_ptr);
    const auto world_legal = rules.legal_actions(world);

    for (std::size_t c = 0; c < cand_n; ++c) {
      const ActionId act = res.actions[order[c]];
      const bool is_leg =
          std::find(world_legal.begin(), world_legal.end(), act) != world_legal.end();
      if (is_leg) {
        std::mt19937_64 line_rng(rseed);
        total[c] += run_single_rollout(world, act, p, cfg_.replies, rules, line_rng);
      } else {
        total[c] += evaluate_position(world, p);
      }
      ++counts[c];
    }
  }

  std::vector<std::uint8_t> in_cands(res.actions.size(), 0);
  std::vector<double> final_scores(res.actions.size(), 0.0);
  double min_cand = std::numeric_limits<double>::infinity();
  for (std::size_t c = 0; c < cand_n; ++c) {
    const std::size_t idx = order[c];
    in_cands[idx] = 1;
    const double mean = (counts[c] > 0) ? (total[c] / static_cast<double>(counts[c])) : 0.0;
    const double v = mean + cfg_.prior_weight * beam_scores[idx];
    final_scores[idx] = v;
    min_cand = std::min(min_cand, v);
  }
  if (!std::isfinite(min_cand)) min_cand = 0.0;

  double max_rest_beam = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < res.actions.size(); ++i) {
    if (!in_cands[i]) max_rest_beam = std::max(max_rest_beam, beam_scores[i]);
  }
  for (std::size_t i = 0; i < res.actions.size(); ++i) {
    if (!in_cands[i]) {
      final_scores[i] = min_cand - 1.0 - std::max(0.0, max_rest_beam - beam_scores[i]);
    }
  }

  res.scores = std::move(final_scores);
  finalize_sorted_result(res);
  return res;
}

}  // namespace board_ai::terraformingmars
