#include "tm_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tm_belief.h"
#include "tm_rules.h"

namespace board_ai::terraformingmars {

namespace {

using Enc = TMTokenEncoder;

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline bool valid_card(int c) noexcept { return c >= 0 && c < kNumProjectCards; }
inline bool valid_corp(int k) noexcept { return k >= 0 && k < kNumCorporations; }
inline bool valid_prelude(int p) noexcept { return p >= 0 && p < kNumPreludes; }
inline int safe_map_id(const TMStateData& d) noexcept {
  return (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
}
inline const auto& current_map(const TMStateData& d) noexcept {
  return kMaps[at(safe_map_id(d))];
}

// Relation hub IDs in [1, Enc::kRelMaxId] (0 = none).
constexpr int kRelTagBase = 1;       // 1..12 (kTagBuilding..kTagWild)
constexpr int kRelTrigSci = 13;
constexpr int kRelTrigBio = 14;
constexpr int kRelTrigEvent = 15;
constexpr int kRelTrigCity = 16;
constexpr int kRelTrigOcean = 17;
constexpr int kRelTrigDiscount = 18;
constexpr int kRelTrigJovian = 19;
constexpr int kRelTrigResHolder = 20;
constexpr int kRelMilestoneBase = 25;  // 25..29
constexpr int kRelAwardBase = 30;      // 30..34
constexpr int kRelPlayerMe = 35;
constexpr int kRelPlayerOpp = 36;
constexpr int kRelHexPlant = 45;
constexpr int kRelHexMineral = 46;
constexpr int kRelHexCard = 47;
constexpr int kRelHexAdjOcean = 48;
constexpr int kRelHexOceanRes = 49;

float compute_est_gens_left(const TMStateData& d) noexcept {
  const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
  const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
  const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
  float sum_heat = 0.0f;
  float sum_plant = 0.0f;
  for (int p = 0; p < d.num_players; ++p) {
    sum_heat += static_cast<float>(std::max<int>(0, d.prod[at(p)][kStdHeat]));
    sum_plant += static_cast<float>(std::max<int>(0, d.prod[at(p)][kStdPlant]));
  }
  const float t_est = static_cast<float>(temp_left) / std::max(sum_heat / 8.0f, 0.8f);
  const float p_est =
      static_cast<float>(oxy_left + ocean_left) / std::max(sum_plant / 8.0f + 1.0f, 1.2f);
  return std::clamp(std::max(t_est, p_est), 0.5f, 14.0f);
}

bool compute_can_close_this_gen(const TMState& st) noexcept {
  const auto& d = st.data;
  const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
  const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
  const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
  if (temp_left + oxy_left + ocean_left == 0) return true;
  int heat_steps = 0;
  int plant_steps = 0;
  for (int p = 0; p < d.num_players; ++p) {
    heat_steps += static_cast<int>(d.res[at(p)][kStdHeat]) / 8;
    const int g_cost = std::max(1, st.greenery_plant_cost(p));
    plant_steps += static_cast<int>(d.res[at(p)][kStdPlant]) / g_cost;
  }
  return temp_left <= heat_steps + 1 && oxy_left <= plant_steps + 1 && ocean_left <= 2 &&
         (temp_left + oxy_left + ocean_left) <= 5;
}

int global_leeway_of(const TMStateData& d, int player) noexcept {
  if (player < 0 || player >= d.num_players) return 0;
  int leeway = static_cast<int>(d.req_leeway_next[at(player)]);
  if (d.free_card_play_flag == 1 && d.current_player == player) leeway += 50;
  if (d.corp_of[at(player)] == 5) leeway += 2;
  if (is_card_in_play(d, player, 152)) leeway += 2;
  return leeway;
}

int card_req_steps_away(const TMStateData& d, int player, int cid) noexcept {
  if (!valid_card(cid) || player < 0 || player >= d.num_players) return 0;
  if (check_card_req(d, player, cid)) return 0;
  const auto& req = kCards[cid].req;
  const int leeway = global_leeway_of(d, player);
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

int effective_mc_cost_for(const TMStateData& d, int player, int cid) noexcept {
  if (!valid_card(cid)) return 0;
  const auto& card = kCards[cid];
  const int disc = (player >= 0 && player < d.num_players) ? compute_card_discount(d, player, cid) : 0;
  int rem = std::max(0, static_cast<int>(card.cost) - disc);
  if (player >= 0 && player < d.num_players) {
    if (card.tag_counts[kTagBuilding] > 0) {
      rem = std::max(0, rem - static_cast<int>(d.res[at(player)][kStdSteel]) * steel_value(d, player));
    }
    if (card.tag_counts[kTagSpace] > 0) {
      rem = std::max(0, rem - static_cast<int>(d.res[at(player)][kStdTitanium]) * titanium_value(d, player));
    }
  }
  return rem;
}

float immediate_rebate_for(const TMStateData& d, int player, int cid) noexcept {
  if (!valid_card(cid) || player < 0 || player >= d.num_players) return 0.0f;
  const auto& card = kCards[cid];
  float rebate = static_cast<float>(std::max<int>(0, card.delta_res[kStdMC]));
  if (d.corp_of[at(player)] == 1 && card.cost >= 20) rebate += 4.0f;
  if (card.type == TMCardType::kEvent) {
    if (d.corp_of[at(player)] == 4) rebate += 2.0f;
    if (is_card_in_play(d, player, 108)) rebate += 3.0f;
    if (is_card_in_play(d, player, 30) && card.tag_counts[kTagSpace] > 0) rebate += 6.0f;
  }
  if (card.places_city) {
    if (d.corp_of[at(player)] == 10) rebate += 3.0f;
    if (is_card_in_play(d, player, 37)) rebate += 2.0f;
    if (is_card_in_play(d, player, 171)) rebate += 2.0f;
  }
  if (card.delta_ocean > 0 && is_card_in_play(d, player, 22)) {
    rebate += 3.0f * static_cast<float>(card.delta_ocean);
  }
  const int bio_pa = static_cast<int>(card.tag_counts[kTagPlant]) +
                     static_cast<int>(card.tag_counts[kTagAnimal]);
  const int bio_all = bio_pa + static_cast<int>(card.tag_counts[kTagMicrobe]);
  if (bio_all > 0 && is_card_in_play(d, player, 73)) rebate += 1.5f * static_cast<float>(bio_all);
  if (bio_all > 0 && is_card_in_play(d, player, 130)) rebate += 1.5f * static_cast<float>(bio_all);
  if (bio_pa > 0 && is_card_in_play(d, player, 127)) rebate += 2.0f * static_cast<float>(bio_pa);
  const int sci = static_cast<int>(card.tag_counts[kTagScience]);
  if (sci > 0 && is_card_in_play(d, player, 72)) rebate += 1.0f * static_cast<float>(sci);
  if (sci > 0 && is_card_in_play(d, player, 184)) rebate += 2.0f * static_cast<float>(sci);
  return rebate;
}

float prod_npv_for(int cid, float est_gens) noexcept {
  if (!valid_card(cid)) return 0.0f;
  const auto& dp = kCards[cid].delta_prod;
  const float equiv = 1.0f * dp[kStdMC] + 2.0f * dp[kStdSteel] + 3.0f * dp[kStdTitanium] +
                      2.2f * dp[kStdPlant] + 1.7f * dp[kStdEnergy] + 1.0f * dp[kStdHeat];
  return equiv * est_gens;
}

int card_dynamic_vp_for(const TMStateData& d, int holder, int cid) noexcept {
  if (!valid_card(cid) || holder < 0 || holder >= d.num_players) return 0;
  const auto& vp = kCards[cid].vp;
  switch (vp.type) {
    case TMVpType::kVpStatic:
      return static_cast<int>(vp.value);
    case TMVpType::kVpPerRes: {
      const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
      return (static_cast<int>(d.card_res[at(cid)]) / per) * static_cast<int>(vp.value);
    }
    case TMVpType::kVpSpecial:
      return (d.card_res[at(cid)] >= 1) ? static_cast<int>(vp.value) : 0;
    case TMVpType::kVpPerJovian:
    case TMVpType::kVpPerTag: {
      const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
      return (static_cast<int>(d.tags[at(holder)][vp.tag]) / per) * static_cast<int>(vp.value);
    }
    case TMVpType::kVpPerCity:
    case TMVpType::kVpPerCityOnMars: {
      int cnt = 0;
      const auto& m = current_map(d);
      for (int h = 0; h < kNumMapHexes; ++h) {
        if (vp.type == TMVpType::kVpPerCityOnMars && m[at(h)].is_space) continue;
        if (is_city_tile(static_cast<TMTileType>(d.hex_tile[at(h)])) &&
            (vp.all_players || d.hex_owner[at(h)] == holder)) {
          ++cnt;
        }
      }
      const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
      return (cnt / per) * static_cast<int>(vp.value);
    }
    case TMVpType::kVpPerOceanAdj: {
      int adj_o = 0;
      const auto& m = current_map(d);
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (d.hex_tile[at(h)] == kTileCapital && d.hex_owner[at(h)] == holder) {
          for (int adj : m[at(h)].neighbors) {
            if (adj >= 0 && is_ocean_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) ++adj_o;
          }
        }
      }
      return adj_o * static_cast<int>(vp.value);
    }
    case TMVpType::kVpAdjCity: {
      int adj_c = 0;
      const auto& m = current_map(d);
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (d.hex_tile[at(h)] == kTileCommercialDistrict && d.hex_owner[at(h)] == holder) {
          for (int adj : m[at(h)].neighbors) {
            if (adj >= 0 && is_city_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) ++adj_c;
          }
        }
      }
      return adj_c * static_cast<int>(vp.value);
    }
    case TMVpType::kVpPerColony:
      return 0;
  }
  return 0;
}

int award_expected_vp(const TMState& st, int award_id, int player) noexcept {
  const int n = st.data.num_players;
  if (n <= 1 || player < 0 || player >= n) return 0;
  std::array<int, kMaxPlayers> scores{};
  int max_s = -100000;
  for (int q = 0; q < n; ++q) {
    scores[at(q)] = st.compute_award_score(award_id, q);
    if (scores[at(q)] > max_s) max_s = scores[at(q)];
  }
  if (max_s <= 0 || scores[at(player)] <= 0) return 0;
  if (scores[at(player)] == max_s) return 5;
  if (n > 2) {
    int ahead = 0;
    for (int q = 0; q < n; ++q) {
      if (scores[at(q)] > scores[at(player)]) ++ahead;
    }
    if (ahead == 1) return 2;
  }
  return 0;
}

float potential_greenery_vp(const TMState& st, int player) noexcept {
  const int g_cost = std::max(1, st.greenery_plant_cost(player));
  const int pot_g = static_cast<int>(st.data.res[at(player)][kStdPlant]) / g_cost;
  const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(st.data.oxy));
  return static_cast<float>(pot_g + std::min(pot_g, oxy_left));
}

int primary_tag_of_card(int cid) noexcept {
  if (!valid_card(cid)) return -1;
  for (int t = 0; t < kNumTags; ++t) {
    if (kCards[cid].tag_counts[at(t)] > 0) return t;
  }
  return -1;
}

int primary_tag_of_corp(int corp_id) noexcept {
  if (!valid_corp(corp_id)) return -1;
  for (int t = 0; t < kTagEvent; ++t) {
    if (kCorps[corp_id].tag_counts[at(t)] > 0) return t;
  }
  return -1;
}

int trigger_hub_of_inplay_card(int cid) noexcept {
  switch (cid) {
    case 72: case 184: return kRelTrigSci;
    case 73: case 130: case 127: return kRelTrigBio;
    case 108: case 30: return kRelTrigEvent;
    case 37: case 171: case 199: return kRelTrigCity;
    case 22: return kRelTrigOcean;
    case 69: case 19: case 24: case 78: case 93: case 104: return kRelTrigDiscount;
    case 91: case 80: case 11: case 196: return kRelTrigJovian;
    default: return 0;
  }
}

float compute_effective_prod_gens(const TMStateData& d, int player, bool can_close,
                                  float est_gens) noexcept {
  if (d.game_over != 0 || d.phase == kPhaseGameOver || d.phase == kPhaseLastForest) {
    return 0.0f;
  }
  const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
  const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
  const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
  if (temp_left + oxy_left + ocean_left == 0) return 0.0f;
  if (player >= 0 && player < d.num_players && d.passed[at(player)] != 0 && can_close) {
    return 0.0f;
  }
  return est_gens;
}

int compute_card_discount_with_one_time(const TMStateData& d, int player, int cid,
                                        int one_time_indentured,
                                        int one_time_free_flag = 0) noexcept {
  if (player < 0 || player >= d.num_players || !valid_card(cid)) return 0;
  int base_disc = compute_card_discount(d, player, cid);
  if (d.free_card_play_flag == 2 && d.current_player == player) {
    base_disc -= 25;
  }
  const int extra_free = (one_time_free_flag == 2) ? 25 : 0;
  return std::max(0, base_disc - static_cast<int>(d.indentured_discount[at(player)]) +
                         one_time_indentured + extra_free);
}

bool check_generic_req_with_leeway(const TMStateData& d, int player, const TMCardReq& req,
                                   int one_time_leeway) noexcept {
  int perm_leeway = 0;
  if (player >= 0 && player < d.num_players) {
    if (d.corp_of[at(player)] == 5) perm_leeway += 2;
    if (is_card_in_play(d, player, 152)) perm_leeway += 2;
  }
  const int leeway = perm_leeway + one_time_leeway;
  switch (req.type) {
    case TMReqType::kReqNone: return true;
    case TMReqType::kReqMinTemp: return static_cast<int>(d.temp) + 2 * leeway >= req.value;
    case TMReqType::kReqMaxTemp: return static_cast<int>(d.temp) - 2 * leeway <= req.value;
    case TMReqType::kReqMinOxy: return static_cast<int>(d.oxy) + leeway >= req.value;
    case TMReqType::kReqMaxOxy: return static_cast<int>(d.oxy) - leeway <= req.value;
    case TMReqType::kReqMinOcean: return static_cast<int>(d.oceans) + leeway >= req.value;
    case TMReqType::kReqMaxOcean: return static_cast<int>(d.oceans) - leeway <= req.value;
    case TMReqType::kReqMinTag:
      return req.sub_type < kTagEvent &&
             effective_tag_count(d, player, req.sub_type, true) >= req.value;
    case TMReqType::kReqMinProd:
      return req.sub_type < kNumStdRes &&
             static_cast<int>(d.prod[at(player)][req.sub_type]) >= req.value;
    case TMReqType::kReqMinResource:
      return req.sub_type < kNumStdRes &&
             static_cast<int>(d.res[at(player)][req.sub_type]) >= req.value;
    case TMReqType::kReqMinCities:
      return (req.all_players ? count_all_cities(d) : count_player_cities(d, player)) >= req.value;
    case TMReqType::kReqMinGreeneries:
      return req.all_players ? (count_all_greeneries(d) >= req.value)
                             : (count_player_greeneries(d, player) >= req.value);
    case TMReqType::kReqSpecial:
      return has_all_tags_with_wild(d, player, {kTagPlant, kTagAnimal, kTagMicrobe});
  }
  return false;
}

int card_req_steps_away_leeway(const TMStateData& d, int player, int cid,
                               int one_time_leeway) noexcept {
  if (!valid_card(cid) || player < 0 || player >= d.num_players) return 0;
  const auto& req = kCards[cid].req;
  if (check_generic_req_with_leeway(d, player, req, one_time_leeway)) return 0;
  int perm_leeway = (d.corp_of[at(player)] == 5 ? 2 : 0) +
                    (is_card_in_play(d, player, 152) ? 2 : 0);
  const int leeway = perm_leeway + one_time_leeway;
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
    default:
      return card_req_steps_away(d, player, cid);
  }
}

float prelude_prod_npv_for(int pid, float est_gens) noexcept {
  if (!valid_prelude(pid)) return 0.0f;
  const auto& dp = kPreludes[pid].delta_prod;
  const float equiv = 1.0f * dp[kStdMC] + 2.0f * dp[kStdSteel] + 3.0f * dp[kStdTitanium] +
                      2.2f * dp[kStdPlant] + 1.7f * dp[kStdEnergy] + 1.0f * dp[kStdHeat];
  return equiv * est_gens;
}

float prelude_immediate_res_equiv(const TMStateData& d, int player, int pid) noexcept {
  if (!valid_prelude(pid) || player < 0 || player >= d.num_players) return 0.0f;
  const auto& pre = kPreludes[pid];
  const float s_val = static_cast<float>(steel_value(d, player));
  const float t_val = static_cast<float>(titanium_value(d, player));
  float v = static_cast<float>(std::max<int>(0, pre.delta_res[kStdMC])) +
            static_cast<float>(std::max<int>(0, pre.delta_res[kStdSteel])) * s_val +
            static_cast<float>(std::max<int>(0, pre.delta_res[kStdTitanium])) * t_val +
            static_cast<float>(std::max<int>(0, pre.delta_res[kStdPlant])) * 2.0f +
            static_cast<float>(std::max<int>(0, pre.delta_res[kStdEnergy])) * 1.5f +
            static_cast<float>(std::max<int>(0, pre.delta_res[kStdHeat])) * 1.0f;
  if (pid == 10) v += 18.0f;  // #P11 Excentric Sponsor (-25 MC card play)
  if ((pid == 8 || pid == 28) && d.corp_of[at(player)] == 10) v += 3.0f;
  if (pre.delta_ocean > 0 && is_card_in_play(d, player, 22)) v += 3.0f * pre.delta_ocean;
  return v;
}

std::array<float, 4> compute_synergy_facts(
    const TMStateData& d, int p, int corp,
    const std::array<std::uint8_t, kNumTags>& tags,
    const std::array<std::int8_t, kNumStdRes>& dprod,
    bool is_event, int base_cost, bool places_city,
    bool places_greenery, bool places_special, int d_tr_steps, int draw_n,
    bool holds_res, bool has_pos_vp, float trig_bonus_mc) noexcept {
  std::array<float, 4> syn{};
  // [0] Tag / discount / trigger rebate synergy (pure Layer-1 board fact).
  syn[0] = std::clamp(trig_bonus_mc / 12.0f, 0.0f, 1.5f);
  // [1] Corporation mechanic & trigger alignment.
  float c_syn = 0.0f;
  if (valid_corp(corp)) {
    const auto& kc = kCorps[corp];
    if (kc.discount_earth > 0 && tags[kTagEarth] > 0) c_syn += 0.8f;
    if (kc.discount_power > 0 && (tags[kTagPower] > 0 || dprod[kStdEnergy] > 0)) c_syn += 0.8f;
    if (kc.discount_building > 0 && tags[kTagBuilding] > 0) c_syn += 0.8f;
    if (kc.discount_science > 0 && tags[kTagScience] > 0) c_syn += 0.8f;
    if (kc.titanium_value_bonus > 0 && (tags[kTagSpace] > 0 || dprod[kStdTitanium] > 0)) c_syn += 0.8f;
    if (kc.greenery_plant_discount > 0 && (tags[kTagPlant] > 0 || dprod[kStdPlant] > 0 || places_greenery)) c_syn += 0.8f;
    if (corp == 1 && (base_cost >= 20 || places_city || places_greenery)) c_syn += 0.7f;
    if (corp == 3 && dprod[kStdHeat] > 0) c_syn += 0.7f;
    if (corp == 4 && is_event) c_syn += 0.8f;
    if (corp == 6 && (places_city || places_greenery || places_special)) c_syn += 0.6f;
    if (corp == 10 && places_city) c_syn += 1.0f;
    if (corp == 12 && d_tr_steps > 0) c_syn += 0.7f;
    if (corp == 14 && tags[kTagJovian] > 0) c_syn += 1.0f;
    if (corp == 15 && tags[kTagEarth] > 0) c_syn += 1.0f;
    if (corp == 17 && has_pos_vp) c_syn += 0.8f;
  }
  syn[1] = std::clamp(c_syn, 0.0f, 1.5f);
  // [2] Active map Milestone & Award alignment.
  float ma_syn = 0.0f;
  const int mid = safe_map_id(d);
  for (int m = 0; m < kMilestonesCount; ++m) {
    if (d.milestone_owner[at(m)] >= 0 || d.milestones_claimed_count >= kMaxMilestonesClaimed) continue;
    const auto mk = kMapMilestones[at(mid)][at(m)].kind;
    if (mk == TMMilestoneKind::kMsTerraformer && d_tr_steps > 0) ma_syn += 0.4f;
    else if (mk == TMMilestoneKind::kMsMayor && places_city) ma_syn += 0.6f;
    else if (mk == TMMilestoneKind::kMsBuilder && tags[kTagBuilding] > 0) ma_syn += 0.5f;
    else if (mk == TMMilestoneKind::kMsGeneralist) {
      for (int r = 0; r < kNumStdRes; ++r) {
        if (dprod[at(r)] > 0 && p >= 0 && p < d.num_players && d.prod[at(p)][at(r)] < (r == kStdMC ? 2 : 1)) ma_syn += 0.35f;
      }
    }
  }
  for (int a = 0; a < kAwardsCount; ++a) {
    const float w = (d.award_funded_by[at(a)] >= 0) ? 0.6f : (d.awards_funded_count < kMaxAwardsFunded ? 0.25f : 0.0f);
    if (w <= 0.0f) continue;
    const auto ak = kMapAwards[at(mid)][at(a)].kind;
    if (ak == TMAwardKind::kAwLandlord && (places_city || places_greenery || places_special)) ma_syn += w;
    else if (ak == TMAwardKind::kAwBanker && dprod[kStdMC] > 0) ma_syn += w;
    else if (ak == TMAwardKind::kAwScientist && tags[kTagScience] > 0) ma_syn += w;
    else if (ak == TMAwardKind::kAwThermalist && dprod[kStdHeat] > 0) ma_syn += w;
    else if (ak == TMAwardKind::kAwMiner && (dprod[kStdSteel] > 0 || dprod[kStdTitanium] > 0)) ma_syn += w;
  }
  syn[2] = std::clamp(ma_syn, 0.0f, 1.5f);
  // [3] Tableau engine / draw / resource-holder / energy-enabler synergy.
  float e_syn = 0.25f * static_cast<float>(draw_n) + (holds_res ? 0.4f : 0.0f);
  if (dprod[kStdEnergy] > 0) e_syn += 0.35f * static_cast<float>(dprod[kStdEnergy]);
  if (dprod[kStdPlant] > 0) e_syn += 0.3f * static_cast<float>(dprod[kStdPlant]);
  if (tags[kTagJovian] > 0 && p >= 0 && p < d.num_players && d.tags[at(p)][kTagJovian] > 0) e_syn += 0.5f;
  syn[3] = std::clamp(e_syn, 0.0f, 1.5f);
  return syn;
}

struct CardAllocInfo {
  // Layer 1: Independent facts evaluated on true board state (never mutated by greedy pass).
  int fact_discount = 0;
  int fact_eff_mc_cost = 0;
  bool fact_req_ok = false;
  int fact_req_steps_away = 0;
  bool fact_affordable = false;
  bool fact_has_place = true;
  bool fact_target_ok = true;
  bool fact_playable_now = false;
  std::array<float, 4> fact_synergy{};

  // Layer 2: Explicit shared-budget selection indicator.
  bool in_budget_plan = false;

  // Layer 3: Budget-deduplicated planned yields (strictly 0 when !in_budget_plan).
  float planned_immediate_vp = 0.0f;
  float planned_endgame_vp = 0.0f;
  float planned_prod_npv = 0.0f;
  float planned_net_ev = 0.0f;
};

struct PreludeAllocInfo {
  // Layer 1: Independent facts evaluated on true board state.
  int fact_eff_mc_cost = 0;
  bool fact_affordable = false;
  bool fact_has_place = true;
  bool fact_playable_now = false;
  std::array<float, 4> fact_synergy{};

  // Layer 2: Explicit shared-budget selection indicator.
  bool in_budget_plan = false;

  // Layer 3: Budget-deduplicated planned yields (strictly 0 when !in_budget_plan).
  float planned_immediate_vp = 0.0f;
  float planned_endgame_vp = 0.0f;
  float planned_prod_npv = 0.0f;
  float planned_net_ev = 0.0f;
};

struct MAAllocInfo {
  bool fact_claimable_now = false;
  bool fact_opp_claimable_now = false;
  bool in_budget_plan = false;
  float planned_vp = 0.0f;
  float planned_net_vp = 0.0f;
};

struct VirtualBudgetAllocator {
  std::array<int, kNumStdRes> res{};
  std::array<int, kNumStdRes> prod{};
  int map_id = 0;
  int corp_id = -1;
  bool helion = false;
  int steel_val = 2;
  int ti_val = 3;
  int microbes_211 = 0;
  int indentured = 0;
  int leeway_next = 0;
  int free_play_flag = 0;
  std::uint64_t occ_mask = 0;
  std::uint64_t city_mask = 0;
  std::uint64_t greenery_mask = 0;
  std::uint64_t own_mask = 0;
  std::uint64_t planned_reserved_hex_mask = 0;
  int temp_left = 0;
  int oxy_left = 0;
  int ocean_left = 0;
  int action_budget = 0;
  int milestones_left = 0;
  int awards_left = 0;
  int awards_funded_so_far = 0;

  void init_for_player(const TMState& st, int p, bool can_close, bool is_me) {
    const auto& d = st.data;
    map_id = safe_map_id(d);
    for (int r = 0; r < kNumStdRes; ++r) {
      res[at(r)] = static_cast<int>(d.res[at(p)][at(r)]);
      prod[at(r)] = static_cast<int>(d.prod[at(p)][at(r)]);
    }
    int corp = d.corp_of[at(p)];
    if (is_me && (d.phase == kPhaseSetupKeep || d.phase == kPhaseSetupPrelude) &&
        !valid_corp(corp) && valid_corp(d.setup_corp_choice[at(p)])) {
      corp = d.setup_corp_choice[at(p)];
      const int kept_n = std::max<int>(0, d.setup_kept_count[at(p)]);
      const int buy_cost = (corp == 0) ? 0 : 3;
      res[kStdMC] += std::max(0, static_cast<int>(kCorps[corp].starting_mc) - kept_n * buy_cost);
      for (int r = 0; r < kNumStdRes; ++r) {
        res[at(r)] += static_cast<int>(kCorps[corp].starting_res[at(r)]);
        prod[at(r)] += static_cast<int>(kCorps[corp].starting_prod[at(r)]);
      }
    }
    corp_id = corp;
    helion = (corp == 3);
    steel_val = steel_value(d, p);
    ti_val = titanium_value(d, p);
    microbes_211 = is_card_in_play(d, p, 211) ? std::max<int>(0, d.card_res[211]) : 0;
    indentured = static_cast<int>(d.indentured_discount[at(p)]);
    leeway_next = static_cast<int>(d.req_leeway_next[at(p)]);
    free_play_flag = (d.current_player == p) ? static_cast<int>(d.free_card_play_flag) : 0;
    occ_mask = city_mask = greenery_mask = own_mask = planned_reserved_hex_mask = 0ULL;
    for (int h = 0; h < kNumMapHexes; ++h) {
      const auto tt = static_cast<TMTileType>(d.hex_tile[at(h)]);
      if (tt != kTileEmpty) {
        const std::uint64_t bit = 1ULL << h;
        occ_mask |= bit;
        if (is_city_tile(tt)) city_mask |= bit;
        if (is_greenery_tile(tt)) greenery_mask |= bit;
        if (d.hex_owner[at(h)] == p) own_mask |= bit;
      }
    }
    temp_left = std::max(0, (kMaxTemp - static_cast<int>(d.temp)) / kTempStep);
    oxy_left = std::max(0, kMaxOxy - static_cast<int>(d.oxy));
    ocean_left = std::max(0, kMaxOceans - static_cast<int>(d.oceans));
    milestones_left = std::max(0, kMaxMilestonesClaimed - static_cast<int>(d.milestones_claimed_count));
    awards_funded_so_far = static_cast<int>(d.awards_funded_count);
    awards_left = std::max(0, kMaxAwardsFunded - awards_funded_so_far);
    const int total_left = temp_left + oxy_left + ocean_left;
    if (d.game_over != 0 || d.phase == kPhaseGameOver || d.phase == kPhaseLastForest) {
      action_budget = 0;
    } else if (d.passed[at(p)] != 0 && (total_left == 0 || can_close)) {
      action_budget = 0;
    } else {
      action_budget = 24;
    }
  }

  int next_award_price() const noexcept {
    switch (awards_funded_so_far) {
      case 0: return 8;
      case 1: return 14;
      case 2: return 20;
      default: return 999;
    }
  }

  bool try_spend_mc_or_heat(int cost, bool commit) noexcept {
    if (cost <= 0) return true;
    const int avail = res[kStdMC] + (helion ? res[kStdHeat] : 0);
    if (avail < cost) return false;
    if (commit) {
      const int use_mc = std::min(res[kStdMC], cost);
      res[kStdMC] -= use_mc;
      res[kStdHeat] -= (cost - use_mc);
    }
    return true;
  }

  bool try_spend_card_cost(int cost, bool allow_steel, bool allow_ti, bool allow_microbe,
                           bool commit) noexcept {
    if (cost <= 0) return true;
    int avail = res[kStdMC] + (helion ? res[kStdHeat] : 0);
    if (allow_steel) avail += res[kStdSteel] * steel_val;
    if (allow_ti) avail += res[kStdTitanium] * ti_val;
    if (allow_microbe) avail += microbes_211 * 2;
    if (avail < cost) return false;
    if (!commit) return true;
    int rem = cost;
    int use_s = allow_steel ? std::min(res[kStdSteel], rem / std::max(1, steel_val)) : 0;
    rem -= use_s * steel_val;
    int use_t = allow_ti ? std::min(res[kStdTitanium], rem / std::max(1, ti_val)) : 0;
    rem -= use_t * ti_val;
    int use_mic = allow_microbe ? std::min(microbes_211, rem / 2) : 0;
    rem -= use_mic * 2;
    int use_m = std::min(res[kStdMC], rem);
    rem -= use_m;
    int use_h = helion ? std::min(res[kStdHeat], rem) : 0;
    rem -= use_h;
    if (rem > 0 && allow_steel && res[kStdSteel] > use_s) {
      ++use_s;
      rem = std::max(0, rem - steel_val);
    }
    if (rem > 0 && allow_ti && res[kStdTitanium] > use_t) {
      ++use_t;
      rem = std::max(0, rem - ti_val);
    }
    if (rem > 0 && allow_microbe && microbes_211 > use_mic) {
      ++use_mic;
      rem = std::max(0, rem - 2);
    }
    res[kStdSteel] -= use_s;
    res[kStdTitanium] -= use_t;
    microbes_211 -= use_mic;
    res[kStdMC] -= use_m;
    res[kStdHeat] -= use_h;
    return true;
  }

  bool try_spend_card_cost(int cost, bool allow_steel, bool allow_ti, bool commit) noexcept {
    return try_spend_card_cost(cost, allow_steel, allow_ti, false, commit);
  }

  bool can_reduce_vprod(int r, int amt) const noexcept {
    const int min_p = (r == kStdMC) ? -5 : 0;
    return prod[at(r)] - amt >= min_p;
  }

  bool is_open_hex(const TMStateData& d, int p, int h) const noexcept {
    return !((occ_mask >> h) & 1ULL) && (d.land_claim[at(h)] < 0 || d.land_claim[at(h)] == p);
  }

  int count_adj_mask(int h, std::uint64_t mask) const noexcept {
    int c = 0;
    for (int adj : kMaps[at(map_id)][at(h)].neighbors) {
      if (adj >= 0 && ((mask >> adj) & 1ULL)) ++c;
    }
    return c;
  }

  bool is_plain_land(int h) const noexcept {
    const auto& hx = kMaps[at(map_id)][at(h)];
    return !hx.is_space && !hx.is_ocean_reserved && !hx.is_noctis;
  }

  int avail_mc_for_hex() const noexcept {
    return res[kStdMC] + (helion ? res[kStdHeat] : 0);
  }

  int find_best_land_hex(const TMStateData& d, int p, int mode,
                         bool ignore_mc_cap = false) const noexcept {
    // mode: 0=normal_city, 1=isolated_city, 2=urbanized_city, 3=noctis,
    // 4=plain_land, 5=ocean_reserved, 6=volcanic, 7=isolated_tile,
    // 8=adj_greenery, 9=adj_city, 10=mining_area, 11=mining_rights, 12=greenery_normal,
    // 13=lava_tube_city
    const auto& m = kMaps[at(map_id)];
    if (mode == 3) {
      bool has_noctis = false;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (m[at(h)].is_noctis) { has_noctis = true; break; }
      }
      if (!has_noctis) mode = 0;
    }
    if (mode == 6 || mode == 13) {
      bool has_volc = false;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (m[at(h)].is_volcanic) { has_volc = true; break; }
      }
      if (!has_volc) mode = (mode == 13) ? 0 : 4;
    }
    const int avail_mc = avail_mc_for_hex();
    int fallback_free = -1;
    int fallback_paid = -1;
    for (int h = 0; h < kNumPlanetHexes; ++h) {
      if (!is_open_hex(d, p, h)) continue;
      const auto& hx = m[at(h)];
      if (!ignore_mc_cap && hx.place_cost_mc > avail_mc) continue;
      if (mode == 3) {
        if (hx.is_noctis) return h;
        continue;
      }
      if (mode == 5) {
        if (hx.is_ocean_reserved) {
          if (hx.place_cost_mc == 0) return h;
          if (fallback_paid < 0 || hx.place_cost_mc < m[at(fallback_paid)].place_cost_mc) {
            fallback_paid = h;
          }
        }
        continue;
      }
      if (!is_plain_land(h)) continue;
      bool ok = false;
      bool preferred = (!hx.is_volcanic && hx.bonus_steel == 0 && hx.bonus_titanium == 0 &&
                        hx.place_cost_mc == 0);
      switch (mode) {
        case 0: ok = (count_adj_mask(h, city_mask) == 0); break;
        case 1:
        case 7: ok = (count_adj_mask(h, occ_mask) == 0); break;
        case 2: ok = (count_adj_mask(h, city_mask) >= 2); break;
        case 4: ok = true; break;
        case 6:
        case 13: ok = hx.is_volcanic; preferred = (hx.place_cost_mc == 0); break;
        case 8: ok = (count_adj_mask(h, greenery_mask) > 0); break;
        case 9: ok = (count_adj_mask(h, city_mask) > 0); break;
        case 10: ok = (hx.bonus_steel > 0 || hx.bonus_titanium > 0) && (count_adj_mask(h, own_mask) > 0); preferred = (hx.place_cost_mc == 0); break;
        case 11: ok = (hx.bonus_steel > 0 || hx.bonus_titanium > 0); preferred = (hx.place_cost_mc == 0); break;
        case 12: ok = true; preferred = (count_adj_mask(h, own_mask) > 0) && (hx.place_cost_mc == 0); break;
        default: break;
      }
      if (!ok) continue;
      if (preferred) return h;
      if (hx.place_cost_mc == 0) {
        if (fallback_free < 0) fallback_free = h;
      } else if (fallback_paid < 0 || hx.place_cost_mc < m[at(fallback_paid)].place_cost_mc) {
        fallback_paid = h;
      }
    }
    return fallback_free >= 0 ? fallback_free : fallback_paid;
  }

  bool try_reserve_oceans_helper(const TMStateData& d, int p, int eff_oceans,
                                 bool ignore_mc_cap, std::uint64_t tmp_occ,
                                 std::array<std::pair<int, int>, 4>& mark_hexes,
                                 int& mark_n, int& extra_mc) const noexcept {
    const auto& m = kMaps[at(map_id)];
    const int avail_mc = avail_mc_for_hex();
    for (int k = 0; k < eff_oceans; ++k) {
      int free_oh = -1;
      int paid_oh = -1;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (m[at(h)].is_ocean_reserved && !((tmp_occ >> h) & 1ULL) &&
            (d.land_claim[at(h)] < 0 || d.land_claim[at(h)] == p) &&
            (ignore_mc_cap || m[at(h)].place_cost_mc <= avail_mc)) {
          if (m[at(h)].place_cost_mc == 0) {
            free_oh = h;
            break;
          }
          if (paid_oh < 0 || m[at(h)].place_cost_mc < m[at(paid_oh)].place_cost_mc) {
            paid_oh = h;
          }
        }
      }
      const int oh = (free_oh >= 0) ? free_oh : paid_oh;
      if (oh < 0) return false;
      tmp_occ |= (1ULL << oh);
      if (mark_n < 4) mark_hexes[at(mark_n++)] = {oh, 3};
      extra_mc += static_cast<int>(m[at(oh)].place_cost_mc);
    }
    return true;
  }

  void commit_marked_hexes(const std::array<std::pair<int, int>, 4>& mark_hexes,
                           int mark_n, bool record_planned) noexcept {
    for (int i = 0; i < mark_n; ++i) {
      const std::uint64_t bit = 1ULL << mark_hexes[at(i)].first;
      occ_mask |= bit;
      own_mask |= bit;
      if (mark_hexes[at(i)].second == 1) city_mask |= bit;
      if (mark_hexes[at(i)].second == 2) greenery_mask |= bit;
      if (record_planned) planned_reserved_hex_mask |= bit;
    }
  }

  bool try_reserve_card_slots(const TMStateData& d, int p, int cid, int eff_oceans,
                              bool commit, int* out_greenery_oxy,
                              int* out_extra_hex_mc = nullptr,
                              bool ignore_mc_cap = false,
                              bool record_planned = true) noexcept {
    if (out_greenery_oxy) *out_greenery_oxy = 0;
    if (out_extra_hex_mc) *out_extra_hex_mc = 0;
    const auto& card = kCards[cid];
    const auto& m = kMaps[at(map_id)];
    std::array<std::pair<int, int>, 4> mark_hexes{};
    int mark_n = 0;
    int extra_mc = 0;
    auto push_hex = [&](int h, int kind) noexcept {
      if (mark_n < 4) mark_hexes[at(mark_n++)] = {h, kind};
      if (h >= 0 && h < kNumPlanetHexes) extra_mc += static_cast<int>(m[at(h)].place_cost_mc);
    };
    if (cid == 20) {
      if ((occ_mask >> 62) & 1ULL) return false;
      push_hex(62, 1);
    } else if (cid == 80) {
      if ((occ_mask >> 63) & 1ULL) return false;
      push_hex(63, 1);
    } else if (cid == 16) {
      const int h = find_best_land_hex(d, p, 3, ignore_mc_cap);
      if (h < 0) return false;
      push_hex(h, 1);
    } else if (cid == 209) {  // #P37 Lava Tube Settlement
      const int h = find_best_land_hex(d, p, 13, ignore_mc_cap);
      if (h < 0) return false;
      push_hex(h, 1);
    } else if (card.places_city) {
      const int mode = (cid == 19) ? 1 : (cid == 119 ? 2 : 0);
      const int h = find_best_land_hex(d, p, mode, ignore_mc_cap);
      if (h < 0) return false;
      push_hex(h, 1);
    } else if (card.places_greenery) {
      const int mode = (cid == 58 || cid == 173) ? 5 : 12;
      const int h = find_best_land_hex(d, p, mode, ignore_mc_cap);
      if (h < 0) return false;
      push_hex(h, 2);
      if (out_greenery_oxy && oxy_left > 0) *out_greenery_oxy = 1;
    } else if (card.places_special_tile) {
      int mode = 4;
      if (cid == 43) mode = 7;
      else if (cid == 63) mode = 10;
      else if (cid == 66) mode = 11;
      else if (cid == 122) mode = 9;
      else if (cid == 127) mode = 8;
      else if (cid == 139) mode = 6;
      else if (cid == 141) mode = 5;
      const int h = find_best_land_hex(d, p, mode, ignore_mc_cap);
      if (h < 0) return false;
      push_hex(h, 0);
    } else if (cid == 115 && ocean_left > 0) {
      const int h = find_best_land_hex(d, p, 4, ignore_mc_cap);
      if (h < 0) return false;
      push_hex(h, 3);
    } else if (cid == 65) {
      if (find_best_land_hex(d, p, 4, ignore_mc_cap) < 0) return false;
    }
    if (eff_oceans > 0 && cid != 115) {
      std::uint64_t tmp_occ = occ_mask;
      for (int i = 0; i < mark_n; ++i) tmp_occ |= (1ULL << mark_hexes[at(i)].first);
      if (!try_reserve_oceans_helper(d, p, eff_oceans, ignore_mc_cap, tmp_occ, mark_hexes, mark_n, extra_mc)) {
        return false;
      }
    }
    if (out_extra_hex_mc) *out_extra_hex_mc = extra_mc;
    if (commit) commit_marked_hexes(mark_hexes, mark_n, record_planned);
    return true;
  }

  bool try_reserve_prelude_slots(const TMStateData& d, int p, int pid, int eff_oceans,
                                 bool commit, int* out_greenery_oxy,
                                 int* out_extra_hex_mc = nullptr,
                                 bool ignore_mc_cap = false) noexcept {
    if (out_greenery_oxy) *out_greenery_oxy = 0;
    if (out_extra_hex_mc) *out_extra_hex_mc = 0;
    const auto& m = kMaps[at(map_id)];
    std::array<std::pair<int, int>, 4> mark_hexes{};
    int mark_n = 0;
    int extra_mc = 0;
    if (pid == 8 || pid == 28) {
      const int h = find_best_land_hex(d, p, 0, ignore_mc_cap);
      if (h < 0) return false;
      mark_hexes[at(mark_n++)] = {h, 1};
      extra_mc += static_cast<int>(m[at(h)].place_cost_mc);
    } else if (pid == 11) {
      const int h = find_best_land_hex(d, p, 12, ignore_mc_cap);
      if (h < 0) return false;
      mark_hexes[at(mark_n++)] = {h, 2};
      extra_mc += static_cast<int>(m[at(h)].place_cost_mc);
      if (out_greenery_oxy && oxy_left > 0) *out_greenery_oxy = 1;
    }
    if (eff_oceans > 0) {
      std::uint64_t tmp_occ = occ_mask;
      for (int i = 0; i < mark_n; ++i) tmp_occ |= (1ULL << mark_hexes[at(i)].first);
      if (!try_reserve_oceans_helper(d, p, eff_oceans, ignore_mc_cap, tmp_occ, mark_hexes, mark_n, extra_mc)) {
        return false;
      }
    }
    if (out_extra_hex_mc) *out_extra_hex_mc = extra_mc;
    if (commit) commit_marked_hexes(mark_hexes, mark_n, true);
    return true;
  }

  bool check_card_target_ok(const TMStateData& d, int p, int cid, bool req_ok, bool has_place) const noexcept {
    const auto& card = kCards[cid];
    if (card.draw_cards > 0 &&
        static_cast<int>(d.deck_size) + static_cast<int>(d.discard_size) < static_cast<int>(card.draw_cards)) {
      return false;
    }
    for (int r = 0; r < kNumStdRes; ++r) {
      if (card.delta_prod[at(r)] < 0 && !can_reduce_vprod(r, -card.delta_prod[at(r)])) return false;
    }
    if ((cid == 16 || cid == 119 || cid == 199 || cid == 209) && !can_reduce_vprod(kStdEnergy, 1)) return false;
    if (cid == 199 && prod[kStdMC] < -4 && corp_id != 10) return false;
    if (cid == 151 && prod[kStdHeat] < 1) return false;
    const bool has_viral = is_card_in_play(d, p, 73);
    if (cid == 121 && res[kStdPlant] < (has_viral ? 0 : 1)) return false;
    if (cid == 145 && res[kStdPlant] < (has_viral ? 1 : 2)) return false;
    if (cid == 189 && res[kStdHeat] < 5) return false;
    if (d.phase != kPhaseSetupKeep && d.phase != kPhaseSetupPrelude &&
        req_ok && has_place && !check_card_req(d, p, cid)) {
      return false;
    }
    return true;
  }

  void eval_card_facts(const TMStateData& d, int p, int cid, int buy_tax, CardAllocInfo* out) const noexcept {
    const auto& card = kCards[cid];
    const int eff_lw = leeway_next + (free_play_flag == 1 ? 50 : 0);
    out->fact_req_ok = check_generic_req_with_leeway(d, p, card.req, eff_lw);
    out->fact_req_steps_away = card_req_steps_away_leeway(d, p, cid, eff_lw);
    out->fact_discount = compute_card_discount_with_one_time(d, p, cid, indentured, free_play_flag);
    const int eff_cost = std::max(0, static_cast<int>(card.cost) - out->fact_discount);
    const int eff_ocean = std::min<int>(std::max<int>(0, card.delta_ocean), ocean_left);
    int g_oxy = 0, min_hex_mc = 0;
    VirtualBudgetAllocator probe = *this;
    out->fact_has_place = probe.try_reserve_card_slots(d, p, cid, eff_ocean, false, &g_oxy, &min_hex_mc, true, false);
    out->fact_target_ok = check_card_target_ok(d, p, cid, out->fact_req_ok, out->fact_has_place);
    const bool allow_s = card.tag_counts[kTagBuilding] > 0;
    const bool allow_t = card.tag_counts[kTagSpace] > 0;
    const bool allow_m = card.tag_counts[kTagPlant] > 0 && microbes_211 > 0;
    const int non_mc = (allow_s ? res[kStdSteel] * steel_val : 0) +
                       (allow_t ? res[kStdTitanium] * ti_val : 0) +
                       (allow_m ? microbes_211 * 2 : 0);
    out->fact_eff_mc_cost = std::max(0, eff_cost - non_mc) + min_hex_mc + buy_tax;
    bool heat_ok = true;
    if (cid == 189) {
      if (probe.res[kStdHeat] >= 5) probe.res[kStdHeat] -= 5;
      else heat_ok = false;
    }
    out->fact_affordable = heat_ok && probe.try_spend_mc_or_heat(buy_tax, true) &&
                           probe.try_spend_card_cost(eff_cost, allow_s, allow_t, allow_m, true) &&
                           probe.try_spend_mc_or_heat(min_hex_mc, true);
    out->fact_playable_now = (action_budget > 0) && out->fact_req_ok && out->fact_affordable &&
                             out->fact_has_place && out->fact_target_ok;
    const float perm_disc = static_cast<float>(std::max(0, out->fact_discount - indentured - (free_play_flag == 2 ? 25 : 0)));
    const float trig_mc = perm_disc * 1.5f + std::max(0.0f, immediate_rebate_for(d, p, cid) - std::max<int>(0, card.delta_res[kStdMC]));
    out->fact_synergy = compute_synergy_facts(
        d, p, corp_id, card.tag_counts, card.delta_prod, card.type == TMCardType::kEvent,
        card.cost, card.places_city, card.places_greenery, card.places_special_tile,
        card.delta_tr + card.delta_temp + card.delta_oxy + card.delta_ocean,
        card.draw_keep, card.holds_res != TMResType::kResNone, card.vp.value > 0, trig_mc);
  }

  void eval_prelude_facts(const TMStateData& d, int p, int pid, PreludeAllocInfo* out) const noexcept {
    const auto& pre = kPreludes[pid];
    const int mc_cost = std::max(0, -static_cast<int>(pre.delta_res[kStdMC]));
    const int eff_ocean = std::min<int>(std::max<int>(0, pre.delta_ocean), ocean_left);
    int g_oxy = 0, min_hex_mc = 0;
    VirtualBudgetAllocator probe = *this;
    out->fact_has_place = probe.try_reserve_prelude_slots(d, p, pid, eff_ocean, false, &g_oxy, &min_hex_mc, true);
    bool prod_ok = true;
    for (int r = 0; r < kNumStdRes; ++r) {
      if (pre.delta_prod[at(r)] < 0 && !can_reduce_vprod(r, -pre.delta_prod[at(r)])) prod_ok = false;
    }
    out->fact_eff_mc_cost = mc_cost + min_hex_mc;
    out->fact_affordable = (avail_mc_for_hex() >= out->fact_eff_mc_cost);
    out->fact_playable_now = (action_budget > 0) && prod_ok && out->fact_affordable && out->fact_has_place;
    const bool p_city = (pid == 8 || pid == 28);
    const bool p_green = (pid == 11);
    float trig_mc = (p_city && corp_id == 10 ? 3.0f : 0.0f) +
                    (pre.delta_ocean > 0 && is_card_in_play(d, p, 22) ? 3.0f * pre.delta_ocean : 0.0f);
    out->fact_synergy = compute_synergy_facts(
        d, p, corp_id, pre.tag_counts, pre.delta_prod, false, 0, p_city, p_green, false,
        pre.delta_tr + pre.delta_temp + pre.delta_oxy + pre.delta_ocean,
        pre.draw_cards, false, false, trig_mc);
  }

  bool try_allocate_prelude(const TMStateData& d, int p, int pid, float eff_prod_gens,
                            PreludeAllocInfo* out) noexcept {
    if (action_budget <= 0 || !valid_prelude(pid)) return false;
    const auto& pre = kPreludes[pid];
    for (int r = 0; r < kNumStdRes; ++r) {
      if (pre.delta_prod[at(r)] < 0 && !can_reduce_vprod(r, -pre.delta_prod[at(r)])) return false;
    }
    const int mc_cost = std::max(0, -static_cast<int>(pre.delta_res[kStdMC]));
    const int eff_temp = std::min<int>(std::max<int>(0, pre.delta_temp), temp_left);
    const int eff_oxy = std::min<int>(std::max<int>(0, pre.delta_oxy), oxy_left);
    const int eff_ocean = std::min<int>(std::max<int>(0, pre.delta_ocean), ocean_left);
    int g_oxy = 0, extra_hex_mc = 0;
    if (!try_reserve_prelude_slots(d, p, pid, eff_ocean, false, &g_oxy, &extra_hex_mc)) return false;
    if (!try_spend_mc_or_heat(mc_cost + extra_hex_mc, true)) return false;
    for (int r = 0; r < kNumStdRes; ++r) {
      if (pre.delta_res[at(r)] > 0) res[at(r)] += pre.delta_res[at(r)];
      prod[at(r)] += pre.delta_prod[at(r)];
    }
    if (pid == 10 && free_play_flag == 0) free_play_flag = 2;
    try_reserve_prelude_slots(d, p, pid, eff_ocean, true, &g_oxy);
    temp_left = std::max(0, temp_left - eff_temp);
    oxy_left = std::max(0, oxy_left - eff_oxy - g_oxy);
    ocean_left = std::max(0, ocean_left - eff_ocean);
    --action_budget;
    if (out) {
      out->in_budget_plan = true;
      out->planned_immediate_vp = static_cast<float>(pre.delta_tr + eff_temp + eff_oxy + g_oxy + eff_ocean);
      out->planned_endgame_vp = ((pid == 8 || pid == 28) ? 1.0f : 0.0f) + (pid == 11 ? 1.0f : 0.0f);
      out->planned_prod_npv = prelude_prod_npv_for(pid, eff_prod_gens);
      out->planned_net_ev = out->planned_immediate_vp * 6.5f + out->planned_endgame_vp * 5.0f +
                            out->planned_prod_npv + prelude_immediate_res_equiv(d, p, pid) +
                            static_cast<float>(pre.draw_cards) * 2.5f - static_cast<float>(mc_cost + extra_hex_mc);
    }
    return true;
  }

  bool try_allocate_card(const TMState& st, int p, int cid, int buy_tax,
                         bool skip_cost_and_req, float eff_prod_gens, CardAllocInfo* out) noexcept {
    const auto& d = st.data;
    const auto& card = kCards[cid];
    if (action_budget <= 0) return false;
    int disc = 0, eff_cost = 0;
    bool req_no_leeway = true;
    if (!skip_cost_and_req) {
      const int eff_leeway = leeway_next + (free_play_flag == 1 ? 50 : 0);
      req_no_leeway = check_generic_req_with_leeway(d, p, card.req, 0);
      if (!check_generic_req_with_leeway(d, p, card.req, eff_leeway)) return false;
      disc = compute_card_discount_with_one_time(d, p, cid, indentured, free_play_flag);
      eff_cost = std::max(0, static_cast<int>(card.cost) - disc);
    }
    const int eff_temp = std::min<int>(std::max<int>(0, card.delta_temp), temp_left);
    const int eff_oxy = std::min<int>(std::max<int>(0, card.delta_oxy), oxy_left);
    const int eff_ocean = std::min<int>(std::max<int>(0, card.delta_ocean), ocean_left);
    int greenery_oxy = 0, extra_hex_mc = 0;
    if (!try_reserve_card_slots(d, p, cid, eff_ocean, false, &greenery_oxy, &extra_hex_mc)) return false;
    if (!skip_cost_and_req && !check_card_target_ok(d, p, cid, true, true)) return false;
    if (skip_cost_and_req) {
      for (int r = 0; r < kNumStdRes; ++r) {
        if (card.delta_prod[at(r)] < 0 && !can_reduce_vprod(r, -card.delta_prod[at(r)])) return false;
      }
      if (extra_hex_mc > 0) try_spend_mc_or_heat(extra_hex_mc, true);
    } else {
      VirtualBudgetAllocator probe = *this;
      if (buy_tax > 0 && !probe.try_spend_mc_or_heat(buy_tax, true)) return false;
      if (cid == 189) {
        if (probe.res[kStdHeat] < 5) return false;
        probe.res[kStdHeat] -= 5;
      }
      const bool allow_s = card.tag_counts[kTagBuilding] > 0;
      const bool allow_t = card.tag_counts[kTagSpace] > 0;
      const bool allow_m = card.tag_counts[kTagPlant] > 0 && probe.microbes_211 > 0;
      if (!probe.try_spend_card_cost(eff_cost, allow_s, allow_t, allow_m, true)) return false;
      if (extra_hex_mc > 0 && !probe.try_spend_mc_or_heat(extra_hex_mc, true)) return false;
      *this = probe;
      if (indentured > 0) indentured = 0;
      if (free_play_flag != 0) free_play_flag = 0;
      else if (!req_no_leeway && leeway_next > 0) leeway_next = 0;
    }
    const bool has_viral = is_card_in_play(d, p, 73);
    if (cid == 121 && !has_viral) res[kStdPlant] = std::max(0, res[kStdPlant] - 1);
    if (cid == 145) res[kStdPlant] = std::max(0, res[kStdPlant] - (has_viral ? 1 : 2));
    for (int r = 0; r < kNumStdRes; ++r) prod[at(r)] += card.delta_prod[at(r)];
    if (cid == 16 || cid == 119 || cid == 199 || cid == 209) prod[kStdEnergy] -= 1;
    if (cid == 199) prod[kStdMC] += (corp_id == 10 ? -1 : -2);
    try_reserve_card_slots(d, p, cid, eff_ocean, true, &greenery_oxy);
    temp_left = std::max(0, temp_left - eff_temp);
    oxy_left = std::max(0, oxy_left - eff_oxy - greenery_oxy);
    ocean_left = std::max(0, ocean_left - eff_ocean);
    --action_budget;
    if (out) {
      out->in_budget_plan = true;
      out->planned_immediate_vp = static_cast<float>(card.delta_tr + eff_temp + eff_oxy + greenery_oxy + eff_ocean);
      out->planned_endgame_vp = static_cast<float>(card_dynamic_vp_for(d, p, cid)) +
                                (card.places_city ? 1.0f : 0.0f) + (card.places_greenery ? 1.0f : 0.0f);
      out->planned_prod_npv = prod_npv_for(cid, eff_prod_gens);
      out->planned_net_ev = out->planned_immediate_vp * 6.5f + out->planned_endgame_vp * 5.0f +
                            out->planned_prod_npv + immediate_rebate_for(d, p, cid) +
                            static_cast<float>(card.draw_keep) * 2.5f -
                            static_cast<float>(eff_cost + buy_tax + extra_hex_mc);
    }
    return true;
  }

  bool try_allocate_active_card(const TMStateData& d, int p, int cid) noexcept {
    if (action_budget <= 0) return false;
    switch (cid) {
      case 4:   if (!try_spend_mc_or_heat(1, true)) return false; break;
      case 6:   if (res[kStdEnergy] < 1) return false; res[kStdEnergy] -= 1; break;
      case 11:
        if (!try_spend_card_cost(12, false, true, true)) return false;
        if (ocean_left > 0) --ocean_left;
        break;
      case 12:  if (res[kStdSteel] < 1) return false; res[kStdSteel] -= 1; break;
      case 13:  if (res[kStdEnergy] < 1) return false; res[kStdEnergy] -= 1; break;
      case 14:  if (!can_reduce_vprod(kStdEnergy, 1)) return false; prod[kStdEnergy] -= 1; break;
      case 27:  if (res[kStdTitanium] < 1) return false; res[kStdTitanium] -= 1; break;
      case 68:
        if (res[kStdPlant] >= 1) res[kStdPlant] -= 1;
        else if (res[kStdSteel] >= 1) res[kStdSteel] -= 1;
        else return false;
        break;
      case 75:  if (!try_spend_mc_or_heat(7, true)) return false; break;
      case 94:  if (res[kStdEnergy] < 6) return false; res[kStdEnergy] -= 6; break;
      case 100:
      case 102:
      case 103: if (res[kStdEnergy] < 4) return false; res[kStdEnergy] -= 4; break;
      case 122: if (!try_spend_mc_or_heat(7, true)) return false; break;
      case 153: if (res[kStdHeat] < 8) return false; res[kStdHeat] -= 8; break;
      case 176: if (res[kStdEnergy] < 3) return false; res[kStdEnergy] -= 3; break;
      case 186:
        if (!try_spend_card_cost(8, true, false, true)) return false;
        if (oxy_left > 0) --oxy_left;
        break;
      case 193: if (res[kStdEnergy] < 1) return false; res[kStdEnergy] -= 1; break;
      case 198: if (!try_spend_mc_or_heat(2, true)) return false; break;
      case 201: if (!try_spend_mc_or_heat(10, true)) return false; break;
      default: break;
    }
    --action_budget;
    (void)d;
    (void)p;
    return true;
  }
};

class Writer {
 public:
  Writer(const TMState& st, int me, const TMBeliefTracker* tr, std::vector<float>* out)
      : st_(st), d_(st.data), me_(me), opp_(1 - me), tr_(tr), out_(out) {
    est_gens_ = compute_est_gens_left(d_);
    can_close_ = compute_can_close_this_gen(st_);
    eff_prod_gens_ = compute_effective_prod_gens(d_, me_, can_close_, est_gens_);
    if (tr_) {
      tr_->get_unseen_pool_summary(st_, me_, &pool_sum_);
      tr_->get_opp_suspect_cards(st_, me_, &suspects_);
    }
    if (d_.phase == kPhaseSelectHex && st_.has_pending_op()) {
      const PendingOp op = st_.top_op();
      const int mode = (op.kind == PendingOpKind::kPlaceSpecialTile) ? op.param1 : op.param0;
      valid_hex_mask_ = compute_valid_hex_mask(d_, op.player, op.kind, mode);
    }
    for (int p = 0; p < d_.num_players; ++p) {
      bds_[at(p)] = st_.compute_vp_breakdown(p);
    }
    prealloc_me();
    prealloc_opp();
  }

  float* add(int token_type, int entity_id, int anchor_idx, int hex_id = -1) {
    const int tok_count = static_cast<int>(out_->size() / Enc::kTokenDim);
    if (tok_count >= Enc::kMaxTokens) {
      throw std::overflow_error("TMTokenEncoder: token count exceeded kMaxTokens");
    }
    if (anchor_idx >= 0) {
      if (anchor_idx >= Enc::kNumAnchors || used_anchors_[at(anchor_idx)]) {
        throw std::logic_error("TMTokenEncoder: duplicate or out-of-range anchor");
      }
      used_anchors_[at(anchor_idx)] = true;
    }
    const std::size_t base = out_->size();
    out_->resize(base + Enc::kTokenDim, 0.0f);
    float* t = out_->data() + base;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity_id);
    t[2] = static_cast<float>(anchor_idx + 1);
    t[3] = static_cast<float>(token_type);
    if (hex_id >= 0 && hex_id < kNumPlanetHexes) {
      const auto& hx = current_map(d_)[at(hex_id)];
      t[4] = 1.0f;
      t[5] = static_cast<float>(hx.q);
      t[6] = static_cast<float>(hx.r);
    }
    return t + Enc::kHeader;
  }

  static void set_rel_key(float* f, int key) noexcept {
    if (key > 0 && key <= Enc::kRelMaxId) f[Enc::kFeatures] = static_cast<float>(key);
  }

  static void add_rel_link(float* f, int& slot, int link) noexcept {
    if (link <= 0 || link > Enc::kRelMaxId || slot >= Enc::kRelLinkCount) return;
    for (int i = 0; i < slot; ++i) {
      if (static_cast<int>(f[Enc::kFeatures + 1 + i]) == link) return;
    }
    f[Enc::kFeatures + 1 + slot++] = static_cast<float>(link);
  }

  void write_global_token() {
    float* f = add(Enc::kTokGlobal, 0, -1);
    const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d_.temp)) / kTempStep);
    const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d_.oxy));
    const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d_.oceans));
    float sum_heat = 0.0f;
    float sum_plant = 0.0f;
    for (int p = 0; p < d_.num_players; ++p) {
      sum_heat += static_cast<float>(std::max<int>(0, d_.prod[at(p)][kStdHeat]));
      sum_plant += static_cast<float>(std::max<int>(0, d_.prod[at(p)][kStdPlant]));
    }
    f[gf::gen] = static_cast<float>(d_.gen) / 14.0f;
    f[gf::temp] = static_cast<float>(d_.temp - kMinTemp) / 38.0f;
    f[gf::oxy] = static_cast<float>(d_.oxy) / 14.0f;
    f[gf::oceans] = static_cast<float>(d_.oceans) / 9.0f;
    f[gf::temp_steps_left] = static_cast<float>(temp_left) / 19.0f;
    f[gf::oxy_steps_left] = static_cast<float>(oxy_left) / 14.0f;
    f[gf::ocean_left] = static_cast<float>(ocean_left) / 9.0f;
    f[gf::total_params_left] = static_cast<float>(temp_left + oxy_left + ocean_left) / 42.0f;
    f[gf::sum_heat_rate] = (sum_heat / 8.0f) / 4.0f;
    f[gf::sum_plant_rate] = (sum_plant / 8.0f) / 4.0f;
    f[gf::est_gens_left] = est_gens_ / 14.0f;
    f[gf::can_close_this_gen] = can_close_ ? 1.0f : 0.0f;
    if (d_.phase >= 0 && d_.phase < 18) f[gf::phase + d_.phase] = 1.0f;
    f[gf::my_turn] = (d_.current_player == me_) ? 1.0f : 0.0f;
    f[gf::me_is_first] = (d_.first_player == me_) ? 1.0f : 0.0f;
    f[gf::opt_corporate_era] = d_.opt_corporate_era ? 1.0f : 0.0f;
    f[gf::opt_draft] = d_.opt_draft ? 1.0f : 0.0f;
    if (d_.map_id >= 0 && d_.map_id < kNumMaps) f[gf::map_id + d_.map_id] = 1.0f;
    f[gf::opt_prelude] = d_.opt_prelude ? 1.0f : 0.0f;
    f[gf::prelude_deck_size] = static_cast<float>(d_.prelude_deck_size) / static_cast<float>(kNumPreludes);
    f[gf::milestones_claimed] = static_cast<float>(d_.milestones_claimed_count) / 3.0f;
    f[gf::awards_funded] = static_cast<float>(d_.awards_funded_count) / 3.0f;
    f[gf::next_award_cost] = std::min(20, award_cost(d_)) / 20.0f;
    f[gf::deck_size] = static_cast<float>(d_.deck_size) / static_cast<float>(kNumProjectCards);
    f[gf::discard_size] = static_cast<float>(d_.discard_size) / static_cast<float>(kNumProjectCards);
    if (tr_) {
      f[gf::unseen_total_size] = static_cast<float>(pool_sum_.unseen_total_size) / static_cast<float>(kNumProjectCards);
      f[gf::unseen_deck_size] = static_cast<float>(pool_sum_.unseen_deck_size) / static_cast<float>(kNumProjectCards);
      f[gf::known_discard_size] = static_cast<float>(pool_sum_.known_discard_size) / static_cast<float>(kNumProjectCards);
      for (int t = 0; t < kNumTags; ++t) {
        f[gf::unseen_tag_density + t] = pool_sum_.unseen_tag_density[at(t)];
      }
      const float denom = static_cast<float>(std::max(1, pool_sum_.unseen_total_size));
      f[gf::unseen_card_types + 0] = static_cast<float>(pool_sum_.unseen_automated) / denom;
      f[gf::unseen_card_types + 1] = static_cast<float>(pool_sum_.unseen_active) / denom;
      f[gf::unseen_card_types + 2] = static_cast<float>(pool_sum_.unseen_events) / denom;
      f[gf::unseen_special_counts + 0] = static_cast<float>(pool_sum_.unseen_temp_cards) / 40.0f;
      f[gf::unseen_special_counts + 1] = static_cast<float>(pool_sum_.unseen_oxy_cards) / 40.0f;
      f[gf::unseen_special_counts + 2] = static_cast<float>(pool_sum_.unseen_ocean_cards) / 40.0f;
      f[gf::unseen_special_counts + 3] = static_cast<float>(pool_sum_.unseen_city_cards) / 30.0f;
      f[gf::unseen_special_counts + 4] = static_cast<float>(pool_sum_.unseen_plant_attack_cards) / 20.0f;
      f[gf::unseen_special_counts + 5] = static_cast<float>(pool_sum_.unseen_high_space_cards) / 30.0f;
      f[gf::reshuffle_count] = static_cast<float>(tr_->memory().reshuffle_count) / 4.0f;
    }
    f[gf::draft_round] = static_cast<float>(d_.draft_round) / 3.0f;
    f[gf::draft_dir] = static_cast<float>(d_.draft_dir);
    const bool plants_live = (d_.game_over == 0 && d_.phase != kPhaseGameOver);
    const float pot_me = plants_live ? potential_greenery_vp(st_, me_) : 0.0f;
    const float pot_opp = plants_live ? potential_greenery_vp(st_, opp_) : 0.0f;
    const float vp_me = static_cast<float>(bds_[at(me_)].total()) + pot_me;
    const float vp_opp = static_cast<float>(bds_[at(opp_)].total()) + pot_opp;
    f[gf::vp_diff_est] = std::clamp((vp_me - vp_opp) / 30.0f, -1.5f, 1.5f);
  }

  void write_decision_token() {
    float* f = add(Enc::kTokDecision, 0, -1);
    f[df::to_move_me] = (d_.current_player == me_) ? 1.0f : 0.0f;
    f[df::to_move_opp] = (d_.current_player == opp_) ? 1.0f : 0.0f;
    f[df::action_step] = static_cast<float>(d_.action_step);
    if (d_.phase >= 0 && d_.phase < 17) f[df::phase + d_.phase] = 1.0f;
    f[df::pay_rem] = static_cast<float>(d_.pay_rem) / 40.0f;
    if (d_.pay_min_res >= 0 && d_.pay_min_res < 4) f[df::pay_min_res + d_.pay_min_res] = 1.0f;
    f[df::pay_allow + 0] = d_.pay_allow_steel ? 1.0f : 0.0f;
    f[df::pay_allow + 1] = d_.pay_allow_titanium ? 1.0f : 0.0f;
    f[df::pay_allow + 2] = d_.pay_allow_heat ? 1.0f : 0.0f;
    f[df::pay_allow + 3] = d_.pay_allow_microbe ? 1.0f : 0.0f;
    f[df::pay_used + 0] = static_cast<float>(d_.pay_steel_used) / 10.0f;
    f[df::pay_used + 1] = static_cast<float>(d_.pay_titanium_used) / 10.0f;
    f[df::pay_used + 2] = static_cast<float>(d_.pay_heat_used) / 20.0f;
    f[df::pay_used + 3] = static_cast<float>(d_.pay_microbe_used) / 10.0f;
    f[df::pick_min_card] = static_cast<float>(d_.pick_min_card) / static_cast<float>(kNumProjectCards);
    f[df::pick_count] = static_cast<float>(d_.pick_count) / 10.0f;
    f[df::op_top] = static_cast<float>(d_.op_top) / 8.0f;
    if (st_.has_pending_op()) {
      const PendingOp top = st_.top_op();
      const int kind_i = static_cast<int>(top.kind);
      if (kind_i >= 0 && kind_i < 30) f[df::top_op_kind + kind_i] = 1.0f;
      f[df::top_op_me] = (top.player == me_) ? 1.0f : 0.0f;
      f[df::top_op_opp] = (top.player == opp_) ? 1.0f : 0.0f;
      if (top.kind != PendingOpKind::kPlayPrelude && valid_card(top.card_id)) {
        f[df::top_op_card_cost] = kCards[top.card_id].cost / 40.0f;
      }
      f[df::top_op_param0] = static_cast<float>(top.param0) / 10.0f;
      f[df::top_op_param1] = static_cast<float>(top.param1) / 10.0f;
      f[df::top_op_mandatory] = (top.flags & op_flag::kMandatory) ? 1.0f : 0.0f;
      for (int i = 0; i + 1 < d_.op_top; ++i) {
        const int k = static_cast<int>(d_.op_kind[at(i)]);
        if (k >= 0 && k < 30) f[df::pending_below + k] += 0.25f;
      }
      if (d_.phase == kPhaseChooseBranch || d_.phase == kPhaseSelectPlayer ||
          d_.phase == kPhaseSelectLowestProd) {
        std::vector<ActionId> ops;
        legal_actions_pending(st_, top, ops);
        for (ActionId a : ops) {
          if (a >= kActBranchBase && a < kActBranchBase + kNumBranches) {
            f[df::branch_avail + (a - kActBranchBase)] = 1.0f;
          }
        }
      }
    }
    if (d_.phase == kPhaseMain && d_.current_player == me_) {
      for (int i = 0; i < 6; ++i) {
        if (can_play_standard_project(d_, me_, kActStanSellPatents + i)) {
          f[df::stan_proj_avail + i] = 1.0f;
        }
      }
      f[df::can_heat_temp] = (d_.res[at(me_)][kStdHeat] >= 8) ? 1.0f : 0.0f;
      f[df::can_plant_greenery] =
          (d_.res[at(me_)][kStdPlant] >= st_.greenery_plant_cost(me_) &&
           has_legal_greenery_hex(d_, me_, GreeneryPlaceMode::kNormal))
              ? 1.0f
              : 0.0f;
    }
  }

  void write_player_token(int p) {
    float* f = add(Enc::kTokPlayer, 0, Enc::kAnchorPlayer + p);
    set_rel_key(f, p == me_ ? kRelPlayerMe : kRelPlayerOpp);
    f[pf::is_me] = (p == me_) ? 1.0f : 0.0f;
    f[pf::is_opp] = (p == opp_) ? 1.0f : 0.0f;
    f[pf::is_to_move] = (d_.current_player == p) ? 1.0f : 0.0f;
    f[pf::is_first] = (d_.first_player == p) ? 1.0f : 0.0f;
    f[pf::passed] = d_.passed[at(p)] ? 1.0f : 0.0f;
    f[pf::tr] = static_cast<float>(d_.tr[at(p)]) / 60.0f;
    for (int r = 0; r < kNumStdRes; ++r) {
      f[pf::res + r] = static_cast<float>(d_.res[at(p)][at(r)]) /
                       (r == kStdMC ? 50.0f : (r == kStdHeat ? 20.0f : 15.0f));
      f[pf::prod + r] = static_cast<float>(d_.prod[at(p)][at(r)]) /
                        (r == kStdMC ? 20.0f : (r == kStdHeat ? 10.0f : 8.0f));
    }
    f[pf::steel_val] = static_cast<float>(steel_value(d_, p)) / 4.0f;
    f[pf::ti_val] = static_cast<float>(titanium_value(d_, p)) / 5.0f;
    f[pf::greenery_cost] = static_cast<float>(st_.greenery_plant_cost(p)) / 8.0f;
    for (int t = 0; t < kNumTags; ++t) {
      f[pf::tags + t] = static_cast<float>(d_.tags[at(p)][at(t)]) / 10.0f;
    }
    f[pf::hand_count] = static_cast<float>(d_.hand_count[at(p)]) / 15.0f;
    int played_cnt = 0;
    int disc_all = 0, disc_sp = 0, disc_ea = 0, disc_po = 0, disc_bu = 0, disc_sc = 0;
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d_.played_by[at(c)] != p) continue;
      ++played_cnt;
      disc_all += kCards[c].discount_all;
      disc_sp += kCards[c].discount_space;
      disc_ea += kCards[c].discount_earth;
      disc_po += kCards[c].discount_power;
      disc_bu += kCards[c].discount_building;
      disc_sc += kCards[c].discount_science;
    }
    const int corp = d_.corp_of[at(p)];
    if (valid_corp(corp)) {
      f[pf::corp_id + corp] = 1.0f;
      disc_ea += kCorps[corp].discount_earth;
      disc_po += kCorps[corp].discount_power;
      disc_bu += kCorps[corp].discount_building;
      disc_sc += kCorps[corp].discount_science;
    }
    f[pf::played_count] = static_cast<float>(played_cnt) / 30.0f;
    f[pf::event_count] = static_cast<float>(d_.event_count[at(p)]) / 15.0f;
    f[pf::discounts + 0] = static_cast<float>(disc_all) / 4.0f;
    f[pf::discounts + 1] = static_cast<float>(disc_sp) / 4.0f;
    f[pf::discounts + 2] = static_cast<float>(disc_ea) / 4.0f;
    f[pf::discounts + 3] = static_cast<float>(disc_po) / 4.0f;
    f[pf::discounts + 4] = static_cast<float>(disc_bu) / 4.0f;
    f[pf::discounts + 5] = static_cast<float>(disc_sc) / 4.0f;
    f[pf::indentured_discount] = static_cast<float>(d_.indentured_discount[at(p)]) / 8.0f;
    f[pf::req_leeway] = static_cast<float>(global_leeway_of(d_, p)) / 4.0f;
    f[pf::protected_habitats] = has_protected_habitats(d_, p) ? 1.0f : 0.0f;
    f[pf::terraformed_this_gen] = d_.terraformed_this_gen[at(p)] ? 1.0f : 0.0f;
    f[pf::played_prelude_count] = static_cast<float>(d_.played_prelude_count[at(p)]) / 3.0f;
    int unplayed_pre = 0;
    if (p == me_) {
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        if (d_.prelude_hand[at(me_)][at(i)] >= 0) ++unplayed_pre;
      }
    } else if (d_.opt_prelude != 0 && d_.opt_beginner_corp == 0) {
      if (d_.phase == kPhaseSetupCorp || d_.phase == kPhaseSetupKeep || d_.phase == kPhaseSetupPrelude) {
        unplayed_pre = 2;
      } else if (d_.phase == kPhasePlayPrelude || (d_.action_step == 2 && d_.op_top > 0)) {
        if (p != d_.first_player && d_.current_player == d_.first_player) unplayed_pre = 2;
        else if (d_.current_player == p) {
          unplayed_pre = std::max(0, 2 - static_cast<int>(d_.played_prelude_count[at(p)]));
        }
      }
    }
    f[pf::unplayed_prelude_count] = static_cast<float>(unplayed_pre) / 3.0f;

    const VPBreakdown& bd = bds_[at(p)];
    const bool plants_live = (d_.game_over == 0 && d_.phase != kPhaseGameOver);
    const float pot_g_vp = plants_live ? potential_greenery_vp(st_, p) : 0.0f;
    f[pf::vp_tr] = static_cast<float>(bd.tr) / 60.0f;
    f[pf::vp_milestones] = static_cast<float>(bd.milestones) / 15.0f;
    f[pf::vp_awards] = static_cast<float>(bd.awards) / 15.0f;
    f[pf::vp_greeneries] = static_cast<float>(bd.greeneries) / 15.0f;
    f[pf::vp_cities] = static_cast<float>(bd.cities) / 15.0f;
    f[pf::vp_static_cards] = static_cast<float>(bd.static_cards) / 25.0f;
    f[pf::vp_dynamic_cards] = static_cast<float>(bd.dynamic_cards) / 25.0f;
    f[pf::vp_potential_greeneries] = pot_g_vp / 10.0f;
    f[pf::vp_tiebreak_mc] = static_cast<float>(bd.tiebreak_mc) / 100.0f;
    f[pf::projected_total_vp] = (static_cast<float>(bd.total()) + pot_g_vp) / 120.0f;
    int unfunded_lead = 0;
    if (d_.game_over == 0 && d_.phase != kPhaseGameOver && d_.phase != kPhaseLastForest &&
        d_.awards_funded_count < kMaxAwardsFunded) {
      std::array<int, kAwardsCount> leads{};
      int ln = 0;
      for (int aw = 0; aw < kAwardsCount; ++aw) {
        if (d_.award_funded_by[at(aw)] < 0) leads[at(ln++)] = award_expected_vp(st_, aw, p);
      }
      std::sort(leads.begin(), leads.end(), std::greater<int>());
      const int cap = std::min(ln, kMaxAwardsFunded - static_cast<int>(d_.awards_funded_count));
      for (int i = 0; i < cap; ++i) unfunded_lead += leads[at(i)];
    }
    f[pf::unfunded_award_lead] = static_cast<float>(unfunded_lead) / 15.0f;
    write_player_hand_and_behavior(f, p);
  }

  void write_player_hand_and_behavior(float* f, int p) {
    if (p == me_) {
      f[pf::hand_summary + 0] = static_cast<float>(planned_hand_count_) / 10.0f;
      f[pf::hand_summary + 1] = static_cast<float>(unplanned_hand_count_) / 10.0f;
      f[pf::hand_summary + 2] = std::clamp(planned_hand_ev_sum_ / 40.0f, -1.0f, 1.5f);
      f[pf::hand_summary + 3] = std::clamp(planned_hand_vp_sum_ / 20.0f, 0.0f, 1.5f);
      f[pf::playable_now_hand_fact_count] = static_cast<float>(playable_now_hand_fact_count_) / 10.0f;
      f[pf::affordable_hand_fact_count] = static_cast<float>(affordable_hand_fact_count_) / 10.0f;
    } else if (tr_) {
      int known_cnt = 0, known_play = 0;
      float plant_threat_sum = 0.0f;
      for (std::size_t i = 0; i < suspects_.size(); ++i) {
        const auto& s = suspects_[i];
        if (s.known_exact) {
          ++known_cnt;
          if (i < suspect_play_alloc_.size() && suspect_play_alloc_[i]) ++known_play;
        }
        if (s.threat_plant && !opp_endgame_closed_) plant_threat_sum += s.prob;
      }
      const int unk = std::max(0, static_cast<int>(d_.hand_count[at(p)]) - known_cnt);
      f[pf::hand_summary + 0] = static_cast<float>(known_play) / 10.0f;
      f[pf::hand_summary + 1] = static_cast<float>(known_cnt) / 10.0f;
      f[pf::hand_summary + 2] = std::min(3.0f, plant_threat_sum) / 3.0f;
      f[pf::hand_summary + 3] = static_cast<float>(unk) / 15.0f;

      const auto& hist = tr_->get_opp_behavior_history(p);
      const auto& mem = tr_->memory();
      if (hist[0].valid != 0) {
        f[pf::opp_behavior + 0] = static_cast<float>(hist[0].cards_bought) / 4.0f;
        f[pf::opp_behavior + 1] = static_cast<float>(hist[0].patents_sold) / 6.0f;
        f[pf::opp_behavior + 2] = static_cast<float>(hist[0].cards_played) / 8.0f;
        f[pf::opp_behavior + 3] = static_cast<float>(hist[0].passed_mc) / 30.0f;
        f[pf::opp_behavior + 4] = static_cast<float>(hist[0].passed_titanium) / 10.0f;
        f[pf::opp_behavior + 5] = static_cast<float>(hist[0].passed_plants) / 12.0f;
        f[pf::opp_behavior + 6] = static_cast<float>(hist[0].passed_heat) / 12.0f;
        f[pf::opp_behavior + 10] = (hist[0].passed_titanium >= 3) ? 1.0f : 0.0f;
        f[pf::opp_behavior + 11] = (hist[0].passed_plants >= 5) ? 1.0f : 0.0f;
      }
      f[pf::opp_behavior + 7] = static_cast<float>(mem.total_cards_bought[at(p)]) / 30.0f;
      f[pf::opp_behavior + 8] = static_cast<float>(mem.total_blind_draws[at(p)]) / 20.0f;
      f[pf::opp_behavior + 9] = static_cast<float>(mem.total_blind_discards[at(p)]) / 15.0f;
    } else {
      f[pf::hand_summary + 3] = static_cast<float>(d_.hand_count[at(p)]) / 15.0f;
    }
    f[pf::has_tracker] = tr_ ? 1.0f : 0.0f;
  }

  void write_card_token(int cid, int loc_idx, int anchor_idx, int holder, bool chosen_flag) {
    const auto& card = kCards[cid];
    float* f = add(Enc::kTokCard, Enc::kEntityCard + cid, anchor_idx);
    f[cf::loc + loc_idx] = 1.0f;
    f[cf::card_type + static_cast<int>(card.type)] = 1.0f;

    const bool in_play = (loc_idx == 2 || loc_idx == 3);
    const CardAllocInfo* ai = (!in_play) ? &((loc_idx == 0) ? hand_alloc_[at(cid)] : peek_alloc_[at(cid)]) : nullptr;
    const int disc = ai ? ai->fact_discount : compute_card_discount(d_, holder, cid);
    const int eff_cost = ai ? ai->fact_eff_mc_cost : effective_mc_cost_for(d_, holder, cid);
    const bool req_ok = ai ? ai->fact_req_ok : check_card_req(d_, holder, cid);
    f[cf::base_cost] = static_cast<float>(card.cost) / 40.0f;
    f[cf::effective_mc_cost] = static_cast<float>(eff_cost) / 40.0f;
    f[cf::discount_amt] = static_cast<float>(disc) / 8.0f;
    f[cf::affordable_fact] = (!in_play && ai && ai->fact_affordable) ? 1.0f : 0.0f;
    f[cf::playable_now_fact] = (!in_play && ai && ai->fact_playable_now) ? 1.0f : 0.0f;
    for (int t = 0; t < kNumTags; ++t) f[cf::tags + t] = static_cast<float>(card.tag_counts[at(t)]);

    f[cf::has_req] = (card.req.type != TMReqType::kReqNone) ? 1.0f : 0.0f;
    f[cf::req_ok_fact] = req_ok ? 1.0f : 0.0f;
    const int steps_away = ai ? ai->fact_req_steps_away : card_req_steps_away(d_, holder, cid);
    f[cf::req_steps_away] = static_cast<float>(steps_away) / 10.0f;
    const bool is_min = (card.req.type == TMReqType::kReqMinTemp || card.req.type == TMReqType::kReqMinOxy ||
                         card.req.type == TMReqType::kReqMinOcean || card.req.type == TMReqType::kReqMinTag ||
                         card.req.type == TMReqType::kReqMinProd || card.req.type == TMReqType::kReqMinResource ||
                         card.req.type == TMReqType::kReqMinCities || card.req.type == TMReqType::kReqMinGreeneries);
    const bool is_max = (card.req.type == TMReqType::kReqMaxTemp || card.req.type == TMReqType::kReqMaxOxy ||
                         card.req.type == TMReqType::kReqMaxOcean);
    f[cf::req_is_min] = is_min ? 1.0f : 0.0f;
    f[cf::req_is_max] = is_max ? 1.0f : 0.0f;

    f[cf::has_action] = card.has_action ? 1.0f : 0.0f;
    if (loc_idx == 2) {
      f[cf::active_ready_fact] =
          (card.has_action && d_.active_used[at(cid)] == 0 && can_activate_card(d_, me_, cid)) ? 1.0f : 0.0f;
    } else if (loc_idx == 3) {
      f[cf::active_ready_fact] = (card.has_action && d_.active_used[at(cid)] == 0 && !opp_endgame_closed_) ? 1.0f : 0.0f;
    }
    f[cf::active_used] = (in_play && card.has_action && d_.active_used[at(cid)] != 0) ? 1.0f : 0.0f;
    f[cf::holds_res + static_cast<int>(card.holds_res)] = 1.0f;
    f[cf::card_res] = static_cast<float>(d_.card_res[at(cid)]) / 10.0f;

    // Layer 1: Intrinsic card mechanics are ALWAYS emitted (never zeroed by greedy budget).
    for (int r = 0; r < kNumStdRes; ++r) {
      f[cf::delta_prod + r] = static_cast<float>(card.delta_prod[at(r)]) / 4.0f;
      f[cf::delta_res + r] = static_cast<float>(card.delta_res[at(r)]) / 8.0f;
    }
    f[cf::delta_tr] = static_cast<float>(card.delta_tr) / 3.0f;
    f[cf::delta_temp] = static_cast<float>(card.delta_temp) / 3.0f;
    f[cf::delta_oxy] = static_cast<float>(card.delta_oxy) / 3.0f;
    f[cf::delta_ocean] = static_cast<float>(card.delta_ocean) / 3.0f;
    f[cf::draw_cards] = static_cast<float>(card.draw_cards) / 4.0f;
    f[cf::draw_keep] = static_cast<float>(card.draw_keep) / 4.0f;
    f[cf::places_city] = card.places_city ? 1.0f : 0.0f;
    f[cf::places_greenery] = card.places_greenery ? 1.0f : 0.0f;
    f[cf::places_special] = card.places_special_tile ? 1.0f : 0.0f;
    f[cf::grants_discounts + 0] = static_cast<float>(card.discount_all) / 3.0f;
    f[cf::grants_discounts + 1] = static_cast<float>(card.discount_space) / 3.0f;
    f[cf::grants_discounts + 2] = static_cast<float>(card.discount_earth) / 3.0f;
    f[cf::grants_discounts + 3] = static_cast<float>(card.discount_power) / 3.0f;
    f[cf::grants_discounts + 4] = static_cast<float>(card.discount_building) / 3.0f;
    f[cf::grants_discounts + 5] = static_cast<float>(card.discount_science) / 3.0f;
    f[cf::opp_prod_attack] = (card.opp_delta_prod_amt < 0) ? 1.0f : 0.0f;
    f[cf::opp_res_attack] = (card.opp_delta_res_amt < 0 || cid == 49 || cid == 120 || cid == 123) ? 1.0f : 0.0f;
    f[cf::static_vp] = (card.vp.type == TMVpType::kVpStatic) ? static_cast<float>(card.vp.value) / 5.0f : 0.0f;
    f[cf::tableau_dynamic_vp] = in_play ? (static_cast<float>(card_dynamic_vp_for(d_, holder, cid)) / 10.0f) : 0.0f;
    f[cf::immediate_rebate_fact] = in_play ? 0.0f : (immediate_rebate_for(d_, holder, cid) / 10.0f);
    f[cf::has_place_fact] = in_play ? 1.0f : ((ai && ai->fact_has_place) ? 1.0f : 0.0f);
    f[cf::target_ok_fact] = in_play ? 1.0f : ((ai && ai->fact_target_ok) ? 1.0f : 0.0f);
    if (!in_play && ai) {
      for (int s = 0; s < 4; ++s) f[cf::synergy_fact + s] = ai->fact_synergy[at(s)];
    }

    // Layer 2 & Layer 3: Explicit shared-budget selection and deduplicated planned yields.
    const bool planned = in_play ? (loc_idx == 2 && active_alloc_[at(cid)]) : (ai && ai->in_budget_plan);
    f[cf::in_budget_plan] = planned ? 1.0f : 0.0f;
    if (!in_play && ai && ai->in_budget_plan) {
      f[cf::planned_immediate_vp] = ai->planned_immediate_vp / 5.0f;
      f[cf::planned_endgame_vp] = ai->planned_endgame_vp / 10.0f;
      f[cf::planned_prod_npv] = ai->planned_prod_npv / 30.0f;
      f[cf::planned_net_ev] = std::clamp(ai->planned_net_ev / 25.0f, -1.0f, 1.5f);
    }
    f[cf::is_rw_target] = (loc_idx == 2 && holder == me_ && is_robotic_workforce_target(d_, me_, cid)) ? 1.0f : 0.0f;
    f[cf::chosen_setup_or_buy] = chosen_flag ? 1.0f : 0.0f;
    if (loc_idx == 1 && !opp_endgame_closed_ && opp_ >= 0 && opp_ < d_.num_players) {
      f[cf::opp_can_play_if_peek] =
          (check_card_req(d_, opp_, cid) && can_afford_card(st_, opp_, cid)) ? 1.0f : 0.0f;
    }
    f[cf::is_corporate_era] = card.is_corporate_era ? 1.0f : 0.0f;
    f[cf::is_prelude_card] = card.is_prelude_card ? 1.0f : 0.0f;
    f[cf::is_prelude_token] = 0.0f;

    auto ms_hub = [&](TMMilestoneKind kind) -> int {
      const int mid = safe_map_id(d_);
      for (int m = 0; m < kMilestonesCount; ++m) {
        if (kMapMilestones[at(mid)][at(m)].kind == kind) return kRelMilestoneBase + m;
      }
      return 0;
    };
    auto aw_hub = [&](TMAwardKind kind) -> int {
      const int mid = safe_map_id(d_);
      for (int a = 0; a < kAwardsCount; ++a) {
        if (kMapAwards[at(mid)][at(a)].kind == kind) return kRelAwardBase + a;
      }
      return 0;
    };

    int link_slot = 0;
    if (in_play) {
      int key = trigger_hub_of_inplay_card(cid);
      if (key == 0 && card.holds_res != TMResType::kResNone) key = kRelTrigResHolder;
      if (key == 0) {
        const int pt = primary_tag_of_card(cid);
        if (pt >= 0) key = kRelTagBase + pt;
      }
      set_rel_key(f, key);
    }
    for (int t = 0; t < kNumTags && link_slot < 2; ++t) {
      if (card.tag_counts[at(t)] > 0) add_rel_link(f, link_slot, kRelTagBase + t);
    }
    if (card.tag_counts[kTagScience] > 0) add_rel_link(f, link_slot, kRelTrigSci);
    else if (card.tag_counts[kTagPlant] + card.tag_counts[kTagAnimal] + card.tag_counts[kTagMicrobe] > 0)
      add_rel_link(f, link_slot, kRelTrigBio);
    else if (card.type == TMCardType::kEvent) add_rel_link(f, link_slot, kRelTrigEvent);
    else if (card.places_city) add_rel_link(f, link_slot, kRelTrigCity);
    else if (card.delta_ocean > 0) add_rel_link(f, link_slot, kRelTrigOcean);
    else if (card.tag_counts[kTagJovian] > 0) add_rel_link(f, link_slot, kRelTrigJovian);
    if (!in_play) {
      if (card.places_city) add_rel_link(f, link_slot, ms_hub(TMMilestoneKind::kMsMayor));
      else if (card.places_greenery) add_rel_link(f, link_slot, kRelHexPlant);
      else if (card.delta_ocean > 0) add_rel_link(f, link_slot, kRelHexOceanRes);
      else if (card.opp_delta_prod_amt < 0 || card.opp_delta_res_amt < 0) add_rel_link(f, link_slot, kRelPlayerOpp);
      else if (card.tag_counts[kTagBuilding] > 0) add_rel_link(f, link_slot, ms_hub(TMMilestoneKind::kMsBuilder));
      if (card.places_city || card.places_greenery || card.places_special_tile)
        add_rel_link(f, link_slot, aw_hub(TMAwardKind::kAwLandlord));
      else if (card.tag_counts[kTagScience] > 0) add_rel_link(f, link_slot, aw_hub(TMAwardKind::kAwScientist));
      else if (card.delta_prod[kStdSteel] > 0 || card.delta_prod[kStdTitanium] > 0)
        add_rel_link(f, link_slot, aw_hub(TMAwardKind::kAwMiner));
      else if (card.delta_prod[kStdHeat] > 0) add_rel_link(f, link_slot, aw_hub(TMAwardKind::kAwThermalist));
      else if (card.delta_prod[kStdMC] > 0) add_rel_link(f, link_slot, aw_hub(TMAwardKind::kAwBanker));
      else if (card.delta_tr > 0 || card.delta_temp > 0 || card.delta_oxy > 0)
        add_rel_link(f, link_slot, ms_hub(TMMilestoneKind::kMsTerraformer));
    }
  }

  void write_prelude_token(int pid, int loc_idx, int anchor_idx, int holder, bool chosen_flag) {
    if (!valid_prelude(pid)) return;
    const auto& pre = kPreludes[pid];
    float* f = add(Enc::kTokCard, Enc::kEntityPrelude + pid, anchor_idx);
    f[cf::loc + loc_idx] = 1.0f;
    f[cf::card_type + 0] = 1.0f;
    const bool in_play = (loc_idx == 2 || loc_idx == 3);
    const PreludeAllocInfo* pai = (!in_play && holder == me_) ? &prelude_alloc_[at(pid)] : nullptr;
    const int mc_cost = std::max(0, -static_cast<int>(pre.delta_res[kStdMC]));
    const int eff_mc = pai ? pai->fact_eff_mc_cost : mc_cost;
    f[cf::base_cost] = static_cast<float>(mc_cost) / 40.0f;
    f[cf::effective_mc_cost] = static_cast<float>(eff_mc) / 40.0f;
    f[cf::affordable_fact] = (!in_play && pai && pai->fact_affordable) ? 1.0f : 0.0f;
    f[cf::playable_now_fact] = (!in_play && pai && pai->fact_playable_now) ? 1.0f : 0.0f;
    for (int t = 0; t < kNumTags; ++t) f[cf::tags + t] = static_cast<float>(pre.tag_counts[at(t)]);
    f[cf::req_ok_fact] = 1.0f;
    for (int r = 0; r < kNumStdRes; ++r) {
      f[cf::delta_prod + r] = static_cast<float>(pre.delta_prod[at(r)]) / 4.0f;
      f[cf::delta_res + r] = static_cast<float>(std::max<int>(0, pre.delta_res[at(r)])) / 8.0f;
    }
    f[cf::delta_tr] = static_cast<float>(pre.delta_tr) / 3.0f;
    f[cf::delta_temp] = static_cast<float>(pre.delta_temp) / 3.0f;
    f[cf::delta_oxy] = static_cast<float>(pre.delta_oxy) / 3.0f;
    f[cf::delta_ocean] = static_cast<float>(pre.delta_ocean) / 3.0f;
    f[cf::draw_cards] = static_cast<float>(pre.draw_cards) / 4.0f;
    f[cf::draw_keep] = static_cast<float>(pre.draw_cards) / 4.0f;
    f[cf::places_city] = (pid == 8 || pid == 28) ? 1.0f : 0.0f;
    f[cf::places_greenery] = (pid == 11) ? 1.0f : 0.0f;
    f[cf::immediate_rebate_fact] = in_play ? 0.0f : (prelude_immediate_res_equiv(d_, holder, pid) / 20.0f);
    f[cf::is_rw_target] =
        (loc_idx == 2 && holder == me_ && is_robotic_workforce_prelude_target(d_, me_, pid)) ? 1.0f : 0.0f;
    f[cf::chosen_setup_or_buy] = chosen_flag ? 1.0f : 0.0f;
    f[cf::is_prelude_card] = 1.0f;
    f[cf::is_prelude_token] = 1.0f;
    f[cf::has_place_fact] = in_play ? 1.0f : ((pai && pai->fact_has_place) ? 1.0f : 0.0f);
    f[cf::target_ok_fact] = 1.0f;
    if (!in_play && pai) {
      for (int s = 0; s < 4; ++s) f[cf::synergy_fact + s] = pai->fact_synergy[at(s)];
      f[cf::in_budget_plan] = pai->in_budget_plan ? 1.0f : 0.0f;
      if (pai->in_budget_plan) {
        f[cf::planned_immediate_vp] = pai->planned_immediate_vp / 5.0f;
        f[cf::planned_endgame_vp] = pai->planned_endgame_vp / 10.0f;
        f[cf::planned_prod_npv] = pai->planned_prod_npv / 30.0f;
        f[cf::planned_net_ev] = std::clamp(pai->planned_net_ev / 25.0f, -1.0f, 1.5f);
      }
    }

    int link_slot = 0;
    for (int t = 0; t < kNumTags && link_slot < 2; ++t) {
      if (pre.tag_counts[at(t)] > 0) add_rel_link(f, link_slot, kRelTagBase + t);
    }
    if (pre.tag_counts[kTagScience] > 0) add_rel_link(f, link_slot, kRelTrigSci);
    else if (pre.tag_counts[kTagPlant] + pre.tag_counts[kTagMicrobe] > 0)
      add_rel_link(f, link_slot, kRelTrigBio);
    else if (pid == 8 || pid == 28) add_rel_link(f, link_slot, kRelTrigCity);
    else if (pre.delta_ocean > 0) add_rel_link(f, link_slot, kRelTrigOcean);
    else if (pre.tag_counts[kTagJovian] > 0) add_rel_link(f, link_slot, kRelTrigJovian);
  }

  void write_suspect_token(int idx) {
    const auto& s = suspects_[at(idx)];
    if (!valid_card(s.card_id)) return;
    const auto& card = kCards[s.card_id];
    float* f = add(Enc::kTokOppSuspectCard, Enc::kEntityCard + s.card_id, -1);
    const bool can_play_real = (at(idx) < suspect_play_alloc_.size()) && suspect_play_alloc_[at(idx)];
    f[sf::prob] = s.prob;
    f[sf::known_exact] = s.known_exact ? 1.0f : 0.0f;
    f[sf::age_gens] = static_cast<float>(std::min(12, s.age_gens)) / 12.0f;
    f[sf::req_met_now] = s.req_met_now ? 1.0f : 0.0f;
    f[sf::req_steps_away] = static_cast<float>(std::min(10, s.req_steps_away)) / 10.0f;
    f[sf::opp_can_play_now] = can_play_real ? 1.0f : 0.0f;
    f[sf::opp_effective_mc_cost] = static_cast<float>(effective_mc_cost_for(d_, opp_, s.card_id)) / 40.0f;
    if (!opp_endgame_closed_) {
      f[sf::threats + 0] = s.threat_plant ? 1.0f : 0.0f;
      f[sf::threats + 1] = s.threat_attack ? 1.0f : 0.0f;
      f[sf::threats + 2] = s.threat_tile ? 1.0f : 0.0f;
      f[sf::threats + 3] = s.threat_mult ? 1.0f : 0.0f;
      f[sf::threats + 4] = s.threat_clock ? 1.0f : 0.0f;
    }
    f[sf::card_type + static_cast<int>(card.type)] = 1.0f;
    f[sf::base_cost] = static_cast<float>(card.cost) / 40.0f;
    for (int t = 0; t < kNumTags; ++t) f[sf::tags + t] = static_cast<float>(card.tag_counts[at(t)]);
    if (!opp_endgame_closed_) {
      for (int r = 0; r < kNumStdRes; ++r) {
        f[sf::delta_prod + r] = static_cast<float>(card.delta_prod[at(r)]) / 4.0f;
      }
      f[sf::delta_params + 0] = static_cast<float>(card.delta_tr) / 3.0f;
      f[sf::delta_params + 1] = static_cast<float>(card.delta_temp) / 3.0f;
      f[sf::delta_params + 2] = static_cast<float>(card.delta_oxy) / 3.0f;
      f[sf::delta_params + 3] = static_cast<float>(card.delta_ocean) / 3.0f;
      f[sf::places_tile + 0] = card.places_city ? 1.0f : 0.0f;
      f[sf::places_tile + 1] = card.places_greenery ? 1.0f : 0.0f;
      f[sf::places_tile + 2] = card.places_special_tile ? 1.0f : 0.0f;
      f[sf::static_vp] = (card.vp.type == TMVpType::kVpStatic) ? static_cast<float>(card.vp.value) / 5.0f : 0.0f;
      f[sf::opp_prod_npv] = prod_npv_for(s.card_id, eff_opp_prod_gens_) / 30.0f;
    }

    int link_slot = 0;
    if (s.threat_plant || s.threat_attack) add_rel_link(f, link_slot, kRelPlayerMe);
    if (s.threat_mult || s.threat_clock || s.threat_tile) add_rel_link(f, link_slot, kRelPlayerOpp);
    for (int t = 0; t < kNumTags && link_slot < Enc::kRelLinkCount; ++t) {
      if (card.tag_counts[at(t)] > 0) add_rel_link(f, link_slot, kRelTagBase + t);
    }
  }

  void write_corp_token(int corp_id, int role_idx) {
    if (!valid_corp(corp_id)) return;
    const auto& corp = kCorps[corp_id];
    float* f = add(Enc::kTokCorp, Enc::kEntityCorp + corp_id, Enc::kAnchorCorp + corp_id);
    f[rf::role + role_idx] = 1.0f;
    f[rf::corp_id + corp_id] = 1.0f;
    f[rf::starting_mc] = static_cast<float>(corp.starting_mc) / 60.0f;
    for (int r = 0; r < kNumStdRes; ++r) {
      f[rf::starting_prod + r] = static_cast<float>(corp.starting_prod[at(r)]) / 4.0f;
      f[rf::starting_res + r] = static_cast<float>(corp.starting_res[at(r)]) / 20.0f;
    }
    for (int t = 0; t < kNumTags; ++t) f[rf::tags + t] = static_cast<float>(corp.tag_counts[at(t)]);
    f[rf::has_first_action] = corp.has_first_action ? 1.0f : 0.0f;
    f[rf::has_active_action] = corp.has_active_action ? 1.0f : 0.0f;
    f[rf::corp_active] = d_.corp_active[at(corp_id)] ? 1.0f : 0.0f;
    f[rf::is_prelude_corp] = corp.is_prelude_corp ? 1.0f : 0.0f;
    f[rf::mechanics + 0] = static_cast<float>(corp.discount_earth) / 3.0f;
    f[rf::mechanics + 1] = static_cast<float>(corp.discount_power) / 3.0f;
    f[rf::mechanics + 2] = static_cast<float>(corp.starting_draw) / 10.0f;
    f[rf::mechanics + 3] = static_cast<float>(corp.titanium_value_bonus);
    f[rf::mechanics + 4] = static_cast<float>(corp.greenery_plant_discount);
    f[rf::mechanics + 5] = (corp_id == 3) ? 1.0f : 0.0f;
    f[rf::triggers + 0] = (corp_id == 1) ? 1.0f : 0.0f;
    f[rf::triggers + 1] = (corp_id == 4) ? 1.0f : 0.0f;
    f[rf::triggers + 2] = (corp_id == 6) ? 1.0f : 0.0f;
    f[rf::triggers + 3] = (corp_id == 7) ? 1.0f : 0.0f;
    f[rf::triggers + 4] = (corp_id == 10) ? 1.0f : 0.0f;
    f[rf::triggers + 5] = (corp_id == 13) ? 1.0f : 0.0f;
    f[rf::triggers + 6] = (corp_id == 14) ? 1.0f : 0.0f;
    f[rf::triggers + 7] = (corp_id == 15) ? 1.0f : 0.0f;
    f[rf::triggers + 8] = (corp_id == 16) ? 1.0f : 0.0f;
    f[rf::triggers + 9] = (corp_id == 17) ? 1.0f : 0.0f;

    const int pt = primary_tag_of_corp(corp_id);
    if (pt >= 0) set_rel_key(f, kRelTagBase + pt);
    else if (corp_id == 1) set_rel_key(f, kRelTrigDiscount);
    int link_slot = 0;
    if (role_idx == 1) add_rel_link(f, link_slot, kRelPlayerMe);
    else if (role_idx == 2) add_rel_link(f, link_slot, kRelPlayerOpp);
    if (corp_id == 1) add_rel_link(f, link_slot, kRelTrigCity);
    if (corp_id == 4) add_rel_link(f, link_slot, kRelTrigEvent);
    if (corp_id == 7) add_rel_link(f, link_slot, kRelTrigJovian);
    if (corp_id == 10) add_rel_link(f, link_slot, kRelTrigCity);
    if (corp_id == 9 || corp_id == 11 || corp_id == 15 || corp_id == 16) {
      add_rel_link(f, link_slot, kRelTrigDiscount);
    }
    if (corp_id == 13) add_rel_link(f, link_slot, kRelTagBase + kTagEarth);
  }

  void write_milestone_award_tokens() {
    const int mid = safe_map_id(d_);
    for (int m = 0; m < kMilestonesCount; ++m) {
      const auto& def = kMapMilestones[at(mid)][at(m)];
      float* f = add(Enc::kTokMilestoneAward, 0, Enc::kAnchorMilestone + m);
      set_rel_key(f, kRelMilestoneBase + m);
      f[mf::kind + 0] = 1.0f;
      f[mf::index + m] = 1.0f;
      f[mf::semantic_kind + static_cast<int>(def.kind)] = 1.0f;
      const int owner = d_.milestone_owner[at(m)];
      if (owner < 0) f[mf::status + 0] = 1.0f;
      else if (owner == me_) f[mf::status + 1] = 1.0f;
      else f[mf::status + 2] = 1.0f;
      f[mf::cost] = static_cast<float>(milestone_cost(d_)) / 20.0f;
      const int p_me = milestone_progress(d_, me_, m);
      const int p_opp = milestone_progress(d_, opp_, m);
      const int tgt = (def.kind == TMMilestoneKind::kMsGeneralist)
                          ? 6
                          : std::max<int>(1, def.threshold);
      f[mf::my_progress] = static_cast<float>(p_me) / static_cast<float>(tgt);
      f[mf::opp_progress] = static_cast<float>(p_opp) / static_cast<float>(tgt);
      f[mf::lead_diff] = static_cast<float>(p_me - p_opp) / 10.0f;
      const auto& mai = ms_alloc_[at(m)];
      f[mf::claimable_now_fact] = mai.fact_claimable_now ? 1.0f : 0.0f;
      f[mf::opp_claimable_now_fact] = mai.fact_opp_claimable_now ? 1.0f : 0.0f;
      f[mf::me_target_gap] = static_cast<float>(std::max(0, tgt - p_me)) / 10.0f;
      f[mf::opp_target_gap] = static_cast<float>(std::max(0, tgt - p_opp)) / 10.0f;
      f[mf::in_budget_plan] = mai.in_budget_plan ? 1.0f : 0.0f;
      if (mai.in_budget_plan) {
        f[mf::planned_vp] = mai.planned_vp / 5.0f;
        f[mf::planned_net_vp] = mai.planned_net_vp / 5.0f;
      }
    }
    for (int a = 0; a < kAwardsCount; ++a) {
      const auto& def = kMapAwards[at(mid)][at(a)];
      float* f = add(Enc::kTokMilestoneAward, 0, Enc::kAnchorAward + a);
      set_rel_key(f, kRelAwardBase + a);
      f[mf::kind + 1] = 1.0f;
      f[mf::index + a] = 1.0f;
      f[mf::semantic_kind + static_cast<int>(def.kind)] = 1.0f;
      const int funder = d_.award_funded_by[at(a)];
      if (funder < 0) f[mf::status + 0] = 1.0f;
      else {
        f[mf::status + (funder == me_ ? 1 : 2)] = 1.0f;
        f[mf::status + 3] = 1.0f;
      }
      f[mf::cost] = std::min(20, award_cost(d_)) / 20.0f;
      const int s_me = st_.compute_award_score(a, me_);
      const int s_opp = st_.compute_award_score(a, opp_);
      f[mf::my_progress] = static_cast<float>(s_me) / 20.0f;
      f[mf::opp_progress] = static_cast<float>(s_opp) / 20.0f;
      f[mf::lead_diff] = static_cast<float>(s_me - s_opp) / 10.0f;
      const auto& aai = aw_alloc_[at(a)];
      f[mf::claimable_now_fact] = aai.fact_claimable_now ? 1.0f : 0.0f;
      f[mf::opp_claimable_now_fact] = aai.fact_opp_claimable_now ? 1.0f : 0.0f;
      if (funder >= 0) {
        const int vp_me = award_expected_vp(st_, a, me_);
        const int vp_opp = award_expected_vp(st_, a, opp_);
        f[mf::funded_award_vp_diff] = static_cast<float>(vp_me - vp_opp) / 5.0f;
      }
      f[mf::in_budget_plan] = aai.in_budget_plan ? 1.0f : 0.0f;
      if (aai.in_budget_plan) {
        f[mf::planned_vp] = aai.planned_vp / 5.0f;
        f[mf::planned_net_vp] = std::clamp(aai.planned_net_vp / 5.0f, -1.0f, 1.0f);
      }
    }
  }

  void write_hex_tokens() {
    const auto& m = current_map(d_);
    const std::uint64_t ocean_fact_mask =
        (d_.oceans < kMaxOceans) ? compute_valid_hex_mask(d_, me_, PendingOpKind::kPlaceOcean, 0) : 0ULL;
    const std::uint64_t greenery_fact_mask =
        compute_valid_hex_mask(d_, me_, PendingOpKind::kPlaceGreenery, static_cast<int>(GreeneryPlaceMode::kNormal));
    const std::uint64_t city_fact_mask =
        compute_valid_hex_mask(d_, me_, PendingOpKind::kPlaceCity, static_cast<int>(CityPlaceMode::kNormal));
    for (int h = 0; h < kNumMapHexes; ++h) {
      const auto& hx = m[at(h)];
      float* f = add(Enc::kTokHexCell, 0, Enc::kAnchorHex + h, h);
      const bool is_land = !hx.is_space && !hx.is_ocean_reserved && !hx.is_noctis;
      f[hf::terrain + 0] = is_land ? 1.0f : 0.0f;
      f[hf::terrain + 1] = hx.is_ocean_reserved ? 1.0f : 0.0f;
      f[hf::terrain + 2] = hx.is_noctis ? 1.0f : 0.0f;
      f[hf::terrain + 3] = hx.is_volcanic ? 1.0f : 0.0f;
      f[hf::terrain + 4] = hx.is_space ? 1.0f : 0.0f;

      const int tile_i = static_cast<int>(d_.hex_tile[at(h)]);
      const auto tt = static_cast<TMTileType>(tile_i);
      if (tile_i >= 0 && tile_i < 15) f[hf::tile_type + tile_i] = 1.0f;
      f[hf::tile_cat + 0] = (tt == kTileEmpty) ? 1.0f : 0.0f;
      f[hf::tile_cat + 1] = is_ocean_tile(tt) ? 1.0f : 0.0f;
      f[hf::tile_cat + 2] = is_greenery_tile(tt) ? 1.0f : 0.0f;
      f[hf::tile_cat + 3] = is_city_tile(tt) ? 1.0f : 0.0f;

      const int own = d_.hex_owner[at(h)];
      f[hf::owner + (own < 0 ? 0 : (own == me_ ? 1 : 2))] = 1.0f;
      const int lc = d_.land_claim[at(h)];
      f[hf::land_claim + (lc < 0 ? 0 : (lc == me_ ? 1 : 2))] = 1.0f;
      f[hf::bonuses + 0] = static_cast<float>(hx.bonus_steel) / 2.0f;
      f[hf::bonuses + 1] = static_cast<float>(hx.bonus_titanium) / 2.0f;
      f[hf::bonuses + 2] = static_cast<float>(hx.bonus_plant) / 2.0f;
      f[hf::bonuses + 3] = static_cast<float>(hx.bonus_card) / 2.0f;
      f[hf::bonuses + 4] = static_cast<float>(hx.bonus_heat) / 2.0f;
      f[hf::bonuses + 5] = static_cast<float>(hx.bonus_ocean);
      f[hf::bonuses + 6] = static_cast<float>(hx.bonus_temp);
      f[hf::place_cost_mc] = static_cast<float>(hx.place_cost_mc) / 6.0f;
      int adj_o = 0, adj_mc = 0, adj_oc = 0, adj_mg = 0, adj_og = 0, adj_any = 0;
      bool adj_own = false;
      for (int adj : hx.neighbors) {
        if (adj < 0) continue;
        const auto atype = static_cast<TMTileType>(d_.hex_tile[at(adj)]);
        if (!is_real_tile(atype)) continue;
        ++adj_any;
        if (d_.hex_owner[at(adj)] == me_) adj_own = true;
        if (is_ocean_tile(atype)) ++adj_o;
        else if (is_city_tile(atype)) (d_.hex_owner[at(adj)] == me_ ? ++adj_mc : ++adj_oc);
        else if (is_greenery_tile(atype)) (d_.hex_owner[at(adj)] == me_ ? ++adj_mg : ++adj_og);
      }
      f[hf::adj_oceans] = static_cast<float>(adj_o) / 6.0f;
      f[hf::adj_my_cities] = static_cast<float>(adj_mc) / 3.0f;
      f[hf::adj_opp_cities] = static_cast<float>(adj_oc) / 3.0f;
      f[hf::adj_my_greeneries] = static_cast<float>(adj_mg) / 6.0f;
      f[hf::adj_opp_greeneries] = static_cast<float>(adj_og) / 6.0f;
      f[hf::adj_any_tile] = static_cast<float>(adj_any) / 6.0f;
      f[hf::is_legal_hex] = ((valid_hex_mask_ >> h) & 1ULL) ? 1.0f : 0.0f;
      f[hf::has_adj_own] = adj_own ? 1.0f : 0.0f;
      f[hf::can_place_ocean_fact] = ((ocean_fact_mask >> h) & 1ULL) ? 1.0f : 0.0f;
      f[hf::can_place_greenery_fact] = ((greenery_fact_mask >> h) & 1ULL) ? 1.0f : 0.0f;
      f[hf::can_place_city_fact] = ((city_fact_mask >> h) & 1ULL) ? 1.0f : 0.0f;
      f[hf::planned_reserved_hex] = ((planned_reserved_hex_mask_ >> h) & 1ULL) ? 1.0f : 0.0f;

      if (tt == kTileEmpty && !hx.is_space) {
        if (hx.bonus_plant > 0) set_rel_key(f, kRelHexPlant);
        else if (hx.bonus_steel > 0 || hx.bonus_titanium > 0) set_rel_key(f, kRelHexMineral);
        else if (hx.bonus_card > 0) set_rel_key(f, kRelHexCard);
        else if (adj_o > 0) set_rel_key(f, kRelHexAdjOcean);
        else if (hx.is_ocean_reserved) set_rel_key(f, kRelHexOceanRes);
      }
    }
  }

  const std::vector<SuspectCardInfo>& suspects() const noexcept { return suspects_; }

 private:
  float estimate_card_gain(int cid, int buy_tax, const VirtualBudgetAllocator& v) const noexcept {
    const auto& card = kCards[cid];
    const int disc = compute_card_discount_with_one_time(d_, me_, cid, v.indentured, v.free_play_flag);
    const int eff_cost = std::max(0, static_cast<int>(card.cost) - disc) + buy_tax;
    const float vp_val = static_cast<float>(card_dynamic_vp_for(d_, me_, cid)) * 5.0f;
    const int eff_t = std::min<int>(std::max<int>(0, card.delta_temp), v.temp_left);
    const int eff_o = std::min<int>(std::max<int>(0, card.delta_oxy) + (card.places_greenery ? 1 : 0), v.oxy_left);
    const int eff_w = std::min<int>(std::max<int>(0, card.delta_ocean), v.ocean_left);
    const float tr_val = static_cast<float>(card.delta_tr + eff_t + eff_o + eff_w) * 6.5f;
    const float prod_val = prod_npv_for(cid, eff_prod_gens_);
    const float rebate_val = immediate_rebate_for(d_, me_, cid);
    const float draw_val = static_cast<float>(card.draw_keep) * 2.5f;
    const float city_val = card.places_city ? 5.0f : 0.0f;
    return vp_val + tr_val + prod_val + rebate_val + draw_val + city_val - static_cast<float>(eff_cost);
  }

  float estimate_prelude_gain(int pid, const VirtualBudgetAllocator& v) const noexcept {
    const auto& pre = kPreludes[pid];
    const int mc_cost = std::max(0, -static_cast<int>(pre.delta_res[kStdMC]));
    const int eff_t = std::min<int>(std::max<int>(0, pre.delta_temp), v.temp_left);
    const int eff_o = std::min<int>(std::max<int>(0, pre.delta_oxy) + (pid == 11 ? 1 : 0), v.oxy_left);
    const int eff_w = std::min<int>(std::max<int>(0, pre.delta_ocean), v.ocean_left);
    const float tr_val = static_cast<float>(pre.delta_tr + eff_t + eff_o + eff_w) * 6.5f;
    const float tile_val = ((pid == 8 || pid == 28 || pid == 11) ? 5.0f : 0.0f);
    return tr_val + tile_val + prelude_prod_npv_for(pid, eff_prod_gens_) +
           prelude_immediate_res_equiv(d_, me_, pid) + static_cast<float>(pre.draw_cards) * 2.5f -
           static_cast<float>(mc_cost);
  }

  void prealloc_me() {
    VirtualBudgetAllocator v_fact;
    v_fact.init_for_player(st_, me_, can_close_, true);

    std::array<bool, kAwardsCount> free_aw_me{};
    if (st_.has_pending_op() && st_.top_op().player == me_) {
      std::vector<ActionId> ops;
      legal_actions_pending(st_, st_.top_op(), ops);
      for (ActionId act : ops) {
        if (act >= kActAwardBase && act < kActAwardBase + kAwardsCount) {
          free_aw_me[at(act - kActAwardBase)] = true;
        }
      }
    }

    // Gather candidate sets into canonical-ID bitsets (zero dependence on array slot order).
    std::array<bool, kNumProjectCards> is_peek{};
    auto mark_peek = [&](int c) noexcept {
      if (valid_card(c) && d_.hand[at(me_)][at(c)] != 1) is_peek[at(c)] = true;
    };
    if (d_.phase == kPhaseSetupKeep) {
      for (int i = 0; i < kMaxSetupDeal; ++i) mark_peek(d_.setup_deal[at(me_)][at(i)]);
    } else if (d_.phase == kPhaseDraftPick) {
      for (int i = 0; i < kMaxDraftCards; ++i) mark_peek(d_.draft_pool[at(me_)][at(i)]);
      for (int i = 0; i < kMaxDraftCards; ++i) mark_peek(d_.draft_kept[at(me_)][at(i)]);
    } else if (d_.phase == kPhaseBuyCards) {
      for (int i = 0; i < kMaxDraftCards; ++i) mark_peek(d_.draft_kept[at(me_)][at(i)]);
    }
    for (int i = 0; i < kMaxPeekCards; ++i) mark_peek(d_.draw_peek[at(me_)][at(i)]);

    std::array<int, kNumPreludes> pre_cand_kind{};  // 0=none, 1=hand, 2=deal, 3=peek
    if (d_.phase == kPhaseSetupPrelude) {
      for (int i = 0; i < kMaxPreludeDeal; ++i) {
        const int pid = d_.prelude_deal[at(me_)][at(i)];
        if (valid_prelude(pid)) pre_cand_kind[at(pid)] = 2;
      }
    } else {
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        const int pid = d_.prelude_hand[at(me_)][at(i)];
        if (valid_prelude(pid)) pre_cand_kind[at(pid)] = 1;
      }
      for (int i = 0; i < kMaxPreludePeek; ++i) {
        const int pid = d_.prelude_peek[at(me_)][at(i)];
        if (valid_prelude(pid) && pre_cand_kind[at(pid)] == 0) pre_cand_kind[at(pid)] = 3;
      }
    }

    // Layer 1: Independent per-candidate facts evaluated strictly in canonical ID order.
    const int mid = safe_map_id(d_);
    const int buy_tax = (d_.phase == kPhaseSetupKeep && d_.setup_corp_choice[at(me_)] == 0) ? 0 : 3;
    for (int m = 0; m < kMilestonesCount; ++m) {
      const auto& def = kMapMilestones[at(mid)][at(m)];
      const int tgt = (def.kind == TMMilestoneKind::kMsGeneralist) ? 6 : static_cast<int>(def.threshold);
      ms_alloc_[at(m)].fact_claimable_now =
          (v_fact.action_budget > 0 && v_fact.milestones_left > 0 && d_.milestone_owner[at(m)] < 0 &&
           milestone_progress(d_, me_, m) >= tgt && v_fact.avail_mc_for_hex() >= milestone_cost(d_));
    }
    for (int a = 0; a < kAwardsCount; ++a) {
      aw_alloc_[at(a)].fact_claimable_now =
          (v_fact.action_budget > 0 && v_fact.awards_left > 0 && d_.award_funded_by[at(a)] < 0 &&
           (v_fact.avail_mc_for_hex() >= award_cost(d_) || free_aw_me[at(a)]));
    }
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (pre_cand_kind[at(pid)] != 0) v_fact.eval_prelude_facts(d_, me_, pid, &prelude_alloc_[at(pid)]);
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d_.hand[at(me_)][at(c)] == 1) {
        v_fact.eval_card_facts(d_, me_, c, 0, &hand_alloc_[at(c)]);
      }
      if (is_peek[at(c)]) v_fact.eval_card_facts(d_, me_, c, buy_tax, &peek_alloc_[at(c)]);
    }

    // Layer 2 & 3: Shared-budget greedy pass ordered strictly by (score DESC, kind ASC, id ASC).
    VirtualBudgetAllocator v = v_fact;
    int locked_card = -1;
    if (d_.phase == kPhasePay && d_.current_player == me_ && st_.has_pending_op()) {
      v.res[kStdSteel] = std::max(0, v.res[kStdSteel] - static_cast<int>(d_.pay_steel_used));
      v.res[kStdTitanium] = std::max(0, v.res[kStdTitanium] - static_cast<int>(d_.pay_titanium_used));
      v.res[kStdHeat] = std::max(0, v.res[kStdHeat] - static_cast<int>(d_.pay_heat_used));
      v.microbes_211 = std::max(0, v.microbes_211 - static_cast<int>(d_.pay_microbe_used));
      v.try_spend_card_cost(d_.pay_rem, d_.pay_allow_steel != 0, d_.pay_allow_titanium != 0,
                            d_.pay_allow_microbe != 0, true);
      for (int i = d_.op_top - 1; i >= 0; --i) {
        if (d_.op_player[at(i)] == me_ &&
            static_cast<PendingOpKind>(d_.op_kind[at(i)]) != PendingOpKind::kPlayPrelude &&
            valid_card(d_.op_card_id[at(i)])) {
          locked_card = d_.op_card_id[at(i)];
          break;
        }
      }
      if (valid_card(locked_card)) {
        if (d_.hand[at(me_)][at(locked_card)] == 1) {
          v.try_allocate_card(st_, me_, locked_card, 0, true, eff_prod_gens_, &hand_alloc_[at(locked_card)]);
          hand_alloc_[at(locked_card)].fact_eff_mc_cost = d_.pay_rem;
          hand_alloc_[at(locked_card)].fact_affordable = true;
          hand_alloc_[at(locked_card)].fact_playable_now = true;
        } else if (d_.played_by[at(locked_card)] == me_ && kCards[locked_card].has_action) {
          active_alloc_[at(locked_card)] = true;
          if (v.action_budget > 0) --v.action_budget;
        }
      }
    } else if (d_.op_top > 0) {
      for (int i = 0; i < d_.op_top; ++i) {
        if (d_.op_player[at(i)] != me_) continue;
        const auto kind = static_cast<PendingOpKind>(d_.op_kind[at(i)]);
        const int cid = (kind == PendingOpKind::kPlayPrelude) ? -1 : static_cast<int>(d_.op_card_id[at(i)]);
        if (kind == PendingOpKind::kPlaceOcean && v.ocean_left > 0) --v.ocean_left;
        if (kind == PendingOpKind::kPlaceGreenery && v.oxy_left > 0) --v.oxy_left;
        if (valid_card(cid) && d_.hand[at(me_)][at(cid)] == 1 && locked_card < 0) {
          locked_card = cid;
          v.try_allocate_card(st_, me_, cid, 0, true, eff_prod_gens_, &hand_alloc_[at(cid)]);
        } else if (valid_card(cid) && (kind == PendingOpKind::kPlaceCity ||
                   kind == PendingOpKind::kPlaceGreenery || kind == PendingOpKind::kPlaceSpecialTile)) {
          v.try_reserve_card_slots(d_, me_, cid, 0, true, nullptr, nullptr, false, false);
        }
      }
    }

    // kind: 0=prelude, 1=milestone, 2=hand_card, 3=peek_card, 4=active_card, 5=award
    struct Item { int kind; int id; float score; };
    std::vector<Item> items;
    items.reserve(72);
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (pre_cand_kind[at(pid)] != 0) items.push_back({0, pid, estimate_prelude_gain(pid, v)});
    }
    for (int m = 0; m < kMilestonesCount; ++m) {
      const auto& def = kMapMilestones[at(mid)][at(m)];
      const int tgt = (def.kind == TMMilestoneKind::kMsGeneralist) ? 6 : static_cast<int>(def.threshold);
      if (d_.milestone_owner[at(m)] < 0 && milestone_progress(d_, me_, m) >= tgt) {
        items.push_back({1, m, 22.0f});
      }
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d_.hand[at(me_)][at(c)] == 1 && c != locked_card) {
        items.push_back({2, c, estimate_card_gain(c, 0, v)});
      }
      if (is_peek[at(c)]) {
        items.push_back({3, c, estimate_card_gain(c, buy_tax, v)});
      }
      if (d_.played_by[at(c)] == me_ && kCards[c].has_action && d_.active_used[at(c)] == 0 &&
          c != locked_card && can_activate_card(d_, me_, c)) {
        const float act_score = (c == 94 || c == 51 || c == 71 || c == 183) ? 10.0f : 5.0f;
        items.push_back({4, c, act_score});
      }
    }
    for (int a = 0; a < kAwardsCount; ++a) {
      if (d_.award_funded_by[at(a)] < 0) {
        const int diff = award_expected_vp(st_, a, me_) - award_expected_vp(st_, a, opp_);
        if (diff > 0 || (free_aw_me[at(a)] && diff >= 0)) {
          items.push_back({5, a, static_cast<float>(diff) * 6.0f - (free_aw_me[at(a)] ? 0.0f : 8.0f)});
        }
      }
    }

    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
      if (a.score != b.score) return a.score > b.score;
      if (a.kind != b.kind) return a.kind < b.kind;
      return a.id < b.id;
    });

    int pre_deal_left = 2;
    int pre_peek_left = 1;
    bool free_aw_avail = false;
    for (bool b : free_aw_me) if (b) free_aw_avail = true;

    for (const auto& it : items) {
      if (v.action_budget <= 0) break;
      if (it.kind == 0) {
        const int pk = pre_cand_kind[at(it.id)];
        if ((pk == 2 && pre_deal_left <= 0) || (pk == 3 && pre_peek_left <= 0)) continue;
        if (v.try_allocate_prelude(d_, me_, it.id, eff_prod_gens_, &prelude_alloc_[at(it.id)])) {
          if (pk == 2) --pre_deal_left;
          if (pk == 3) --pre_peek_left;
        }
      } else if (it.kind == 1) {
        if (v.milestones_left > 0 && v.try_spend_mc_or_heat(milestone_cost(d_), true)) {
          ms_alloc_[at(it.id)].in_budget_plan = true;
          ms_alloc_[at(it.id)].planned_vp = 5.0f;
          ms_alloc_[at(it.id)].planned_net_vp = 5.0f;
          --v.milestones_left;
          --v.action_budget;
        }
      } else if (it.kind == 2) {
        v.try_allocate_card(st_, me_, it.id, 0, false, eff_prod_gens_, &hand_alloc_[at(it.id)]);
      } else if (it.kind == 3) {
        v.try_allocate_card(st_, me_, it.id, buy_tax, false, eff_prod_gens_, &peek_alloc_[at(it.id)]);
      } else if (it.kind == 4) {
        if (v.try_allocate_active_card(d_, me_, it.id)) active_alloc_[at(it.id)] = true;
      } else if (it.kind == 5) {
        const bool use_free = free_aw_avail && free_aw_me[at(it.id)];
        const int price = use_free ? 0 : v.next_award_price();
        if (v.awards_left > 0 && v.try_spend_mc_or_heat(price, true)) {
          aw_alloc_[at(it.id)].in_budget_plan = true;
          const int vp_me = award_expected_vp(st_, it.id, me_);
          const int vp_opp = award_expected_vp(st_, it.id, opp_);
          aw_alloc_[at(it.id)].planned_vp = static_cast<float>(vp_me);
          aw_alloc_[at(it.id)].planned_net_vp = static_cast<float>(vp_me - vp_opp);
          --v.awards_left;
          if (use_free) free_aw_avail = false;
          else ++v.awards_funded_so_far;
          --v.action_budget;
        }
      }
    }

    planned_reserved_hex_mask_ = v.planned_reserved_hex_mask;
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d_.hand[at(me_)][at(c)] != 1) continue;
      const auto& ha = hand_alloc_[at(c)];
      if (ha.fact_playable_now) ++playable_now_hand_fact_count_;
      if (ha.fact_affordable) ++affordable_hand_fact_count_;
      if (ha.in_budget_plan) {
        ++planned_hand_count_;
        planned_hand_ev_sum_ += ha.planned_net_ev;
        planned_hand_vp_sum_ += ha.planned_immediate_vp + ha.planned_endgame_vp;
      } else {
        ++unplanned_hand_count_;
      }
    }
  }

  void prealloc_opp() {
    const int temp_left = std::max(0, (kMaxTemp - static_cast<int>(d_.temp)) / kTempStep);
    const int oxy_left = std::max(0, kMaxOxy - static_cast<int>(d_.oxy));
    const int ocean_left = std::max(0, kMaxOceans - static_cast<int>(d_.oceans));
    const int total_left = temp_left + oxy_left + ocean_left;
    const bool phase_closed = (d_.game_over != 0 || d_.phase == kPhaseGameOver || d_.phase == kPhaseLastForest);
    opp_endgame_closed_ = phase_closed ||
        (opp_ >= 0 && opp_ < d_.num_players && d_.passed[at(opp_)] != 0 && (total_left == 0 || can_close_));
    eff_opp_prod_gens_ = compute_effective_prod_gens(d_, opp_, can_close_, est_gens_);

    if (!opp_endgame_closed_ && opp_ >= 0 && opp_ < d_.num_players) {
      VirtualBudgetAllocator ov;
      ov.init_for_player(st_, opp_, can_close_, false);
      std::array<bool, kAwardsCount> free_aw_opp{};
      if (st_.has_pending_op() && st_.top_op().player == opp_) {
        std::vector<ActionId> ops;
        legal_actions_pending(st_, st_.top_op(), ops);
        for (ActionId act : ops) {
          if (act >= kActAwardBase && act < kActAwardBase + kAwardsCount) {
            free_aw_opp[at(act - kActAwardBase)] = true;
          }
        }
      }
      for (int m = 0; m < kMilestonesCount; ++m) {
        ms_alloc_[at(m)].fact_opp_claimable_now = can_claim_milestone(d_, opp_, m);
        if (ov.milestones_left > 0 && ms_alloc_[at(m)].fact_opp_claimable_now &&
            ov.try_spend_mc_or_heat(milestone_cost(d_), true)) {
          --ov.milestones_left;
        }
      }
      for (int a = 0; a < kAwardsCount; ++a) {
        aw_alloc_[at(a)].fact_opp_claimable_now =
            (d_.awards_funded_count < kMaxAwardsFunded && d_.award_funded_by[at(a)] < 0 &&
             (can_fund_award(d_, opp_, a) || free_aw_opp[at(a)]));
      }
      std::vector<std::pair<int, int>> opp_aw;
      for (int a = 0; a < kAwardsCount; ++a) {
        if (d_.award_funded_by[at(a)] < 0) {
          const int diff = award_expected_vp(st_, a, opp_) - award_expected_vp(st_, a, me_);
          if (diff > 0) opp_aw.push_back({-diff, a});
        }
      }
      std::sort(opp_aw.begin(), opp_aw.end());
      for (const auto& pr : opp_aw) {
        (void)pr;
        if (ov.awards_left <= 0) break;
        if (ov.try_spend_mc_or_heat(ov.next_award_price(), true)) {
          --ov.awards_left;
          ++ov.awards_funded_so_far;
        }
      }

      suspect_play_alloc_.assign(suspects_.size(), false);
      std::vector<int> order;
      order.reserve(suspects_.size());
      for (int i = 0; i < static_cast<int>(suspects_.size()); ++i) order.push_back(i);
      std::sort(order.begin(), order.end(), [&](int i, int j) {
        const auto& a = suspects_[at(i)];
        const auto& b = suspects_[at(j)];
        if (a.known_exact != b.known_exact) return a.known_exact > b.known_exact;
        if (a.prob != b.prob) return a.prob > b.prob;
        const float sa = static_cast<float>(kCards[a.card_id].vp.value) + prod_npv_for(a.card_id, eff_opp_prod_gens_);
        const float sb = static_cast<float>(kCards[b.card_id].vp.value) + prod_npv_for(b.card_id, eff_opp_prod_gens_);
        if (sa != sb) return sa > sb;
        return a.card_id < b.card_id;
      });
      float opp_slots = static_cast<float>(std::max<int>(0, d_.hand_count[at(opp_)]));
      for (int idx : order) {
        const auto& s = suspects_[at(idx)];
        if (!s.can_play_now || !valid_card(s.card_id) || opp_slots <= 0.05f) continue;
        const auto& card = kCards[s.card_id];
        if (!ov.can_reduce_vprod(kStdEnergy, std::max(0, -static_cast<int>(card.delta_prod[kStdEnergy])) +
                                 ((s.card_id == 16 || s.card_id == 119 || s.card_id == 199 || s.card_id == 209) ? 1 : 0))) {
          continue;
        }
        const int disc = compute_card_discount_with_one_time(d_, opp_, s.card_id, ov.indentured);
        const int eff_cost = std::max(0, static_cast<int>(card.cost) - disc);
        const int scale_cost = s.known_exact ? eff_cost : std::max(0, static_cast<int>(std::ceil(eff_cost * s.prob)));
        const bool allow_m = card.tag_counts[kTagPlant] > 0 && ov.microbes_211 > 0;
        if (ov.try_spend_card_cost(scale_cost, card.tag_counts[kTagBuilding] > 0,
                                   card.tag_counts[kTagSpace] > 0, allow_m, true)) {
          suspect_play_alloc_[at(idx)] = true;
          opp_slots -= (s.known_exact ? 1.0f : s.prob);
          if (ov.indentured > 0 && s.known_exact) ov.indentured = 0;
        }
      }
    } else {
      suspect_play_alloc_.assign(suspects_.size(), false);
    }
  }

  const TMState& st_;
  const TMStateData& d_;
  int me_;
  int opp_;
  const TMBeliefTracker* tr_;
  std::vector<float>* out_;
  float est_gens_ = 1.0f;
  float eff_prod_gens_ = 1.0f;
  float eff_opp_prod_gens_ = 1.0f;
  bool can_close_ = false;
  bool opp_endgame_closed_ = false;
  UnseenPoolSummary pool_sum_{};
  std::vector<SuspectCardInfo> suspects_;
  std::uint64_t valid_hex_mask_ = 0ULL;
  std::uint64_t planned_reserved_hex_mask_ = 0ULL;
  std::array<VPBreakdown, kMaxPlayers> bds_{};
  std::array<bool, Enc::kNumAnchors> used_anchors_{};
  std::array<CardAllocInfo, kNumProjectCards> hand_alloc_{};
  std::array<CardAllocInfo, kNumProjectCards> peek_alloc_{};
  std::array<PreludeAllocInfo, kNumPreludes> prelude_alloc_{};
  std::array<bool, kNumProjectCards> active_alloc_{};
  std::array<MAAllocInfo, kMilestonesCount> ms_alloc_{};
  std::array<MAAllocInfo, kAwardsCount> aw_alloc_{};
  std::vector<bool> suspect_play_alloc_;
  int planned_hand_count_ = 0;
  int unplanned_hand_count_ = 0;
  float planned_hand_ev_sum_ = 0.0f;
  float planned_hand_vp_sum_ = 0.0f;
  int playable_now_hand_fact_count_ = 0;
  int affordable_hand_fact_count_ = 0;
};

}  // namespace

namespace {

struct FeatureDesc {
  const char* name;
  int offset;
  int width;
};

#define TM_DESC_TABLE(var, ns, macro)                                                              \
  constexpr FeatureDesc var[] = {                                                                  \
      macro(TM_DESC_ITEM)                                                                          \
  };
#define TM_DESC_ITEM(name, width) {#name, 0, width},

// Populate compile-time names; offsets are resolved sequentially in append_type.
TM_DESC_TABLE(kGlobalDesc, gf, TM_GLOBAL_FEATURES)
TM_DESC_TABLE(kDecisionDesc, df, TM_DECISION_FEATURES)
TM_DESC_TABLE(kPlayerDesc, pf, TM_PLAYER_FEATURES)
TM_DESC_TABLE(kCardDesc, cf, TM_CARD_FEATURES)
TM_DESC_TABLE(kSuspectDesc, sf, TM_SUSPECT_FEATURES)
TM_DESC_TABLE(kCorpDesc, rf, TM_CORP_FEATURES)
TM_DESC_TABLE(kMADesc, mf, TM_MA_FEATURES)
TM_DESC_TABLE(kHexDesc, hf, TM_HEX_FEATURES)
#undef TM_DESC_ITEM
#undef TM_DESC_TABLE

template <std::size_t N>
void append_type(std::string& out, const char* name, const FeatureDesc (&table)[N]) {
  out += std::string("{\"name\":\"") + name + "\",\"features\":[";
  int off = 0;
  for (std::size_t i = 0; i < N; ++i) {
    if (i) out += ',';
    out += std::string("[\"") + table[i].name + "\"," + std::to_string(off) + "," +
           std::to_string(table[i].width) + "]";
    off += table[i].width;
  }
  out += "]}";
}

void append_range(std::string& out, const char* name, int base, int count, bool last = false) {
  out += std::string("[\"") + name + "\"," + std::to_string(base) + "," + std::to_string(count) + "]";
  if (!last) out += ',';
}

}  // namespace

TMTokenEncoder::TMTokenEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = true;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kTokenTypeCount;
  layout_.num_entity_ids = kNumEntities;
  layout_.num_pointer_heads = kNumHeads;
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.action_token.assign(kNumActions, -1);
  layout_.action_head.assign(kNumActions, -1);
  layout_.num_anchor_ids = kNumAnchors;
  layout_.anchor_action.assign(static_cast<std::size_t>(kNumAnchors * kNumHeads), -1);

  auto bind = [this](int anchor, int head, ActionId a) {
    layout_.anchor_action[static_cast<std::size_t>(anchor * kNumHeads + head)] = a;
  };
  for (int c = 0; c < kNumProjectCards; ++c) {
    bind(kAnchorHand + c, kHeadPrimary, kActPlayCardBase + c);
    bind(kAnchorHand + c, kHeadDiscard, kActDiscardCardBase + c);
    bind(kAnchorPeek + c, kHeadPrimary, kActAcquireCardBase + c);
    bind(kAnchorTableau + c, kHeadActivate, kActActivateCardBase + c);
    bind(kAnchorTableau + c, kHeadTarget, kActTargetCardBase + c);
  }
  for (int k = 0; k < kNumCorporations; ++k) {
    bind(kAnchorCorp + k, kHeadPrimary, kActCorpBase + k);
    bind(kAnchorCorp + k, kHeadActivate, kActActivateCorpBase + k);
  }
  for (int pid = 0; pid < kNumPreludes; ++pid) {
    bind(kAnchorPrelude + pid, kHeadPrimary, kActPreludeBase + pid);
  }
  for (int m = 0; m < kMilestonesCount; ++m) {
    bind(kAnchorMilestone + m, kHeadPrimary, kActMilestoneBase + m);
  }
  for (int a = 0; a < kAwardsCount; ++a) {
    bind(kAnchorAward + a, kHeadPrimary, kActAwardBase + a);
  }
  for (int h = 0; h < kNumMapHexes; ++h) {
    bind(kAnchorHex + h, kHeadPrimary, kActHexBase + h);
  }
  for (int p = 0; p < kMaxPlayers; ++p) {
    bind(kAnchorPlayer + p, kHeadTarget, kActTargetPlayerBase + p);
  }
}

std::string TMTokenEncoder::layout_json() {
  std::string out = "{\"token_dim\":" + std::to_string(kTokenDim) +
                    ",\"header\":" + std::to_string(kHeader) +
                    ",\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"has_position\",\"q\",\"r\"]" +
                    ",\"num_heads\":" + std::to_string(kNumHeads) + ",\"types\":[";
  append_type(out, "global", kGlobalDesc);
  out += ',';
  append_type(out, "decision", kDecisionDesc);
  out += ',';
  append_type(out, "player", kPlayerDesc);
  out += ',';
  append_type(out, "card", kCardDesc);
  out += ',';
  append_type(out, "opp_suspect_card", kSuspectDesc);
  out += ',';
  append_type(out, "corp", kCorpDesc);
  out += ',';
  append_type(out, "milestone_award", kMADesc);
  out += ',';
  append_type(out, "hex_cell", kHexDesc);
  out += "],\"entities\":[";
  append_range(out, "card", kEntityCard, kNumProjectCards);
  append_range(out, "corp", kEntityCorp, kNumCorporations);
  append_range(out, "prelude", kEntityPrelude, kNumPreludes);
  append_range(out, "hidden_card", kEntityHiddenCard, 1, true);
  out += "],\"anchors\":[";
  append_range(out, "hand", 1 + kAnchorHand, kNumProjectCards);
  append_range(out, "peek", 1 + kAnchorPeek, kNumProjectCards);
  append_range(out, "tableau", 1 + kAnchorTableau, kNumProjectCards);
  append_range(out, "corp", 1 + kAnchorCorp, kNumCorporations);
  append_range(out, "prelude", 1 + kAnchorPrelude, kNumPreludes);
  append_range(out, "milestone", 1 + kAnchorMilestone, kMilestonesCount);
  append_range(out, "award", 1 + kAnchorAward, kAwardsCount);
  append_range(out, "hex", 1 + kAnchorHex, kNumMapHexes);
  append_range(out, "player", 1 + kAnchorPlayer, kMaxPlayers, true);
  out += "],\"relation_key_column\":" + std::to_string(kRelKeyCol) +
         ",\"relation_link_column\":" + std::to_string(kRelLinkCol) +
         ",\"relation_link_count\":" + std::to_string(kRelLinkCount) +
         ",\"relation_max_id\":" + std::to_string(kRelMaxId) + "}";
  return out;
}

void TMTokenEncoder::encode_features(const IGameState& masked_state,
                                     int perspective_player,
                                     const IBeliefTracker* tracker,
                                     std::vector<float>* out) const {
  const auto& st = checked_cast<TMState>(masked_state);
  const auto& d = st.data;
  if (perspective_player < 0 || perspective_player >= d.num_players) {
    throw std::invalid_argument("TMTokenEncoder: perspective_player out of range");
  }
  out->clear();
  out->reserve(static_cast<std::size_t>(160 * kTokenDim));

  const auto* tm_tracker = dynamic_cast<const TMBeliefTracker*>(tracker);
  Writer w(st, perspective_player, tm_tracker, out);

  w.write_global_token();
  w.write_decision_token();
  w.write_player_token(perspective_player);
  for (int p = 0; p < d.num_players; ++p) {
    if (p != perspective_player) w.write_player_token(p);
  }

  std::array<bool, kNumCorporations> corp_emitted{};
  if (valid_corp(d.corp_of[at(perspective_player)])) {
    const int k = d.corp_of[at(perspective_player)];
    corp_emitted[at(k)] = true;
    w.write_corp_token(k, 1);
  }
  for (int p = 0; p < d.num_players; ++p) {
    if (p == perspective_player) continue;
    const int k = d.corp_of[at(p)];
    if (valid_corp(k) && !corp_emitted[at(k)]) {
      corp_emitted[at(k)] = true;
      w.write_corp_token(k, 2);
    }
  }
  if (d.phase == kPhaseSetupCorp) {
    std::array<bool, kNumCorporations> in_setup_corps{};
    for (int i = 0; i < kMaxSetupCorps; ++i) {
      const int k = d.setup_corps[at(perspective_player)][at(i)];
      if (valid_corp(k)) in_setup_corps[at(k)] = true;
    }
    for (int k = 0; k < kNumCorporations; ++k) {
      if (in_setup_corps[at(k)] && !corp_emitted[at(k)]) {
        corp_emitted[at(k)] = true;
        w.write_corp_token(k, 0);
      }
    }
  } else if (d.phase == kPhaseSetupKeep || d.phase == kPhaseSetupPrelude) {
    const int k = d.setup_corp_choice[at(perspective_player)];
    if (valid_corp(k) && !corp_emitted[at(k)]) {
      corp_emitted[at(k)] = true;
      w.write_corp_token(k, 1);
    }
  }

  std::array<bool, kNumPreludes> prelude_emitted{};
  std::array<bool, kNumPreludes> in_pre_hand{};
  for (int i = 0; i < kMaxPreludeHand; ++i) {
    const int pid = d.prelude_hand[at(perspective_player)][at(i)];
    if (valid_prelude(pid)) in_pre_hand[at(pid)] = true;
  }
  if (d.phase == kPhaseSetupPrelude) {
    std::array<bool, kNumPreludes> in_pre_deal{};
    for (int i = 0; i < kMaxPreludeDeal; ++i) {
      const int pid = d.prelude_deal[at(perspective_player)][at(i)];
      if (valid_prelude(pid)) in_pre_deal[at(pid)] = true;
    }
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (in_pre_deal[at(pid)] && !prelude_emitted[at(pid)]) {
        prelude_emitted[at(pid)] = true;
        w.write_prelude_token(pid, 1, kAnchorPrelude + pid, perspective_player, in_pre_hand[at(pid)]);
      }
    }
  } else {
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (in_pre_hand[at(pid)] && !prelude_emitted[at(pid)]) {
        prelude_emitted[at(pid)] = true;
        w.write_prelude_token(pid, 0, kAnchorPrelude + pid, perspective_player, false);
      }
    }
    std::array<bool, kNumPreludes> in_pre_peek{};
    for (int i = 0; i < kMaxPreludePeek; ++i) {
      const int pid = d.prelude_peek[at(perspective_player)][at(i)];
      if (valid_prelude(pid)) in_pre_peek[at(pid)] = true;
    }
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (in_pre_peek[at(pid)] && !prelude_emitted[at(pid)]) {
        prelude_emitted[at(pid)] = true;
        w.write_prelude_token(pid, 1, kAnchorPrelude + pid, perspective_player, false);
      }
    }
  }
  std::array<bool, kNumPreludes> in_my_played_pre{};
  for (int i = 0; i < d.played_prelude_count[at(perspective_player)] && i < kMaxPreludeHand; ++i) {
    const int pid = d.played_preludes[at(perspective_player)][at(i)];
    if (valid_prelude(pid)) in_my_played_pre[at(pid)] = true;
  }
  for (int pid = 0; pid < kNumPreludes; ++pid) {
    if (in_my_played_pre[at(pid)] && !prelude_emitted[at(pid)]) {
      prelude_emitted[at(pid)] = true;
      w.write_prelude_token(pid, 2, kAnchorPrelude + pid, perspective_player, false);
    }
  }
  for (int p = 0; p < d.num_players; ++p) {
    if (p == perspective_player) continue;
    std::array<bool, kNumPreludes> in_opp_played_pre{};
    for (int i = 0; i < d.played_prelude_count[at(p)] && i < kMaxPreludeHand; ++i) {
      const int pid = d.played_preludes[at(p)][at(i)];
      if (valid_prelude(pid)) in_opp_played_pre[at(pid)] = true;
    }
    for (int pid = 0; pid < kNumPreludes; ++pid) {
      if (in_opp_played_pre[at(pid)]) w.write_prelude_token(pid, 3, -1, p, false);
    }
  }

  std::array<bool, kNumProjectCards> in_draft_kept{};
  for (int i = 0; i < kMaxDraftCards; ++i) {
    const int c = d.draft_kept[at(perspective_player)][at(i)];
    if (valid_card(c)) in_draft_kept[at(c)] = true;
  }
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.hand[at(perspective_player)][at(c)] == 1) {
      w.write_card_token(c, 0, kAnchorHand + c, perspective_player, in_draft_kept[at(c)]);
    }
  }

  std::array<bool, kNumProjectCards> peek_emitted{};
  if (d.phase == kPhaseSetupKeep) {
    std::array<bool, kNumProjectCards> in_setup_kept{}, in_setup_deal{};
    const int kept_n = std::max<int>(0, d.setup_kept_count[at(perspective_player)]);
    for (int i = 0; i < kept_n && i < kMaxSetupDeal; ++i) {
      const int c = d.setup_kept[at(perspective_player)][at(i)];
      if (valid_card(c)) in_setup_kept[at(c)] = true;
    }
    for (int i = 0; i < kMaxSetupDeal; ++i) {
      const int c = d.setup_deal[at(perspective_player)][at(i)];
      if (valid_card(c)) in_setup_deal[at(c)] = true;
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (in_setup_deal[at(c)] && d.hand[at(perspective_player)][at(c)] != 1 && !peek_emitted[at(c)]) {
        peek_emitted[at(c)] = true;
        w.write_card_token(c, 1, kAnchorPeek + c, perspective_player, in_setup_kept[at(c)]);
      }
    }
  } else if (d.phase == kPhaseDraftPick) {
    std::array<bool, kNumProjectCards> in_draft_pool{};
    for (int i = 0; i < kMaxDraftCards; ++i) {
      const int c = d.draft_pool[at(perspective_player)][at(i)];
      if (valid_card(c)) in_draft_pool[at(c)] = true;
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (in_draft_pool[at(c)] && d.hand[at(perspective_player)][at(c)] != 1 && !peek_emitted[at(c)]) {
        peek_emitted[at(c)] = true;
        w.write_card_token(c, 1, kAnchorPeek + c, perspective_player, false);
      }
    }
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (in_draft_kept[at(c)] && d.hand[at(perspective_player)][at(c)] != 1 && !peek_emitted[at(c)]) {
        peek_emitted[at(c)] = true;
        w.write_card_token(c, 1, -1, perspective_player, true);
      }
    }
  } else if (d.phase == kPhaseBuyCards) {
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (in_draft_kept[at(c)] && d.hand[at(perspective_player)][at(c)] != 1 && !peek_emitted[at(c)]) {
        peek_emitted[at(c)] = true;
        w.write_card_token(c, 1, kAnchorPeek + c, perspective_player, false);
      }
    }
  }
  std::array<bool, kNumProjectCards> in_draw_peek{};
  for (int i = 0; i < kMaxPeekCards; ++i) {
    const int c = d.draw_peek[at(perspective_player)][at(i)];
    if (valid_card(c)) in_draw_peek[at(c)] = true;
  }
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (in_draw_peek[at(c)] && d.hand[at(perspective_player)][at(c)] != 1 && !peek_emitted[at(c)]) {
      peek_emitted[at(c)] = true;
      w.write_card_token(c, 1, kAnchorPeek + c, perspective_player, false);
    }
  }

  for (int c = 0; c < kNumProjectCards; ++c) {
    const int owner = d.played_by[at(c)];
    if (owner >= 0 && kCards[c].type != TMCardType::kEvent) {
      w.write_card_token(c, owner == perspective_player ? 2 : 3, kAnchorTableau + c, owner, false);
    }
  }

  for (std::size_t i = 0; i < w.suspects().size(); ++i) {
    w.write_suspect_token(static_cast<int>(i));
  }
  w.write_milestone_award_tokens();
  w.write_hex_tokens();
}

}  // namespace board_ai::terraformingmars
