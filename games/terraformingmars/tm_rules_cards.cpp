#include "tm_rules.h"

#include <algorithm>
#include <array>

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

int global_param_leeway(const TMStateData& d, int player) noexcept {
  int leeway = static_cast<int>(d.req_leeway_next[at(player)]);
  if (d.free_card_play_flag == 1 && d.current_player == player) {
    leeway += 50;  // #P10 Ecology Experts (ignore global requirements)
  }
  if (d.corp_of[at(player)] == 5) leeway += 2;          // Inventrix
  if (is_card_in_play(d, player, 152)) leeway += 2;     // #153 Adaptation Technology
  return leeway;
}

bool has_player_res_card(const TMStateData& d, int player, TMResType res_type,
                         int min_res = 0) noexcept {
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.played_by[at(c)] != player) continue;
    if (kCards[c].holds_res == TMResType::kResNone) continue;
    if (res_type != TMResType::kResNone && kCards[c].holds_res != res_type) continue;
    if (d.card_res[at(c)] >= min_res) return true;
  }
  return false;
}

bool any_player_can_reduce_prod(const TMStateData& d, int res_type, int amount) noexcept {
  for (int q = 0; q < d.num_players; ++q) {
    if (can_reduce_prod(d, q, res_type, amount)) return true;
  }
  return false;
}

int find_mining_bonus_res(const TMStateData& d, TMTileType tile) noexcept {
  const int mid = (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
  const auto& m = kMaps[at(mid)];
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (static_cast<TMTileType>(d.hex_tile[at(h)]) == tile) {
      if (m[at(h)].bonus_titanium > 0) return kStdTitanium;
      if (m[at(h)].bonus_steel > 0) return kStdSteel;
    }
  }
  return kStdNone;
}

std::array<int, kNumStdRes> robotic_workforce_prod_box(const TMStateData& d,
                                                       int player,
                                                       int target_card_id) noexcept {
  std::array<int, kNumStdRes> box{};
  if (target_card_id < 0 || target_card_id >= kNumProjectCards) return box;
  const auto& card = kCards[target_card_id];
  for (int r = 0; r < kNumStdRes; ++r) {
    box[at(r)] = static_cast<int>(card.delta_prod[at(r)]);
  }
  switch (target_card_id) {
    case 16:   // #017 Noctis City
    case 119:  // #120 Urbanized Area
      box[kStdEnergy] -= 1;
      break;
    case 199:  // #200 Immigrant City
      box[kStdEnergy] = -1;
      box[kStdMC] = -2;
      break;
    case 63: {  // #064 Mining Area
      const int r = find_mining_bonus_res(d, kTileMiningArea);
      if (r != kStdNone) box[at(r)] = 1;
      break;
    }
    case 66: {  // #067 Mining Rights
      const int r = find_mining_bonus_res(d, kTileMiningRights);
      if (r != kStdNone) box[at(r)] = 1;
      break;
    }
    case 206:  // #207 Medical Lab
      box[kStdMC] = effective_tag_count(d, player, kTagBuilding, true) / 2;
      break;
    default:
      break;
  }
  return box;
}

bool check_generic_req(const TMStateData& d, int player, const TMCardReq& req) noexcept {
  const int leeway = global_param_leeway(d, player);
  switch (req.type) {
    case TMReqType::kReqNone:
      return true;
    case TMReqType::kReqMinTemp:
      return static_cast<int>(d.temp) + leeway * kTempStep >= static_cast<int>(req.value);
    case TMReqType::kReqMaxTemp:
      return static_cast<int>(d.temp) - leeway * kTempStep <= static_cast<int>(req.value);
    case TMReqType::kReqMinOxy:
      return static_cast<int>(d.oxy) + leeway >= static_cast<int>(req.value);
    case TMReqType::kReqMaxOxy:
      return static_cast<int>(d.oxy) - leeway <= static_cast<int>(req.value);
    case TMReqType::kReqMinOcean:
      return static_cast<int>(d.oceans) + leeway >= static_cast<int>(req.value);
    case TMReqType::kReqMaxOcean:
      return static_cast<int>(d.oceans) - leeway <= static_cast<int>(req.value);
    case TMReqType::kReqMinTag:
      return req.sub_type < kNumTags && req.sub_type != kTagEvent &&
             effective_tag_count(d, player, req.sub_type, true) >= static_cast<int>(req.value);
    case TMReqType::kReqMinProd:
      return req.sub_type < kNumStdRes &&
             static_cast<int>(d.prod[at(player)][req.sub_type]) >= static_cast<int>(req.value);
    case TMReqType::kReqMinResource:
      return req.sub_type < kNumStdRes &&
             static_cast<int>(d.res[at(player)][req.sub_type]) >= static_cast<int>(req.value);
    case TMReqType::kReqMinCities: {
      const int cnt = req.all_players ? count_all_cities(d) : count_player_cities(d, player);
      return cnt >= static_cast<int>(req.value);
    }
    case TMReqType::kReqMinGreeneries: {
      const int cnt =
          req.all_players ? count_all_greeneries(d) : count_player_greeneries(d, player);
      return cnt >= static_cast<int>(req.value);
    }
    case TMReqType::kReqSpecial:
      // #135 Advanced Ecosystems: >=1 Plant, >=1 Animal, >=1 Microbe tag (incl. Wild).
      return has_all_tags_with_wild(d, player, {kTagPlant, kTagAnimal, kTagMicrobe});
  }
  return false;
}

}  // namespace

bool is_robotic_workforce_target(const TMStateData& d, int player, int target_card_id) noexcept {
  if (player < 0 || player >= d.num_players || target_card_id < 0 ||
      target_card_id >= kNumProjectCards) {
    return false;
  }
  if (d.played_by[at(target_card_id)] != player) return false;
  const auto& card = kCards[target_card_id];
  if (card.type == TMCardType::kEvent || card.tag_counts[kTagBuilding] == 0) return false;

  const auto box = robotic_workforce_prod_box(d, player, target_card_id);
  bool has_effect = (target_card_id == 206);  // #207 Medical Lab always has a productionBox.
  for (int r = 0; r < kNumStdRes; ++r) {
    if (box[at(r)] != 0) has_effect = true;
    if (box[at(r)] < 0 && !can_reduce_prod(d, player, r, -box[at(r)])) return false;
  }
  if (card.opp_delta_prod_type != kStdNone && card.opp_delta_prod_amt < 0) {
    has_effect = true;
    if (!any_player_can_reduce_prod(d, card.opp_delta_prod_type, -card.opp_delta_prod_amt)) {
      return false;
    }
  }
  return has_effect;
}

void apply_robotic_workforce_copy(TMState& st, int player, int target_card_id) {
  if (!is_robotic_workforce_target(st.data, player, target_card_id)) return;
  const auto box = robotic_workforce_prod_box(st.data, player, target_card_id);
  for (int r = 0; r < kNumStdRes; ++r) {
    if (box[at(r)] != 0) add_prod(st, player, r, box[at(r)]);
  }
  push_opp_attack_ops(st, player, target_card_id);
}

bool is_robotic_workforce_prelude_target(const TMStateData& d, int player,
                                         int target_prelude_id) noexcept {
  if (player < 0 || player >= d.num_players || target_prelude_id < 0 ||
      target_prelude_id >= kNumPreludes) {
    return false;
  }
  bool played = false;
  for (int i = 0; i < d.played_prelude_count[at(player)]; ++i) {
    if (d.played_preludes[at(player)][at(i)] == target_prelude_id) {
      played = true;
      break;
    }
  }
  if (!played) return false;
  const auto& pre = kPreludes[target_prelude_id];
  if (pre.tag_counts[kTagBuilding] == 0 && pre.tag_counts[kTagWild] == 0) return false;
  bool has_effect = false;
  for (int r = 0; r < kNumStdRes; ++r) {
    if (pre.delta_prod[at(r)] != 0) has_effect = true;
    if (pre.delta_prod[at(r)] < 0 && !can_reduce_prod(d, player, r, -pre.delta_prod[at(r)])) {
      return false;
    }
  }
  return has_effect;
}

void apply_robotic_workforce_copy_prelude(TMState& st, int player, int target_prelude_id) {
  if (!is_robotic_workforce_prelude_target(st.data, player, target_prelude_id)) return;
  const auto& pre = kPreludes[target_prelude_id];
  for (int r = 0; r < kNumStdRes; ++r) {
    if (pre.delta_prod[at(r)] != 0) add_prod(st, player, r, pre.delta_prod[at(r)]);
  }
}

bool check_card_req(const TMStateData& d, int player, int card_id) noexcept {
  if (player < 0 || player >= d.num_players || card_id < 0 || card_id >= kNumProjectCards) {
    return false;
  }
  const auto& card = kCards[card_id];
  if (!check_generic_req(d, player, card.req)) return false;

  for (int r = 0; r < kNumStdRes; ++r) {
    if (card.delta_prod[at(r)] < 0 && !can_reduce_prod(d, player, r, -card.delta_prod[at(r)])) {
      return false;
    }
  }
  if (card.draw_cards > 0 &&
      static_cast<int>(d.deck_size) + static_cast<int>(d.discard_size) <
          static_cast<int>(card.draw_cards)) {
    return false;
  }
  if (card.opp_delta_prod_type != kStdNone && card.opp_delta_prod_amt < 0 &&
      card_id != 124 && card_id != 159 && card_id != 200) {
    if (!any_player_can_reduce_prod(d, card.opp_delta_prod_type, -card.opp_delta_prod_amt)) {
      return false;
    }
  }

  switch (card_id) {
    case 15:   // #016 Domed Crater
    case 28:   // #029 Cupola City
    case 31:   // #032 Underground City
    case 107:  // #108 Open City
    case 181:  // #182 Corporate Stronghold
      return has_legal_city_hex(d, player, CityPlaceMode::kNormal);
    case 7:    // #008 Capital
      return has_legal_city_hex(d, player, CityPlaceMode::kCapital);
    case 16:   // #017 Noctis City
      return can_reduce_prod(d, player, kStdEnergy, 1) &&
             has_legal_city_hex(d, player, CityPlaceMode::kNoctis);
    case 19:   // #020 Research Outpost
      return has_legal_city_hex(d, player, CityPlaceMode::kIsolated);
    case 20:   // #021 Phobos Space Haven
      return d.hex_tile[62] == kTileEmpty;
    case 80:   // #081 Ganymede Colony
      return d.hex_tile[63] == kTileEmpty;
    case 119:  // #120 Urbanized Area
      return can_reduce_prod(d, player, kStdEnergy, 1) &&
             has_legal_city_hex(d, player, CityPlaceMode::kUrbanized);
    case 209:  // #P37 Lava Tube Settlement
      return can_reduce_prod(d, player, kStdEnergy, 1) &&
             has_legal_city_hex(d, player, CityPlaceMode::kLavaTube);
    case 199:  // #200 Immigrant City
      return can_reduce_prod(d, player, kStdEnergy, 1) &&
             (d.prod[at(player)][kStdMC] >= -4 || d.corp_of[at(player)] == 10) &&
             has_legal_city_hex(d, player, CityPlaceMode::kNormal);
    case 192:  // #193 Plantation
      return has_legal_greenery_hex(d, player, GreeneryPlaceMode::kNormal);
    case 58:   // #059 Mangrove
    case 173:  // #174 Protected Valley
      return has_legal_greenery_hex(d, player, GreeneryPlaceMode::kOceanReserved);
    case 115:  // #116 Artificial Lake
      return d.oceans >= kMaxOceans || has_legal_special_hex(d, player, TilePlaceMode::kLand);
    case 43:   // #044 Natural Preserve
      return has_legal_special_hex(d, player, TilePlaceMode::kIsolated);
    case 63:   // #064 Mining Area
      return has_legal_special_hex(d, player, TilePlaceMode::kMiningArea);
    case 65:   // #066 Land Claim
      return !legal_hexes_for_land_claim(d).empty();
    case 66:   // #067 Mining Rights
      return has_legal_special_hex(d, player, TilePlaceMode::kMiningRights);
    case 84:   // #085 Commercial District
    case 96:   // #097 Nuclear Zone
    case 198:  // #199 Restricted Area
      return has_legal_special_hex(d, player, TilePlaceMode::kLand);
    case 122:  // #123 Industrial Center
      return has_legal_special_hex(d, player, TilePlaceMode::kAdjCity);
    case 127:  // #128 Ecological Zone
      return has_legal_special_hex(d, player, TilePlaceMode::kAdjGreenery);
    case 139:  // #140 Lava Flows
      return has_legal_special_hex(d, player, TilePlaceMode::kVolcanic);
    case 141:  // #142 Mohole Area
      return has_legal_special_hex(d, player, TilePlaceMode::kOceanReserved);
    case 85: {  // #086 Robotic Workforce
      if (d.corp_of[at(player)] == 6 || d.corp_of[at(player)] == 15) return true;  // Mining Guild / Cheung Shing MARS
      for (int i = 0; i < d.played_prelude_count[at(player)]; ++i) {
        if (is_robotic_workforce_prelude_target(d, player, d.played_preludes[at(player)][at(i)])) {
          return true;
        }
      }
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (is_robotic_workforce_target(d, player, c)) return true;
      }
      return false;
    }
    case 121:  // #122 Moss
      return d.res[at(player)][kStdPlant] >= 1 || is_card_in_play(d, player, 73);
    case 145:  // #146 Nitrophilic Moss
      return d.res[at(player)][kStdPlant] >= 2 ||
             (d.res[at(player)][kStdPlant] >= 1 && is_card_in_play(d, player, 73));
    case 148:  // #149 CEO's Favorite Project
      return has_player_res_card(d, player, TMResType::kResNone, 1);
    case 151:  // #152 Insulation
      return d.prod[at(player)][kStdHeat] >= 1;
    case 189: {  // #190 Local Heat Trapping
      if (d.corp_of[at(player)] == 3) {  // Helion: must afford cost without dipping into 5 heat.
        const int net_cost = std::max(
            0, static_cast<int>(card.cost) - compute_card_discount(d, player, 189));
        return static_cast<int>(d.res[at(player)][kStdMC]) +
                   (static_cast<int>(d.res[at(player)][kStdHeat]) - 5) >=
               net_cost;
      }
      return true;
    }
    default:
      return true;
  }
}

namespace {

inline void push_city(TMState& st, int player, int card_id, CityPlaceMode mode) {
  st.push_op(PendingOp{PendingOpKind::kPlaceCity, static_cast<std::int8_t>(player),
                       static_cast<std::int16_t>(card_id), static_cast<std::int16_t>(mode), 0,
                       0});
}

inline void push_greenery(TMState& st, int player, int card_id, GreeneryPlaceMode mode) {
  st.push_op(PendingOp{PendingOpKind::kPlaceGreenery, static_cast<std::int8_t>(player),
                       static_cast<std::int16_t>(card_id), static_cast<std::int16_t>(mode), 0,
                       0});
}

inline void push_special_tile(TMState& st, int player, int card_id, TMTileType tile,
                              TilePlaceMode mode) {
  st.push_op(PendingOp{PendingOpKind::kPlaceSpecialTile, static_cast<std::int8_t>(player),
                       static_cast<std::int16_t>(card_id), static_cast<std::int16_t>(tile),
                       static_cast<std::int16_t>(mode), 0});
}

}  // namespace

void play_card_effect(TMState& st, int player, int card_id, std::mt19937_64& rng) {
  if (player < 0 || player >= st.data.num_players || card_id < 0 || card_id >= kNumProjectCards) {
    return;
  }
  auto& d = st.data;
  switch (card_id) {
    case 15:   // #016 Domed Crater
    case 28:   // #029 Cupola City
    case 31:   // #032 Underground City
    case 107:  // #108 Open City
    case 181:  // #182 Corporate Stronghold
      push_standard_card_effects(st, player, card_id, rng);
      push_city(st, player, card_id, CityPlaceMode::kNormal);
      break;
    case 7:  // #008 Capital
      push_standard_card_effects(st, player, card_id, rng);
      push_city(st, player, card_id, CityPlaceMode::kCapital);
      break;
    case 16: {  // #017 Noctis City
      push_standard_card_effects(st, player, card_id, rng);
      const int mid = (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
      const auto& m = kMaps[at(mid)];
      bool placed_noctis = false;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (m[at(h)].is_noctis) {
          place_tile(st, player, h, kTileCity, rng, true);
          placed_noctis = true;
          break;
        }
      }
      if (!placed_noctis) {
        push_city(st, player, card_id, CityPlaceMode::kNormal);
      }
      add_prod(st, player, kStdEnergy, -1);
      break;
    }
    case 209:  // #P37 Lava Tube Settlement
      push_standard_card_effects(st, player, card_id, rng);
      push_city(st, player, card_id, CityPlaceMode::kLavaTube);
      break;
    case 19:  // #020 Research Outpost
      push_city(st, player, card_id, CityPlaceMode::kIsolated);
      break;
    case 20:  // #021 Phobos Space Haven
      push_standard_card_effects(st, player, card_id, rng);
      if (d.hex_tile[62] == kTileEmpty) place_tile(st, player, 62, kTileCity, rng, false);
      break;
    case 80:  // #081 Ganymede Colony
      if (d.hex_tile[63] == kTileEmpty) place_tile(st, player, 63, kTileCity, rng, false);
      break;
    case 119:  // #120 Urbanized Area
      push_standard_card_effects(st, player, card_id, rng);
      add_prod(st, player, kStdEnergy, -1);
      push_city(st, player, card_id, CityPlaceMode::kUrbanized);
      break;
    case 199:  // #200 Immigrant City: PlaceCityTile triggers +1 MC prod before -1 energy / -2 MC prod.
      push_city(st, player, card_id, CityPlaceMode::kNormal);
      break;
    case 192:  // #193 Plantation
      push_greenery(st, player, card_id, GreeneryPlaceMode::kNormal);
      break;
    case 58:   // #059 Mangrove
    case 173:  // #174 Protected Valley
      push_standard_card_effects(st, player, card_id, rng);
      push_greenery(st, player, card_id, GreeneryPlaceMode::kOceanReserved);
      break;
    case 115:  // #116 Artificial Lake
      if (d.oceans < kMaxOceans) {
        push_special_tile(st, player, card_id, kTileOcean, TilePlaceMode::kLand);
      }
      break;
    case 43:  // #044 Natural Preserve
      push_standard_card_effects(st, player, card_id, rng);
      push_special_tile(st, player, card_id, kTileNaturalPreserve, TilePlaceMode::kIsolated);
      break;
    case 63:  // #064 Mining Area
      push_special_tile(st, player, card_id, kTileMiningArea, TilePlaceMode::kMiningArea);
      break;
    case 65:  // #066 Land Claim
      st.push_op(PendingOp{PendingOpKind::kLandClaim, static_cast<std::int8_t>(player),
                           static_cast<std::int16_t>(card_id), 0, 0, 0});
      break;
    case 66:  // #067 Mining Rights
      push_special_tile(st, player, card_id, kTileMiningRights, TilePlaceMode::kMiningRights);
      break;
    case 84:  // #085 Commercial District
      push_standard_card_effects(st, player, card_id, rng);
      push_special_tile(st, player, card_id, kTileCommercialDistrict, TilePlaceMode::kLand);
      break;
    case 96:  // #097 Nuclear Zone
      push_special_tile(st, player, card_id, kTileNuclearZone, TilePlaceMode::kLand);
      push_standard_card_effects(st, player, card_id, rng);
      break;
    case 122:  // #123 Industrial Center
      push_special_tile(st, player, card_id, kTileIndustrialCenter, TilePlaceMode::kAdjCity);
      break;
    case 127:  // #128 Ecological Zone
      push_special_tile(st, player, card_id, kTileEcologicalZone, TilePlaceMode::kAdjGreenery);
      break;
    case 139:  // #140 Lava Flows
      push_special_tile(st, player, card_id, kTileLavaFlows, TilePlaceMode::kVolcanic);
      push_standard_card_effects(st, player, card_id, rng);
      break;
    case 141:  // #142 Mohole Area
      push_standard_card_effects(st, player, card_id, rng);
      push_special_tile(st, player, card_id, kTileMoholeArea, TilePlaceMode::kOceanReserved);
      break;
    case 198:  // #199 Restricted Area
      push_special_tile(st, player, card_id, kTileRestrictedArea, TilePlaceMode::kLand);
      break;
    case 36:  // #037 Nitrogen-Rich Asteroid
      push_standard_card_effects(st, player, card_id, rng);
      add_prod(st, player, kStdPlant,
               effective_tag_count(d, player, kTagPlant, true) >= 3 ? 4 : 1);
      break;
    case 50:   // #051 Miranda Resort
    case 136:  // #137 Cartel
      add_prod(st, player, kStdMC, effective_tag_count(d, player, kTagEarth, true));
      break;
    case 95:  // #096 Greenhouses
      add_res(st, player, kStdPlant, count_all_cities(d));
      break;
    case 98: {  // #099 Toll Station (opponents' Space tags only; Wild tags do NOT count)
      int opp_space = 0;
      for (int q = 0; q < d.num_players; ++q) {
        if (q != player) opp_space += effective_tag_count(d, q, kTagSpace, false);
      }
      add_prod(st, player, kStdMC, opp_space);
      break;
    }
    case 101:  // #102 Power Grid
      add_prod(st, player, kStdEnergy, effective_tag_count(d, player, kTagPower, true));
      break;
    case 106: {  // #107 Media Archives
      int total_events = 0;
      for (int q = 0; q < d.num_players; ++q) {
        total_events += static_cast<int>(d.event_count[at(q)]);
      }
      add_res(st, player, kStdMC, total_events);
      break;
    }
    case 128: {  // #129 Zeppelins
      int mars_cities = 0;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (is_city_tile(static_cast<TMTileType>(d.hex_tile[at(h)]))) ++mars_cities;
      }
      add_prod(st, player, kStdMC, mars_cities);
      break;
    }
    case 129:  // #130 Worms
      add_prod(st, player, kStdPlant, effective_tag_count(d, player, kTagMicrobe, true) / 2);
      break;
    case 147:  // #148 Insects
      add_prod(st, player, kStdPlant, effective_tag_count(d, player, kTagPlant, true));
      break;
    case 174:  // #175 Satellites
      add_prod(st, player, kStdMC, effective_tag_count(d, player, kTagSpace, true));
      break;
    case 188:  // #189 Energy Saving
      add_prod(st, player, kStdEnergy, count_all_cities(d));
      break;
    case 196:  // #197 Terraforming Ganymede
      gain_tr(st, player, effective_tag_count(d, player, kTagJovian, true));
      break;
    case 206:  // #207 Medical Lab
      add_prod(st, player, kStdMC, effective_tag_count(d, player, kTagBuilding, true) / 2);
      break;
    case 146:  // #147 Herbivores
      push_standard_card_effects(st, player, card_id, rng);
      ++d.card_res[146];
      break;
    case 156:  // #157 Nitrite Reducing Bacteria
      d.card_res[156] = static_cast<std::int16_t>(d.card_res[156] + 3);
      break;
    case 171:  // #172 Pets
      ++d.card_res[171];
      break;
    case 121:  // #122 Moss
    case 145: {  // #146 Nitrophilic Moss
      const int plant_loss = (card_id == 121) ? 1 : 2;
      add_prod(st, player, kStdPlant, plant_loss);
      if (is_card_in_play(d, player, 73)) {
        // OSS bespokePlay allows plants to dip temporarily to -1 before Viral Enhancers adds +1.
        d.res[at(player)][kStdPlant] =
            static_cast<std::int16_t>(static_cast<int>(d.res[at(player)][kStdPlant]) - plant_loss);
      } else {
        add_res(st, player, kStdPlant, -plant_loss);
      }
      break;
    }
    case 194:  // #195 Indentured Workers
      d.indentured_discount[at(player)] = 8;
      break;
    case 205:  // #206 Special Design
      d.req_leeway_next[at(player)] = 2;
      break;
    case 18:  // #019 Imported Hydrogen
      if (!has_player_res_card(d, player, TMResType::kResMicrobe) &&
          !has_player_res_card(d, player, TMResType::kResAnimal)) {
        add_res(st, player, kStdPlant, 3);
      } else {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, static_cast<std::int8_t>(player), 18,
                             0, 0, 0});
      }
      push_standard_card_effects(st, player, card_id, rng);
      break;
    case 25:  // #026 Eos Chasma National Park
      push_standard_card_effects(st, player, card_id, rng);
      if (has_player_res_card(d, player, TMResType::kResAnimal)) {
        st.push_op(PendingOp{PendingOpKind::kAddCardRes, static_cast<std::int8_t>(player), 25,
                             static_cast<std::int16_t>(TMResType::kResAnimal), 1, 0});
      }
      break;
    case 49:   // #050 Virus
    case 114:  // #115 Artificial Photosynthesis
    case 120:  // #121 Sabotage
      st.push_op(PendingOp{PendingOpKind::kChooseBranch, static_cast<std::int8_t>(player),
                           static_cast<std::int16_t>(card_id), 0, 0, 0});
      break;
    case 85:  // #086 Robotic Workforce
      st.push_op(PendingOp{PendingOpKind::kCopyBuildingProd, static_cast<std::int8_t>(player), 85,
                           0, 0, op_flag::kMandatory});
      break;
    case 123:  // #124 Hired Raiders
      st.push_op(PendingOp{PendingOpKind::kStealRes, static_cast<std::int8_t>(player), 123, 0, 0,
                           0});
      break;
    case 142:  // #143 Large Convoy
      if (!has_player_res_card(d, player, TMResType::kResAnimal)) {
        add_res(st, player, kStdPlant, 5);
      } else {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, static_cast<std::int8_t>(player), 142,
                             0, 0, 0});
      }
      push_standard_card_effects(st, player, card_id, rng);
      break;
    case 148:  // #149 CEO's Favorite Project
      st.push_op(PendingOp{PendingOpKind::kAddCardRes, static_cast<std::int8_t>(player), 148,
                           static_cast<std::int16_t>(TMResType::kResNone), 1,
                           op_flag::kMandatory});
      break;
    case 151:  // #152 Insulation
      st.push_op(PendingOp{PendingOpKind::kSelectAmount, static_cast<std::int8_t>(player), 151, 1,
                           d.prod[at(player)][kStdHeat], op_flag::kMandatory});
      break;
    case 159:  // #160 Power Supply Consortium
    case 200:  // #201 Energy Tapping
      if (d.prod[at(player)][kStdEnergy] == 0 && d.prod[at(1 - player)][kStdEnergy] > 0) {
        add_prod(st, 1 - player, kStdEnergy, -1);
        add_prod(st, player, kStdEnergy, 1);
      } else {
        push_standard_card_effects(st, player, card_id, rng);
      }
      break;
    case 162:  // #163 Imported Nitrogen
      push_standard_card_effects(st, player, card_id, rng);
      if (has_player_res_card(d, player, TMResType::kResMicrobe)) {
        st.push_op(PendingOp{PendingOpKind::kAddCardRes, static_cast<std::int8_t>(player), 162,
                             static_cast<std::int16_t>(TMResType::kResMicrobe), 3, 0});
      }
      if (has_player_res_card(d, player, TMResType::kResAnimal)) {
        st.push_op(PendingOp{PendingOpKind::kAddCardRes, static_cast<std::int8_t>(player), 162,
                             static_cast<std::int16_t>(TMResType::kResAnimal), 2, 0});
      }
      break;
    case 169:  // #170 Aerobraked Ammonia Asteroid
      push_standard_card_effects(st, player, card_id, rng);
      if (has_player_res_card(d, player, TMResType::kResMicrobe)) {
        st.push_op(PendingOp{PendingOpKind::kAddCardRes, static_cast<std::int8_t>(player), 169,
                             static_cast<std::int16_t>(TMResType::kResMicrobe), 2, 0});
      }
      break;
    case 187:  // #188 Flooding
      if (d.oceans < kMaxOceans && has_legal_ocean_hex(d, player)) {
        st.push_op(PendingOp{PendingOpKind::kFloodingPenalty, static_cast<std::int8_t>(player),
                             187, 4, 0, 0});
      }
      push_standard_card_effects(st, player, card_id, rng);
      break;
    case 189:  // #190 Local Heat Trapping
      push_standard_card_effects(st, player, card_id, rng);
      if (!has_player_res_card(d, player, TMResType::kResAnimal)) {
        add_res(st, player, kStdPlant, 4);
      } else {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, static_cast<std::int8_t>(player), 189,
                             0, 0, 0});
      }
      break;
    default:
      push_standard_card_effects(st, player, card_id, rng);
      break;
  }
}

}  // namespace board_ai::terraformingmars
